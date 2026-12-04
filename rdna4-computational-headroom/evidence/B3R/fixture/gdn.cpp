#include "ggml-backend-impl.h"
#include <hip/hip_runtime_api.h>
#include <limits>
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <openssl/sha.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using F=std::vector<float>;
using D=std::vector<double>;
static constexpr int W=128,H=48,HK=16,QWIDTH=W*HK,VWIDTH=W*H,STRIDE=2*QWIDTH+VWIDTH,STATE=H*W*W;
static void require(bool b,const char* why){if(!b)throw std::runtime_error(why);}
template<class V>static std::string hash(const V& v){
 unsigned char h[32];SHA256(reinterpret_cast<const unsigned char*>(v.data()),v.size()*sizeof(v[0]),h);
 std::ostringstream s;for(auto c:h)s<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c);return s.str();
}
struct Rng{
 uint32_t s;
 float unit(){s^=s<<13;s^=s>>17;s^=s<<5;return float(s>>8)/16777216.0f;}
 float sym(){return unit()*2-1;}
};
static bool stress(){return std::getenv("B3_STRESS")!=nullptr;}
static std::string arm(){return std::string(std::getenv("GGML_CUDA_GDN_CHUNKED"))=="1" ? "chunked":"recurrent";}
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();}
struct Inputs{
 int n;F q,k,packed,g,b,s;
 Inputs(int n):n(n),q(n*QWIDTH),k(n*QWIDTH),packed(n*STRIDE),g(n*H),b(n*H),s(STATE){
  Rng qr{20539},kr{71129},vr{19079},gr{54371},br{28123},sr{91009};
  auto fill_unit=[](F& a,Rng& rng){for(size_t off=0;off<a.size();off+=W){
   double e=0;for(int i=0;i<W;i++){a[off+i]=rng.sym();e+=double(a[off+i])*a[off+i];}
   double scale=1.0/std::sqrt(e+1.e-6);for(int i=0;i<W;i++)a[off+i]=float(a[off+i]*scale);
  }};
  fill_unit(q,qr);fill_unit(k,kr);
  for(int t=0;t<n;t++)for(int c=0;c<VWIDTH;c++)packed[t*STRIDE+2*QWIDTH+c]=vr.sym();
  for(auto& x:g)x=-(0.005f+0.04f*gr.unit());
  for(auto& x:b)x=0.25f+0.5f*br.unit();
  for(auto& x:s)x=sr.sym()/8;
  if(stress()){
   for(int t=0;t<n;t++) for(int h=0;h<H;h++){
    int j=(t/64+h)%W;
    if(t%64==0||t%64==63||t==n-17||t==n-16){
     packed[t*STRIDE+2*QWIDTH+h*W+j]+=(t%2?-3.f:3.f);
     b[t*H+h]=0.91f;
    }
    g[t*H+h]=(t%64==0 ? -0.125f : -0.001f);
   }
  }
 }
 void identities(){std::cout<<"{\"inputs\":[\""<<hash(q)<<"\",\""<<hash(k)<<"\",\""<<hash(packed)<<"\",\""<<hash(g)<<"\",\""<<hash(b)<<"\",\""<<hash(s)<<"\"]}"<<std::endl;}
};
static std::string filename(int n){return (stress()?std::string("scratch/stress-"):std::string("scratch/reference-"))+std::to_string(n)+".f64";}
static void oracle(const Inputs& a){
 // State uses mathematical [key][value] coordinates internally. Transpose only at the file boundary.
 int n=a.n;D result(size_t(n)*VWIDTH+STATE);double scale=1/std::sqrt(double(W));
 for(int h=0;h<H;h++){
  D S(W*W);
  for(int i=0;i<W;i++)for(int j=0;j<W;j++)S[i*W+j]=a.s[(h*W+j)*W+i];
  for(int t=0;t<n;t++){
   const float *k=&a.k[(t*HK+h%HK)*W],*q=&a.q[(t*HK+h%HK)*W];
   const float *v=&a.packed[t*STRIDE+2*QWIDTH+h*W];
   double decay=std::exp(double(a.g[t*H+h])),beta=a.b[t*H+h];
   std::array<double,W> predicted{},delta{},output{};
   for(int i=0;i<W;i++)for(int j=0;j<W;j++)predicted[j]+=k[i]*S[i*W+j];
   for(int j=0;j<W;j++)delta[j]=beta*(v[j]-decay*predicted[j]);
   for(int i=0;i<W;i++)for(int j=0;j<W;j++){
    double z=decay*S[i*W+j]+k[i]*delta[j];S[i*W+j]=z;output[j]+=q[i]*z;}
   for(int j=0;j<W;j++)result[(t*H+h)*W+j]=output[j]*scale;
  }
  for(int i=0;i<W;i++)for(int j=0;j<W;j++)result[n*VWIDTH+(h*W+j)*W+i]=S[i*W+j];
 }
 std::ofstream f(filename(n),std::ios::binary);f.write(reinterpret_cast<const char*>(result.data()),result.size()*8);f.close();require(bool(f),"reference write");
 std::cout<<"{\"reference_sha256\":\""<<hash(result)<<"\",\"values\":"<<result.size()<<"}"<<std::endl;
 if(n==512){std::ofstream trace("scratch/oracle-check.f32",std::ios::binary);int h=35,col=79;
  auto wr=[&](const float *x,int count){trace.write(reinterpret_cast<const char*>(x),4*count);};
  wr(&a.s[(h*W+col)*W],W);
  for(int t=0;t<n;t++){wr(&a.q[(t*HK+h%HK)*W],W);wr(&a.k[(t*HK+h%HK)*W],W);wr(&a.packed[t*STRIDE+2*QWIDTH+h*W+col],1);wr(&a.g[t*H+h],1);wr(&a.b[t*H+h],1);}
 }
}
struct Metrics{ double worst_l2=0,worst_peak=0;bool finite=true;
 bool pass()const{return finite && worst_l2<=.02 && worst_peak<=.04;}};
static Metrics metric(const float* x,const double* y,int steps,int width){
 Metrics m;for(int h=0;h<H;h++){double se=0,en=0,peak=0,delta=0;
  for(int t=0;t<steps;t++){auto off=(size_t(t)*H+h)*width;
   for(int i=0;i<width;i++){
    double d=x[off+i]-y[off+i];m.finite &= std::isfinite(d);se+=d*d;en+=y[off+i]*y[off+i];peak=std::max(peak,std::abs(y[off+i]));delta=std::max(delta,std::abs(d));}}
  require(en>0 && peak>0,"zero oracle norm");m.worst_l2=std::max(m.worst_l2,std::sqrt(se/en));m.worst_peak=std::max(m.worst_peak,delta/peak);}
 return m;
}
static auto sensor(){
 auto dir=std::string(std::getenv("B2_HWMON"));std::array<long long,3> out{};int i=0;
 for(auto name:{"freq1_input","freq2_input","temp2_input"}){std::ifstream f(dir+"/"+name);f>>out[i++];require(bool(f),"sensor");}return out;
}
static void device(Inputs& a,const std::string& mode,const char* plugin,const char* name){
 auto setup=Clock::now(); const int n=a.n;require(ggml_backend_load(plugin),"GGML plugin");
 auto d=ggml_backend_dev_by_name(name);require(d && ggml_backend_dev_type(d)==GGML_BACKEND_DEVICE_TYPE_GPU,"device");
 auto be=ggml_backend_dev_init(d,nullptr);require(be,"backend");
 auto ctx=ggml_init({1<<20,nullptr,true});require(ctx,"context");
 auto tensor=[&](int x,int h,int t){return ggml_new_tensor_4d(ctx,GGML_TYPE_F32,x,h,t,1);};
 auto q=tensor(W,HK,n), k=tensor(W,HK,n), backing=tensor(STRIDE,1,n),gate=tensor(1,H,n),beta=tensor(1,H,n),state=tensor(W,W,H);
 auto v=ggml_view_4d(ctx,backing,W,H,n,1,W*4,STRIDE*4,size_t(n)*STRIDE*4,2*QWIDTH*4);
 auto y=ggml_gated_delta_net_ext(ctx,q,k,v,gate,beta,state,nullptr,nullptr,nullptr,nullptr,false);
 require(ggml_backend_supports_op(be,y),"backend rejects Gated DeltaNet");
 auto graph=ggml_new_graph_custom(ctx,16,false);ggml_build_forward_expand(graph,y);
 auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);require(buf,"buffers");
 auto set=[](ggml_tensor* t,const F& z){require(ggml_nbytes(t)==z.size()*4,"input extent");ggml_backend_tensor_set(t,z.data(),0,z.size()*4);};
 std::cerr<<"B3_SETUP_US "<<elapsed(setup)<<"\n";auto upload=Clock::now();
 set(q,a.q);set(k,a.k);set(backing,a.packed);set(gate,a.g);set(beta,a.b);set(state,a.s);
 ggml_backend_synchronize(be);std::cerr<<"B3_UPLOAD_US "<<elapsed(upload)<<"\n";
 auto bytes=ggml_nbytes(y);size_t head=size_t(n)*VWIDTH;require(bytes==(head+STATE)*4,"output extent");
 require(n==2048 && !stress(),"primary fixture only");
 const bool traced=(mode=="trace");
 require(traced || mode=="continuous","run mode");
 constexpr int batch=16,warm=64,scored=5;
 const int observations=traced ? 1 : warm+scored;
 D ref(head+STATE);
 std::ifstream rf(filename(n),std::ios::binary);
 rf.read(reinterpret_cast<char*>(ref.data()),ref.size()*sizeof(double));
 require(bool(rf) && rf.peek()==EOF,"full independent reference");
 std::string expected;
 std::ifstream digest("../rdna4-b3-gdn/results/"+arm()+"-2048.digest");
 require(bool(digest>>expected)&&expected.size()==64,"B3 expected digest");
 F actual(head+STATE);
 auto verify_inputs=[&]{
  for(const auto& entry:std::array<std::pair<ggml_tensor*,const F*>,6>{{
     {q,&a.q},{k,&a.k},{backing,&a.packed},{gate,&a.g},{beta,&a.b},{state,&a.s}}}){
   auto& original=*entry.second;
   F copy(original.size());
   ggml_backend_tensor_get(entry.first,copy.data(),0,original.size()*sizeof(float));
   require(std::memcmp(copy.data(),original.data(),original.size()*sizeof(float))==0,"mutated device input");
  }
 };
 auto validate=[&](const char* phase){
  ggml_backend_tensor_get(y,actual.data(),0,bytes);
  auto dig=hash(actual);
  auto o=metric(actual.data(),ref.data(),n,W);
  auto last=metric(actual.data()+head,ref.data()+head,1,W*W);
  require(o.pass() && last.pass() && dig==expected,"boundary reference or B3 digest mismatch");
  const size_t output_index=W,state_index=head+W*W+17;
  const float saved=actual[output_index];actual[output_index]+=16;
  bool bad_o=!metric(actual.data(),ref.data(),n,W).pass();
  actual[output_index]=saved;actual[state_index]+=16;
  bool bad_s=!metric(actual.data()+head,ref.data()+head,1,W*W).pass();
  require(bad_o && bad_s,"negative controls");
  verify_inputs();
  std::cout<<std::setprecision(12)<<"{\"boundary\":\""<<phase<<"\",\"output_l2\":"<<o.worst_l2
   <<",\"output_peak\":"<<o.worst_peak<<",\"state_l2\":"<<last.worst_l2<<",\"state_peak\":"<<last.worst_peak
   <<",\"finite\":true,\"bad_output_rejected\":true,\"bad_state_rejected\":true,\"six_inputs_bitwise_equal\":true,\"digest\":\""<<dig<<"\"}"<<std::endl;
 };
 verify_inputs();
 require(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS,"preflight compute");
 validate("before");
 // Poison the destination only, outside timing, to exclude reuse of a previous output.
 std::fill(actual.begin(),actual.end(),std::numeric_limits<float>::quiet_NaN());
 ggml_backend_tensor_set(y,actual.data(),0,bytes); ggml_backend_synchronize(be);
 // The pinned ggml HIP event adapter records event.context on cuda_ctx->stream().
 hipEvent_t raw[batch+1]{}; ggml_backend_event markers[batch+1]{};
 auto hipcheck=[](hipError_t rc){require(rc==hipSuccess,hipGetErrorString(rc));};
 for(int i=0;i<=batch;i++){
  hipcheck(hipEventCreateWithFlags(&raw[i],hipEventDefault));markers[i]={d,static_cast<void*>(raw[i])};
 }
 struct Observation{double wall;float device_ms;std::array<float,batch> per_graph_ms;std::array<long long,3> before,after;};
 std::vector<Observation> records(observations);
 for(auto& x:records){
  x.before=sensor();auto start=Clock::now();
  ggml_backend_event_record(&markers[0],be);
  for(int i=0;i<batch;i++){
   require(ggml_backend_graph_compute_async(be,graph)==GGML_STATUS_SUCCESS,"eager graph enqueue");
   ggml_backend_event_record(&markers[i+1],be);
  }
  ggml_backend_synchronize(be);
  x.wall=elapsed(start);x.after=sensor();
  hipcheck(hipEventElapsedTime(&x.device_ms,raw[0],raw[batch]));
  for(int i=0;i<batch;i++){
   hipcheck(hipEventElapsedTime(&x.per_graph_ms[i],raw[i],raw[i+1]));
   require(std::isfinite(x.per_graph_ms[i])&&x.per_graph_ms[i]>0,"invalid device event");
  }
  require(std::isfinite(x.device_ms) && x.device_ms>0 && x.wall>0,"invalid batch time");
 }
 // Persist timing evidence even if the subsequent boundary check fails.
 for(int j=0;j<observations;j++){
  const auto& x=records[j];
  std::cout<<"{\"iteration\":"<<j<<",\"wall_us\":"<<x.wall<<",\"device_us\":"<<1000.*x.device_ms
   <<",\"before\":["<<x.before[0]<<","<<x.before[1]<<","<<x.before[2]<<"],\"after\":["<<x.after[0]<<","<<x.after[1]<<","<<x.after[2]<<"],\"launch_event_us\":[";
  for(int i=0;i<batch;i++)std::cout<<(i?",":"")<<1000.*x.per_graph_ms[i];
  std::cout<<"]}\n";
 }
 std::cout.flush();validate("after");
 for(auto ev:raw)hipcheck(hipEventDestroy(ev));
 ggml_backend_buffer_free(buf);ggml_free(ctx);ggml_backend_free(be);
}
int main(int argc,char**argv){try{
 require(argc==3||argc==5,"mode T [plugin device]");int n=std::stoi(argv[2]);require(n==512||n==2048||n==4096,"extent");
 auto prep=Clock::now();Inputs a(n);std::cerr<<"B3_INPUT_PREP_US "<<elapsed(prep)<<"\n";a.identities();if(argc==3 && std::string(argv[1])=="oracle")oracle(a);else{require(argc==5,"arguments");device(a,argv[1],argv[3],argv[4]);}return 0;
}catch(const std::exception& e){std::cerr<<"B2_STOP "<<e.what()<<std::endl;return 1;}}
