#include "ggml.h"
#include "telemetry.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void test(bool ok,const char *s){if(!ok)throw std::runtime_error(s);}
static uint64_t next(uint64_t &s){
    uint64_t z=(s+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
// Native layout: two fp16 scales, 12 packed 6-bit group parameters, 128 nibbled bytes.
static void block(uint8_t *p,uint64_t &state){
    uint16_t a=0x1800|(next(state)&1023),b=0x1800|(next(state)&1023);
    memcpy(p,&a,2);memcpy(p+2,&b,2);
    // All bit patterns in the scale/min packing are valid, so sample encoded fields directly.
    for(int i=4;i<144;i+=4){uint32_t w=next(state);memcpy(p+i,&w,4);}
}
static double half_scale(const uint8_t *p){
    uint16_t a;memcpy(&a,p,2);return std::ldexp(1.0+(a&1023)/1024.0,int(a>>10)-15);
}
static void unpack(const uint8_t *p,double *w){
    double d=half_scale(p),m=half_scale(p+2);const uint8_t *s=p+4,*q=p+16;
    for(int g=0;g<8;++g){
        int sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        for(int j=0;j<32;++j)w[g*32+j]=d*sc*((q[(g/2)*32+j]>>(4*(g%2)))&15)-m*mn;
    }
}
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();}
struct Arm{int n;ggml_context *ctx;ggml_tensor *x,*y;ggml_backend_buffer_t buf;ggml_cgraph *graph;};
static void compare(const std::vector<double>&ref,const std::vector<float>&actual){
    double err=0,en=0,peak=0,delta=0;
    for(size_t i=0;i<ref.size();++i){test(std::isfinite(actual[i]),"nonfinite result");double e=actual[i]-ref[i];err+=e*e;en+=ref[i]*ref[i];delta=std::max(delta,std::abs(e));peak=std::max(peak,std::abs(ref[i]));}
    test(en>0 && std::sqrt(err/en)<=.01 && delta<=.02*peak,"FP64 operator oracle");
}
static int run(int argc,char **argv){
    test(argc==7,"q4 PLUGIN DEVICE K M REPS SCOPE");int K=std::stoi(argv[3]),M=std::stoi(argv[4]),reps=std::stoi(argv[5]);
    test(K%256==0 && K>0 && M>=32 && reps==69,"shape");
    test(ggml_backend_load(argv[1]),"backend load");auto dev=ggml_backend_dev_by_name(argv[2]);test(dev,"device");
    auto be=ggml_backend_dev_init(dev,nullptr);test(be,"backend open");
    test(ggml_blck_size(GGML_TYPE_Q4_K)==256 && ggml_type_size(GGML_TYPE_Q4_K)==144,"native layout");
    auto wc=ggml_init({1U<<16,nullptr,true});auto w=ggml_new_tensor_2d(wc,GGML_TYPE_Q4_K,K,M);
    auto wb=ggml_backend_alloc_ctx_tensors(wc,be);test(wb,"weight allocation");
    ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t row_bytes=ggml_row_size(GGML_TYPE_Q4_K,K);
    std::set<int> rows={0,M-1};uint64_t rs=16017;while(rows.size()<32)rows.insert(next(rs)%M);
    std::vector<float>xhost(size_t(K)*16);uint64_t seed=197;for(size_t i=0;i<xhost.size();++i)xhost[i]=(i%32==0?127:int(next(seed)%251)-125)/64.f;
    std::vector<double>ref(rows.size()*16),decoded(256);std::vector<int> idx(rows.begin(),rows.end());
    std::vector<uint8_t> bytes(16*row_bytes);seed=17031;auto start=Clock::now();
    for(int r=0;r<M;r+=16){
        int nr=std::min(16,M-r);
        for(size_t off=0;off<nr*row_bytes;off+=144)block(bytes.data()+off,seed);
        for(auto it=rows.lower_bound(r);it!=rows.end() && *it<r+nr;++it){
            size_t ri=std::lower_bound(idx.begin(),idx.end(),*it)-idx.begin();
            for(int k=0;k<K;k+=256){auto src=bytes.data()+(*it-r)*row_bytes+k/256*144;unpack(src,decoded.data());
                if(*it==0 && k==0){std::array<float,256> native{};ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(src,native.data(),256);
                    for(int j=0;j<256;++j)test(std::abs(native[j]-decoded[j])<1e-6,"independent block decode");}
                for(int n=0;n<16;++n){double sum=0;for(int j=0;j<256;++j)sum+=decoded[j]*xhost[n*K+k+j];ref[n*idx.size()+ri]+=sum;}
            }
        }
        ggml_backend_tensor_set(w,bytes.data(),r*row_bytes,nr*row_bytes);
    }
    ggml_backend_synchronize(be);double setup=elapsed(start);
    std::vector<int> widths=std::string(argv[6])=="small-cache"?std::vector<int>{5,8}:std::vector<int>{1,3,5,8,16};
    std::cout<<"{\"setup_us\":"<<setup<<",\"weights_bytes\":"<<ggml_nbytes(w)<<",\"k\":"<<K<<",\"m\":"<<M<<"}"<<std::endl;
    std::vector<Arm> arms;
    for(int n:widths){Arm a{};a.n=n;a.ctx=ggml_init({1U<<20,nullptr,true});a.x=ggml_new_tensor_2d(a.ctx,GGML_TYPE_F32,K,n);
        a.y=ggml_mul_mat(a.ctx,w,a.x);test(ggml_backend_supports_op(be,a.y),"device rejects mul_mat");
        a.graph=ggml_new_graph_custom(a.ctx,16,false);ggml_build_forward_expand(a.graph,a.y);a.buf=ggml_backend_alloc_ctx_tensors(a.ctx,be);test(a.buf,"operand allocation");
        ggml_backend_tensor_set(a.x,xhost.data(),0,K*n*sizeof(float));arms.push_back(a);}
    for(int rep=0;rep<reps;++rep)for(size_t i=0;i<arms.size();++i){
        size_t slot=(i+rep)%arms.size();auto &a=arms[slot];ggml_backend_synchronize(be);
        std::cerr<<"Q4_PHASE rep="<<rep<<" columns="<<a.n<<" begin"<<std::endl;
        auto before=observed();auto t=Clock::now();test(ggml_backend_graph_compute(be,a.graph)==GGML_STATUS_SUCCESS,"graph execution");ggml_backend_synchronize(be);
        double us=elapsed(t);auto after=observed();mark_clock(rep,a.n,before,after);std::cerr<<"Q4_PHASE end"<<std::endl;
        std::vector<float>ans(a.n*idx.size()),full(size_t(M)*a.n);
        ggml_backend_tensor_get(a.y,full.data(),0,full.size()*4);
        test(std::all_of(full.begin(),full.end(),[](float x){return std::isfinite(x);}),"nonfinite output");
        for(int c=0;c<a.n;++c)for(size_t r=0;r<idx.size();++r)ans[c*idx.size()+r]=full[c*M+idx[r]];
        std::vector<double>truth(ref.begin(),ref.begin()+ans.size());compare(truth,ans);
        if(rep==0){auto corrupt=ans;corrupt[0]+=1e6f;bool rejected=false;try{compare(truth,corrupt);}catch(const std::runtime_error&){rejected=true;}test(rejected,"negative control");}
        std::cout<<"{\"rep\":"<<rep<<",\"n\":"<<a.n<<",\"compute_sync_us\":"<<us<<",\"checked_rows\":"<<idx.size()<<",\"finite_outputs\":"<<full.size()<<",\"oracle\":\"PASS\"}"<<std::endl;
    }
    for(auto &a:arms){ggml_backend_buffer_free(a.buf);ggml_free(a.ctx);}ggml_backend_buffer_free(wb);ggml_free(wc);ggml_backend_free(be);return 0;
}
int main(int argc,char **argv){try{return run(argc,argv);}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
