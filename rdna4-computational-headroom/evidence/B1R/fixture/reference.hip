// A fixed coalesced, read-only shader baseline. Each float4 is consumed exactly once.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
static void ck(hipError_t e){if(e!=hipSuccess){std::fprintf(stderr,"%s\n",hipGetErrorString(e));std::exit(1);}}
__global__ void b1_read_only(const float4 *data,size_t size,float *result){
    unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;unsigned stride=blockDim.x*gridDim.x;
    float4 acc={0,0,0,0};
    for(size_t i=tid;i<size;i+=stride){auto v=data[i];acc.x+=v.x;acc.y+=v.y;acc.z+=v.z;acc.w+=v.w;}
    result[tid]=(acc.x+acc.y)+(acc.z+acc.w);
}
#include "telemetry.hpp"
int main(){
    int ndev=0;ck(hipGetDeviceCount(&ndev));if(ndev!=1)return 1;
    char bus[32];ck(hipDeviceGetPCIBusId(bus,sizeof(bus),0));std::fprintf(stderr,"HIP PCI %s\n",bus);
    if(std::string(bus)!="selected PCI device")return 1;
    constexpr size_t bytes=uint64_t(5120)*248320/256*144, nf=bytes/4;
    const unsigned grid=512,block=256,nt=grid*block;
    float4 *device;float *out;ck(hipMalloc(&device,bytes));ck(hipMalloc(&out,nt*4));
    std::vector<float> host(1<<18),partial(nt);double expected=0;
    uint32_t state=101;
    for(size_t pos=0;pos<nf;pos+=host.size()){
        size_t size=std::min(host.size(),nf-pos);
        for(size_t i=0;i<size;++i){state^=state<<13;state^=state>>17;state^=state<<5;
            host[i]=float(state&0xfffff)/1048576.f;expected+=host[i];}
        ck(hipMemcpy(reinterpret_cast<float*>(device)+pos,host.data(),size*4,hipMemcpyHostToDevice));
    }
    hipEvent_t a,b;ck(hipEventCreate(&a));ck(hipEventCreate(&b));
    for(int rep=0;rep<69;++rep){ck(hipDeviceSynchronize());auto before=observed();auto t=std::chrono::steady_clock::now();ck(hipEventRecord(a));
        hipLaunchKernelGGL(b1_read_only,dim3(grid),dim3(block),0,0,device,nf/4,out);
        ck(hipGetLastError());ck(hipEventRecord(b));ck(hipEventSynchronize(b));auto t1=std::chrono::steady_clock::now();
        auto after=observed();mark_clock(rep,0,before,after);float ms;ck(hipEventElapsedTime(&ms,a,b));ck(hipMemcpy(partial.data(),out,nt*4,hipMemcpyDeviceToHost));
        double sum=0;for(float x:partial)sum+=x;
        if(!std::isfinite(sum)||std::abs(sum-expected)>expected*1e-5)return 2;
        std::printf("{\"rep\":%d,\"read_bytes\":%zu,\"write_bytes\":%u,\"event_ms\":%.8g,\"wall_us\":%.8g,\"checksum_rel_error\":%.8g}\n",
                    rep,bytes,nt*4,ms,std::chrono::duration<double,std::micro>(t1-t).count(),std::abs(sum-expected)/expected);}
    ck(hipEventDestroy(b));ck(hipEventDestroy(a));ck(hipFree(device));ck(hipFree(out));return 0;
}
