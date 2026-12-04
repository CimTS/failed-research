// Read host-visible telemetry outside both timers. Sysfs sensors may cache values.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>
struct Sensors {
 long long t,core,mem,junction;
};
static long long sensor(const char *name) {
 std::string p=std::string(std::getenv("B1R_HWMON"))+"/"+name;
 FILE *f=std::fopen(p.c_str(),"r");
 long long n=0;if(!f) throw std::runtime_error("missing sensor");
 int rc=std::fscanf(f,"%lld",&n);std::fclose(f);
 if(rc!=1)throw std::runtime_error("invalid sensor");
 return n;
}
static Sensors observed() {
 using namespace std::chrono;
 return {duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count(),
         sensor("freq1_input"),sensor("freq2_input"),sensor("temp2_input")};
}
static void mark_clock(int rep,int n,Sensors a,Sensors b) {
 std::fprintf(stderr,"B1R_CLOCK %d %d %lld %lld %lld %lld %lld %lld %lld %lld\n",
              rep,n,a.t,a.core,a.mem,a.junction,b.t,b.core,b.mem,b.junction);
}
