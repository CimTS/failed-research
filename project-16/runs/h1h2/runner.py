"""Offline serial wrapper adapted from LP1. Sample process and host telemetry."""
import hashlib,json,os,resource,subprocess,sys,time
from pathlib import Path
cfg=json.loads(Path('config.json').read_bytes())
stage=sys.argv[1]
assert stage in ('fixtures','pilot','expansion','summary','fixtures-repair')
assert os.uname().nodename==os.environ['PROJECT16_APPROVED_HOST']
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS,(cfg['AS_bytes'],)*2)
env=dict(os.environ,**{x:'1' for x in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')})
def proc(path,keys):
    return {k:int(v.split()[0]) for k,v in (line.split(':',1) for line in Path(path).read_text().splitlines() if ':' in line) if k in keys}
def host():
    return dict(mem_KiB=proc('/proc/meminfo',('MemTotal','MemAvailable','SwapFree','SwapTotal')),pages={k:int(v) for k,v in (l.split() for l in Path('/proc/vmstat').read_text().splitlines()) if k in ('pswpin','pswpout')})
def disk():
    return sum(max(s.st_size,s.st_blocks*512) for p in Path.cwd().rglob('*') if (s:=p.stat()))
before=host();start=time.time();peak=disk();assert start<cfg['deadline_epoch']
argv=['python3','-IB',('fixtures' if stage.startswith('fixtures') else 'summary' if stage=='summary' else 'score')+'.py',stage]
peaks={}
with open(stage+'.log','xb') as log:
    child=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT)
    while child.poll() is None:
        try:
            for k,v in proc(f'/proc/{child.pid}/status',('VmRSS','VmPeak','VmSwap','Threads')).items():
                peaks[k]=max(peaks.get(k,0),v)
        except FileNotFoundError: pass
        peak=max(peak,disk())
        if peak>cfg['peak_new_disk'] or time.time()>=cfg['deadline_epoch']: child.kill()
        time.sleep(.025)
end=time.time();u=resource.getrusage(resource.RUSAGE_CHILDREN)
record=dict(stage=stage,argv=argv,exit=child.returncode,start=start,end=end,seconds=end-start,cpu_seconds=u.ru_utime+u.ru_stime,
            worker_peak_RSS_KiB=u.ru_maxrss,child_minflt=u.ru_minflt,child_majflt=u.ru_majflt,observed_proc_peaks=peaks,
            host_start=before,host_end=host(),system_page_bytes=os.sysconf('SC_PAGE_SIZE'),cpu_affinity=sorted(os.sched_getaffinity(0)),
            AS_bytes=cfg['AS_bytes'],disk_observed_peak=max(peak,disk()))
Path(stage+'-usage.json').write_text(json.dumps(record,indent=2)+'\n')
if child.returncode: print(Path(stage+'.log').read_text()[-2000:])
sys.exit(child.returncode)
