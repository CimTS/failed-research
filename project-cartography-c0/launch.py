"""Run sequential stages in bounded, single-threaded CPU children; preserve freeze order."""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
ROOT=Path.cwd()
def limit():
    resource.setrlimit(resource.RLIMIT_CPU,(cpu_limit,cpu_limit))
    resource.setrlimit(resource.RLIMIT_AS,(2<<30,2<<30))
    resource.setrlimit(resource.RLIMIT_FSIZE,(32<<20,32<<20))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.nice(15)
def status(pid):
    data=Path(f'/proc/{pid}/status').read_text()
    lines=[x.split() for x in data.splitlines() if x.startswith(('VmSwap:','VmRSS:'))]
    return {parts[0][:-1]:int(parts[1]) for parts in lines}
def main():
    global cpu_limit
    used=0; runs=[]
    assert not any((ROOT/n).exists() for n in ('dev.json','eval.json','selection.json','resources.json'))
    (ROOT/'maps').mkdir(exist_ok=True)
    for args in (['sample.py'],['run.py','dev'],['run.py','eval'],['decision.py']):
        cpu_limit=min(180,int(480-used))
        assert cpu_limit>0 and os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize>256*(1<<20)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',
                 CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
        start=time.monotonic()
        p=subprocess.Popen([sys.executable,'-B',*args],env=env,preexec_fn=limit)
        max_swap=0
        while True:
            pid,code,r=os.wait4(p.pid,os.WNOHANG)
            if pid: break
            v=status(p.pid)
            max_swap=max(max_swap,v.get('VmSwap',0))
            if max_swap>0 or v.get('VmRSS',0)>1024*1024:
                p.kill()
            time.sleep(.10)
        p.returncode=os.waitstatus_to_exitcode(code)
        used+=r.ru_utime+r.ru_stime
        runs.append(dict(args=args,exit=p.returncode,user_s=r.ru_utime,sys_s=r.ru_stime,wall_s=time.monotonic()-start,
                         peak_rss_KiB=r.ru_maxrss,sampled_peak_swap_KiB=max_swap,major_faults=r.ru_majflt,swaps=r.ru_nswap,
                         block_inputs=r.ru_inblock,block_outputs=r.ru_oublock))
        (ROOT/'resources.json').write_text(json.dumps(runs,indent=2)+'\n')
        print(runs[-1],flush=True)
        if p.returncode: sys.exit(1)
if __name__=='__main__':
    main()
