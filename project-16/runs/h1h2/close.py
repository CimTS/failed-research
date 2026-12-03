"""Administrative closure using saved records and hashes only."""
from pathlib import Path
import hashlib,json,math,time
here=Path.cwd()
project=here.parents[1]
def read(p):return json.loads(Path(p).read_bytes())
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def charge(p):
    s=p.stat()
    return max(s.st_blocks*512,s.st_size)
def footprint():
    return sum(charge(p) for p in [here,project/'STATUS.md',*here.rglob('*')])
cfg=read('config.json')
d=read('metrics.json')
for f,h in read('implementation-lock.json')['sha256'].items():assert filehash(f)==h
stages=[read(s+'-usage.json') for s in ['fixtures','pilot','expansion','summary']]
assert all(s['exit']==0 and s['observed_proc_peaks']['Threads']==1 for s in stages)
arm_files=d['files'];assert len(arm_files)==13
for arm,f in arm_files.items():
    p=Path(arm.replace('/','-')+'.p16')
    assert p.stat().st_size==f['serialized_bytes'] and filehash(p)==f['file_sha256']
    v=d['metrics'][arm]
    r=sum(v['tile'+str(i)]['SSE'] for i in range(4))/sum(v['tile'+str(i)]['reference_energy'] for i in range(4))
    assert math.isclose(r,v['pooled']['D'],rel_tol=1e-14)
assert d['outcome']=='NEGATIVE' and not d['all_qualifying'] and d['nominee'] is None
assert all(not g['pooled_25'] and g['gap_50'] is False and g['both_roles'] and g['payload'] for g in d['gates'].values())
(project/'STATUS.md').write_text('''# Project 16

**H1 PASS · H2 DONE / NEGATIVE.** All eight fixed signed-Hadamard candidates improved reconstruction on both sampled roles. None met the pooled improvement and gap-closure thresholds. No nominee or active experiment remains. The H0 admission records retain their original hashes.

[Decision and all 13 arms](runs/h1h2/DECISION.md) · [Per-tile and per-role measurements](runs/h1h2/metrics.json) · [Diagnostics](runs/h1h2/diagnostics.json) · [Accounting](runs/h1h2/resources.json) · [Run inventory](runs/h1h2/SHA256SUMS)
''')
Path('results.jsonl').write_text('\n'.join(json.dumps(row) for row in [
    dict(stage='H1',work_status='DONE',outcome='PASS',repairs=0,evidence='h1.json'),
    dict(stage='H2',work_status='DONE',outcome=d['outcome'],qualifying=0,nominee=None,
         pilot_included_once=True,original_weights=524288,scored_arms=13,inputs='original.bf16',
         metrics='metrics.json',diagnostics='diagnostics.json',resources='resources.json')])+'\n')
end=time.time()
before=footprint()
resources=dict(start_epoch=cfg['start_epoch'],record_epoch=end,active_wall_seconds_through_record=end-cfg['start_epoch'],
               wall_seconds_upper_including_final_file_checks=end-cfg['start_epoch']+5,
               wall_limit_seconds=1200,workers=len(stages),pre_score_repairs=0,
               worker_CPU_seconds=sum(s['cpu_seconds'] for s in stages),worker_wall_seconds=sum(s['seconds'] for s in stages),
               observed_worker_peak_RSS_KiB=max(s['worker_peak_RSS_KiB'] for s in stages),
               worker_AS_limit_bytes=cfg['AS_bytes'],max_sampled_worker_VmPeak_KiB=max(s['observed_proc_peaks']['VmPeak'] for s in stages),
               max_sampled_worker_VmSwap_KiB=max(s['observed_proc_peaks']['VmSwap'] for s in stages),
               max_sampled_threads=max(s['observed_proc_peaks']['Threads'] for s in stages),
               host_before_H1=stages[0]['host_start'],host_after_aggregation=stages[-1]['host_end'],
               system_page_bytes=stages[0]['system_page_bytes'],
               system_swap_pages_delta_over_worker_intervals={k:sum(s['host_end']['pages'][k]-s['host_start']['pages'][k] for s in stages) for k in ('pswpin','pswpout')},
               worker_faults={k:sum(s[k] for s in stages) for k in ('child_minflt','child_majflt')},
               interpretation='Swap counters are system-wide. Major faults include file-backed paging. VmSwap and VmPeak were polled while each worker was live. CPU excludes orchestration.',
               peak_new_and_retained_conservative_bytes=before+65536,peak_new_limit_bytes=cfg['peak_new_disk'],
               retention_limit_bytes=cfg['retained_bytes'],disk_basis='Monotone allocated outputs, max(logical,allocated) for run tree and status; reserve 64 KiB for final JSON, manifest and directory changes.',
               disk_observed_over_wrapped_workers=max(s['disk_observed_peak'] for s in stages),
               source_BF16_window_bytes=1048576,serialized_bytes=sum(r['serialized_bytes'] for r in arm_files.values()),
               network_bytes=0,model_inference=0,GPU_access=0,installations=0,builds=0,
               session_tokens_and_cost=None,orchestration_outer_calls_through_close=11,nested_calls_through_close=12)
assert resources['wall_seconds_upper_including_final_file_checks']<1200 and before+65536<cfg['retained_bytes']
Path('resources.json').write_text(json.dumps(resources,indent=2)+'\n')
files=[p for p in sorted(here.iterdir()) if p.is_file() and p.name!='SHA256SUMS']+[project/'STATUS.md']
Path('SHA256SUMS').write_text(''.join(filehash(p)+'  '+(p.name if p.parent==here else '../../STATUS.md')+'\n' for p in files))
actual=footprint()
assert actual<=resources['peak_new_and_retained_conservative_bytes']
print('active wall to stamp %.2f s; measured workers %.4f CPU s; peak RSS %d KiB; sampled swap %d KiB; retained %d bytes = %.3f MiB; bound %d bytes; %d inventory entries' % (end-cfg['start_epoch'],resources['worker_CPU_seconds'],resources['observed_worker_peak_RSS_KiB'],resources['max_sampled_worker_VmSwap_KiB'],actual,actual/2**20,before+65536,len(files)))
