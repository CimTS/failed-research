"""Closure audit of the frozen input records, file layout and decision. No weight reads."""
import hashlib,json,math,os,struct,time,resource
from pathlib import Path
from datetime import datetime,timezone
out=Path.cwd()
root=out.parents[1]
setup=out.parent/'pair-apparatus'
cal=out.parent/'pair-cal'
def read(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
p=read(setup/'plan.json'); m=read(out/'metrics.json'); cm=read(cal/'metrics.json')
lock=read(cal/'lock.json')
for n,h in read(setup/'freeze.json').items():assert sha((out.parent/n).read_bytes())==h
assert sha((cal/'metrics.json').read_bytes())==lock['calibration_metrics_sha256']
assert read(out/'started.json')['first_access_after_lock']>=lock['frozen_epoch']
assert read(out/'started.json')['lock_sha256']==sha((cal/'lock.json').read_bytes())
assert read(setup/'metrics.json')['status']=='PASS' and all(read(d/'manifest.json')['exit']==0 for d in (setup,cal,out))
assert set(p['eval']).isdisjoint(p['cal']+p['old_rows'])
assert 2*p['total_weights']==cm['read_bytes']+m['read_bytes']==1310720
baseline=m['arms']['AU']['actual_bytes']
controls=[v['D'] for name,v in m['arms'].items() if name[0] in 'ABC']
lines=['# LP1 · learned channel pairing', '', '**DONE / '+m['outcome']+'.** '+('No candidate qualified for fresh confirmation.' if not m['nominated'] else 'Nominate '+m['nominated']+' for fresh confirmation.'),'',
'Calibration used 128 rows per tile to learn signed pairs and one fixed selective orientation per representation. Evaluation used the same 512 disjoint rows in both tiles and excluded all prior C2/W2 rows of this tensor. Column starts were 1536 and 4608. The target was the official BF16 layer 63 attention output. Both maps and all selectors were frozen before evaluation access. One apparatus gate passed without repair.','',
'| Arm | Tile 1536 D | Tile 4608 D | Pooled D | Reduction vs native uniform | Sample bytes | Sample overhead vs AU | Calculated full-tensor bytes |','|---|---:|---:|---:|---:|---:|---:|---:|']
for name,v in m['arms'].items():
    a,policy=name
    raw=(out/(name+'.lp01')).read_bytes()
    assert sha(raw)==v['sha256'] and len(raw)==v['actual_bytes']==sum(v['components'].values())
    assert struct.unpack_from('<4sBBHII',raw)==(b'LP01',ord(a),ord(policy),512,512,2)
    assert list(struct.unpack_from('<512H',raw,16))==p['eval']
    pos=1040
    for i,t in enumerate(v['tiles']):
        assert struct.unpack_from('<H',raw,pos)[0]==t['start']==p['starts'][i];pos+=2
        if policy=='S':
            assert raw[pos]==t['Q6_group']==lock['orientations'][i][a];pos+=1
        if a in 'BD':
            assert sha(raw[pos:pos+1056])==lock['maps'][i];pos+=1056
        pos+=t['payload_bytes']
        assert math.isclose(t['SSE']/t['energy'],t['D'])
    assert pos==len(raw) and v['energy']==m['arms']['AU']['energy']
    dd=sum(t['SSE'] for t in v['tiles'])/sum(t['energy'] for t in v['tiles'])
    assert math.isclose(dd,v['D'],rel_tol=1e-15)
    lines.append(f'| {name} | {v["tiles"][0]["D"]:.9f} | {v["tiles"][1]["D"]:.9f} | {dd:.9f} | {v["reduction_vs_AU"]:+.2%} | {pos:,} | {v["overhead_vs_AU"]:.3%} | {v["full_tensor_calculated_bytes"]:,} |')
lines+=['','A = native, B = learned signed permutation, C = adjacent Haar, D = learned signed Haar. U uses two Q5_K groups. S uses one Q4_K and one Q6_K. D in the numeric columns is original-coordinate SSE divided by original BF16 energy. All FP32 operand rounding is included.','',
'Per sample file, native payload is 360,448 bytes for U or 362,496 for S. Each file includes a 16-byte header, 1,024 bytes of row indices and four bytes of tile starts. S adds two selector bytes. B and D add 2,112 bytes for the two endpoint maps and signs. No padding or additional index was used. Full-tensor figures are layout calculations for 5,120 rows and 12 tiles with independent maps, with no quality inference for unsampled tiles.','',
'| Column start | Stage | Sign agreement | Mean aligned cosine | Shared energy | Shared min / max | Detail min / max | Peak / RMS, shared / detail |','|---|---|---:|---:|---:|---|---|---|']
for i,t in enumerate(cm['tiles']):
    for stage,d in [('Calibration',t['pairing']),('Evaluation',m['tiles'][i])]:
        b=d['bands']['D'];l=b['first'];h=b['second']
        lines.append(f'| {t["start"]} | {stage} | {d["sign_agreements"]}/256 | {d["mean_aligned_cosine"]:.4f} | {b["first_fraction"]:.2%} | {l["min"]:.5f} / {l["max"]:.5f} | {h["min"]:.5f} / {h["max"]:.5f} | {l["peak_over_rms"]:.2f} / {h["peak_over_rms"]:.2f} |')
lines+=['','Best pooled control was '+m['strongest_control']+'.']
for name,g in m['gates'].items():
    arm=m['arms'][name]
    assert g['storage_pass']==(arm['actual_bytes']*1000<=baseline*1015)
    assert g['primary_pass']==(arm['D']<=.9*min(controls))
    delta=g['reduction_vs_best']
    wins=all(arm['tiles'][i]['D']<m['arms'][other+name[1]]['tiles'][i]['D'] for other in 'AB' for i in range(2))
    assert wins==g['within_tile_pass']
    assert (g['storage_pass'] and wins and g['primary_pass'])==g['qualified']
    lines.append(f'{name} reduction versus that control was {delta:+.2%}. Storage pass {g["storage_pass"]}, paired tile pass {wins}, 10% primary pass {g["primary_pass"]}.')
lines+=['',f'Choosing selective precision over uniform within learned Haar changed pooled error by {(-m["selective_reduction_vs_uniform"]["D"]):+.2%}. The sign and energy diagnostics are descriptive. This comparison measures development-weight reconstruction at closely matched actual storage. Output divergence, task fidelity, GPU memory and speed were unmeasured.','',
'See ../pair-cal/metrics.json for both calibration orientation losses and calibration distributions, metrics.json for pooled and per-tile sums, cast-only errors, distributions, byte reconciliation and gate checks, and resources.json for accounting.']
assert not m['nominated'] and not any(g['qualified'] for g in m['gates'].values())
(out/'decision.md').write_text('\n'.join(lines)+'\n')
# Preserve earlier records, update only the current card and contract.
for name,old,new in [
 ('CARDS.md','## LP1 · authorized, apparatus then calibration and evaluation','## LP1 closed · apparatus PASS · development screen DONE / NEGATIVE'),
 ('CONTROL.md','LP1 only is authorized under runs/pair-apparatus/plan.json.','LP1 closed DONE / NEGATIVE under runs/pair-apparatus/plan.json. No continuation authorized.')]:
    path=root/name;s=path.read_text();assert old in s;s=s.replace(old,new,1)
    if name=='CARDS.md':
        s=s.replace('Freeze and decision rule in runs/pair-apparatus/plan.json.', 'Both learned-Haar candidates missed the 10% pooled advantage requirement. [Eight arms and tile gates](runs/pair-eval/decision.md) · [Frozen design](runs/pair-apparatus/plan.json). No active card.',1)
    path.write_text(s)
ledger=root/'results.jsonl'
assert not set([d.name for d in (setup,cal,out)])&{json.loads(s)['run_id'] for s in ledger.read_text().splitlines()}
with ledger.open('a') as f:
    for d in (setup,cal,out):
        row=dict(run_id=d.name,card_id='LP1',work_status='DONE',research_outcome=m['outcome'] if d==out else 'NOT_APPLICABLE',manifest=f'runs/{d.name}/manifest.json',metrics=f'runs/{d.name}/metrics.json')
        if d==out:row.update(decision='runs/pair-eval/decision.md',advance=False,resources='runs/pair-eval/resources.json')
        f.write(json.dumps(row)+'\n')
manifests=[read(d/'manifest.json') for d in (setup,cal,out)]
used=sum(max(f.stat().st_size,f.stat().st_blocks*512) for d in (setup,cal,out) for f in d.iterdir() if f.is_file())
shared=sum((root/n).stat().st_blocks*512 for n in ('results.jsonl','CARDS.md','CONTROL.md'))
cap=256<<20
elapsed=time.time()-p['start_epoch']+3
assert all(v['env']['AS_bytes']==cap and set(v['env']['thread_vars'].values())=={'1'} for v in manifests)
assert elapsed<1500 and used+shared+131072<8<<20
r=dict(elapsed_active_wall_upper_seconds=elapsed,wall_cap_seconds=1500,worker_cpu_seconds=sum(v['child_cpu_s'] for v in manifests),
    actual_encoded_bytes=sum(v['actual_bytes'] for v in m['arms'].values()),disk_allocated_or_logical_run_files_at_accounting=used,
    disk_peak_and_retained_upper_including_shared_ledgers=used+shared+131072,
    disk_note='No removed payload or external temp files. In-place writes. Bound includes all run files, full shared ledgers and 128 KiB for closure and metadata.',
    retained_limit_bytes=8<<20,peak_new_limit_bytes=16<<20,worker_peak_RSS_KiB=max(v['child_peak_rss_KiB'] for v in manifests),
    worker_address_space_limit=cap,one_logical_CPU=manifests[0]['env']['cpu'],per_worker_threads=1,
    scientific_launches=3,prescore_repairs=0,network_bytes=0,GPU_access=0,inference=0,weight_bytes_accessed=cm['read_bytes']+m['read_bytes'],
    command='bash ../pair-apparatus/launch.sh from each scientific run directory; offline one-core closure via close.py',
    orchestration_overhead_outer_calls_through_close=7,orchestration_nested_calls_through_close=8,closed_utc=datetime.now(timezone.utc).isoformat())
save(out/'resources.json',r)
print(r);print('\n'.join(l for l in lines if ' / ' in l and l.startswith('|')))
