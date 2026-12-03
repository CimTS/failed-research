"""Verify the completed streams and gate independently, using only archived outputs."""
import math, json, hashlib, struct, time, resource
from pathlib import Path
from collections import Counter
from statistics import mean
from datetime import datetime,timezone

here=Path.cwd()
pilot=here.parent/'w2-pilot'
apparatus=here.parent/'w1-apparatus'
project=here.parents[1]
load=lambda p:json.loads(p.read_bytes())
def sha(b):
    return hashlib.sha256(b).hexdigest()

m=load(here/'metrics.json'); pm=load(pilot/'metrics.json'); fm=load(apparatus/'metrics.json')
sizing=load(here.parent/'w0-wavelet/sizing.json')
assert all(sha((here.parent/n).read_bytes())==d for n,d in load(apparatus/'freeze.json')['sha256'].items())
rows=load(pilot/'rows.json')+load(here/'rows.json')
roles=sorted(m['roles'])
max_difference=0
for name,rec in m['files'].items():
    data=(here/name).read_bytes()
    prefix=(pilot/name).read_bytes()
    assert sha(data)==rec['sha256'] and sha(prefix)==pm['files'][name]['sha256']
    assert data[16:len(prefix)]==prefix[16:]
passed=[]
for i,role in enumerate(roles):
    fractions=[[],[]]
    for index,order in enumerate(('native','shuffled')):
        b=(here/f'r{i}-{order}.bf16').read_bytes()
        assert struct.unpack('<4sIII',b[:16])==(b'BF16',8,512,1)
        for s,j in enumerate((0,2,5,7)):
            segment=b[16+s*2048:16+(s+1)*2048]
            record=next(r for r in rows if r['role']==role and r['stratum']==j)
            if order=='native':
                assert sha(segment)==record['source_sha256']
            else:
                native=(here/f'r{i}-native.bf16').read_bytes()
                for t in range(2):
                    first=16+s*2048+t*1024
                    words=struct.unpack_from('<512H',native,first)
                    indices=sorted(range(512),key=lambda a:(sha(f'W2|{role}|{j}|{t}|{a}'.encode('ascii')),a))
                    assert struct.pack('<512H',*(words[a] for a in indices))==segment[1024*t:1024*(t+1)]
            x=[struct.unpack('<f',b'\0\0'+segment[k:k+2])[0] for k in range(0,2048,2)]
            energy=math.fsum(v*v for v in x)
            # For complete pairs in an orthonormal Haar tile, f = 1/2 + sum(a*b)/energy.
            frac=0.5+math.fsum(a*b for a,b in zip(x[::2],x[1::2]))/energy
            max_difference=max(max_difference,abs(frac-record[order]['linear_low_fraction']))
            fractions[index].append(frac)
    f,s=fractions
    lo=mean(f)>=.55 and sum(a-b>=.05 for a,b in zip(f,s))>=3
    hi=mean(f)<=.45 and sum(b-a>=.05 for a,b in zip(f,s))>=3
    assert m['roles'][role]['passed']==(lo or hi)
    passed.append(lo or hi)
assert max_difference<1e-14 and sum(passed)==m['passing_roles']==0
assert pm['expand'] and pm['input_bytes']+m['input_bytes']==sizing['sample_bytes']
uniform_unpadded=sizing['matched_W3_bytes_per_arm']-sizing['tiles']*sizing['uniform_pad_per_tile']
lines=['# W2 decision','', '**DONE / NEGATIVE.** Zero of three roles passed. Close one-level adjacent-input-channel linear Haar on the frozen C2 development windows under the ordering gate. W1 completed with all controls passing.', '',
'| Role | Native mean low energy | Shuffled mean low energy | Dominant native band | Qualifying rows | Pass |','|---|---:|---:|---|---:|---|']
for role in roles:
    v=m['roles'][role]
    lines.append(f'| {role} | {v["mean_native"]:.4%} | {v["mean_shuffled"]:.4%} | {v["dominant"]} | {v["qualifying_rows"]}/4 | No |')
lines+=['','The native mean had to be at least five percentage points from 50%. The native-versus-shuffled gap had to favor that same band by at least five points on three or more rows. At least two roles had to pass. The FFN gate had one row with a qualifying-size difference in the opposite direction. The largest native role mean was 52.84% low-band energy for the linear-attention output.','',
f'All 12 archived BF16 window digests, shuffled tile permutations, stream digests and copied pilot payload prefixes were checked at closure. A dot-product identity independently reproduced the recorded row fractions to {max_difference:.3g} absolute error. Pilot rows were included once.','',
'| Native-order reconstruction path | Pooled SSE / original BF16 energy |','|---|---:|']
for key in ('FP64_inverse','FP32_inverse','grid_conversion','integer_coefficient_path_vs_grid','integer_total'):
    lines.append(f'| {key} | {m["pooled_reconstruction"]["native"]["normalized"][key]:.6g} |')
lines+=['','The integer path recovered every fixed-point grid value exactly. Linear inverse error after FP32 storage and conversion error before integer lifting are different quantities. Diagnostic file lengths per order were 24,624 bytes for the BF16 reference, 49,200 for Haar FP32, 24,672 for the fixed-point grid, and 25,440 for packed integer lifting. Each total includes three headers. These streams characterize the representation before selective precision allocation.','',
f'Historical W0 sizing used {sizing["matched_W3_bytes_per_arm"]:,} bytes as a common serialized envelope. The planned unpadded uniform and selective sizes including descriptors were {uniform_unpadded:,} and {sizing["matched_W3_bytes_per_arm"]:,} bytes. No W3 arm was encoded or scored.','',
'Per-row band distributions, original-coordinate errors and fixed-point exponents are in ../w2-pilot/rows.json and rows.json. Full per-role gate inputs and serialized file identities are in metrics.json. Model divergence, GPU residency and inference speed remain unmeasured.']
(here/'decision.md').write_text('\n'.join(lines)+'\n')
for name in ('CARDS.md','CONTROL.md'):
    path=project/name;s=path.read_text()
    if name=='CARDS.md':
        start=s.index('## W0 closed');end=s.index('## CPU-R1 closed',start)
        s=s[:start]+'## W1 and W2 closed · apparatus passed · W2 DONE / NEGATIVE\n\nW0 accepted. W1 verified linear Haar and integer lifting, including odd tails and FP32 overflow. Zero of three roles met the frozen W2 ordering gate on 12 development windows. No active card. [Role decisions](runs/w2-screen/decision.md) · [Frozen W0 design](runs/w0-wavelet/card.md)\n\n'+s[end:]
    else:
        old='W1/W2 authorized under runs/w1-apparatus/grant.json, through W2 closure only. W3 proposal conditional on a two-role pass.'
        assert old in s
        s=s.replace(old,'W1/W2 grant closed after one fixture gate, one pilot and one expansion. No apparatus repair. W2 DONE / NEGATIVE under the frozen two-of-three gate. No W3 proposal triggered or active execution grant. Separate accounting in runs/w2-screen/resources.json.',1)
    path.write_text(s)
ledger=project/'results.jsonl'
manifests=[load(d/'manifest.json') for d in (apparatus,pilot,here)]
assert all(v['exit']==0 and v['env']['AS_bytes']==128<<20 for v in manifests)
assert not {apparatus.name,pilot.name,here.name}&{json.loads(l)['run_id'] for l in ledger.read_text().splitlines()}
with ledger.open('a') as o:
    for d in (apparatus,pilot,here):
        row=dict(card_id='W1' if d==apparatus else 'W2',run_id=d.name,work_status='DONE',research_outcome='NEGATIVE' if d==here else 'NOT_APPLICABLE',manifest=f'runs/{d.name}/manifest.json',metrics=f'runs/{d.name}/metrics.json')
        if d==here:row.update(role_passes=0,advance=False,resources='runs/w2-screen/resources.json',decision='runs/w2-screen/decision.md')
        if d==apparatus:row.update(verification='PASS')
        o.write(json.dumps(row)+'\n')
allfiles=[f for d in (apparatus,pilot,here) for f in d.iterdir() if f.is_file()]
used=sum(max(f.stat().st_blocks*512,f.stat().st_size) for f in allfiles)
ledgers=sum((project/n).stat().st_blocks*512 for n in ('CONTROL.md','CARDS.md','results.jsonl'))
bound=used+ledgers+131072
assert bound<2<<20
elapsed=time.time()-load(apparatus/'grant.json')['start_epoch']
assert elapsed+3<25*60
resources=dict(closed_utc=datetime.now(timezone.utc).isoformat(),active_wall_seconds_upper=elapsed+3,wall_limit_seconds=1500,
    accounting='Continuous active wall from before first workspace read, plus 3 seconds for final write. Retained and peak disk bound includes all three run directories, complete shared ledgers and 128 KiB headroom. Streams appended in place. Prior W0 sizing and existing C2 inputs excluded.',
    peak_and_retained_disk_upper_bytes=bound,peak_new_disk_cap_bytes=4<<20,retention_cap_bytes=2<<20,ram_AS_cap_bytes=128<<20,
    largest_observed_process_RSS_KiB=max([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]+[max(v['child_peak_rss_KiB'],v['runner_peak_rss_KiB']) for v in manifests]),
    science_child_cpu_seconds=sum(v['child_cpu_s'] for v in manifests),threads=1,cpu=manifests[0]['env']['cpu'],
    acquisition_network_bytes=0,execution_network_bytes=0,fixture_gates=1,prescore_repairs=0,pilot=1,expansion=1,
    original_window_bytes_read=pm['input_bytes']+m['input_bytes'],W3_encodes=0,model_executions=0,GPU_access=0,
    independent_max_abs_fraction_difference=max_difference,tool_calls_outer_through_closure=6,tool_invocations_nested_through_closure=7,
    invocation='Each phase used bwrap --unshare-net with read-only root, writable active run directory, and python3 -IB ../w1-apparatus/runner.py. Closure used the same offline namespace with writable ledgers and a one-core 128 MiB process limit.')
(here/'resources.json').write_text(json.dumps(resources,indent=2)+'\n')
print(resources)
