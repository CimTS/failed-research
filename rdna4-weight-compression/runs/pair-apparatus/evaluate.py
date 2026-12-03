import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
verify_freeze()
cal=runs/'pair-cal'
lock=read(cal/'lock.json')
assert sha((cal/'metrics.json').read_bytes())==lock['calibration_metrics_sha256']
assert sha((here/'freeze.json').read_bytes())==lock['implementation']
maps=[]
for t,h in enumerate(lock['maps']):
    wire=(cal/f'tile{t}.map').read_bytes()
    assert sha(wire)==h
    maps.append(unpackmap(wire))
assert len(maps)==2 and not Path('started.json').exists()
save('started.json',dict(first_access_after_lock=time.time(),lock_sha256=sha((cal/'lock.json').read_bytes())))
xs,hashes=sample('eval')
rows=plan['eval'];starts=plan['starts']
diagnostics_by_tile=[diagnostics(x,m) for x,m in zip(xs,maps)]
engine=Native();arms={}
for arm in 'ABCD':
    for pol in 'US':
        label=arm+pol
        path=Path(label+'.lp01')
        cast_sse=[]
        with path.open('xb') as out:
            out.write(prefix(arm,pol,rows,2))
            for t,(x,m) in enumerate(zip(xs,maps)):
                ori=lock['orientations'][t][arm] if pol=='S' else None
                z=forward(x,arm,m)
                assert energy(x-inverse(z,arm,m))<=1e-24*energy(x)
                cast_sse.append(energy(x-inverse(z.astype(np.float32).astype(np.float64),arm,m)))
                out.write(descriptor(starts[t],arm,pol,ori,m))
                out.write(encode(engine,z,pol,ori))
        data=path.read_bytes()
        size=path.stat().st_size
        assert len(data)==size==plan['expected_sample_sizes'][label]
        tile_metrics=[]
        for t,(ori,m,payload) in enumerate(parse(data,arm,pol,rows,starts)):
            if m is not None:assert sha(packmap(m))==lock['maps'][t]
            assert ori==(lock['orientations'][t][arm] if pol=='S' else None)
            x=xs[t]
            reconstructed=inverse(decode(engine,payload,pol,ori,len(rows)),arm,m)
            err=energy(x-reconstructed);en=energy(x)
            tile_metrics.append(dict(start=starts[t],SSE=err,energy=en,D=err/en,FP32_cast_only_SSE=cast_sse[t],Q6_group=ori,payload_bytes=len(payload)))
        err=math.fsum(v['SSE'] for v in tile_metrics);en=math.fsum(v['energy'] for v in tile_metrics)
        components=dict(header=H.size,row_ids=2*len(rows),tile_starts=4,selectors=2 if pol=='S' else 0,
            maps_and_signs=2112 if arm in 'BD' else 0,native_payload=sum(v['payload_bytes'] for v in tile_metrics),padding=0)
        assert sum(components.values())==size
        arms[label]=dict(tiles=tile_metrics,SSE=err,energy=en,D=err/en,actual_bytes=size,sha256=sha(data),components=components,
                         full_tensor_calculated_bytes=plan['calculated_full_sizes'][label])
engine.close()
control=min((v['D'],name) for name,v in arms.items() if name[0]!='D')
gates={}
for label,v in arms.items():
    v['reduction_vs_AU']=1-v['D']/arms['AU']['D']
    v['reduction_vs_same_policy_native']=1-v['D']/arms['A'+label[1]]['D']
    v['overhead_vs_AU']=v['actual_bytes']/arms['AU']['actual_bytes']-1
for pol in 'US':
    v=arms['D'+pol]
    comparisons={a:[1-row['D']/baseline['D'] for row,baseline in zip(v['tiles'],arms[a+pol]['tiles'])] for a in 'AB'}
    g=dict(storage_pass=1000*v['actual_bytes']<=1015*arms['AU']['actual_bytes'],
           primary_pass=v['D']<=0.9*control[0], reduction_vs_best=1-v['D']/control[0],
           reductions_by_tile=comparisons,within_tile_pass=all(d>0 for a in comparisons.values() for d in a))
    g['qualified']=g['storage_pass'] and g['primary_pass'] and g['within_tile_pass']
    gates['D'+pol]=g
qualified=[name for name,g in gates.items() if g['qualified']]
selected=qualified[0] if qualified else None
if len(qualified)==2:selected='DS' if arms['DS']['D']<=.9*arms['DU']['D'] else 'DU'
save('metrics.json',dict(work_status='DONE',outcome='POSITIVE' if selected else 'NEGATIVE',nominated=selected,
    eval_input_sha256=hashes,read_bytes=plan['eval_BF16_bytes'],arms=arms,tiles=diagnostics_by_tile,
    strongest_control=control[1],gates=gates,selective_reduction_vs_uniform={a:1-arms[a+'S']['D']/arms[a+'U']['D'] for a in 'ABCD'}))
print('Evaluation complete.', 'Nominated:',selected)
