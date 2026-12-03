"""Read-only aggregation of frozen measurements plus generated decision records."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from score import check_lock

def stats(a):
    a=np.asarray(a).flatten()
    vals=np.sort(a[np.isfinite(a)]);n=len(vals)
    d=dict(count=len(a),finite=n,undefined=len(a)-n,zeros=int(np.sum(vals==0)),negative=int(np.sum(vals<0)),
           positive=int(np.sum(vals>0)))
    if n:
        d.update(min=float(vals[0]),max=float(vals[-1]))
        for p in (50,95,99):d['p'+str(p)]=float(vals[(p*n+99)//100-1])
    return d

def crest(energy,lo,hi,n):
    rms=np.sqrt(energy/n)
    return np.divide(np.maximum(np.abs(lo),np.abs(hi)),rms,out=np.full(rms.shape,np.nan),where=rms>0)

def ranks(a):
    idx=np.argsort(a,kind='stable')
    sorted_values=a[idx]
    cuts=np.r_[0,np.flatnonzero(sorted_values[1:]!=sorted_values[:-1])+1,len(a)]
    result=np.empty(len(a))
    result[idx]=np.repeat((cuts[:-1]+cuts[1:]-1)*.5,np.diff(cuts))
    return result
def association(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    n=int(np.sum(ok));v=None
    if n>1:
        x=ranks(a[ok]);y=ranks(b[ok]);x-=x.mean();y-=y.mean()
        denom=np.linalg.norm(x)*np.linalg.norm(y)
        if denom>0:v=float(np.dot(x,y)/denom)
    return dict(pairs=n,excluded_pairs=int(ok.size-n),spearman=v,undefined_correlations=int(v is None))

def grouped(raw,sse,g):
    lo=raw[...,0].reshape(-1,g).min(1)
    hi=raw[...,1].reshape(-1,g).max(1)
    en=raw[...,2].reshape(-1,g).sum(1)
    return dict(minimum=lo,maximum=hi,dynamic_range=hi-lo,RMS=np.sqrt(en/(g*32)),
                crest=crest(en,lo,hi,g*32),original_SSE=sse[...,0].reshape(-1,g).sum(1),
                operand_SSE=sse[...,1].reshape(-1,g).sum(1))

def pooled_metric(s,e):
    assert e>0 and s>=0
    return dict(SSE=s,reference_energy=e,D=s/e)
def percentages(row,native,ref):
    d=row['D'];a=native['D'];gap=a-ref['D']
    row.update(D_native=a,D_Q5K=ref['D'],gap_denominator=gap,R=(a-d)/a if a>0 else None,
               G=(a-d)/gap if gap>0 else None)

def verify_file(arm,parts):
    q,m=arm.split('/');data=Path(filename(arm)).read_bytes()
    start=validate(data,q,m);end=start;w=rowbytes(q)
    # Every record must have exactly one historical encoding receipt, no gaps or overlaps.
    for rec in sorted((r for p in parts for r in p['encode_receipts'][arm]),key=lambda r:r['offset']):
        assert rec['offset']==end and rec['length']%w==0
        end+=rec['length']
        assert sha(data[rec['offset']:end])==rec['sha256']
    assert end==len(data)
    return dict(file_sha256=sha(data),payload_sha256=sha(data[start:]),payload_bytes=end-start,
                metadata_bytes=start,serialized_bytes=len(data)),data[start:]

def run():
    lock=check_lock()
    parts=[read(stage+'.json') for stage in ('pilot','expansion')]
    assert [p['implementation_lock'] for p in parts]==[lock,lock]
    assert [(p['first'],p['stop']) for p in parts]==[(0,1),(1,256)]
    assert sum(p['original_bytes'] for p in parts)==plan['sizing']['input_bytes']
    assert parts[0]['admitted'] and all(read(p['stage']+'-usage.json')['exit']==0 for p in parts)
    operands=arrays('operands.f64',(3,4,256,16,3),'r')
    errors=arrays('errors.f64',(len(arms),4,256,16,2),'r')
    casts=arrays('cast.f64',(3,4,256),'r')
    # Cross-check original energy in the retained BF16 windows against raw group measurements.
    raw=Path('original.bf16').read_bytes();assert len(raw)==plan['sizing']['input_bytes']
    tile_hash=[];energy=[]
    for t in range(4):
        b=raw[t*256*1024:(t+1)*256*1024]
        for p in parts:
            i,j=p['first'],p['stop']
            assert sha(b[i*1024:j*1024])==p['inputs'][t]['source_sha256']
        tile_hash.append(sha(b))
        x=bf(b)
        assert np.array_equal((x.reshape(-1,32)**2).sum(1),operands[0,t,:,:,2].reshape(-1))
        energy.append(math.fsum(operands[0,t,:,:,2].ravel()))
    result={};diag={};byte_records={}
    for ai,arm in enumerate(arms):
        q,m=arm.split('/');mi=modes.index(m)
        byte_records[arm],payload=verify_file(arm,parts)
        result[arm]={};diag[arm]={}
        for level,tiles in {'tile0':[0],'tile1':[1],'tile2':[2],'tile3':[3],'attention':[0,1],'ffn_down':[2,3],'pooled':[0,1,2,3]}.items():
            ss=math.fsum(errors[ai,tiles,:,:,0].ravel());en=math.fsum(energy[t] for t in tiles)
            v=pooled_metric(ss,en)
            v.update(reference_energy_share=en/math.fsum(energy),cast_only_SSE=math.fsum(casts[mi,tiles].ravel()),
                     operand_SSE=math.fsum(errors[ai,tiles,:,:,1].ravel()))
            result[arm][level]=v
        for r,role in enumerate(('attention','ffn_down')):
            sl=slice(2*r,2*r+2);f=formats[q]
            subpayload=payload[r*len(payload)//2:(r+1)*len(payload)//2]
            scales=scale_fields(q,subpayload)
            di={};diag[arm][role]=di
            # Superblock base scales occur once per native block. Multipliers and effective terms once per 32.
            di['stored_fields']={k:stats(v) for k,v in scales.items()}
            for grouping,g in [('scale_group',1),('native_block',f['values']//32)]:
                values=grouped(operands[mi,sl],errors[ai,sl],g)
                group_summary={k:stats(v) for k,v in values.items()}
                group_summary['weights_per_group']=32*g
                if m!='N':
                    ni=list(arms).index(q+'/N')
                    nv=grouped(operands[0,sl],errors[ni,sl],g)
                    group_summary['paired_crest_SSE_decreases']=association(nv['crest']-values['crest'],nv['original_SSE']-values['original_SSE'])
                di[grouping]=group_summary
    gates={};qualifiers=[]
    for arm,v in result.items():
        q,m=arm.split('/')
        for level,row in v.items():percentages(row,result[q+'/N'][level],result['Q5_K/N'][level])
        if m=='N':continue
        pooled=v['pooled'];g=pooled['G']
        gates[arm]=dict(controls=True,payload=byte_records[arm]['payload_bytes']==byte_records[q+'/N']['payload_bytes'],
                        pooled_25=pooled['R'] is not None and pooled['R']>=.25,
                        both_roles=all(v[k]['D']<v[k]['D_native'] for k in ('attention','ffn_down')),
                        gap_50=(g>=.5 if g is not None else None))
        if all(x is not False for x in gates[arm].values()): qualifiers.append(arm)
    def priority(arm):
        q,m=arm.split('/')
        return byte_records[arm]['serialized_bytes'],result[arm]['pooled']['D'],int(m[1:]),['IQ4_XS','Q4_0','IQ4_NL','Q4_K'].index(q)
    nominee=min(qualifiers,key=priority) if qualifiers else None
    save('diagnostics.json',diag)
    save('metrics.json',dict(work_status='DONE',outcome='POSITIVE' if nominee else 'NEGATIVE',nominee=nominee,
         all_qualifying=qualifiers,gates=gates,metrics=result,files=byte_records,input_tile_sha256=tile_hash,
         input_sha256=sha(raw),tiles=[(r['role'],start) for r in roles for start in r['tile_starts']],
         raw_schema={'order':'C contiguous, little-endian. Tile=2*role+within-role tile. Rows follow freeze.json.',
             'original.bf16':'[4,256,512] little-endian BF16 words','modes':list(modes),'arms':list(arms),
             'operands.f64':'[3 modes,4,256,16,3] FP32 operand min, max, FP64 energy per group of 32',
             'cast.f64':'[3 modes,4,256] original-coordinate SSE after FP32 cast and inverse only',
             'errors.f64':'[13 arms,4,256,16,2] original-coordinate SSE and operand-coordinate SSE'},
         implementation_lock=lock))
    def pc(v):return 'n/a' if v is None else f'{100*v:+.2f}%'
    lines=['# Project 16 · H1/H2 development decision','',
           '**H1 PASS · H2 DONE / '+('POSITIVE' if nominee else 'NEGATIVE')+'.** '+
           ('Fresh confirmation nominee: '+nominee+'.' if nominee else 'No configuration qualifies for independent confirmation.'),'',
           'D is original-coordinate SSE divided by original BF16 energy. R is improvement over the same-format native arm. G is the fraction of the positive native-to-Q5_K error gap closed.','',
           '| Format | Transform | Pooled D | Attention R | FFN down R | Pooled R | Pooled G | Actual bytes |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    order=[q+'/'+m for q in ('IQ4_XS','Q4_0','Q4_K','IQ4_NL','Q5_K') for m in modes if q+'/'+m in arms]
    for arm in order:
        q,m=arm.split('/');v=result[arm];p=v['pooled']
        lines.append(f"| {q} | {m} | {p['D']:.9f} | {pc(v['attention']['R'])} | {pc(v['ffn_down']['R'])} | {pc(p['R'])} | {pc(p['G'])} | {byte_records[arm]['serialized_bytes']:,} |")
    lines.extend(['','| Arm | Attention tile 0 D | Attention tile 1 D | FFN tile 0 D | FFN tile 1 D |',
                  '|---|---:|---:|---:|---:|'])
    for arm in order:lines.append('| '+arm+' | '+' | '.join(f"{result[arm]['tile'+str(t)]['D']:.9f}" for t in range(4))+' |')
    lines+=['','| Role | Original energy | Pool share | Native IQ4_XS D | H32 D / G | H64 D / G | Q5_K D |','|---|---:|---:|---:|---:|---:|---:|']
    for role in ('attention','ffn_down'):
        n=result['IQ4_XS/N'][role];a=result['IQ4_XS/H32'][role];b=result['IQ4_XS/H64'][role]
        lines.append(f"| {role} | {n['reference_energy']:.9f} | {n['reference_energy_share']:.2%} | {n['D']:.9f} | {a['D']:.9f} / {pc(a['G'])} | {b['D']:.9f} / {pc(b['G'])} | {result['Q5_K/N'][role]['D']:.9f} |")
    lines+=['','| IQ4_XS role | Arm | 32-weight crest p50 / p95 / p99 | 256-weight crest p50 / p95 / p99 | Spearman, group / block |','|---|---|---:|---:|---:|']
    for role in ('attention','ffn_down'):
        for m in modes:
            v=diag['IQ4_XS/'+m][role]
            def triplet(name):return ' / '.join(f"{v[name]['crest'][p]:.3f}" for p in ('p50','p95','p99'))
            def corr(name):
                a=v[name].get('paired_crest_SSE_decreases',{}).get('spearman')
                return '—' if a is None else f'{a:+.3f}'
            lines.append(f"| {role} | {m} | {triplet('scale_group')} | {triplet('native_block')} | {corr('scale_group')} / {corr('native_block')} |")
    lines+=['','All 13 standalone P16 files were reopened. The encoded row receipts cover each payload exactly once. Each transformed file adds eight explicit sign-mask bytes to its native comparator. The pilot contributes one row per tile to each final file. [Per-tile, role and pooled scores and byte accounting](metrics.json) · [Raw-field summaries, native-block and scale-group distributions and correlations](diagnostics.json) · [H1 controls](h1.json) · [Pilot admission](pilot.json)',
            '', 'Scope is calibration-free sampled weight reconstruction on two BF16 tensor roles. Target-model output fidelity, matched calibrated baselines, practical 16 GiB GPU residency and inference performance remain unmeasured.']
    Path('DECISION.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':run()
