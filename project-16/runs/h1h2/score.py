"""One included pilot followed by its disjoint complement, using the frozen program."""
import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
sys.path.insert(0,str(h0))
import freeze

def check_lock():
    lock=read('implementation-lock.json')
    for name,h in lock['sha256'].items(): assert sha(Path(name).read_bytes())==h,name
    assert read('h1.json')['status']=='PASS'
    return sha(Path('implementation-lock.json').read_bytes())

def acquire(stage,first,stop):
    # Repeat H0's metadata-only identity and read-only mount check before window reads.
    assert freeze.inputs()==plan['inputs']
    snapshot=Path(read(old/'c3-resume/checkpoint.json')['staging_request']['destination'])
    assert os.statvfs(snapshot).f_flag & os.ST_RDONLY
    records=[]
    for role_index,r in enumerate(roles):
        with (snapshot/r['shard']).open('rb',buffering=0) as src:
            for tile,start in enumerate(r['tile_starts']):
                t=2*role_index+tile
                chunks=[]
                for row in r['rows'][first:stop]:
                    offset=r['absolute_start']+2*(row*r['shape'][1]+start)
                    chunk=os.pread(src.fileno(),1024,offset);assert len(chunk)==1024
                    chunks.append(chunk)
                raw=b''.join(chunks)
                with open('original.bf16','r+b') as out:
                    out.seek(1024*(256*t+first));out.write(raw)
                records.append(dict(tile=t,first=first,stop=stop,source_sha256=sha(raw),bytes=len(raw)))
    save(stage+'-inputs.json',records)
    return records

def allocate():
    for name,n in [('original.bf16',plan['sizing']['input_bytes']),('operands.f64',3*4*256*16*3*8),
                   ('errors.f64',len(arms)*4*256*16*2*8),('cast.f64',3*4*256*8)]:
        with open(name,'xb') as f:f.truncate(n)
    for arm,spec in arms.items():
        with open(filename(arm),'xb') as out:
            out.write(header(*arm.split('/')));out.truncate(spec['serialized_bytes'])

def phase(stage):
    began=time.monotonic()
    lock_sha=check_lock()
    if stage=='pilot':
        first,stop=0,1;allocate()
    else:
        assert stage=='expansion' and read('pilot.json')['admitted'] and read('pilot-usage.json')['exit']==0
        first,stop=1,256
    input_receipts=acquire(stage,first,stop)
    operands=arrays('operands.f64',(3,4,256,16,3))
    errors=arrays('errors.f64',(len(arms),4,256,16,2))
    casts=arrays('cast.f64',(3,4,256))
    eng=Engine();receipts={}
    encode_score_seconds=0.
    try:
        for t in range(4):
            with open('original.bf16','rb') as f:
                raw=os.pread(f.fileno(),(stop-first)*1024,(t*256+first)*1024)
            assert sha(raw)==input_receipts[t]['source_sha256']
            x=bf(raw).reshape(-1,512);assert np.isfinite(x).all()
            start=roles[t//2]['tile_starts'][t%2]
            for im,m in enumerate(modes):
                f=forward(x,m,start);rounded=cast(f); y=rounded.astype(np.float64)
                groups=y.reshape(-1,16,32)
                operands[im,t,first:stop]=np.stack([groups.min(-1),groups.max(-1),np.sum(groups*groups,axis=-1)],axis=-1)
                casts[im,t,first:stop]=np.sum((x-forward(y,m,start,True))**2,axis=-1)
                for ia,arm in enumerate(arms):
                    q,mode=arm.split('/')
                    if mode!=m: continue
                    clock=time.monotonic()
                    stream=b''.join(eng.encode(q,row) for row in rounded)
                    rowlen=rowbytes(q);offset=len(header(q,m))+rowlen*(t*256+first)
                    assert len(stream)==(stop-first)*rowlen
                    digest=sha(stream)
                    with open(filename(arm),'r+b') as out:
                        out.seek(offset);out.write(stream)
                    with open(filename(arm),'rb') as disk:
                        actual=os.pread(disk.fileno(),len(stream),offset)
                    assert sha(actual)==digest
                    # Parse parameter fields and enforce their finite-value contract before scoring.
                    assert all(np.isfinite(a).all() for a in scale_fields(q,actual).values())
                    decoded=np.stack([eng.decode(q,actual[i:i+rowlen]) for i in range(0,len(actual),rowlen)])
                    reconstructed=forward(decoded,m,start,True);assert np.isfinite(reconstructed).all()
                    def sse(a,b):return ((a-b)**2).reshape(-1,16,32).sum(-1)
                    errors[ia,t,first:stop,:,0]=sse(x,reconstructed)
                    errors[ia,t,first:stop,:,1]=sse(y,decoded)
                    receipts.setdefault(arm,[]).append(dict(tile=t,offset=offset,length=len(actual),sha256=digest))
                    encode_score_seconds+=time.monotonic()-clock
    finally:eng.close()
    operands.flush();errors.flush();casts.flush()
    for arm in arms:
        data=Path(filename(arm)).read_bytes()
        pos=validate(data,*arm.split('/'))
        assert pos==arms[arm]['metadata_bytes']
        for rec in receipts[arm]:
            start=rec['offset']
            assert sha(data[start:start+rec['length']])==rec['sha256']
    assert np.isfinite(errors[:,:,first:stop]).all() and np.isfinite(operands[:,:,first:stop]).all()
    elapsed=time.monotonic()-began
    record=dict(stage=stage,first=first,stop=stop,original_bytes=sum(r['bytes'] for r in input_receipts),
                inputs=input_receipts,encode_receipts=receipts,elapsed_seconds=elapsed,codec_score_seconds=encode_score_seconds,
                implementation_lock=lock_sha,logical_row_arm_measurements=len(arms)*4*(stop-first))
    if stage=='pilot':
        # Conservative pilot estimate: scale the measured encoding+decode work, reserve
        # additional time for I/O, vectorized transforms, diagnostics and closure.
        full_sec=encode_score_seconds*255*2+elapsed+120
        projected=read(h0/'static-audit.json')['retention_plan_total']
        usage=os.statvfs('.')
        record.update(projected_remaining_seconds=full_sec,projected_retained_bytes=projected,
                      pilot_thread_count=[x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('Threads:')])
        cfg=read('config.json')
        record['admitted']=bool(time.time()+full_sec<cfg['deadline_epoch'] and projected<cfg['retained_bytes']
                                and usage.f_bavail*usage.f_frsize>cfg['peak_new_disk'])
    save(stage+'.json',record)
    if stage=='pilot':assert record['admitted'],'pilot resource admission failed'

if __name__=='__main__':phase(sys.argv[1])
