import hashlib,json,math,os,struct,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
runs=here.parent
sys.path.insert(0,str(runs/'c2-format'))
from native import Native, FORMATS, FP
sys.path.insert(0,str(runs/'w1-apparatus'))
import mathio as w1
def read(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(x):return hashlib.sha256(x).hexdigest()
plan=read(here/'plan.json')
H=struct.Struct('<4sBBHII')
k=w1.K
def verify_freeze():
    lock=read(here/'freeze.json')
    for n,h in lock.items():assert sha((runs/n).read_bytes())==h,n

def sample(split):
    cfg=read(runs/'c3-resume/checkpoint.json')['staging_request']
    pin=read(runs/'c2-gates/input-pins.json')[plan['role']]
    path=Path(cfg['destination'])/pin['shard']
    state=read(runs/'c3-staging/state.json')['verified'][path.name]
    st=path.stat()
    assert st.st_size==state['bytes']==pin['shard_pin']['size'] and st.st_dev==state['device'] and st.st_ino==state['inode'] and st.st_mtime_ns==state['mtime_ns']
    assert state['identity_verified']==pin['shard_pin']['publisher_sha256'] and st.st_mode&0o222==0 and os.statvfs(path).f_flag&os.ST_RDONLY
    R,C=plan['shape'];rows=plan[split];width=512
    xs=[];hashes=[]
    with path.open('rb',buffering=0) as f:
        n=struct.unpack('<Q',f.read(8))[0]
        assert n+8==pin['origin']
        spec=json.loads(f.read(n))[pin['tensor']]
        assert spec['shape']==[R,C] and spec['dtype']=='BF16' and spec['data_offsets']==pin['offsets'] and spec['data_offsets'][1]-spec['data_offsets'][0]==2*R*C
        for col in plan['starts']:
            buf=bytearray()
            for row in rows:
                f.seek(pin['origin']+pin['offsets'][0]+2*(C*row+col))
                block=f.read(width*2);assert len(block)==width*2
                buf.extend(block)
            hashes.append(sha(buf))
            x=(np.frombuffer(buf,dtype='<u2').astype('<u4')<<16).view('<f4').astype(np.float64).reshape(len(rows),width)
            assert np.isfinite(x).all()
            xs.append(x)
    return xs,hashes

def matching(x):
    gram=x.T@x
    i,j=np.triu_indices(gram.shape[0],1)
    order=np.lexsort((j,i,-np.abs(gram[i,j])))
    used=set();pairs=[];sign=[]
    for edge in order:
        a,b=int(i[edge]),int(j[edge])
        if a in used or b in used:continue
        used.update((a,b));pairs.append((a,b));sign.append(-1 if gram[a,b]<0 else 1)
        if len(used)==x.shape[1]:break
    return np.array(pairs),np.array(sign)

def packmap(m):
    pairs,sign=m
    if pairs.shape!=(256,2) or sorted(pairs.ravel())!=list(range(512)) or np.any(pairs[:,0]>=pairs[:,1]) or sign.shape!=(256,) or not np.isin(sign,[-1,1]).all():
        raise ValueError('invalid map')
    return pairs.astype('<u2').tobytes()+np.packbits(sign<0,bitorder='little').tobytes()

def unpackmap(blob):
    if len(blob)!=1056:raise ValueError('invalid map size')
    pairs=np.frombuffer(blob[:1024],dtype='<u2').astype(int).reshape(256,2)
    sign=1-2*np.unpackbits(np.frombuffer(blob[1024:],dtype='u1'),bitorder='little').astype(int)
    if packmap((pairs,sign))!=blob:raise ValueError('noncanonical map')
    return pairs,sign

def forward(x,arm,m):
    if arm=='A':return x.copy()
    if arm=='C':a,b=x[:,::2],x[:,1::2]
    else:
        edges,s=m;a=x[:,edges[:,0]];b=x[:,edges[:,1]]*s
    if arm=='B':return np.concatenate((a,b),axis=1)
    return np.concatenate(((a+b)*k,(a-b)*k),axis=1)

def inverse(z,arm,m):
    if arm=='A':return z.copy()
    a,b=np.split(z,2,axis=1)
    if arm!='B':a,b=(a+b)*k,(a-b)*k
    out=np.empty_like(z)
    if arm=='C':out[:,::2],out[:,1::2]=a,b
    else:
        edges,s=m;out[:,edges[:,0]],out[:,edges[:,1]]=a,b*s
    return out

def energy(x):
    return math.fsum(np.sum(x*x,axis=-1,dtype=np.float64).ravel())

def stats(v):
    return dict(min=float(v.min()),max=float(v.max()),rms=float(np.sqrt(np.mean(v*v))),p99_abs=float(np.quantile(np.abs(v),.99)),peak_over_rms=float(np.max(np.abs(v))/np.sqrt(np.mean(v*v))) if np.any(v) else None)

def diagnostics(x,m):
    pairs,sign=m
    a=x[:,pairs[:,0]];b=x[:,pairs[:,1]]
    dot=np.sum(a*b,axis=0)
    den=np.sqrt(np.sum(a*a,axis=0)*np.sum(b*b,axis=0))
    valid=den>0
    cos=dot[valid]*sign[valid]/den[valid]
    bands={}
    for label in 'ABCD':
        z=forward(x,label,m);l,d=np.split(z,2,axis=1);el,ed=energy(l),energy(d)
        bands[label]=dict(first_energy=el,second_energy=ed,first_fraction=el/(el+ed),first=stats(l),second=stats(d))
    return dict(pairs=256,positive_calibration_signs=int(np.sum(sign==1)),sign_agreements=int(np.sum(dot*sign>0)),zero_dots=int(np.sum(dot==0)),valid_cosines=int(valid.sum()),mean_aligned_cosine=float(np.mean(cos)),median_aligned_cosine=float(np.median(cos)),mean_abs_product_per_row=float(np.mean(np.abs(dot))/len(x)),bands=bands)

def formats(policy,orientation):
    if policy=='U':return ('Q5_K','Q5_K')
    return ('Q6_K','Q4_K') if orientation==0 else ('Q4_K','Q6_K')

def encode(engine,z,policy,orientation):
    qtypes=formats(policy,orientation)
    z32=np.ascontiguousarray(z,dtype=np.float32)
    assert np.isfinite(z32).all()
    payload=bytearray()
    for row in z32:
        for j,q in enumerate(qtypes):
            buf=(engine_type*256).from_buffer(row,1024*j)
            payload.extend(engine.encode(q,buf))
    return bytes(payload)
import ctypes
engine_type=ctypes.c_float

def decode(engine,raw,policy,orientation,n):
    out=np.empty((n,512),np.float64)
    pos=0
    for row in out:
        for j,q in enumerate(formats(policy,orientation)):
            end=pos+FORMATS[q][1];assert end<=len(raw)
            row[256*j:256*(j+1)]=engine.decode(q,raw[pos:end]);pos=end
    assert pos==len(raw)
    return out

def prefix(arm,policy,rows,nt):
    return H.pack(b'LP01',ord(arm),ord(policy),512,len(rows),nt)+np.asarray(rows,dtype='<u2').tobytes()
def descriptor(col,arm,policy,ori,m):
    blob=struct.pack('<H',col)
    if policy=='S':
        if ori not in (0,1):raise ValueError('bad selector')
        blob+=bytes([ori])
    return blob+(packmap(m) if arm in 'BD' else b'')

def parse(blob,arm,policy,rows,starts):
    prefix_bytes=prefix(arm,policy,rows,len(starts))
    if not blob.startswith(prefix_bytes):raise ValueError('bad file header / row index')
    pos=len(prefix_bytes);out=[]
    for col in starts:
        if blob[pos:pos+2]!=struct.pack('<H',col):raise ValueError('bad tile')
        pos+=2;ori=None;m=None
        if policy=='S':
            if blob[pos:pos+1] not in (b'\0',b'\1'):raise ValueError('bad selector')
            ori=blob[pos];pos+=1
        if arm in 'BD':
            m=unpackmap(blob[pos:pos+1056]);pos+=1056
        length=len(rows)*plan['row_bytes'][policy]
        raw=blob[pos:pos+length];pos+=length
        if len(raw)!=length:raise ValueError('short tile')
        out.append((ori,m,raw))
    if pos!=len(blob):raise ValueError('trailing bytes')
    return out
