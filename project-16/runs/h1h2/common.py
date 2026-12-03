import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import numpy as np

here=Path(__file__).resolve().parent
h0=here.parent/'h0'
old=here.parents[2]/'rdna4_feasibility/runs'
sys.path.insert(0,str(old/'c2-format'))
import native
def read(p): return json.loads(Path(p).read_bytes())
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(b): return hashlib.sha256(b).hexdigest()
plan=read(h0/'freeze.json')
formats=plan['instrument']['formats']
roles=plan['inputs']['records']
arms=plan['sizing']['arms']
modes=('N','H32','H64')
mask=np.array(plan['signs']['values'],dtype=np.float64)
codebook=np.array(plan['instrument']['iq_codebook'],dtype=np.float64)
def bf(raw): return (np.frombuffer(raw,dtype='<u2').astype('<u4')<<16).view('<f4').astype(np.float64)
def forward(x,mode,start=0,inverse=False):
    y=np.array(x,dtype=np.float64,copy=True)
    if mode=='N': return y
    n=int(mode[1:])
    assert start%n==0 and y.shape[-1]%n==0
    signs=mask[(start+np.arange(y.shape[-1]))%64]
    if not inverse: y*=signs
    step=1
    while step<n:
        pairs=y.reshape(-1,2,step)
        a=pairs[:,0,:].copy()
        b=pairs[:,1,:].copy()
        pairs[:,0,:]=a+b
        pairs[:,1,:]=a-b
        step*=2
    y*=1/math.sqrt(n)
    if inverse: y*=signs
    return y
def cast(x):
    if not np.isfinite(x).all() or np.max(np.abs(x))>float(np.finfo(np.float32).max):
        raise ValueError('nonfinite or FP32 overflow')
    return x.astype('<f4')
def header(q,m):
    sign=bytes.fromhex(plan['signs']['wire_hex']) if m!='N' else b''
    b=struct.pack('<4sBBBBHHI',b'P16A',1,formats[q]['id'],modes.index(m),len(sign),512,2,1024)
    for i,r in enumerate(roles):
        b+=struct.pack('<6H',i,*r['shape'],*r['tile_starts'],256)+struct.pack('<256H',*r['rows'])
    return b+sign
def validate(data,q,m,check_digest=None):
    def require(ok):
        if not ok: raise ValueError('invalid P16 file')
    require(len(data)==arms[q+'/'+m]['serialized_bytes'])
    magic,v,typ,mid,nmask,w,nroles,nrecords=struct.unpack_from('<4sBBBBHHI',data)
    require((magic,v,typ,mid,w,nroles,nrecords)==(b'P16A',1,formats[q]['id'],modes.index(m),512,2,1024))
    pos=16
    for i,r in enumerate(roles):
        desc=struct.unpack_from('<6H',data,pos);pos+=12
        require(desc==(i,*r['shape'],*r['tile_starts'],len(r['rows'])))
        ids=struct.unpack_from('<256H',data,pos);pos+=512
        require(list(ids)==r['rows'])
    require(nmask==(0 if m=='N' else 8))
    if nmask: require(sha(data[pos:pos+nmask])==plan['signs']['sha256'])
    pos+=nmask
    require(len(data)-pos==1024*rowbytes(q))
    if check_digest: require(sha(data[pos:])==check_digest)
    return pos
def rowbytes(q): return 512//formats[q]['values']*formats[q]['bytes']
def filename(arm): return arm.replace('/','-')+'.p16'
def arrays(path,shape,mode='r+'):
    return np.memmap(path,dtype='<f8',mode=mode,shape=shape)

class Aligned:
    def __init__(self,length,dtype):
        self.buf=np.full(length*np.dtype(dtype).itemsize+192,165,dtype=np.uint8)
        self.start=64+(-self.buf.ctypes.data)%64
        self.end=self.start+length*np.dtype(dtype).itemsize
        self.v=self.buf[self.start:self.end].view(dtype)
    def check(self):
        assert self.v.ctypes.data%64==0 and (self.buf[:self.start]==165).all() and (self.buf[self.end:]==165).all()

class Engine:
    def __init__(self):
        prev=Path.cwd()
        try:
            os.chdir(old/'c2-format');self.ctx=native.Native()
        finally: os.chdir(prev)
        lib=self.ctx.lib
        self.enc={};self.dec={}
        for q,spec in formats.items():
            bulk=q.startswith('IQ')
            enc=getattr(lib,spec['encoder'])
            enc.argtypes=[native.FP,native.U8,C.c_int64]+([C.c_int64,native.FP] if bulk else [])
            enc.restype=C.c_size_t if bulk else None
            dec=getattr(lib,spec['decoder']);dec.argtypes=[native.U8,native.FP,C.c_int64];dec.restype=None
            self.enc[q]=enc;self.dec[q]=dec
    def encode(self,q,x):
        assert x.shape==(512,) and x.dtype==np.float32 and np.isfinite(x).all()
        # A native half scale and native float weighted sums must be representable.
        if float(np.max(np.abs(x)))>65504: raise ValueError('outside safe native fixture/weight range')
        inp=Aligned(512,'<f4');out=Aligned(rowbytes(q),'u1')
        inp.v[:]=x
        p=inp.v.ctypes.data_as(native.FP);b=out.v.ctypes.data_as(native.U8)
        if q.startswith('IQ'): assert self.enc[q](p,b,1,512,None)==len(out.v)
        else: self.enc[q](p,b,512)
        inp.check();out.check();assert inp.v.tobytes()==x.tobytes()
        return out.v.tobytes()
    def decode(self,q,packed):
        width=formats[q]['bytes']
        assert len(packed)%width==0
        inp=Aligned(len(packed),'u1');inp.v[:]=np.frombuffer(packed,dtype='u1')
        out=Aligned(len(packed)//width*formats[q]['values'],'<f4');out.v.fill(np.nan)
        self.dec[q](inp.v.ctypes.data_as(native.U8),out.v.ctypes.data_as(native.FP),len(out.v))
        inp.check();out.check();assert np.isfinite(out.v).all() and inp.v.tobytes()==packed
        return out.v.astype(np.float64)
    def close(self): self.ctx.close()

def scale_fields(q,blob):
    block=np.frombuffer(blob,dtype='u1').reshape(-1,formats[q]['bytes'])
    def half(i):
        return block[:,i:i+2].copy().view('<f2').astype(np.float64)
    base=half(0)
    assert np.isfinite(base).all()
    if q in ('Q4_0','IQ4_NL'): return {'base_scale':base,'effective_scale':base}
    if q=='IQ4_XS':
        high=block[:,2:4].copy().view('<u2')
        low=block[:,4:8]
        s=np.column_stack([((low[:,k//2]>>(4*(k%2)))&15) |
                           (((high[:,0]>>(2*k))&3)<<4) for k in range(8)]).astype(int)-32
        return {'base_scale':base,'scale_multiplier':s,'effective_scale':base*s}
    mins=half(2)
    assert np.isfinite(mins).all()
    z=block[:,4:16].astype(int)
    s=np.column_stack([z[:,k]&63 if k<4 else (z[:,k+4]&15)+16*(z[:,k-4]>>6) for k in range(8)])
    m=np.column_stack([z[:,4+k]&63 if k<4 else (z[:,k+4]>>4)+16*(z[:,k]>>6) for k in range(8)])
    return {'base_scale':base,'base_min':mins,'scale_multiplier':s,'min_multiplier':m,
            'effective_scale':base*s,'effective_offset':-mins*m}
