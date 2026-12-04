"""FP64 orthonormal transforms, fixed orders, geometry diagnostics and native baseline."""
import ctypes as ct
import hashlib
import numpy as np
from sample import LIB, LIB_SHA, filehash

N=256
SIZE=N*N
COUNTS=(1024,4096,8192,16384,18432,32768,49152,65536)
METHODS=('A','B','C','D','E','F')
Y,X=np.indices((N,N))
INDEX=np.arange(SIZE)
ORDERS={
 'A':np.random.default_rng(160).permutation(SIZE),
 'B':np.lexsort((INDEX,X.ravel())),
 'C':INDEX,
 'D':INDEX,
 'E':np.lexsort((INDEX,(X*X+Y*Y).ravel())),
 'F':np.lexsort((INDEX,np.ceil(np.log2(np.maximum(X,Y)+1)).ravel()))}

def norm2(x):
    return float(np.vdot(x,x))

def cosine(x,axis,inverse=False):
    """DCT-II via the length-2n even extension; inverse reconstructs its spectrum."""
    x=np.swapaxes(x,axis,-1)
    n=x.shape[-1]
    phase=np.exp(-0.5j*np.pi*np.arange(n)/n)
    scale=np.full(n,1/np.sqrt(2*n)); scale[0]=1/(2*np.sqrt(n))
    if inverse:
        spectrum=np.zeros(x.shape[:-1]+(n+1,),dtype=complex)
        spectrum[...,:n]=x/(scale*phase)
        y=np.fft.irfft(spectrum,n=2*n)[...,:n]
    else:
        even=np.concatenate([x,x[...,::-1]],axis=-1)
        y=(np.fft.rfft(even)[...,:n]*phase).real*scale
    return np.swapaxes(y,-1,axis)

def haar(x,inverse):
    a=x.copy()
    for width in ([2,4,8,16,32,64,128,256] if inverse else [256,128,64,32,16,8,4,2]):
        half=width//2
        for axis in ((0,1) if inverse else (1,0)):
            w=np.swapaxes(a[:width,:width],axis,-1)
            if inverse:
                lo,hi=w[...,:half].copy(),w[...,half:].copy()
                w[...,::2]=(lo+hi)/np.sqrt(2)
                w[...,1::2]=(lo-hi)/np.sqrt(2)
            else:
                left,right=w[...,::2].copy(),w[...,1::2].copy()
                w[...,:half]=(left+right)/np.sqrt(2)
                w[...,half:]=(left-right)/np.sqrt(2)
    return a

def transform(x,method,inverse=False):
    if method=='A': return x.copy()
    if method=='B': return cosine(x,1,inverse)
    if method=='C': return cosine(x,0,inverse)
    if method=='D': return cosine(x.ravel(),0,inverse).reshape(N,N)
    if method=='E': return cosine(cosine(x,1,inverse),0,inverse)
    return haar(x,inverse)

def rng(tile,stream):
    digest=hashlib.sha256((tile+'|'+stream).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest[:8],'little')))

def families(w,tile):
    rows=rng(tile,'rows').permutation(N); cols=rng(tile,'columns').permutation(N)
    shuffled=w[rows][:,cols]
    full=rng(tile,'elements').permutation(w.ravel()).reshape(N,N)
    ordered=np.sort(w,axis=None)
    for a in (shuffled,full):
        assert np.array_equal(ordered,np.sort(a,axis=None))
    surface=sum(amp*(2/N)*np.cos((Y+.5)*np.pi*v/N)*np.cos((X+.5)*np.pi*h/N)
                for v,h,amp in [(2,3,3),(5,1,-2),(7,6,1)])
    return dict(native=w,axes=shuffled,elements=full,noise=rng(tile,'noise').normal(size=w.shape),surface=surface)

def lag(a,dy,dx):
    left=a[max(0,-dy):N-max(0,dy),max(0,-dx):N-max(0,dx)]
    right=a[max(0,dy):N-max(0,-dy),max(0,dx):N-max(0,-dx)]
    u,v=left-left.mean(),right-right.mean()
    diff=left-right
    return dict(pearson=float(np.vdot(u,v)/np.sqrt(norm2(u)*norm2(v))),
                mean_abs_diff=float(np.abs(diff).mean()),mean_sq_diff=norm2(diff)/diff.size)
DIRS={'h':(0,1),'v':(1,0),'diag':(1,1),'anti':(1,-1)}

def geometry(w):
    rm,cm=w.mean(1),w.mean(0)
    rv,cv=w.var(1),w.var(0)
    residual=w-rm[:,None]-cm[None,:]+w.mean()
    scaled=residual/np.maximum(residual.std(1)[:,None],1e-100)
    scaled=scaled/np.maximum(scaled.std(0)[None,:],1e-100)
    limit=np.quantile(abs(w),.995)
    clipped=np.clip(w,-limit,limit)
    s=np.linalg.svd(w,compute_uv=False)
    co=transform(w,'E')
    energy=norm2(w)
    top=int(np.ceil(.01*SIZE))
    g=dict(energy=energy,grand_mean=float(w.mean()),row_mean_energy=N*norm2(rm-w.mean())/energy,
           col_mean_energy=N*norm2(cm-w.mean())/energy,row_var_cv=float(rv.std()/rv.mean()),
           col_var_cv=float(cv.std()/cv.mean()),max_entry_energy=float((w*w).max()/energy),
           top_1pct_energy=float(np.partition((w*w).ravel(),-top)[-top:].sum()/energy),
           lag={f'{dr}{k}':lag(w,k*dy,k*dx) for dr,(dy,dx) in DIRS.items() for k in (1,2,4,8,16)},
           adjusted={name:{dr:lag(a,*d)['pearson'] for dr,d in DIRS.items()}
                     for name,a in [('standardized',scaled),('clipped',clipped)]},
           svd_D={r:norm2(s[r:])/energy for r in (1,4,8,16,32,64,128,256)})
    arrays=dict(row_mean=rm,col_mean=cm,row_var=rv,col_var=cv,singular=s,
                spectral_bins=(co.reshape(16,16,16,16)**2).sum(axis=(1,3))/energy)
    return g,arrays

def measure(w,name):
    e=norm2(w)
    errors, checks={},{}
    for m in METHODS:
        c=transform(w,m)
        recon=transform(c,m,True)
        rt=np.sqrt(norm2(recon-w)/e)
        parseval=abs(norm2(c)/e-1)
        assert rt<=1e-11 and parseval<=1e-11
        ordered=c.ravel()[ORDERS[m]]
        ascending=np.sort(abs(c.ravel()))
        fixed=[norm2(ordered[k:])/e for k in COUNTS]
        oracle=[norm2(ascending[:SIZE-k])/e for k in COUNTS]
        mask=np.zeros(SIZE)
        sub=ORDERS[m][:16384]
        assert len(np.unique(sub))==16384
        mask[sub]=c.ravel()[sub]
        sse=norm2(w-transform(mask.reshape(N,N),m,True))
        discrepancy=abs(sse/e-fixed[3])
        assert discrepancy<=1e-11 and max(np.subtract(oracle,fixed))<=1e-11
        if name=='noise' and m!='A': assert abs(fixed[3]-.75)<.025
        errors[m]=dict(D=fixed,oracle_D=oracle,primary_SSE=sse,primary_D=sse/e)
        checks[m]=dict(roundtrip_relative_L2=float(rt),parseval_relative=abs(parseval),direct_D_discrepancy=discrepancy)
        if m=='E':
            if name=='surface':
                top3=norm2(ascending[:-3])/e
                assert top3<1e-12 and fixed[3]<1e-12
                checks[m]['top3_D']=top3
            altered=c.copy()
            altered[0,0]+=.25*np.sqrt(e)
            bad=np.sqrt(norm2(transform(altered,m,True)-w)/e)
            assert bad>1e-11 and abs(bad-.25)<1e-11
            checks[m]['corrupt_relative_L2']=float(bad)
    return errors,checks

class Context(ct.Structure):
    _fields_=[('mem_size',ct.c_size_t),('mem_buffer',ct.c_void_p),('no_alloc',ct.c_bool)]

class Q4:
    def __init__(self):
        assert filehash(LIB)==LIB_SHA
        self.lib=ct.CDLL(str(LIB))
        def bind(n,ret,*args):
            f=getattr(self.lib,n); f.restype=ret; f.argtypes=list(args); return f
        self.ctx=bind('ggml_init',ct.c_void_p,Context)(Context(2<<20,None,True))
        assert self.ctx
        self.release=bind('ggml_free',None,ct.c_void_p)
        assert bind('ggml_type_name',ct.c_char_p,ct.c_int)(12)==b'q4_K'
        assert bind('ggml_row_size',ct.c_size_t,ct.c_int,ct.c_int64)(12,N)==144
        self.enc=bind('quantize_row_q4_K_ref',None,ct.c_void_p,ct.c_void_p,ct.c_int64)
        self.dec=bind('dequantize_row_q4_K',None,ct.c_void_p,ct.c_void_p,ct.c_int64)
    def score(self,w):
        x=w.astype('float32'); code=np.empty((N,144),dtype='uint8'); y=np.empty_like(x)
        for row in range(N):
            self.enc(x[row].ctypes.data,code[row].ctypes.data,N)
            self.dec(code[row].ctypes.data,y[row].ctypes.data,N)
        assert np.isfinite(y).all() and code.nbytes==36864
        sse=norm2(w-y)
        return dict(bytes=code.nbytes,sha256=hashlib.sha256(code).hexdigest(),SSE=sse,D=sse/norm2(w))
