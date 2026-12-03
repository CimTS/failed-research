import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from decimal import Decimal,localcontext

def oracle(x,start,inverse):
    n=len(x)
    signs=[1-2*(hashlib.sha256(('Project16-v1|sign|%d'%((i+start)%64)).encode()).digest()[0]%2) for i in range(n)]
    with localcontext() as ctx:
        ctx.prec=80
        inp=[Decimal.from_float(float(v)) for v in x]
        if not inverse: inp=[v*s for v,s in zip(inp,signs)]
        roots=Decimal(n).sqrt()
        return np.array([float(sum((-a if (j&i).bit_count()%2 else a) for i,a in enumerate(inp))
                               /roots*(signs[j] if inverse else 1)) for j in range(n)])
def rejects(fn,*args):
    try: fn(*args)
    except (ValueError,OverflowError): return True
    raise AssertionError('negative control accepted')

def math_checks():
    rng=np.random.Generator(np.random.PCG64(16))
    worst={}; gains={}; ranges={};cast_errors={}
    def check(name,err,scale):
        v=abs(float(err))
        assert v<=1e-12*scale,(name,v,scale)
        worst[name]=max(worst.get(name,0),v/scale if scale else 0.)
    bfmax=float(bf(bytes.fromhex('7f7f'))[0]);sub=float(bf(bytes.fromhex('0100'))[0])
    for n,start in ((32,0),(32,32),(64,0)):
        mode='H'+str(n);sg=mask[start:start+n];ii=np.arange(n)
        impulse=(ii==n//3).astype(float)
        coherent=sg*np.where(ii%2,1.,-1.)
        multi=coherent*((ii%5==0)|(ii%7==0));x=rng.normal(size=n)
        label=f'{mode}@{start}'; extremes=[]
        for w in [ii*0.,ii*0.+3,np.where(ii%2,-1.,1.),impulse,x,coherent,multi,ii**2-3.*ii,
                  sg*bfmax,np.where(ii%3,sub,-sub)]:
            norm=float(np.linalg.norm(w))
            f=forward(w,mode,start); inv=forward(f,mode,start,True)
            extremes.append([float(np.max(np.abs(w))),float(np.max(np.abs(f)))])
            check('forward oracle',np.linalg.norm(f-oracle(w,start,False)),norm)
            check('inverse oracle arbitrary input',np.linalg.norm(forward(w,mode,start,True)-oracle(w,start,True)),norm)
            check('inverse cycle',np.linalg.norm(inv-w),norm)
            check('energy',np.dot(f,f)-np.dot(w,w),norm*norm)
            check('compensated dot',np.dot(f,forward(x,mode,start))-np.dot(w,x),norm*np.linalg.norm(x))
        assert np.linalg.norm(forward(forward(x,mode,start),mode,start)-x)>1e-3*np.linalg.norm(x)
        ratio1=float(np.max(np.abs(forward(impulse,mode,start))))
        ratio2=float(np.max(np.abs(forward(coherent,mode,start))))
        assert math.isclose(ratio1,1/math.sqrt(n)) and math.isclose(ratio2,math.sqrt(n))
        gains[label]=[ratio1,ratio2];ranges[label]=np.max(extremes,axis=0).tolist()
        assert rejects(cast,forward(sg*bfmax,mode,start))
        f=forward(ii**2-3.*ii,mode,start)
        a=cast(f)
        assert a.tobytes()==b''.join(struct.pack('<f',v) for v in oracle(ii**2-3.*ii,start,False))
        cast_errors[label]=float(np.sum((f-a.astype(np.float64))**2))
        assert np.array_equal(forward(np.tile(x,512//n),mode,0).reshape(-1,n)[start//n],forward(x,mode,start))
    for v in (np.nan,np.inf,-np.inf):assert rejects(cast,np.array([v]))
    return dict(max_normalized_errors=worst,dispersion_and_constructive_peak_ratios=gains,input_output_peak_ranges=ranges,
                cast_only_fixture_SSE=cast_errors,wrong_direction_rejected=True,overflow_and_nonfinite_rejected=True)

def unpack_new(q,b):
    out=[]
    for j in range(0,len(b),formats[q]['bytes']):
        block=b[j:j+formats[q]['bytes']]
        base=struct.unpack_from('<e',block)[0]
        for i in range(formats[q]['values']):
            g,k=divmod(i,32)
            if q=='IQ4_XS':
                hi=(int.from_bytes(block[2:4],'little')//(4**g))%4
                lo=(block[4+g//2]//(16**(g%2)))%16
                scale=base*(lo+16*hi-32); offset=8+16*g
            else:scale,offset=base,2
            nib=(block[offset+k%16]//(16**(k//16)))%16
            out.append(scale*(nib-8 if q=='Q4_0' else codebook[nib]))
    return np.array(out)

def native_checks():
    c2=read(old/'c2-format/metrics.json');assert c2['valid']
    eng=Engine();res={}
    try:
        scales=[-32,-17,-1,0,1,15,16,31]
        low=bytes((i|((15-i)<<4)) for i in range(16))
        for q in formats:
            if q not in ('Q4_K','Q5_K'):
                if q=='IQ4_XS':
                    nums=[s+32 for s in scales]
                    b=struct.pack('<eH',.5,sum((s//16)<<(2*g) for g,s in enumerate(nums)))
                    b+=bytes((nums[i]&15)|((nums[i+1]&15)<<4) for i in range(0,8,2))+8*low
                else:b=struct.pack('<e',.5)+low
                expected=[.5*s*(i-8 if q=='Q4_0' else codebook[i]) for s in (scales if q=='IQ4_XS' else [1])
                          for i in list(range(16))+list(range(15,-1,-1))]
                assert np.array_equal(eng.decode(q,b),expected) and np.array_equal(unpack_new(q,b),expected)
            samples=np.array([0.]*256+[float((i%63)-31) for i in range(256)],dtype='<f4')
            packed=eng.encode(q,samples); assert len(packed)==rowbytes(q) and packed==eng.encode(q,samples)
            if q in ('Q4_K','Q5_K'):
                assert sha(packed)==c2['results'][q]['encoded_fixture_sha256']
                width=formats[q]['bytes']
                independent=np.array(native.independent(q,packed[:width])+native.independent(q,packed[width:]))
            else:independent=unpack_new(q,packed)
            decoded=eng.decode(q,packed)
            assert np.array_equal(decoded,independent) and np.all(decoded[:256]==0) and min(decoded)<0<max(decoded)
            # An unchanged block at each position must have the same bytes and guard outcome.
            w=formats[q]['values'];size=formats[q]['bytes']
            repeated=np.tile(samples[-w:],512//w)
            chunks=eng.encode(q,repeated)
            assert chunks==chunks[:size]*(512//w) and chunks[:size]==packed[-size:]
            assert rejects(eng.encode,q,np.full(512,np.finfo(np.float32).max,dtype='<f4'))
            f=forward(samples.astype(float),'H64')
            x=cast(f)
            assert x.tobytes()==struct.pack('<512f',*f)
            assert np.isfinite(eng.decode(q,eng.encode(q,x))).all()
            res[q]=dict(sha256=sha(packed),known_answer='C2 known answers and current fixture digest' if q in ('Q4_K','Q5_K') else 'hand packed',
                        stride=w,guards=True)
    finally:eng.close()
    return res

def wire_checks():
    for arm,spec in arms.items():
        q,m=arm.split('/')
        payload=bytes(spec['payload_bytes']);data=header(q,m)+payload
        assert validate(data,q,m,sha(payload))==len(header(q,m))
        assert rejects(validate,data[:-1],q,m)
        flipped=bytearray(data);flipped[5]^=127
        assert rejects(validate,flipped,q,m)
        flipped=bytearray(data);flipped[-1]^=1
        assert rejects(validate,flipped,q,m,sha(payload))
        if m!='N':
            flipped=bytearray(data);flipped[len(header(q,m))-1]^=1
            assert rejects(validate,flipped,q,m)
    return dict(layouts=13,truncation_wrong_type_payload_and_mask_rejected=True)

if __name__=='__main__':
    save('h1.json',dict(status='PASS',math=math_checks(),quantizers=native_checks(),wire=wire_checks()))
