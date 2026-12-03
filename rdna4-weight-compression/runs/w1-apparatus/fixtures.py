import sys,random,json,math,struct
from decimal import Decimal, getcontext
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mathio import *

getcontext().prec=160
root=Decimal(2).sqrt()
D=Decimal.from_float
rng=random.Random(20261203)
mx,sub=unpackbf([0x7f7f,1])
tol=1e-12
errors={'inverse_norm':0.,'energy':0.,'dot_explicit':0.,'dot_transformed':0.,'decimal_forward':0.}
def bound(key,err,scale):
    assert err<=tol*scale,(key,err,scale)
    errors[key]=max(errors[key],err/scale if scale else 0)

def one_linear(w):
    n=len(w)
    x=[(i%7-3.5)/3 for i in range(n)]
    c=haar(w)
    mid=(n+1)//2
    da=list(map(D,w[::2]));db=list(map(D,w[1::2]))
    ref=[float((a+b)/root) for a,b in zip(da,db)] + (w[-1:] if n%2 else []) + [float((a-b)/root) for a,b in zip(da,db)]
    norm=math.hypot(*w)
    bound('decimal_forward',math.dist(ref,c),norm)
    inv=unhaar(c)
    bound('inverse_norm',math.dist(w,inv),norm)
    en=math.fsum(v*v for v in w)
    bound('energy',abs(math.fsum(v*v for v in c)-en),en)
    dot=lambda a,b:math.fsum(v*t for v,t in zip(a,b,strict=True))
    truth=dot(w,x)
    for key,result in [('dot_explicit',dot(inv,x)),('dot_transformed',dot(c,haar(x)))]:
        bound(key,abs(truth-result),norm*math.hypot(*x))
    if n%2:
        assert c[mid-1]==w[-1] and inv[-1]==w[-1]
    return c

def integer_oracle(w):
    pairs=list(zip(w[::2],w[1::2]))
    return [(a+b)//2 for a,b in pairs]+(w[-1:] if len(w)%2 else [])+[b-a for a,b in pairs]

for a in range(-8,8):
    for b in range(-8,8):
        assert lift([a,b])==integer_oracle([a,b]) and unlift(lift([a,b]))==[a,b]
for a,b in [(-32768,32767),(32767,-32768),(-32768,-32768),(32767,32767)]:
    assert lift([a,b])==integer_oracle([a,b]) and unlift(lift([a,b]))==[a,b]

def reject(fn,*args):
    try:fn(*args)
    except (OverflowError,ValueError):return True
    raise AssertionError('invalid input accepted')

cases=0
for n in (1,2,5,512):
    impulse=[0]*n;impulse[n//2]=1
    for v in ([0]*n,[7]*n,[(-1)**i for i in range(n)],impulse,[rng.randint(-32768,32767) for i in range(n)],([-32768,32767]*n)[:n]):
        assert lift(v)==integer_oracle(v) and unlift(lift(v))==v
        one_linear(list(map(float,v)));cases+=1
    for v in ([mx]*n,([mx,-mx,sub,-sub,0.]*n)[:n],[sub]*n):
        one_linear(v);cases+=1
# Check coefficient impulses on odd/even layouts against independent coordinate placement.
perturbations=0
for n in (1,2,5,512):
    mid=(n+1)//2
    w=[float(i%9-4) for i in range(n)]
    c=haar(w)
    for j in sorted({0,mid-1,n-1}):
        altered=c.copy();altered[j]+=2.
        actual=[a-b for a,b in zip(unhaar(altered),unhaar(c))]
        expected=[0.]*n
        if n%2 and j==mid-1:
            expected[-1]=2.
            assert actual[-1]==2.
        else:
            start=2*(j if j<mid else j-mid)
            expected[start]=float(Decimal(2)/root)
            expected[start+1]=expected[start] if j<mid else -expected[start]
        assert math.dist(actual,expected)<1e-12
        perturbations+=1
for w in ([5,-2],[-4,2],[3,-7,12]):
    base=lift(list(w));mid=(len(w)+1)//2
    for j in range(len(w)):
        for delta in (-1,1):
            z=base.copy();z[j]+=delta
            low=z[0];h=z[mid]
            ref=[low+(-h+1)//2,low+(h+1)//2] + ([z[1]] if len(w)==3 else [])
            assert unlift(z)==ref
w=[1.,4.,-2.,8.,3.]
c=haar(w);rejected=[]
for case in ('low','detail','band order'):
    bad=c.copy()
    if case=='band order':bad[0],bad[3]=bad[3],bad[0]
    else:bad[0 if case=='low' else 3]+=1
    assert math.dist(w,unhaar(bad))>tol*math.hypot(*w)
    rejected.append(case)
# Positive and negative overflow after an otherwise valid FP64 path.
for sign in (-1,1):
    c=one_linear([sign*mx,sign*mx])
    reject(fp32,c)
reject(fp32,[math.inf]);reject(grid,[math.nan]);reject(lift,[32768]);reject(i32,2**31)
assert grid([0.,-0.])==(0,[0,0])
assert grid([32767.,0.5,1.5,-2.5])==(0,[32767,0,2,-2])
words=([0x3f80,0xbf80,0,0x8000,1,0x4070,0xbe80,0x4000]*64)
encoded=tile_encode(words)
rw,cf,e,q,ez,z=tile_decode(encoded)
assert list(rw)==words and e==ez and unlift(z)==q
# Independent wire check of all packed 17-bit words including their sign bit.
bits=''.join(f'{b:08b}'[::-1] for b in encoded['LIFT'][514:])
pred=integer_oracle(q)[256:]
assert all(int(bits[17*i:17*i+17][::-1],2)==(v%131072) for i,v in enumerate(pred))
bad=encoded.copy();bad['HF32']=struct.pack('<f',float('nan'))+bad['HF32'][4:]
reject(tile_decode,bad)
metrics=dict(work_status='DONE',fixture_status='PASS',integer_pairs_exhaustive=256,int16_extreme_pairs=4,linear_fixture_vectors=cases+2,
             maximum_relative_errors=errors,tolerance=tol,perturbation_cases_linear=perturbations,
             integer_perturbation_oracle='all signs, floor parities and odd tail passed',rejected_corruptions=rejected,
             fp32_overflow_rejections=2,nonfinite_store_and_read_rejected=True,checked_integer_overflow=True,
             odd_tail_identity_and_perturbation=True,wire_fixture='passed')
Path('metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(json.dumps(metrics))
