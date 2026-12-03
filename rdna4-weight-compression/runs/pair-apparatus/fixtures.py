import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
def reject(fn,*args):
    try:fn(*args)
    except (ValueError,OverflowError):return
    raise AssertionError('bad wire data accepted')

assert read(runs/'w1-apparatus/metrics.json')['fixture_status']=='PASS'
assert read(runs/'c2-format/metrics.json')['valid']
assert len(plan['cal'])==128 and len(plan['eval'])==512 and len(set(plan['cal']+plan['eval']))==640
assert set(plan['cal']+plan['eval']).isdisjoint(plan['old_rows'])
assert plan['starts'][0]+512<=plan['starts'][1]<=plan['shape'][1]-512
# Enumerate remaining pairs afresh with exact integer arithmetic, distinct from Gram sort.
toy=np.array([[0,1,-2,1,0,1],[3,-1,4,1,5,-9],[2,6,-5,3,5,8]],dtype=np.float64)
edges,signs=matching(toy)
free=set(range(6))
for pair,s in zip(edges,signs):
    costs=[]
    for a in free:
        for b in free:
            if a<b:
                dot=sum(int(row[a])*int(row[b]) for row in toy)
                costs.append((-abs(dot),a,b,-1 if dot<0 else 1))
    _,a,b,sg=min(costs)
    assert tuple(pair)==(a,b) and sg==s
    free.difference_update([a,b])
for val in (0.,1.):
    edges,signs=matching(np.full((2,512),val))
    assert np.array_equal(edges,np.arange(512).reshape(256,2)) and (signs==1).all()
rng=np.random.default_rng(20261203)
m=matching(rng.integers(-5,6,(15,512)).astype(np.float64))
wire=packmap(m);restored=unpackmap(wire)
assert np.array_equal(restored[0],m[0]) and np.array_equal(restored[1],m[1])
assert all(struct.unpack_from('<HH',wire,4*j)==tuple(m[0][j]) and bool(wire[1024+j//8] & 1<<(j%8))==(m[1][j]<0) for j in range(256))
reject(unpackmap,wire[:-1]);reject(unpackmap,wire+b'!');reject(unpackmap,b'\xff\xff'+wire[2:]);reject(unpackmap,wire[:2]+wire[:2]+wire[4:])
w=rng.normal(size=(1,512));x=rng.normal(size=(1,512))
truth=math.fsum(float(a)*float(b) for a,b in zip(w[0],x[0]))
records={}
engine=Native()
from native import independent
for arm in 'ABCD':
    z=forward(w,arm,m)
    if arm=='C':assert np.allclose(z[0],w1.haar(w[0].tolist()),rtol=0,atol=1e-14)
    if arm=='D':
        aligned=[v for (a,b),s in zip(*m) for v in (w[0,a],s*w[0,b])]
        assert np.allclose(z[0],w1.haar(aligned),rtol=0,atol=1e-14)
    err=math.dist(w[0],inverse(z,arm,m)[0]);en=abs(energy(z)-energy(w))
    product=math.fsum(a*b for a,b in zip(z[0],forward(x,arm,m)[0]))
    assert err<=1e-12*math.sqrt(energy(w)) and en<=1e-12*energy(w)
    assert abs(product-truth)<=1e-12*math.sqrt(energy(w)*energy(x))
    records[arm]=[err,en,abs(product-truth)]
    for pol,ori in [('U',None),('S',0),('S',1)]:
        raw=encode(engine,z,pol,ori)
        prefix_bytes=prefix(arm,pol,[1],1); encoded=prefix_bytes+descriptor(0,arm,pol,ori,m)+raw
        (o,parsed,payload),=parse(encoded,arm,pol,[1],[0])
        assert o==ori and raw==payload
        assert arm not in 'BD' or packmap(parsed)==wire
        reject(parse,encoded+b'x',arm,pol,[1],[0]);reject(parse,encoded[:-1],arm,pol,[1],[0])
        decoded=decode(engine,payload,pol,o,1)
        pos=0
        for j,q in enumerate(formats(pol,ori)):
            group=z[0,j*256:(j+1)*256]
            ref=(ctypes.c_float*256)(*group)
            packed=engine.encode(q,ref)
            assert raw[pos:pos+len(packed)]==packed and np.array_equal(decoded[0,j*256:(j+1)*256],independent(q,packed))
            pos+=len(packed)
engine.close()
tampered=bytearray(wire);tampered[1024]^=1
wrong=unpackmap(bytes(tampered))
for arm in 'BD':
    assert math.dist(w[0],inverse(forward(w,arm,m),arm,wrong)[0])>1e-8
assert sha(tampered)!=sha(wire)
save('metrics.json',dict(status='PASS',matching='independent greedy oracle, all-tied and zero-dot fixtures',controls='duplicate, out of bounds, short, extra, serialized sign flip (digest and numeric); C2 independent decode and W1 Haar oracle passed',per_arm_inverse_energy_dot_absolute_errors=records,repair_count=0))
