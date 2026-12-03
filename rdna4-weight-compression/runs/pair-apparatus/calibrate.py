import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
verify_freeze()
assert read(here/'metrics.json')['status']=='PASS'
assert not Path('started.json').exists()
save('started.json',dict(phase='calibration',start=time.time()))
xs,hashes=sample('cal')
engine=Native()
info=[]
for t,x in enumerate(xs):
    m=matching(x)
    p=Path(f'tile{t}.map');p.write_bytes(packmap(m));m=unpackmap(p.read_bytes())
    diag=diagnostics(x,m)
    assert diag['sign_agreements']+diag['zero_dots']==256
    choices={}
    for arm in 'ABCD':
        z=forward(x,arm,m)
        assert energy(x-inverse(z,arm,m))<=1e-24*energy(x)
        losses=[]
        for ori in (0,1):
            raw=encode(engine,z,'S',ori)
            reconstructed=inverse(decode(engine,raw,'S',ori,len(x)),arm,m)
            losses.append(energy(x-reconstructed))
        choices[arm]=dict(Q6_group=int(losses[1]<losses[0]),orientation_SSE=losses)
    info.append(dict(start=plan['starts'][t],map_sha256=sha(p.read_bytes()),BF16_sha256=hashes[t],
                     orientations=choices,reference_energy=energy(x),pairing=diag))
engine.close()
save('metrics.json',dict(status='PASS',tiles=info,read_bytes=plan['cal_BF16_bytes']))
save('lock.json',dict(frozen_epoch=time.time(),implementation=sha((here/'freeze.json').read_bytes()),
    calibration_metrics_sha256=sha(Path('metrics.json').read_bytes()),maps=[row['map_sha256'] for row in info],
    orientations=[{a:v['Q6_group'] for a,v in row['orientations'].items()} for row in info]))
print('Locked two maps and eight selective orientations.')
