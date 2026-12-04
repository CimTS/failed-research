import csv
import json
import os
import resource
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from sample import OUT,SNAP,read,save,filehash,sha
from geometry import N,Q4,COUNTS,families,geometry,measure

PINS=('sampling.json','protocol.md','sample.py','run.py','geometry.py','launch.py','decision.py')
def pins():
    return {n:filehash(n) for n in PINS}

def worker(phase):
    manifest=read('sampling.json')
    assert os.statvfs(SNAP).f_flag & os.ST_RDONLY
    assert filehash('protocol.md')==manifest['protocol_sha256']
    if phase=='eval':
        frozen=read('selection.json')
        assert frozen['inputs']==pins() and frozen['dev_sha256']==filehash('dev.json')
        assert frozen['candidate'] in ('E','F')
    else:
        assert phase=='dev' and not Path('selection.json').exists()
    q4=Q4()
    metrics=[]; arrays={}; bytes_read=0
    for t in manifest['tiles']:
        if t['phase']!=phase: continue
        fd=os.open(SNAP/t['shard'],os.O_RDONLY)
        try:
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM)
            base=t['offset']+2*(t['row']*t['shape'][1]+t['col'])
            raw=b''.join(os.pread(fd,2*N,base+2*i*t['shape'][1]) for i in range(N))
        finally:
            os.close(fd)
        assert len(raw)==2*N*N
        bytes_read+=len(raw)
        w=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').astype('float64').reshape(N,N)
        assert np.isfinite(w).all()
        rec=dict(tile=t['id'],role=t['role'],layer=t['layer'],quadrant=t['quadrant'],source_sha256=sha(raw),q4=q4.score(w),families={})
        panel=[]
        for name,a in families(w,t['id']).items():
            g,detail=geometry(a)
            arrays.update({f"{t['id']}.{name}.{k}":v for k,v in detail.items()})
            if name=='native': singular=detail['singular']
            if name=='axes':
                discrepancy=float(np.max(np.abs(singular-detail['singular']))/singular[0])
                assert discrepancy<=1e-11
                rec['axis_singular_max_error_relative_to_s1']=discrepancy
            error,checks=measure(a,name)
            rec['families'][name]=dict(geometry=g,methods=error,checks=checks)
            if name in ('native','axes','elements'):
                scale=np.quantile(abs(w),.99)
                panel.append(np.uint8(np.rint(127.5*(1+np.clip(a/scale,-1,1)))))
        rec['permutation_multisets_verified']=['axes','elements']
        rec['heatmap_abs_limit']=float(scale)
        Image.fromarray(np.concatenate(panel,axis=1)).save(OUT/'maps'/f"{t['id']}.png")
        metrics.append(rec)
    q4.release(q4.ctx)
    assert len(metrics)==24 and bytes_read==3145728
    np.savez_compressed(OUT/f'{phase}-geometry.npz',**arrays)
    save(f'{phase}.json',dict(counts=COUNTS,source_payload_bytes=bytes_read,tiles=metrics))
    if phase=='dev':
        med={m:float(np.median([r['families']['native']['methods'][m]['primary_D'] for r in metrics])) for m in 'EF'}
        save('selection.json',dict(inputs=pins(),dev_sha256=filehash('dev.json'),median_D=med,candidate=min('EF',key=med.get),
                                   evaluation_payload_bytes_read=0))

if __name__=='__main__':
    worker(sys.argv[1])
