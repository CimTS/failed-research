"""Metadata-only admission and deterministic tiled sampling."""
import hashlib
import json
import os
import struct
from pathlib import Path

OUT = Path.cwd()
REV = '37561816e66b5b9153b1b64c10968c18c1e6f4a0'
SNAP = Path(os.environ.get('C0_SNAPSHOT', Path.home() / 'models' / 'Qwen3.8-27B' / REV))
ARCHIVE = Path(os.environ.get('C0_RECEIPTS', Path.home() / 'Documents/Paper/rdna4_feasibility/runs'))
LIB = Path('/usr/local/lib/ollama/libggml-base.so.0.19.0')
LIB_SHA = '3e9d33d6f2a3df69c23556b2b4f219bdc33902b03a45f3f3e65f275ed9381b2e'
ROLES = {'attn_out':'self_attn.o_proj', 'ffn_up':'mlp.up_proj', 'ffn_down':'mlp.down_proj'}
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read(p):
    return json.loads(Path(p).read_bytes())
def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
def filehash(p):
    return sha(Path(p).read_bytes())

def main():
    expected = read(ARCHIVE/'c3-preflight/expected.json')
    staged = read(ARCHIVE/'c3-staging/state.json')
    assert staged['status']=='DONE' and expected['revision']==REV
    assert expected['repo']=='Qwen/Qwen3.8-27B' and len(expected['assets'])==23
    assert os.statvfs(SNAP).f_flag & os.ST_RDONLY and filehash(LIB)==LIB_SHA
    devices = set()
    for n,s in expected['assets'].items():
        t=(SNAP/n).stat()
        a=staged['verified'][n]
        assert [t.st_ino,t.st_mtime_ns,t.st_size]==[a['inode'],a['mtime_ns'],a['bytes']]
        assert t.st_size==s['bytes'] and not t.st_mode & 0o222 and s['publisher_identity']==a['identity_verified']
        devices.add((a['device'],t.st_dev))
    assert len(devices)==1
    for n in ('config.json','model.safetensors.index.json'):
        data=(SNAP/n).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==expected['assets'][n]['publisher_identity']
    cfg=read(SNAP/'config.json')['text_config']
    idx=read(SNAP/'model.safetensors.index.json')['weight_map']
    def key(layer,role):
        return f'model.language_model.layers.{layer}.{ROLES[role]}.weight'
    layers=[i for i in range(cfg['num_hidden_layers']) if all(key(i,r) in idx for r in ROLES)]
    headers, tiles={},[]
    dims={'ffn_up':[cfg['intermediate_size'],cfg['hidden_size']],'ffn_down':[cfg['hidden_size'],cfg['intermediate_size']],
          'attn_out':[cfg['hidden_size'],cfg['num_attention_heads']*cfg['head_dim']]}
    for j in range(4):
        layer=layers[(2*j+1)*len(layers)//8]
        for role in ROLES:
            k=key(layer,role)
            shard=idx[k]
            if shard not in headers:
                with open(SNAP/shard,'rb',buffering=0) as f:
                    size,=struct.unpack('<Q',f.read(8))
                    assert 0<size<16000000
                    raw=f.read(size)
                    assert len(raw)==size
                headers[shard]=(json.loads(raw),size+8,sha(raw))
            h,origin,hd= headers[shard]
            s=h[k]; nr,nc=s['shape']; lo,hi=s['data_offsets']
            assert [nr,nc]==dims[role] and s['dtype']=='BF16' and hi-lo==nr*nc*2
            assert lo>=0 and origin+hi<=(SNAP/shard).stat().st_size
            for q in range(4):
                coords=[(r,c) for r in range(nr//256) for c in range(nc//256)
                        if (2*r//(nr//256),2*c//(nc//256))==divmod(q,2)]
                r,c=min(coords,key=lambda rc: sha(f'C0-v1|{role}|{layer}|{rc[0]}|{rc[1]}'.encode()))
                tiles.append(dict(id=f'{role}-L{layer}-Q{q}',phase=['dev','eval'][j%2],role=role,layer=layer,quadrant=q,
                                  key=k,shard=shard,header_sha256=hd,shape=[nr,nc],dtype=s['dtype'],offset=origin+lo,row=256*r,col=256*c))
    assert len(tiles)==48 and len(set((t['key'],t['row'],t['col']) for t in tiles))==48
    save('sampling.json',dict(repo=expected['repo'],revision=REV,architecture=cfg['model_type'],snapshot=str(SNAP),
        eligibility=layers,assets_verified=23,archived_and_current_device=list(devices)[0],library_sha256=LIB_SHA,
        header_bytes=sum(x[1] for x in headers.values()),weight_payload_bytes_read=0,
        prior_staging_state_sha256=filehash(ARCHIVE/'c3-staging/state.json'),publisher_shards={
            s:expected['assets'][s]['publisher_identity'] for s in headers},protocol_sha256=filehash(OUT/'protocol.md'),tiles=tiles))

if __name__=='__main__':
    main()
