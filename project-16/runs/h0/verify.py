"""Audit the administrative freeze only. No checkpoint or quantizer calls."""
import hashlib
import json
import math
import struct
from pathlib import Path

root=Path(__file__).resolve().parent
old=root.parents[2]/'rdna4_feasibility/runs'
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
d=read(root/'freeze.json')
a=read(root/'static-audit.json')
receipt=read(old/'c2-provenance/metrics.json')
assert d['instrument']['provenance']==receipt
for line in (old/'c2-provenance/metadata.jsonl').read_text().splitlines():
    item=json.loads(line)
    assert sha((old/'c2-provenance'/item['name']).read_bytes())==item['sha256']
for f,h in a['source_and_reuse_sha256'].items():
    assert sha((old/f).read_bytes())==h
sign=d['signs']
wire=bytes.fromhex(sign['wire_hex'])
assert sha(wire)==sign['sha256'] and sign['generator_file_sha256']==sha((root/'freeze.py').read_bytes())
assert list(sign['values'])==[(-1 if (wire[i//8]>>(i%8))&1 else 1) for i in range(64)]
g=d['sizing'];fs=d['instrument']['formats']
assert len(g['arms'])==13 and g['input_bytes']==1048576
for name,arm in g['arms'].items():
    f,m=name.split('/')
    assert arm['payload_bytes']==(g['input_weights']//fs[f]['values'])*fs[f]['bytes']
    assert arm['serialized_bytes']==a['sample_file_extent_check'][name]
assert sum(v['serialized_bytes'] for v in g['arms'].values())==g['total_encoded_bytes']==3864136
assert sum(a['retention_plan_bytes'].values())==a['retention_plan_total']<16*2**20
for r in d['inputs']['records']:
    assert len(r['rows'])==len(set(r['rows']))==256 and sha(struct.pack('<256H',*r['rows']))==r['rows_u16le_sha256']
    assert max(r['tile_starts'])+512==r['shape'][1] and max(r['rows'])<r['shape'][0]
print('PASS: original source receipts, sample metadata, sign bytes, 13 arm extents and proposed retention.')
