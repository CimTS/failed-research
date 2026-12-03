"""W0 sizing from prior metadata and file stats only. Does not read weight payloads."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
runs = here.parent
read = lambda p: json.loads(p.read_text())
windows = read(runs/'c2-sizing/windows.json')
config = read(runs/'c2-sizing/config.json')
used = (0, 2, 5, 7)
selected = []
for phase in ('c2-pilot', 'c2-expansion'):
    for r in read(runs/phase/'metrics.json')['rows']:
        if r['j'] not in used:
            continue
        w = windows[r['role']][r['j']]
        assert (r['row'], r['column']) == (w['row'], w['column'])
        path = runs/phase/r['BF16_path']
        size = path.stat().st_size
        assert size == 2*w['weights']
        selected.append(dict(role=r['role'], stratum=r['j'], row=r['row'], column=r['column'], weights=w['weights'],
                             bytes=size, path=str(path.relative_to(runs)), expected_sha256=r['BF16_sha256']))
selected.sort(key=lambda x:(x['role'], x['stratum']))
assert len(selected)==12 and all(r['weights']==1024 for r in selected)
tiles=sum(r['weights']//512 for r in selected)
q={k:sum(v.values()) for k,v in config['formats'].items()}
u5=2*q['Q5_K']
mix=q['Q4_K']+q['Q6_K']
assert u5 <= mix
# 16-byte file header per role, one 4-byte descriptor per 512-weight tile, constant stride.
file_headers=16*len(windows)
tile_prefix=4
print(json.dumps(dict(basis='metadata/stat sizing only',revision=config['revision'],sample=selected,
    sample_values=sum(r['weights'] for r in selected),sample_bytes=sum(r['bytes'] for r in selected),
    pilot_bytes=sum(r['bytes'] for r in selected if r['stratum']==0),tiles=tiles,
    integer_int16_input_limits=[-(2**15),2**15-1],detail_integer_limits=[-(2**16-1),2**16-1],
    W2_diagnostic_format_bytes=dict(BF16_reference=file_headers+tiles*512*2,
       Haar_two_FP32_bands=file_headers+tiles*512*4,
       integer_fixed_point=file_headers+tiles*(2+512*2),
       packed_integer_lifting=file_headers+tiles*(2+(256*16+256*17)//8)),
    potential_W3_native_block_bytes=q,uniform_Q5_tile_payload=u5,selective_Q4_Q6_tile_payload=mix,
    uniform_pad_per_tile=mix-u5,matched_W3_bytes_per_arm=file_headers+tiles*(tile_prefix+mix),
    derivation='W2 uses three 16-byte headers and fixed-stride tiles; integer tiles store one int16 exponent each. W3 would include a 4-byte descriptor for every tile in all four arms.'),indent=2))
