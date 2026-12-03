import sys,struct,math,re,json
from pathlib import Path
sys.path.insert(0,str(Path(".").resolve()))
from native import *
headers=Path("../c2-provenance/ggml-quants.h").read_text()
common=Path("../c2-provenance/ggml-common-prefix.h").read_text()
public=Path("../c2-provenance/ggml-prefix.h").read_text()
assert re.search(r'struct ggml_init_params\s*\{\s*//[^\n]*\n\s*size_t\s+mem_size;[\s\S]{0,80}void\s*\*\s*mem_buffer;[\s\S]{0,130}bool\s+no_alloc;',public)
assert re.search(r'ggml_init\s*\(struct ggml_init_params params\)',public)
for q in FORMATS:
    s="q"+q[1:]
    assert f"void quantize_row_{s}_ref(const float * GGML_RESTRICT x, block_{s} * GGML_RESTRICT y, int64_t k);" in headers
    assert f"void dequantize_row_{s}(const block_{s} * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);" in headers
    assert "sizeof(block_"+s+")" in common
# Frozen BF16 mapping and row/column offset fixture, including negative zero and min subnormal.
words=[0x0000,0x8000,0x0001,0x3f80,0xc000,0x7f7f]
raw=struct.pack("<6H",*words)
assert bytes(bf16(raw))==struct.pack("<6I",*(w<<16 for w in words))
blob=bytes(40)+raw
a=8+24+8+2*(1*3+1)
assert bf16(blob[a:a+2])[0]==-2.0
f=read("../s1-format/fixture.json")
pattern=b"".join(bytes.fromhex(h)*(32//len(bytes.fromhex(h))) for h in f["payload_patterns_hex"])
fixed4=bytes.fromhex(f["half_cases"][0][0]+f["packed_scales_hex"])+pattern
lowrows=[list(range(16))*2,list(reversed(range(16)))*2]+[row*(32//len(row)) for row in f["expected_nibble_rows"][2:]]
fixed5=fixed4[:16]+bytes([0x55,0xaa])*16+fixed4[16:]
# Half scale 0.5, signed scales alternating by group; byte patterns exercise signed codes -32..31.
fixed6=bytes([0xf0])*128+bytes([0xe4])*64+struct.pack("<16b",*range(-8,8))+struct.pack("<e",.5)
fixtures={"Q4_K":fixed4,"Q5_K":fixed5,"Q6_K":fixed6}
engine=Native(); results={}
for q,(typ,width) in FORMATS.items():
    packed=fixtures[q];got=engine.decode(q,packed)
    if q=="Q6_K":
        wanted=[.5*(i//16-8)*[-32,-16,15,31][(i//32)%4] for i in range(256)]
    else:
        wanted=[f["scales"][g]*(v+(16 if q=="Q5_K" and (g%2==k%2) else 0))-.5*f["mins"][g] for g in range(8) for k,v in enumerate(lowrows[g])]
    assert got==wanted==independent(q,packed)
    # Exact zero, two signs and span of a signed integer ramp. Two blocks test stride.
    samples=[0.0]*256+[float((i%63)-31) for i in range(256)]
    arr=(C.c_float*512)(*samples)
    coded=engine.encode(q,arr)
    assert len(coded)==2*width
    assert coded==b"".join(engine.encode(q,(C.c_float*256)(*samples[a:a+256])) for a in (0,256))
    out=engine.decode(q,coded)
    assert out==independent(q,coded[:width])+independent(q,coded[width:])
    assert out[:256]==samples[:256] and min(out)<0<max(out)
    d=math.fsum((x-y)**2 for x,y in zip(out,samples))/math.fsum(x*x for x in samples)
    assert d<0.05
    results[q]={"block_size":width,"values_per_block":256,"abi_id":typ,"known_answer_values":len(wanted),"guard_bytes_ok":True,"encoded_fixture_sha256":sha(coded),"zero_exact":True,"stride_fixture_D":d}
engine.close()
Path("metrics.json").write_text(json.dumps({"valid":True,"results":results,"BF16_and_offset_case":"passed","precision":"decoded native observations matched independent fixture values exactly"},indent=2)+"\n")
print(json.dumps(results))
