"""Source-derived in-memory block test. No GGUF file parser."""
import json
from pathlib import Path
import struct

f = json.loads(Path("fixture.json").read_text())

def decode_block(block):
    d, m = struct.unpack_from("<ee",block)
    packed = block[4:16]
    scales, mins = [], []
    for group in range(8):
        if group < 4:
            scales.append(packed[group] & 63)
            mins.append(packed[group+4] & 63)
        else:
            scales.append((packed[group+4]&15) | ((packed[group-4]>>6)<<4))
            mins.append((packed[group+4]>>4) | ((packed[group]>>6)<<4))
    rows = []
    for g in range(8):
        start = 16+32*(g//2)
        rows.append([(x>>(4*(g%2))) & 15 for x in block[start:start+32]])
    return d,m,scales,mins,rows

def repack(d,m,scales,mins,rows):
    out = bytearray(struct.pack("<ee",d,m))
    out.extend(scales[i] | ((scales[i+4]//16)<<6) for i in range(4))
    out.extend(mins[i] | ((mins[i+4]//16)<<6) for i in range(4))
    out.extend((scales[i]%16) | ((mins[i]%16)<<4) for i in range(4,8))
    for g in range(0,8,2):
        out.extend(lo+16*hi for lo,hi in zip(rows[g],rows[g+1],strict=True))
    return bytes(out)

def verify_block(reference,reconstructed):
    return len(reference)==f["block_bytes"] and reference==reconstructed

def reference_row(pattern):
    if pattern=="ascending_mod16":
        return list(range(16))*2
    if pattern=="descending_mod16":
        return list(reversed(range(16)))*2
    return pattern*(32//len(pattern))

rows_expected = [reference_row(p) for p in f["expected_nibble_rows"]]
payload = b"".join(bytes.fromhex(h)*(32//len(bytes.fromhex(h))) for h in f["payload_patterns_hex"])
cases, controls = [], []
for index,(half_bytes,d_ref,m_ref) in enumerate(f["half_cases"]):
    raw = bytes.fromhex(half_bytes+f["packed_scales_hex"])+payload
    d,m,scales,mins,rows = decode_block(raw)
    rebuilt = repack(d,m,scales,mins,rows)
    got = [d*scales[g]*q-m*mins[g] for g,row in enumerate(rows) for q in row]
    wanted = [d_ref*f["scales"][g]*q-m_ref*f["mins"][g] for g,row in enumerate(rows_expected) for q in row]
    value_errors = sum(abs(a-b)>f["absolute_tolerance"] for a,b in zip(got,wanted,strict=True))
    checks = {"scale_fields":scales==f["scales"] and mins==f["mins"],"half_values":(d,m)==(d_ref,m_ref),
              "nibble_order":rows==rows_expected,"restored_block":verify_block(raw,rebuilt),
              "output_exact":value_errors==0}
    cases.append({"case":index,"values":len(got),"value_mismatches":value_errors,"checks":checks})
    neg = f["negative_control"]
    if index==neg["case"]:
        for off in neg["byte_offsets"]:
            altered = bytearray(rebuilt)
            altered[off] ^= neg["mask"]
            controls.append({"offset":off,"mask":neg["mask"],"before":rebuilt[off],"after":altered[off],
                             "accepted":verify_block(raw,bytes(altered))})
valid = all(all(row["checks"].values()) for row in cases) and len(controls)==2 and all(not c["accepted"] for c in controls)
Path("metrics.json").write_text(json.dumps({"valid":valid,"cases":cases,"mutations":controls},indent=2)+"\n")
print(json.dumps({"pass":valid,"fixtures":len(cases),"corrupt_blocks_rejected":sum(not c["accepted"] for c in controls)}))
raise SystemExit(0 if valid else 1)
