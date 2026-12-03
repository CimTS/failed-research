import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rc01
from audit import ORDER, group_prediction

for p in range(16):
    for u, x in enumerate(ORDER[p]):
        assert rc01.mapped(p, x) == u and rc01.original(p, u) == x

def packed(bits):
    padded = bits + '0' * ((-len(bits)) % 8)
    return int(padded, 2).to_bytes(len(padded)//8, 'big')

constant = [9]*32
alternating = [0,15]*16
constant_bits = '001001' + '1'*31
raw_bits = '11' + '00001111'*16
assert rc01.encode_group(constant) == constant_bits
assert rc01.encode_group(alternating) == raw_bits
header = bytes(range(16))
expected_record = header + packed((constant_bits + raw_bits)*4)
native = header + bytes([0x09,0xf9])*64
assert rc01.encode_record(native) == expected_record
assert rc01.decode(expected_record) == (native, [0,3]*4, 4)
# All tags, including split data with both variable quotients and nonzero remainders.
cases = [constant,[0,2]*16,[0,4]*12+[4]*8,alternating]
for k, xs in enumerate(cases):
    tag, costs, ranks = group_prediction(xs)
    s = rc01.encode_group(xs)
    assert tag == k and int(s[:2],2) == k and len(s) == costs[k]
    if k in (1,2):
        q = ''.join('0'*(u//(2**k))+'1' for u in ranks)
        r = ''.join(f'{u%(2**k):0{k}b}' for u in ranks)
        assert s == f'{k:02b}{xs[0]:04b}' + q + r
    test_record = header + packed(s*8)
    assert rc01.decode(test_record)[0] == header + bytes(17*v for v in xs)*4
# Raw tied with k=2, and smaller k tied with k=1.
for xs, winner, tied in [([7,10]*16,3,2), ([7,8]*16,0,1)]:
    tag,costs,_ = group_prediction(xs)
    assert costs[winner] == costs[tied] and tag == winner
    assert int(rc01.encode_group(xs)[:2],2) == winner

def rejects(fn, value):
    try:
        fn(value)
    except ValueError:
        return True
    raise AssertionError('malformed input accepted')

assert rejects(rc01.decode, expected_record[:-1])
assert rejects(rc01.decode, expected_record+b'\0')
assert rejects(rc01.decode, expected_record[:-1]+bytes([expected_record[-1]|1]))
assert rejects(rc01.decode, header+bytes(20))
assert rejects(rc01.file_index, b'RC01'+(1).to_bytes(4,'little')+bytes(8)+b'x')
print('PASS', flush=True)
Path('metrics.json').write_text(json.dumps(dict(status='PASS',mapping_pairs=256,all_modes=True,
    exact_constant_and_raw_wire_bits=True,nibble_order_and_reset=True,tie_controls=2,
    malformed_controls=5,fixture_repairs=0),indent=2)+'\n')
