"""Single matched screen. C1B block equality, mutation positions and shuffle are retained."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

fixture_dir = Path('../r1-fixtures').resolve()
sys.path.insert(0, str(fixture_dir))
import rc01
from audit import predict_record

def read(p):
    return json.loads(Path(p).read_text())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def save(p, data):
    Path(p).write_text(json.dumps(data, indent=2)+'\n')

def exact(expected, actual):
    return len(actual) == 144 and expected == actual

freeze = read('freeze.json')
assert all(sha(Path(p).read_bytes()) == h for p,h in freeze['sha256'].items())
assert read(fixture_dir/'metrics.json')['status'] == 'PASS'
config = read('config.json')
previous = read('../c1b-screen/metrics.json')['tensors']
sample = read('../c1b-directory/sample.json')
inputs = []
for i, (old, selection) in enumerate(zip(previous, sample, strict=True)):
    path = Path(f'../c1b-screen/{i}.native')
    stock = path.read_bytes()
    assert sha(stock) == old['baseline_sha256']
    assert len(stock) == path.stat().st_size == old['baseline_bytes'] == 144 * 1024
    assert old['name'] == selection['name'] and sum(n for _,n in selection['score']) == 1024
    inputs.append(stock)
assert len(inputs)==2 and not any(Path('.').glob('*.rc01'))
save('scoring-started.json', {'input_digests': [sha(s) for s in inputs], 'frozen_manifest':sha(Path('freeze.json').read_bytes())})

def screen(i, stock):
    candidate = Path(f'{i}.rc01')
    rc01.write_file(candidate, stock)
    raw = candidate.read_bytes()
    offsets = rc01.file_index(raw)
    n = len(stock)//144
    assert len(offsets)==n+1
    indices = list(range(n))
    random.Random(config['seed']).shuffle(indices)
    modes, bits, signed, mapped_hist = Counter(), Counter(), Counter(), Counter()
    record_bytes = 0
    negatives = []
    for j in indices:
        native = stock[144*j:144*(j+1)]
        predicted, length, counts = predict_record(native, signed, mapped_hist)
        record = raw[offsets[j]:offsets[j+1]]
        decoded, tags, padding = rc01.decode(record)
        assert exact(native, decoded), ('incorrect reconstruction', j)
        assert tags == predicted and len(record) == length and padding == counts['pad_bits'], ('cost or mode disagreement', j)
        modes.update(tags)
        bits.update(counts)
        record_bytes += length
        if j == indices[0]:
            for pos in (2,143):
                mutated = bytearray(decoded)
                mutated[pos] ^= 1
                accepted = exact(native, mutated)
                negatives.append(dict(block=j, offset=pos, xor=1, accepted=accepted))
                assert not accepted
    measured = candidate.stat().st_size
    predicted_file = 8+4*(n+1)+record_bytes
    assert measured == predicted_file == 8+4*(n+1)+16*n+sum(bits.values())//8
    assert sum(bits.values())%8==0 and sum(modes.values())==8*n
    assert sum(signed.values()) == sum(mapped_hist.values()) == 8*31*n
    return dict(name=previous[i]['name'], native_bytes=len(stock), actual_bytes=measured,
        predicted_bytes=predicted_file,saved_bytes=len(stock)-measured,savings_pct=100*(len(stock)-measured)/len(stock),
        header_bytes=8,offset_bytes=4*(n+1),metadata_bytes=16*n,predicted_record_bytes=record_bytes,
        stream_bits=dict(bits),blocks_verified=n,record_lengths_matched=n,group_modes_matched=8*n,
        mode_counts=dict(zip(('k0','k1','k2','raw'),[modes[t] for t in range(4)])),
        signed_residual_counts=[signed[x] for x in range(-15,16)],mapped_residual_counts=[mapped_hist[x] for x in range(16)],
        negative_controls=negatives, native_sha256=sha(stock),rc01_sha256=sha(raw))

rows = [screen(i,s) for i,s in enumerate(inputs)]
pooled = {k:sum(row[k] for row in rows) for k in ('native_bytes','actual_bytes','predicted_bytes','saved_bytes','header_bytes','offset_bytes','metadata_bytes','predicted_record_bytes','record_lengths_matched','group_modes_matched','blocks_verified')}
for key in ('signed_residual_counts','mapped_residual_counts'):
    pooled[key] = list(map(sum,zip(*(r[key] for r in rows),strict=True)))
for key in ('mode_counts','stream_bits'):
    pooled[key] = dict(sum((Counter(r[key]) for r in rows),Counter()))
pooled['savings_pct'] = 100*pooled['saved_bytes']/pooled['native_bytes']
pooled['rejected_corruption_controls'] = sum(not ctrl['accepted'] for r in rows for ctrl in r['negative_controls'])
threshold=read(fixture_dir/'grant.json')['decision_max_bytes']
assert threshold==pooled['native_bytes']*95//100
passes=pooled['actual_bytes']<=threshold
save('metrics.json',dict(work_status='DONE',research_outcome='POSITIVE' if passes else 'NEGATIVE',
    advance_to_fresh_sample_nomination=passes,threshold_max_bytes=threshold,
    histogram_definition='One x-p and one bounded mapped u per successor, includes raw groups. Signed bins -15..15, mapped bins 0..15. Reference samples excluded.',
    tensors=rows,pooled=pooled))
print(json.dumps(pooled), flush=True)
