"""Independent cost oracle. Rank legal next symbols by distance, lower symbol first."""
from collections import Counter

ORDER = [sorted(range(16), key=lambda x: (abs(x-p), x)) for p in range(16)]
RANK = [[ORDER[p].index(x) for x in range(16)] for p in range(16)]


def group_prediction(samples):
    ranks = [RANK[p][x] for p, x in zip(samples, samples[1:])]
    costs = [6 + 31*(1+k) + sum(u // (2**k) for u in ranks) for k in range(3)]
    costs.append(2 + 32 * 4)
    tag = min([3, 0, 1, 2], key=costs.__getitem__)
    return tag, costs, ranks


def predict_record(block, signed, mapped_hist):
    tags = []
    counts = Counter()
    total = 0
    for g in range(8):
        chunk = 16 + 32*(g // 2)
        samples = [(block[chunk+i] // (16 if g%2 else 1)) % 16 for i in range(32)]
        tag, costs, ranks = group_prediction(samples)
        tags.append(tag)
        signed.update(x-p for x,p in zip(samples[1:], samples))
        mapped_hist.update(ranks)
        counts['tag_bits'] += 2
        if tag == 3:
            counts['raw_bits'] += 128
        else:
            counts['reference_bits'] += 4
            counts['unary_bits'] += sum(1 + u // 2**tag for u in ranks)
            counts['remainder_bits'] += 31 * tag
        total += costs[tag]
    assert sum(counts.values()) == total
    counts['pad_bits'] = (-total) % 8
    return tags, 16 + (total+7)//8, counts
