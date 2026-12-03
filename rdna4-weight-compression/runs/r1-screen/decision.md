# CPU-R1 decision

**DONE / NEGATIVE.** Close RC01 on the two frozen C1B samples. The pooled files grew by 11,814 bytes (4.01%). Advancement required at most 280,166 bytes.

| Sample | Native bytes | RC01 bytes | Bytes saved | k=0 | k=1 | k=2 | Raw |
|---|---:|---:|---:|---:|---:|---:|---:|
| blk.3.ffn_gate.weight | 147,456 | 153,388 | -5,932 | 0 | 8 | 1,101 | 7,083 |
| blk.26.ffn_up.weight | 147,456 | 153,338 | -5,882 | 0 | 7 | 1,169 | 7,016 |
| Pooled | 294,912 | 306,726 | -11,814 | 0 | 15 | 2,270 | 14,099 |

Raw escape accounted for 86.05% of groups. Compared with the calculated all-raw RC01 file bound, local Rice choices saved 498 serialized bytes after record padding. Header and offset overhead alone cost 8,216 bytes relative to native.

All 16,384 serialized tags matched the independent bit-cost calculation, including ties. All 2,048 predicted record lengths and both predicted file sizes matched disk. Every shuffled decode recovered the complete 144 native bytes. All four deliberately altered reconstructions failed equality. Raw escape and Rice groups both contribute to the histogram.

| Stream accounting | Total |
|---|---:|
| header_bytes | 16 |
| offset_bytes | 8,200 |
| metadata_bytes | 32,768 |
| tag_bits | 32,768 |
| reference_bits | 9,140 |
| unary_bits | 133,614 |
| remainder_bits | 141,205 |
| raw_bits | 1,804,672 |
| pad_bits | 4,537 |

## Residual histogram (507,904 transitions)

Each group contributes 31 successive differences. The signed histogram counts x minus its previous nibble. The mapped histogram counts the unsigned value used to cost each Rice parameter.

| Magnitude or mapped value | Negative signed | Zero or positive signed | Mapped |
|---:|---:|---:|---:|
| 0 | — | 39,833 | 39,833 |
| 1 | 38,525 | 38,561 | 39,181 |
| 2 | 36,411 | 36,488 | 39,521 |
| 3 | 33,044 | 33,106 | 38,724 |
| 4 | 28,688 | 28,845 | 39,726 |
| 5 | 24,416 | 24,353 | 38,655 |
| 6 | 19,903 | 19,521 | 39,414 |
| 7 | 15,589 | 15,580 | 37,673 |
| 8 | 11,933 | 12,226 | 36,610 |
| 9 | 8,870 | 8,779 | 34,133 |
| 10 | 6,374 | 6,157 | 29,947 |
| 11 | 4,225 | 4,239 | 25,939 |
| 12 | 2,627 | 2,759 | 20,291 |
| 13 | 1,639 | 1,644 | 16,135 |
| 14 | 1,035 | 1,052 | 13,343 |
| 15 | 739 | 743 | 18,779 |

The conclusion covers sampled serialized storage for this frozen configuration. GPU-resident memory, inference speed and other predictive coders remain unmeasured. Per-tensor histograms, file digests and control records are in metrics.json.
