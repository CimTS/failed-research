# W2 decision

**DONE / NEGATIVE.** Zero of three roles passed. Close one-level adjacent-input-channel linear Haar on the frozen C2 development windows under the ordering gate. W1 completed with all controls passing.

| Role | Native mean low energy | Shuffled mean low energy | Dominant native band | Qualifying rows | Pass |
|---|---:|---:|---|---:|---|
| blk.3.ffn_gate.weight | 49.7764% | 49.2065% | detail | 0/4 | No |
| blk.32.ssm_out.weight | 52.8418% | 51.9483% | low | 0/4 | No |
| blk.63.attn_output.weight | 50.7587% | 50.2008% | low | 0/4 | No |

The native mean had to be at least five percentage points from 50%. The native-versus-shuffled gap had to favor that same band by at least five points on three or more rows. At least two roles had to pass. The FFN gate had one row with a qualifying-size difference in the opposite direction. The largest native role mean was 52.84% low-band energy for the linear-attention output.

All 12 archived BF16 window digests, shuffled tile permutations, stream digests and copied pilot payload prefixes were checked at closure. A dot-product identity independently reproduced the recorded row fractions to 5.55e-17 absolute error. Pilot rows were included once.

| Native-order reconstruction path | Pooled SSE / original BF16 energy |
|---|---:|
| FP64_inverse | 3.83472e-32 |
| FP32_inverse | 6.56323e-16 |
| grid_conversion | 6.27973e-11 |
| integer_coefficient_path_vs_grid | 0 |
| integer_total | 6.27973e-11 |

The integer path recovered every fixed-point grid value exactly. Linear inverse error after FP32 storage and conversion error before integer lifting are different quantities. Diagnostic file lengths per order were 24,624 bytes for the BF16 reference, 49,200 for Haar FP32, 24,672 for the fixed-point grid, and 25,440 for packed integer lifting. Each total includes three headers. These streams characterize the representation before selective precision allocation.

Historical W0 sizing used 8,640 bytes as a common serialized envelope. The planned unpadded uniform and selective sizes including descriptors were 8,592 and 8,640 bytes. No W3 arm was encoded or scored.

Per-row band distributions, original-coordinate errors and fixed-point exponents are in ../w2-pilot/rows.json and rows.json. Full per-role gate inputs and serialized file identities are in metrics.json. Model divergence, GPU residency and inference speed remain unmeasured.
