# LP1 · learned channel pairing

**DONE / NEGATIVE.** No candidate qualified for fresh confirmation.

Calibration used 128 rows per tile to learn signed pairs and one fixed selective orientation per representation. Evaluation used the same 512 disjoint rows in both tiles and excluded all prior C2/W2 rows of this tensor. Column starts were 1536 and 4608. The target was the official BF16 layer 63 attention output. Both maps and all selectors were frozen before evaluation access. One apparatus gate passed without repair.

| Arm | Tile 1536 D | Tile 4608 D | Pooled D | Reduction vs native uniform | Sample bytes | Sample overhead vs AU | Calculated full-tensor bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| AU | 0.001569866 | 0.001599874 | 0.001585365 | +0.00% | 361,492 | 0.000% | 21,637,160 |
| AS | 0.003033098 | 0.002430703 | 0.002721964 | -71.69% | 363,542 | 0.567% | 21,760,052 |
| BU | 0.001405490 | 0.001449264 | 0.001428099 | +9.92% | 363,604 | 0.584% | 21,649,832 |
| BS | 0.002909542 | 0.002824789 | 0.002865768 | -80.76% | 365,654 | 1.151% | 21,772,724 |
| CU | 0.001431503 | 0.001470475 | 0.001451632 | +8.44% | 361,492 | 0.000% | 21,637,160 |
| CS | 0.002968711 | 0.003059017 | 0.003015353 | -90.20% | 363,542 | 0.567% | 21,760,052 |
| DU | 0.001379901 | 0.001409010 | 0.001394936 | +12.01% | 363,604 | 0.584% | 21,649,832 |
| DS | 0.002754600 | 0.002715918 | 0.002734621 | -72.49% | 365,654 | 1.151% | 21,772,724 |

A = native, B = learned signed permutation, C = adjacent Haar, D = learned signed Haar. U uses two Q5_K groups. S uses one Q4_K and one Q6_K. D in the numeric columns is original-coordinate SSE divided by original BF16 energy. All FP32 operand rounding is included.

Per sample file, native payload is 360,448 bytes for U or 362,496 for S. Each file includes a 16-byte header, 1,024 bytes of row indices and four bytes of tile starts. S adds two selector bytes. B and D add 2,112 bytes for the two endpoint maps and signs. No padding or additional index was used. Full-tensor figures are layout calculations for 5,120 rows and 12 tiles with independent maps, with no quality inference for unsampled tiles.

| Column start | Stage | Sign agreement | Mean aligned cosine | Shared energy | Shared min / max | Detail min / max | Peak / RMS, shared / detail |
|---|---|---:|---:|---:|---|---|---|
| 1536 | Calibration | 256/256 | 0.2620 | 63.08% | -0.11739 / 0.11307 | -0.08416 / 0.09253 | 5.68 / 5.85 |
| 1536 | Evaluation | 140/256 | 0.0247 | 51.57% | -0.12033 / 0.31212 | -0.10703 / 0.12257 | 16.69 / 6.76 |
| 4608 | Calibration | 256/256 | 0.2731 | 63.94% | -0.13465 / 0.21648 | -0.11083 / 0.11497 | 10.08 / 7.13 |
| 4608 | Evaluation | 155/256 | 0.0537 | 53.68% | -0.22650 / 0.16745 | -0.12464 / 0.13569 | 11.49 / 7.41 |

Best pooled control was BU.
DU reduction versus that control was +2.32%. Storage pass True, paired tile pass True, 10% primary pass False.
DS reduction versus that control was -91.49%. Storage pass True, paired tile pass False, 10% primary pass False.

Choosing selective precision over uniform within learned Haar changed pooled error by +96.04%. The sign and energy diagnostics are descriptive. This comparison measures development-weight reconstruction at closely matched actual storage. Output divergence, task fidelity, GPU memory and speed were unmeasured.

See ../pair-cal/metrics.json for both calibration orientation losses and calibration distributions, metrics.json for pooled and per-tile sums, cast-only errors, distributions, byte reconciliation and gate checks, and resources.json for accounting.
