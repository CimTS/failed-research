# Results

| GPU and comparison | Tokens or columns | Baseline | Comparison | Interpretation |
|---|---:|---:|---:|---|
| R9700 streaming Q4_K vs checked read | 5 | 632.04 / 631.90 GB/s read brackets | 588.91 logical GB/s | Graph median 1.2144 ms |
| Same | 8 | Same brackets | 581.06 logical GB/s | Graph median 1.2308 ms |
| RX 9070 XT, B2 HIP recurrent vs Vulkan chunked | 512 | 0.864 ms | 0.564 ms | 1.53× |
| Same | 2,048 | 4.074 ms | 1.855 ms | 2.20× |
| Same | 4,096 | 6.210 ms | 4.216 ms | 1.47× |
| RX 9070 XT, B3 matched HIP build | 2,048 | 4.247 ms | 0.906 ms | 78.65% less time |
| RX 9070 XT, B3R continuous HIP, wall | 2,048 | 1.8734 ms/graph | 0.4924 ms/graph | 3.805×, 73.72% less time |
| B3R HIP events | 2,048 | 1.8623 ms/graph | 0.4897 ms/graph | 3.803× |

**Correctness and uncertainty.** On the 2,048-token HIP fixture, worst-head relative L2 errors for recurrent output and terminal state were 1.84e−7 and 2.25e−7. Chunked errors were higher, 0.004295 and 0.002730. Its corresponding peak fractions were 0.005459 and 0.003430. Both paths passed limits of 0.02 and 0.04 respectively, including negative controls. Chunking uses BF16 matrix operands internally. At the model level, accumulation of these errors and their effect on logits remain unknown.

B3R time reductions by order were 73.71% and 74.29%. The four spans of five batch means were 3.83–6.18%, versus 25.78–54.37% for B3's individual synchronized samples. Within each B3R arm/order, the 80 individual device intervals spanned 17.70–45.40% of their median. The core ratios passed. The 1,124 versus 1,258 MHz memory clocks gave 0.893 in both orders (minimum 0.95). Junction differences were 5 and 8 °C (maximum 5 °C). Even the improved repeatability therefore leaves matched-condition acceleration inconclusive.

The [B1 report](evidence/B1/stage-report.md) includes Q8_0, Flash Attention, five Q4_K widths, failed admission and raw-logit limitations. See the [B1R gate](evidence/B1R/summary.json), [B2 distributions](evidence/B2/summary.json), [B3 dispatch and resources](evidence/B3/decision.json) and [all B3R wall, event and sensor observations](evidence/B3R/observations.jsonl).
