# Project 16 technical report

**Final disposition: CLOSED / NEGATIVE.** All eight signed-Hadamard candidates improved reconstruction in each of four development tiles. The strongest primary candidate reduced error by 7.69%, far short of the prespecified 25% relative improvement, and closed 9.93% of a gap for which 50% was required. No candidate earned independent confirmation.

## Question and design

The intended application was a high-fidelity 27B model running entirely on a single 16 GiB AMD GPU. Project 16 examined the cheapest prerequisite for that investment: whether inexpensive fixed preconditioning could improve native low-bit *weight reconstruction* enough to justify an eventual activation-transform path. A prior adjacent-Haar observation suggested testing local outlier dispersion and quantizer compatibility. It supplied no estimate of downstream fidelity or speed. Project 16 used CPU workers exclusively and preserved the earlier study as a separate closed record. [Motivation](../rdna4-weight-compression/runs/pair-eval/decision.md) · [Protocol](PROTOCOL.md)

Two predetermined 512-channel tiles from each of the final attention-output and mid-network FFN-down projections contributed 256 rows per tile. All 13 arms used the same 524,288 BF16 values. Earlier sampled attention rows and LP1 tile locations were excluded; the same official checkpoint had previously been used for inference. The pilot comprised the first row of each tile and contributed once to the final scores. Pilot admission tested controls and resource fit without selecting on effect size. [Frozen coordinates](runs/h0/freeze.json) · [Pilot](runs/h1h2/pilot.json) · [Expansion](runs/h1h2/expansion.json)

For each four-bit format, the three alternatives were native order, signed H32 and signed H64. A common, weight-independent 64-sign mask repeated along the input dimension. Natural-order Sylvester butterflies and a final normalization transformed contiguous groups. The inverse reversed the order of the Hadamard and sign operations. We transformed in FP64, cast once to FP32 for native encoding, decoded to FP32, promoted back to FP64 and inverted into original weight coordinates. Native Q5_K was the higher-precision reference. Every same-format comparison used the same native implementation and settings. The two IQ formats used their bulk encoders with no external importance matrix; their internal fit uses squared operand values, which change under a transform. [Instrument audit](runs/h0/static-audit.json) · [Numerical implementation](runs/h1h2/common.py)

**H1 passed without repair.** Independent scalar Decimal oracles tested forward/inverse direction, orthogonality and compensated dot products. On the synthetic fixtures the largest normalized compensated-dot error was 4.27 × 10⁻¹⁶. H64 reduced the peak of an isolated unit impulse to 0.125 and concentrated a coherent unit-amplitude input to a peak of 8. Those fixtures show why dispersion cannot be assumed for arbitrary vectors. Known-answer native decodes, prior fixture digests, buffer guards, stride checks, finite-value handling and deliberate serialized corruption checks all passed. [Fixtures and errors](runs/h1h2/h1.json)

## Endpoints and decision

For each tile, role and pool, D = Σ(w − ŵ)² / Σw² in original BF16 weight coordinates, using FP64 sums before division. R = (D_native − D_candidate) / D_native. Gap closure G = (D_native − D_candidate) / (D_native − D_Q5_K) when the denominator is positive. All pooled candidate gaps had positive denominators. A qualifier required passing controls, unchanged native payload size, positive improvement on **each** role, pooled R ≥25%, and pooled G ≥50%. The primary baseline was native IQ4_XS. Its reference gap made the half-gap condition more demanding than the nominal 25% requirement. [Frozen gates](H0.md) · [Machine-readable calculations](runs/h1h2/metrics.json)

## Results

| Format | Transform | Pooled D | Attention R | FFN down R | Pooled R | Pooled G | Actual bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ4_XS | N | 0.006341522 | +0.00% | +0.00% | +0.00% | +0.00% | 279,592 |
| IQ4_XS | H32 | 0.005853988 | +9.10% | +3.43% | +7.69% | +9.93% | 279,600 |
| IQ4_XS | H64 | 0.005875853 | +8.74% | +3.13% | +7.34% | +9.48% | 279,600 |
| Q4_0 | N | 0.008343899 | +0.00% | +0.00% | +0.00% | +0.00% | 295,976 |
| Q4_0 | H32 | 0.007315850 | +14.75% | +4.65% | +12.32% | +14.87% | 295,984 |
| Q4_0 | H64 | 0.007354520 | +14.20% | +4.44% | +11.86% | +14.31% | 295,984 |
| Q4_K | N | 0.005578772 | +0.00% | +0.00% | +0.00% | +0.00% | 295,976 |
| Q4_K | H32 | 0.005086266 | +10.48% | +3.73% | +8.83% | +11.87% | 295,984 |
| Q4_K | H64 | 0.005091498 | +10.56% | +3.09% | +8.73% | +11.74% | 295,984 |
| IQ4_NL | N | 0.006242168 | +0.00% | +0.00% | +0.00% | +0.00% | 295,976 |
| IQ4_NL | H32 | 0.005763558 | +9.07% | +3.42% | +7.67% | +9.94% | 295,984 |
| IQ4_NL | H64 | 0.005786694 | +8.67% | +3.14% | +7.30% | +9.46% | 295,984 |
| Q5_K | N | 0.001429542 | +0.00% | +0.00% | +0.00% | n/a | 361,512 |

H32 had lower pooled D than H64 in all four formats. Q4_0 produced the largest relative improvement (12.32%) and still had higher absolute error than native IQ4_XS. Every transformed file added exactly eight sign-mask bytes. For primary IQ4_XS, 278,528 native payload bytes plus 1,064 bytes of descriptors, indices and header made a 279,592-byte native file. Each transformed file occupied 279,600 bytes. Data size and measured improvement therefore answer distinct parts of the feasibility question.

### Two roles and four tiles

| Role | Original energy | Pool share | Native IQ4_XS D | H32 D / G | H64 D / G | Q5_K D |
|---|---:|---:|---:|---:|---:|---:|
| attention | 98.399667292 | 74.10% | 0.006432379 | 0.005847252 / +11.76% | 0.005870464 / +11.29% | 0.001456029 |
| ffn_down | 34.394097119 | 25.90% | 0.006081584 | 0.005873260 / +4.41% | 0.005891270 / +4.03% | 0.001353767 |

| Arm | Attention tile 0 D | Attention tile 1 D | FFN tile 0 D | FFN tile 1 D |
|---|---:|---:|---:|---:|
| IQ4_XS/N | 0.006353066 | 0.006546204 | 0.006106264 | 0.006057217 |
| IQ4_XS/H32 | 0.005871943 | 0.005811817 | 0.005878589 | 0.005867998 |
| IQ4_XS/H64 | 0.005847706 | 0.005903125 | 0.005891670 | 0.005890875 |
| Q4_0/N | 0.008418058 | 0.008755525 | 0.007765977 | 0.007704924 |
| Q4_0/H32 | 0.007284181 | 0.007310408 | 0.007406296 | 0.007345374 |
| Q4_0/H64 | 0.007294574 | 0.007408570 | 0.007391071 | 0.007393102 |
| Q4_K/N | 0.005620350 | 0.005783242 | 0.005277200 | 0.005259792 |
| Q4_K/H32 | 0.005101724 | 0.005076227 | 0.005089258 | 0.005054955 |
| Q4_K/H64 | 0.005087035 | 0.005085743 | 0.005131462 | 0.005080430 |
| IQ4_NL/N | 0.006253289 | 0.006445516 | 0.006006131 | 0.005963165 |
| IQ4_NL/H32 | 0.005786337 | 0.005717028 | 0.005782519 | 0.005777150 |
| IQ4_NL/H64 | 0.005762573 | 0.005812743 | 0.005797140 | 0.005796386 |
| Q5_K/N | 0.001441476 | 0.001476913 | 0.001357013 | 0.001350561 |

Attention supplied 74.10% of reference energy and showed the larger primary gain. The FFN-down H32 gain was 3.43%, compared with 9.10% for attention. All 32 transformed-versus-native tile comparisons favored preconditioning, including cases where the two roles had quite different gains. Both transform sizes missed both pooled thresholds in every format. Separate tile and role SSE, energy, D, R and gap closure for each arm are available in the [measurement record](runs/h1h2/metrics.json).

### Outlier diagnostics

| IQ4_XS role | Arm | 32-weight crest p50 / p95 / p99 | 256-weight crest p50 / p95 / p99 | Spearman, group / block |
|---|---|---:|---:|---:|
| attention | N | 2.461 / 3.279 / 3.754 | 3.318 / 4.383 / 5.280 | — / — |
| attention | H32 | 2.310 / 2.956 / 3.303 | 3.024 / 3.757 / 4.026 | +0.705 / +0.558 |
| attention | H64 | 2.312 / 2.987 / 3.336 | 2.991 / 3.717 / 4.121 | +0.470 / +0.556 |
| ffn_down | N | 2.366 / 3.102 / 3.545 | 3.132 / 4.104 / 5.386 | — / — |
| ffn_down | H32 | 2.322 / 2.999 / 3.327 | 3.010 / 3.637 / 3.947 | +0.696 / +0.555 |
| ffn_down | H64 | 2.320 / 2.989 / 3.327 | 3.013 / 3.656 / 4.038 | +0.459 / +0.536 |

Crest factor is the maximum absolute operand divided by RMS in the specified group. The associations in the table are tie-aware Spearman correlations of **paired decreases** in crest and original-coordinate SSE relative to the same-format native baseline. For IQ4_XS H32 the 256-value block p99 crest fell from 5.280 to 4.026 on attention and from 5.386 to 3.947 on FFN down. The corresponding correlations were +0.558 and +0.555. These observations support an association on these weights. The transform also changes quantizer inputs, local scales and the IQ fitting weights; the comparison cannot attribute the reconstruction gain to a single cause. All format/role diagnostics include min, max, dynamic range, RMS, zero/undefined counts, native field summaries and nearest-rank median and upper-tail statistics. [Diagnostic summaries](runs/h1h2/diagnostics.json) · [Group-level audit data](evidence/groups.csv.gz)

## Interpretation and limitations

H1 established correctness on the declared apparatus controls. H2 established a measurable gain at unchanged native payload cost within each format, with the sign-mask overhead disclosed. For the engineering decision the gains were too small; all candidates missed both spending thresholds. A higher relative gain in Q4_0 does not establish a better practical memory/fidelity trade-off than the smaller IQ4_XS payload.

The sample covers two tensor roles, two channel tiles per role, one checkpoint and one sign mask. Tiles share rows within each role. No independent confirmation, statistical significance, general model-wide improvement or causal outlier mechanism is claimed. The study makes no novelty or production-readiness claim. It leaves the following deployment requirements unmeasured:

- **Downstream model-output fidelity** and task-level behavior.
- **Comparison with matched activation-calibrated quantization** in the appropriate activation coordinates.
- **Whole-model VRAM residency** and **useful context capacity within 16 GiB**, including mixed tensor formats, state, caches, workspace and desktop allocations.
- **Prefill and decode throughput** and **GPU activation-transformation overhead**, including scratch, memory traffic and dispatch.

The RX 9070 XT was the intended deployment device. No inference or GPU activity occurred during the experiment, and no later stage was run. The four scientific workers used 1.231118 CPU seconds within 6.77 active minutes of H1/H2 implementation, checking, execution and closure. AI assistants supported research and review; the study was not independently replicated or human peer reviewed. [Accounting](REPRODUCIBILITY.md) · [Reviewer expectations](PREDICTIONS.md) · [Attribution](REFERENCES.md)
