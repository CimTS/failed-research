# Project 16 · H1/H2 development decision

**H1 PASS · H2 DONE / NEGATIVE.** No configuration qualifies for independent confirmation.

D is original-coordinate SSE divided by original BF16 energy. R is improvement over the same-format native arm. G is the fraction of the positive native-to-Q5_K error gap closed.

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

| Role | Original energy | Pool share | Native IQ4_XS D | H32 D / G | H64 D / G | Q5_K D |
|---|---:|---:|---:|---:|---:|---:|
| attention | 98.399667292 | 74.10% | 0.006432379 | 0.005847252 / +11.76% | 0.005870464 / +11.29% | 0.001456029 |
| ffn_down | 34.394097119 | 25.90% | 0.006081584 | 0.005873260 / +4.41% | 0.005891270 / +4.03% | 0.001353767 |

| IQ4_XS role | Arm | 32-weight crest p50 / p95 / p99 | 256-weight crest p50 / p95 / p99 | Spearman, group / block |
|---|---|---:|---:|---:|
| attention | N | 2.461 / 3.279 / 3.754 | 3.318 / 4.383 / 5.280 | — / — |
| attention | H32 | 2.310 / 2.956 / 3.303 | 3.024 / 3.757 / 4.026 | +0.705 / +0.558 |
| attention | H64 | 2.312 / 2.987 / 3.336 | 2.991 / 3.717 / 4.121 | +0.470 / +0.556 |
| ffn_down | N | 2.366 / 3.102 / 3.545 | 3.132 / 4.104 / 5.386 | — / — |
| ffn_down | H32 | 2.322 / 2.999 / 3.327 | 3.010 / 3.637 / 3.947 | +0.696 / +0.555 |
| ffn_down | H64 | 2.320 / 2.989 / 3.327 | 3.013 / 3.656 / 4.038 | +0.459 / +0.536 |

All 13 standalone P16 files were reopened. The encoded row receipts cover each payload exactly once. Each transformed file adds eight explicit sign-mask bytes to its native comparator. The pilot contributes one row per tile to each final file. [Per-tile, role and pooled scores and byte accounting](metrics.json) · [Raw-field summaries, native-block and scale-group distributions and correlations](diagnostics.json) · [H1 controls](h1.json) · [Pilot admission](pilot.json)

Scope is calibration-free sampled weight reconstruction on two BF16 tensor roles. Target-model output fidelity, matched calibrated baselines, practical 16 GiB GPU residency and inference performance remain unmeasured.
