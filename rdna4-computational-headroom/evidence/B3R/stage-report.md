# B3R continuous-execution timing qualification

**COMPLETE / INCONCLUSIVE. Defer further calibration and production adoption.** The practical gate passed on the 2,048-token fixture. Synchronized host medians were 1.8734 ms recurrent and 0.4924 ms chunked per graph. The observed speedup was 3.805× (73.72% less time). The reductions were 73.71% and 74.29% in reversed orders. HIP-event medians were 1.8623 and 0.4897 ms (3.803×). Device-event intervals include stream scheduling and marker overhead. No clock normalization was applied.

## Scored observations

Wall times below are the five raw synchronized batch durations divided by 16, in milliseconds per graph. Span is (max−min)/median over the five observations. The individual-event column gives the span of all 80 unaveraged device intervals per arm/order.

| Order | Arm | Five wall times, ms/graph | B3R span | Original B3 span | Individual event span |
|---|---|---|---:|---:|---:|
| 1 | recurrent | 1.8498, 1.9095, 1.8684, 1.8263, 1.8784 | 4.45% | 25.78% | 21.77% |
| 1 | chunked | 0.4936, 0.5125, 0.4911, 0.4861, 0.4822 | 6.18% | 54.37% | 45.40% |
| 2 | chunked | 0.4942, 0.5091, 0.4936, 0.4908, 0.4902 | 3.83% | 26.22% | 17.70% |
| 2 | recurrent | 1.8600, 1.9339, 1.8381, 1.9268, 1.9200 | 4.99% | 30.17% | 19.16% |

| Order | Arm | Five HIP-event batch times, ms/graph |
|---|---|---|
| 1 | recurrent | 1.8467, 1.9061, 1.8652, 1.8066, 1.8594 |
| 1 | chunked | 0.4909, 0.5098, 0.4884, 0.4834, 0.4795 |
| 2 | chunked | 0.4915, 0.5078, 0.4909, 0.4881, 0.4876 |
| 2 | recurrent | 1.8409, 1.9149, 1.8352, 1.9079, 1.9171 |

Batch-average timing repeatability improved in each arm/order. All four spans passed 10%. Individual GPU intervals were more variable. The repair removed the B3 host readback and SHA-256 between graphs and also changed synchronization and aggregation from one graph to 16, so it cannot isolate hashing as the cause. The raw evidence retains every warmup, scored observation, device interval, and sensor endpoint.

## Environmental qualification

| Order | Arm | Median core MHz | Median memory MHz | Median junction °C |
|---|---|---:|---:|---:|
| 1 | recurrent | 2449 | 1124 | 66.5 |
| 1 | chunked | 2871.5 | 1258 | 61.5 |
| 2 | chunked | 2827.5 | 1258 | 60 |
| 2 | recurrent | 2460 | 1124 | 68 |

Core ratios were 0.853 and 0.870, above 0.85. Both memory ratios were 0.893, below 0.95. Junction differences were 5.0 °C and 8.0 °C against a 5 °C maximum. The fully matched gate remains inconclusive. Model performance remains unmeasured.

## Numerical and dispatch admission

| Arm | Output relative L2 | Output peak fraction | State relative L2 | State peak fraction |
|---|---:|---:|---:|---:|
| recurrent | 1.840517e-07 | 2.870135e-07 | 2.246248e-07 | 3.654921e-07 |
| chunked | 0.004295234 | 0.00545864 | 0.002730127 | 0.00343028 |

These are worst-head errors over the full 12,582,912 outputs and 786,432 final-state values. Limits were 0.02 relative L2 and 0.04 peak fraction. All checks were finite. The original FP64 reference and same-arm B3 digests matched before and after each measurement block, and both deliberate corruptions were rejected. All six device inputs remained byte-identical, including the nonzero state. The state was uploaded once per worker. The harness poisoned the separate output buffer before each sequence.

The diagnostic batch reproduced the B3 launch sequence and geometry for all 17 graphs per arm. Recurrent dispatched one kernel. Chunked dispatched the group-ratio-three BF16 KKT solve, BF16 scan and the 16-token recurrent tail. Both clean arms used eager graphs on the same backend-stream interface with equal batch size, event placement and synchronization. Tracing was separate. The HIP build SHA-256 was `c30a808f095523e604aeb63844501e3aad1f47fa3cd81fca06b82dd0dad48144`. The original study remains sealed at manifest `eb3e0d2e1aa6f53613f788e500995980cbd29652ed14d39747f1d479d9bf9dbd`.

## Accounting

The window occupied 8.733 of 60 GPU seconds. Metered CPU preparation used 1.220 of 300 aggregate seconds, including the initial host linker invocation and the successful link against the existing runtime. The panel used 13.268 additional host CPU seconds. Small interactive inspection, orchestration and report sealing were unmetered. The panel recorded 256 warmup batches and 20 scored batches, or 4,416 clean executions, plus 38 control executions. Service state and restart count matched before and after the reservation.

Protocol · Decision and controls · All observations · Evidence manifest
