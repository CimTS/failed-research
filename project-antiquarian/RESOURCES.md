# Measured resources and accounting limits

## Environment

| Item | Value |
|---|---|
| Machine | A shared Linux desktop: AMD Ryzen 7 9700X (8 cores, 16 threads), about 60 GiB RAM |
| Software | Python 3.14.10 and NumPy 2.5.5 (reference CBLAS, single-threaded); no other libraries |
| GPU | **None used.** No inference, kernels or GPU queries |
| Host sharing | The host was shared with unrelated workloads, so **all timings are contended and are not isolated performance results** |
| Priority | Workers ran at nice 10 |

## Measured consumption

**How to read the columns**
- **Measured CPU** is the sum of per-job process CPU time (`time.process_time`).
- **Elapsed sum** is the sum of per-job wall times. Each job is a single process, so the elapsed sum is an upper bound on its CPU time.
- **Campaign wall** is the wall-clock span from the run logs.

| Stage | Workers | Measured CPU | Elapsed sum | Campaign wall |
|---|---|---|---|---|
| Development census (565 tensors × 2 domains) | 4 | **not measured** | 6.21 h | development total 2 h 51 min (census and schedules) |
| Development schedules (215 tensors) | 6 | **not measured** | 9.88 h | (included above) |
| Development layer 0 (exploratory, 35 tensors) | 5 | 1.39 h | 1.39 h | — |
| Held-out census (560 tensors × 2 domains) | 4 | 3.54 h | 3.55 h | 53 min 20 s |
| Held-out control check | 3 | **not measured** | 1.04 h | 21 min 50 s |
| Held-out schedules (210 tensors) | 6 | 9.78 h | 9.80 h | 1 h 40 min 01 s |
| Held-out S-L1 (35 tensors) | 5 | 1.41 h | 1.41 h | 17 min 54 s |
| Held-out analysis | 1 | not measured | — | 61 s |
| Post-hoc review resolution (identity hashing, re-analysis, R3 check) | 1–3 | about 3 CPU-min measured | — | about 5 min |
| Independent AI review (two rounds) | — | about 45 s CPU on the study host, plus under 20 s elsewhere | — | — |

**Totals.**
- Held-out A: 14.73 CPU-hours measured, plus about 1.05 h unmeasured; chain wall 3 h 13 min.
- Peak per-job resident memory: 3.1 GB (development census, which included the large output tensor) and 0.6 GB (held-out census).

**Data volumes**

| Item | Size |
|---|---|
| Staged weights | 28.2 GB, retained privately and not redistributed |
| Raw per-tile records | About 2.5 GB, not published; identified by SHA-256 in [evidence/raw-outputs.SHA256SUMS](evidence/raw-outputs.SHA256SUMS) |

## Accounting gaps (disclosed)

- **CPU not measured** for Gate 0, the census equivalence run, the pilot, both control checks and the development census and schedules.
- **An invalid figure.** One log line reports "cpu 58s" for the held-out control check. It comes from the parent process's child-usage counter, which does not include its forkserver workers, so it is invalid and is not used.
- **Not metered:** energy, AI tokens and cost, network transfer for the weight acquisition, and whole-study peak memory.
- **Thermal-monitoring lapse.**
  - During the bandwidth-bound held-out census, one memory-module sensor read 55.25 °C. That is above its 55 °C warning threshold (critical 85 °C), and its alarm flag was set.
  - The operator intended to recheck temperatures when the schedule stage began, **and did not**: that stage ran unattended.
  - After the run, all sensors read 37–41 °C, the alarms had cleared, and the kernel had logged no thermal or machine-check events.
  - **No evidence of temperature-related computational corruption was observed.** For the held-out census (the stage during which the alarm occurred), the control check independently recomputed the stored pair-support values of every census tensor from re-decoded coefficients: they agreed to ≤ 1.8 × 10⁻¹⁵, and the rebuilt control draws matched exactly. For the schedule stage, all executed proof flags passed. Held-out A agreed with development, and the post-hoc reruns reproduced their outputs byte for byte. This is an observation, not a guarantee.
  - Contention on the shared host affects timings, not the deterministic computation.
