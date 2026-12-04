# B1R bandwidth reference qualification

**Reference repeatability passed. The strict cross-workload qualification is inconclusive.** Both original spending screens passed. Shelve SWMMAC implementation for the 248,320-row streaming fixture. The evidence offers little measured headroom worth purchasing here. Physical DRAM saturation and the behavior of model-sized Q4_K projections remain open.

## Controlled repair

The B1 read kernel consumed 715,161,600 bytes and wrote 524,288 checksum bytes per launch. Both B1 series continued accelerating after the single warmup. Their pre/post event-time spans were 54.76% and 57.47% of the median. HIP events enclosed the read kernel, and the wall timer ended after event synchronization. The original 200 ms sensors could not resolve the individual launches.

B1R preserved that kernel, both timing scopes, the inputs, the checksum and the Q4_K oracle. Each bracket and each Q4 width received 64 fixed warmups followed by five scored observations. All samples are retained. In both reference brackets the memory clock rose from 456 to 1,258 MHz across the first three launches, and the read time fell from more than 3.26 ms to about 1.13 ms at steady state. This associates the timing progression with clock ramp-up. Neither the clock contribution nor the other warmup costs were isolated. Frozen protocol · All warmups, scores and clock readings

| Read reference | Median event GB/s | Event-time span / median | Synchronized wall-time span / median |
|---|---:|---:|---:|
| Before Q4_K | 632.04 | 0.15% | 2.01% |
| After Q4_K | 631.90 | 0.07% | 2.01% |

| Columns | Median graph ms | Range ms | Median logical GB/s | Minimum logical / fastest event bandwidth |
|---:|---:|---:|---:|---:|
| 5 | 1.2144 | 1.2109–1.2676 | 588.91 | 89.24% |
| 8 | 1.2308 | 1.2278–1.2597 | 581.06 | 89.80% |

Every output was finite. The independent FP64 comparison checked 32 rows per column and the deliberate corruption controls passed. A separate pass with the original binary reproduced the exact activation-conversion and multiply launches, geometry and dynamic LDS from B1. Both widths selected the same few-column WMMA specialization. The graph timer includes conversion, multiplication and synchronization. Setup and host readback were outside that timer. Logical weight bytes are a derived traffic measure. No external-traffic counter was available.

The largest paired five-to-eight-column time departure was 1.51%, within the 5% limit. Both bandwidth ratios exceeded 85%; the fastest scored reference was 632.22 GB/s. All four group-median memory clocks were 1,258 MHz. Median core clock was 3,282–3,295 MHz in the reference and 2,754–2,767 MHz in Q4_K. The lowest/highest ratio was 83.58% against the predeclared 85% condition. Median junction temperatures differed by 5.5 °C against a 5 °C limit. Those two misses withhold a thermally and frequency-matched admission. All original numerical criteria, the additional comparability criteria and the unfavorable readings are reported. Gate calculations

The prospective condition for the optional model-sized GPU runs was missed. At native Q4_K size the 6,144 × 5,120 attention and 17,408 × 5,120 FFN matrices occupy 17,694,720 and 50,135,040 bytes, both smaller than the reported 64 MiB last-level cache. B1 measured the attention shape in Q8_0 at other widths. Neither those measurements nor the repeated small-cache Q4_K control establish performance for these two Q4_K projections. Earlier operator results

## Why worker swap and high MemAvailable coexisted

The B1 worker group read 12.36 GiB and reached 6.74 GiB of summed RSS. In the last four samples its VmSwap rose from 31.41 to 82.84 MiB. Device allocation rose only 60 KiB over idle. Across the load, host-wide swap-out accounted for 104.15 MiB. The guard stopped on the process reading. Summed RSS can double-count shared mappings. Historic worker and host receipts

Host-wide sysstat shortly before the load showed 346,960 KiB free, 13,069,704 KiB available, and 11,960,236 KiB cached. Its interval covering the load shows active background and direct page scanning and 44.38 pages/s of swap-out. MemAvailable includes reclaimable file cache. Streaming a large mapped file can make the kernel reclaim pages to satisfy individual allocations, including swapping cold anonymous pages, while that estimate stays high. The verified loader requested prefetch with mmap, advised sequential access, and has a MAP_POPULATE path when there are no lazy ranges and NUMA prefetch suppression is inactive. The actual mmap flags and identities of evicted pages were not traced. Historic sysstat · Loader mapping code

No effective cgroup ceiling was found in the later snapshot. Historical per-mapping ownership and the exact cause of individual evictions were unavailable. No model load was retried.

## Accounting and integrity

The renewed GPU reservation used 7.07 seconds of 600. Measured CPU was 4.79 seconds including local build, guarded target jobs, service probes and the memory snapshot. Interactive orchestration, parts of transfer and final reporting were unmetered. The isolated target workspace added about 412 KiB within its measurement subdirectory. No packages or system settings changed. The release receipt shows matching service states, zero research processes and both VRAM heaps back at their starting allocations. Release receipt

The 407-entry B1 manifest and 173-entry preparation snapshot verified. B1's frozen manifest SHA-256 is `7e2be4f416f69e20c9befb9cd17efd54d8f1144eb86c1ad5f84fad4a75401217`. B1 remains PARTIAL. Recheck B1R with `python3 -B verify.py` and `sha256sum -c SHA256SUMS` from this directory. Machine-readable summary · B1R evidence manifest
