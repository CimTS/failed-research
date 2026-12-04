# RDNA4 B1 baseline measurements

**PARTIAL.** The selected R9700 passed independent Q4_K, Q8_0 and Flash Attention operator checks. The first Q8 model load triggered the host-swap stop before a token was evaluated. The HIP few-column sweep produced checked timings and identified the kernels, but its sustained-bandwidth control exceeded the frozen variability limit. Defer a sparse-kernel implementation.

## Apparatus and admission

Both backends used llama.cpp `74e7f44650e264c311e777cd894e24f9847dc050`, Clang 23.1.5, the prepared gfx1201 HIP build with ROCm 7.2.1 interfaces, and RADV Mesa 26.0.8 on R9700 host. The acquisition-verified `Qwen3.8-27B-Q8_0.gguf` is 29,047,086,048 bytes, SHA-256 `a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348`. The unchanged size, device, inode, mtime and ctime matched its acquisition receipt. All staged binaries and frozen input prefixes passed checksum verification. Build, source and tool identities · Live admission · Additional tool identities

The operator cleared the CPU-attached Gen5 ×16 device. HIP and Vulkan independently identified PCI `selected PCI device`. The research processes saw only renderD128. The installed ROCr initially failed single-card discovery when KFD returned both process apertures. A process-local wrapper limited the discovery request to one genuine driver entry and checked the selected device identifier. It remained loaded in HIP timing and profiling runs. GPU kernels, clocks and system settings were untouched. The wrapper forwards other ioctls and its userspace overhead was not independently timed. Wrapper source · GPU identity · Vulkan device and counters

Two initial HIP helpers exited with a host-side fault inside libamdhip64. Both passed with writable research scratch as TMPDIR. The first launch-attribution pass failed the numerical oracle when the interposer could not forward into the locally loaded HIP library. Loading the installed runtime explicitly restored forwarding. Both the small control and full traced matrix passed before attribution was accepted. Failed records are retained beside successful controls. HIP faults · Failed profile · Checked profile

## Model correctness and residency

The short load used one sequence, a 4,096-token context, FP16 K/V, mmap, 999 requested GPU layers, no device split, 128-token ubatches and the frozen 512-ID prefix. Vulkan FA-off was the reference. The guard terminated this research worker after 25.89 s when sampled process-group swap reached 82.84 MiB and persisted across four samples. Peak sampled group RSS was 6.74 GiB. System MemAvailable stayed above 12.31 GiB, while the worker had read 13,267,374,080 bytes. Swap counters are host-wide. The worker's own VmSwap identified the process pressure.

Sampled device allocation rose only 60 KiB above idle before cancellation. The loader placed the input embedding on CPU. It never established the model weight, KV, recurrent-state or compute-buffer allocations. Full GPU residency remains unresolved. Zero target-model tokens and zero complete trajectories mean there is no model logit, EOS, generation, prefill or decode comparison. The pressure stop withheld a second model load and long-context inference. A separately qualified host-memory-safe load of this exact checkpoint is the prerequisite for those measurements. Loader log · Process and device telemetry

## Operator correctness

Synthetic Q8_0 used K=6,144 and M=5,120, with N=1, 4 and 64 for one matrix, and N=16 for each of two distinct batch matrices. Native signed bytes and FP16 scales were decoded independently. A bounded integer block dot with FP64 scaling and accumulation covered every output. CPU, HIP and Vulkan used the same hashed weights, activations and reference for each shape. Altering one answer per matrix failed the checker. Every timed repetition also passed and reproduced its backend's qualified digest.

| Backend | Largest Q8_0 relative L2 | Largest error / reference peak |
|---|---:|---:|
| HIP | 0.003784 | 0.003779 |
| VK | 0.003789 | 0.003818 |

For grouped-query Flash Attention the independent FP64 masked-softmax oracle covered two causal query positions, 24 query heads, four KV heads and head width 256. Measured errors follow. Each altered output failed its negative control. The 32,768-key fixture tests the attention operator only. The reported issue #30884 used different weights, software and longer prefixes. B1 neither reproduced that case nor cleared it. Saved HIP outputs and checks · Saved Vulkan outputs and checks

| Backend | KV depth | Worst head relative L2 | Max absolute error |
|---|---:|---:|---:|
| HIP | 512 | 0.0001419 | 0.0001427 |
| HIP | 32,768 | 0.0001428 | 0.0001480 |
| VK | 512 | 0.0001418 | 0.0001425 |
| VK | 32,768 | 0.0001420 | 0.0001442 |

## HIP Q4_K few-column screen

The 715,161,600-byte native matrix (K=5,120 and M=248,320) was 10.66 times the 64 MiB reported last-level cache. One warmup preceded five timed rounds of rotated widths. The timer includes backend conversion, compute, launch and synchronization. Weight generation and upload preceded the timer, and complete output readback and checking followed it. Every output was finite and 32 predetermined rows per column agreed with an independent FP64 reference. Trace collection was separate. GB/s below is one logical native weight payload per synchronized graph second. External DRAM bytes were unavailable.

| Columns | Median ms | Min–max ms | Median logical GB/s | Observed multiply |
|---:|---:|---:|---:|---|
| 1 | 1.217 | 1.215–1.281 | 587.5 | Quantized matvec |
| 3 | 1.197 | 1.196–3.792 | 597.4 | Few-column WMMA |
| 5 | 1.234 | 1.212–1.262 | 579.7 | Few-column WMMA |
| 8 | 1.251 | 1.251–1.291 | 571.6 | Few-column WMMA |
| 16 | 1.294 | 1.282–1.344 | 552.8 | Few-column WMMA |

A separate 715,161,600-byte coalesced read with a verified checksum and 524,288 bytes of result writes bracketed the sweep. Across the ten scored repetitions device-event read rates ranged from 372.8 to 631.7 GB/s. Before and after median rates were 510.2 and 522.6 GB/s. The event-time spans were 54.8% and 57.5% of their respective medians. Both exceeded the 10% stability gate. Raw read times fell substantially across repetitions. Sensor sampling was too coarse to assign a cause to individual millisecond launches.

At five and eight columns the worst measured logical rates reached 89.7% and 87.7% of the fastest observed device-event read rate. Maximum paired time departure was 3.54% against the 5% limit. Both point comparisons clear the 85% screen, but the unstable reference makes the frozen verdict **INCONCLUSIVE**. The smaller 1,474,560-byte cache control yielded median times of 46.4 and 60.0 µs, with substantial variation. The cache state of individual transactions was unobserved. Full timings · Dispatch by width · Reference measurements

At five and eight columns the traced graph launched input quantization followed by the same `mul_mat_q_few_wmma` specialization. Its code object reports 140 VGPRs, 48 SGPRs, wave32, zero fixed LDS, zero private bytes and zero compiler-reported spills. The launch requested 3,072 bytes of dynamic LDS. Its disassembly contains 16 static `v_wmma_i32_16x16x16_iu8` instructions and no scratch instructions. The one-column kernel contains integer dot operations. Instruction execution counts and external memory traffic were unavailable. One shared FA combine symbol appeared in multiple objects and could not be uniquely attributed by name. Selected code-object metadata

## Matched Q8_0 operator timings

One excluded warmup and three synchronized, output-checked samples per backend and shape. Backend order alternated by shape. The same small operand matrices were reused within each run. Values are median [min, max] in microseconds. They describe these operators only. Several HIP samples differed by milliseconds, so the panel cannot support a stable backend speed ratio.

| Columns | Matrices | HIP µs | Vulkan µs |
|---:|---:|---:|---:|
| 1 | 1 | 64.8 [62.0, 3002.9] | 145.5 [128.2, 147.4] |
| 4 | 1 | 70.4 [68.9, 2265.9] | 173.6 [166.1, 203.4] |
| 64 | 1 | 141.8 [112.8, 2316.6] | 484.0 [402.7, 648.7] |
| 16 | 2 | 136.8 [112.5, 3309.7] | 444.7 [401.1, 529.2] |

RADV exposed driver pipeline hashes, VGPRs, SGPRs, spill counts, LDS, scratch size and subgroup limits for actually bound and dispatched Vulkan pipelines. Pipeline capture, HIP launch tracing, hwmon, sysfs heap accounting and process memory/I/O telemetry worked. RADV did not expose KHR_performance_query, and no rocprof frontend was installed. GPU hardware counters for external memory bytes, executed matrix instructions, DMA volume or dynamic spill events were unavailable. Across the Q4 streaming job, 200 ms samples saw 23–24 °C edge, 25–28 °C junction, and 0–3,297 MHz engine clock. These include setup and teardown. Vulkan dispatch and resource reports · Q4 telemetry

## Spending decision

| Retained direction | Recommendation | Evidence or missing prerequisite |
|---|---|---|
| INT8 SWMMAC sparse activation folding | DEFER PENDING EVIDENCE | Five and eight columns already show nearly flat time. A repeatable read-bandwidth reference is required to decide how much headroom remains. |
| Hardware transpose loads | DEFER PENDING EVIDENCE | No attributed layout-conversion bottleneck. |
| Native INT4 and FP8 | DEFER PENDING EVIDENCE | The selected few-column path uses integer WMMA. No matched candidate fidelity or throughput evidence. |
| Compiler lowering and register pressure | DEFER PENDING EVIDENCE | The selected primary kernel reports no spills. Occupancy and an actionable register-pressure cost remain unresolved. |
| Existing gfx12 chunked Gated DeltaNet | DEFER PENDING EVIDENCE | No qualified model trajectory or recurrent-state comparison. |
| Quantized KV cache | DEFER PENDING EVIDENCE | The reference model load never allocated the FP16 KV baseline. |
| Flash Attention correctness and dispatch | DEFER PENDING EVIDENCE | Both operators passed at both depths. Target-model raw logits and the reported original failure remain unqualified. |

Delayed scale folding stays closed. Dynamic VGPR allocation, direct-dequantization matvec porting, multi-GPU work, pruning and further weight compression stay shelved.

## Resources and evidence

The cumulative accounted CPU was 19.64 of 120 minutes. Matched compilation consumed 18.25 aggregate CPU-minutes in 5.07 elapsed minutes. The new guarded commands and their monitors account for 27.97 CPU-seconds including observed CPU ticks of the worker stopped during load. Interactive shells, portions of transfer and final reporting were unmetered. Prior preparation took 28.64 elapsed minutes. The cleared GPU window used 12.77 of 60 occupied minutes, including admission, setup, teardown and idle gaps. From first preparation to GPU release, 107.63 wall minutes elapsed including the wait for clearance.

R9700 host retained 181,321,728 allocated bytes for B1, of which 14,299,136 were added in this window. Final free space was 100,719,226,880 bytes against the 68,378,871,071-byte reserve. Prior local build-tree high-water observations and the recorded local close are in the accounting receipts. At final accounting the local B1 directory occupied 1,004,572,672 bytes, including 9,756,672 in the continuation. From clearance through off-card reporting, 18.83 minutes elapsed. Instantaneous peak disk and engineering-token counts are unavailable.

Both inference services remained active with identical start times, zero restarts and zero resident models at the endpoint checks. Both cards returned to 59,936,768 bytes of idle allocation. Only the CPU-attached card ran research workloads. Before · After · Release receipt

The FA operand digests were reconstructed off-card from the same host initialization statements. FA input identities

The machine-readable result pools the original measurements without additional GPU execution. The transfer manifest links original remote receipts to the portable copies, which replace private path prefixes. Full synthetic Q8 and FA output buffers, positive and negative checks, failed attempts and profiler receipts are retained. Results · Receipt integrity · B1 evidence manifest
