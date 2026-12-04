# B2-GDN • RX 9070 XT recurrent operator admission

**COMPLETE. The median timing gate passed at 2,048 and 4,096 tokens. Advance to a separately authorized, isolated comparison with the existing external gfx12 HIP chunked operator.** At 2,048 tokens the reduction exceeded 53% in either backend order. That is sufficient to investigate the HIP implementation. Clock and timing variation limit the precision of the speedup estimate.

## Measurements

One sequence, FP32 interface operands, 16 key heads, 48 value heads, 128 dimensions, scalar gate and a nonzero initial state. The shape and strided value view follow the Qwen3.8-27B text graph. Each entry below is the median [minimum–maximum] of ten scored, synchronized graph executions across two reversed-order blocks. Timing includes dispatch and synchronization. Host checks, upload, setup, profiling and readback are outside the timer.

| Tokens | HIP ms | Vulkan ms | Time reduction | Operator throughput ratio | Reduction by order |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.864 [0.766–0.922] | 0.564 [0.489–0.644] | 34.78% | 1.53× | 34.26% / 34.98% |
| 2048 | 4.074 [3.023–4.550] | 1.855 [1.695–2.582] | 54.47% | 2.20× | 54.87% / 53.68% |
| 4096 | 6.210 [5.850–7.020] | 4.216 [3.352–4.935] | 32.11% | 1.47× | 26.49% / 32.09% |

All 768 fixed warmups and 60 scored timings are retained. The first 63 warmups in each block ran without readback. The final warmup and every score were followed by a full digest check. That difference in host idle gaps can affect clocks between measurements. Natural desktop and power-management activity continued. At both decision lengths, both block comparisons missed B1R's core- and memory-clock comparability bounds. Junction medians differed by 1 °C. Some five-sample timing spans exceeded 10%. Even the slowest Vulkan observation was faster than the fastest HIP observation at each decision length, although those extreme pairings imply gains of only 14.57% and 15.64%. The pooled median gate measures ordinary observed execution. A 20% minimum under matched clocks remains unestablished. Raw scores, clock summaries and variability by block

## Independent correctness and dispatch

The FP64 reference stores the state in key-by-value order. Each token decays the prior state, applies the gated rank-one correction, and projects the updated state using the query divided by √128. A second vector recurrence independently checked a 512-token trajectory and the terminal column of 128 state elements. Comparison used all outputs and the entire final state, including 25,952,256 scalars at 4,096 tokens. All outputs were finite. Altered temporal output and altered final state were rejected separately, and repeated same-backend digests matched for every shape.

| Tokens | Backend | Output relative L2 | Output peak fraction | State relative L2 | State peak fraction |
|---:|---|---:|---:|---:|---:|
| 512 | HIP | 1.88e-07 | 3.08e-07 | 2.14e-07 | 3.86e-07 |
| 512 | Vulkan | 6.07e-05 | 7.14e-05 | 4.24e-05 | 6.11e-05 |
| 2048 | HIP | 1.84e-07 | 2.87e-07 | 2.25e-07 | 3.65e-07 |
| 2048 | Vulkan | 6.08e-05 | 7.2e-05 | 4.23e-05 | 5.61e-05 |
| 4096 | HIP | 1.82e-07 | 2.88e-07 | 2.16e-07 | 3.12e-07 |
| 4096 | Vulkan | 6.07e-05 | 7.21e-05 | 4.3e-05 | 5.59e-05 |

Each column reports the worst head, with common prospective limits of 0.02 relative L2 and 0.04 peak fraction. Both backends used the same hashed operands and initial state. Independent reference control · Protocol

| Actual path at all three lengths | Registers | LDS | Scratch and spills |
|---|---|---:|---|
| HIP `gated_delta_net_cuda<128,false,false,false,4>`, grid 48×1×8, block 32×4×1. One dispatch loops over the sequence. | 75 VGPR, 58 SGPR, wave32 | 0 fixed + 0 dynamic bytes | 0 private bytes and 0 reported spills. No scratch instruction in the selected code object's disassembly. |
| Vulkan `gated_delta_net_f32_cm1_bf16acc_v128`, dispatch 1×1×48. Upstream chunked cooperative-matrix path. | 96 VGPR, 108 SGPR per subgroup | 37,888 bytes/workgroup | RADV reported 0 scratch bytes and 0 spilled registers. Its machine instruction stream could not be independently identified in the local cache. |

The Vulkan pipeline's native hash was 207459796657122758. The allocations and instruction listings describe compiled code. Dynamic instruction counts and causal attribution of the timing difference remain unmeasured. Dispatch and compiler records · HIP ISA · Vulkan cache identity check

## Identities, resources and limits

The unmodified matched ggml plugins came from llama.cpp `74e7f44650e264c311e777cd894e24f9847dc050`. RX workstation used PCI selected PCI device, ROCm 7.2.1 runtime and Mesa RADV 26.3.1. The model configuration revision was `37561816e66b5b9153b1b64c10968c18c1e6f4a0`; the test used synthetic post-normalization operands. The isolated worker exposed renderD128 only. Profiling and clean runs used separate processes. The KFD visibility wrapper remained present in HIP timing. The resident desktop continued operating. Frozen binary, fixture and input identities

CPU preparation and offline checks used 2.70 accounted seconds against 1,200 authorized. The execution panel and its monitor used 9.31 further CPU-seconds. The occupied GPU window was 9.93 seconds of 900. Sampled card allocation peaked at 1.348 GiB including the desktop. Starting and ending card usage matched at 833,196,032 bytes, with the same visible client set and service status. Sampled worker swap remained zero. Evidence and scratch occupied approximately 335.7 MiB, primarily regenerable FP64 references. Interactive orchestration CPU and instantaneous peak disk are unavailable. Release receipt

The result supports one follow-up at 2,048 tokens using the identical operands, initial state and FP64 checks. Comparing both HIP paths in one runtime would remove the cross-backend difference. Match warmup and scored readback cadence, reverse the order, and report clocks and variation. The external fork was not integrated or executed. Model-level speed, quality, and the layer's share of end-to-end prefill remain unmeasured. B1R's archived evidence remains intact.

To verify this run locally, use `sha256sum -c SHA256SUMS`. The measurement harness and reference are in gdn.cpp. The panel runner contains the clearance-dependent GPU entry point. Verification of retained evidence requires no GPU work.
