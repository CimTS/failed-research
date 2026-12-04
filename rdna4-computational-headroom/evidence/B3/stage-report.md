# B3-GDN · isolated HIP chunked recurrent operator

**PARTIAL · DEFER.** At 2,048 tokens the recurrent median was 4.247 ms and the chunked median was 0.906 ms. The observed 78.65% reduction cleared the 20% practical gate in both orders. Both order blocks failed the clock and timing qualification. The resulting acceleration estimate applies to ordinary observed conditions on this device. The spending decision is to defer adoption. The 512- and 4,096-token panels were ineligible. Model throughput is unmeasured.

| Backend order | Recurrent ms | Chunked ms | Reduction | Span/median, recurrent / chunked | Core / memory ratios | Junction difference °C |
|---|---:|---:|---:|---:|---:|---:|
| recurrent then chunked | 4.328 | 0.972 | 77.55% | 25.8% / 54.4% | 0.968 / 0.696 | 0.0 |
| chunked then recurrent | 4.166 | 0.860 | 79.35% | 30.2% / 26.2% | 0.794 / 0.696 | 0.0 |

All 256 warmups and 20 scores are retained. Each synchronized launch had the same full readback and digest cadence. Memory clocks at the scored boundaries were 875 MHz for recurrent and 1,258 MHz for chunked in both blocks. Thresholds were 0.95 memory ratio, 0.85 core ratio, at most 5 °C temperature difference and at most 10% within-block span/median. Endpoints do not measure continuous in-kernel clocks.

## Numerical qualification

Complete FP32 output and terminal state were compared separately against the independent FP64 recurrence. Each row reports the worst head. Limits were 0.02 relative L2 and 0.04 for maximum absolute error divided by the corresponding reference peak. Each arm repeated identically on each fixture and rejected the two deliberate errors independently.

| Fixture | Arm | Output relative L2 | Output peak fraction | State relative L2 | State peak fraction |
|---|---|---:|---:|---:|---:|
| check | recurrent | 1.84052e-07 | 2.87013e-07 | 2.24625e-07 | 3.65492e-07 |
| stress | recurrent | 1.21631e-06 | 1.50333e-06 | 1.27147e-06 | 1.36029e-06 |
| check | chunked | 0.00429523 | 0.00545864 | 0.00273013 | 0.00343028 |
| stress | chunked | 0.00477643 | 0.00578681 | 0.00399581 | 0.00473625 |

Each comparison covers 12,582,912 output values and 786,432 terminal-state values. The primary fixture uses B2's original six operand hashes and reference. The second 2,048-token fixture stresses chunk boundaries and the 2,032/16 prefix-tail handoff. Both retain B2's strided V layout and nonzero initial state.

## Actual dispatch and allocations

The HIP trace observed one upstream recurrent launch on A. On B it observed the group-ratio-three BF16 KKT solve, BF16 chunk scan, and the same recurrent kernel for the last 16 tokens, in that order. Compiled resource footprints follow.

| Dispatched kernel | VGPR | SGPR | Static LDS bytes | Static scratch instructions | Compiler SGPR / VGPR spills |
|---|---:|---:|---:|---:|---:|
| Recurrent and tail | 75 | 58 | 0 | 0 | 0 / 0 |
| BF16 KKT solve | 169 | 38 | 11,776 | 0 | 0 / 0 |
| BF16 chunk scan | 246 | 72 | 61,184 | 0 | 0 / 0 |

All three launches requested zero dynamic LDS. Both chunked kernels contained gfx12 BF16 WMMA instructions. Both arms allocated a 174,850,048-byte ggml buffer and returned 53,477,376 bytes. The chunked BF16 workspace requested 12,582,912 bytes and the allocator obtained 13,212,160 bytes via hipMalloc. Device-side FP32/BF16 conversions, the workspace management during graph execution, and the recurrent tail were included in synchronized graph timing. Conversion time alone was unmeasured. The separate fixture generation, setup, upload, readback and digest times are retained in results/decision.json and the per-worker logs.

## Build identity and permissions

llama.cpp base `81a22ceb7bf3026860664cc08d8918849c7ad65d`, tree `b12c13b263991087c4d0c9deab12d437d1199130`. Candidate repository `stew675/llama-cpp-rdna-boosts` at `63ebb3d632a27b8553b8946ceaa12d04e630e758`, release `v18-81a22ceb7-r416`. Patch 0005 SHA-256 `4a645ab160f9171f3b0d04330b4b17e7a400818b00fc69894764d66b28c55384`. The isolated HIP plugin SHA-256 is `c30a808f095523e604aeb63844501e3aad1f47fa3cd81fca06b82dd0dad48144`. Upstream and surrounding delivery code use MIT. The gfx12 TU derives from radiance `04247d11253321f0bce34218c2951302ca3207b8` under Apache-2.0. License and notice receipts are in evidence/source.

Only the released gfx12 source and its launch header were added to the upstream backend. The delivery distributes some lines of these files across several numbered patches. Replaying only these file paths produced byte-identical inputs. The per-block hashes are in evidence/source/dependencies.json. The fixture-specific host adapter uses the published selector name and the default 16-token tail, with fail-closed layout and launch checks. The upstream recurrent device implementation is unchanged. Clang 23.1.5 targeted gfx1201 against the installed 7.2 HIP runtime. One compile-only header bitcasts BF16 vector operands to the same-width type required by this compiler's intrinsic. Actual device instructions, full-array checks, and retained failure logs document the adaptation.

## Resources and operational status

Metered preparation and source verification consumed 622.03 aggregate CPU seconds. The isolated main build accounted for 616.24 CPU seconds. Panel supervision and workers used another 9.60 host CPU seconds. Initial inventory, small shell orchestration and reporting have no exact aggregate CPU meter. The conservatively charged GPU window was 38.60 seconds out of 300, including the admission gap. The admitted panel occupied 9.88 seconds of that window. The first admission saw one Ollama model. The service API reported zero accelerator bytes for it. The supervisor was corrected before any graph launch to distinguish CPU-only residency from GPU demand, with the original absolute deadline and frozen scoring preserved. Service state and restart count matched before and after. B2's original evidence manifest verified at closure.
