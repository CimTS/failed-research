# RDNA4 Phase B1 • matched baseline apparatus

**PARTIAL.** The HIP and Vulkan instruments built from one audited revision and passed their CPU-side admission checks. Explicit operator clearance for R9700 host PCI selected PCI device was requested. It was outstanding at this checkpoint. The GPU execution allowance is untouched.

| Deliverable | Outcome |
|---|---|
| Matched tools | Release build of upstream ggml-org/llama.cpp at `74e7f44650e264c311e777cd894e24f9847dc050`, ggml 1.1.1. One common frontend/core, independently selectable HIP gfx1201 and Vulkan plugins, llama-bench and test-backend-ops. All staged binary checksums verified on R9700 host. |
| Numerical controls | The same CPU-only synthetic model ran on RX workstation and R9700 host. Capture selected 3 positions out of 6 input IDs, across two batches, writing all 9 unnormalized logits at each position. Maximum absolute error against the independently calculated FP64 projection was 8.07e−7 (limit 3e−5). Altered logits, a NaN, truncation and row reordering were rejected. Cross-host scoring also rejected a deliberately altered vector. |
| Operator admission | Deterministic native Q4_K blocks, an independent scalar decoder, FP64 dot products and finite checks passed on CPU at 1, 3, 5, 8 and 16 columns. An altered output failed the oracle. Pinned upstream operator test and perf entry points both ran a restricted CPU case on R9700 host. The FA CPU fixture passed against a masked, grouped FP64 attention oracle with early and late sentinel keys at 512 and 32,768 KV positions. The 32k fixture ran on RX workstation. A deliberate FA-output alteration was rejected. |
| Input identity | R9700 host Qwen3.8-27B-Q8_0.gguf, 29,047,086,048 bytes, SHA-256 `a680f44a06920e5d689774823782006aa3acc8db95750323373b24139b67e348`. The current stat tuple matched all five fields in the earlier full-hash receipt. A vocabulary-only load produced 32,768 deterministic IDs, with explicitly matched 512- and 4,096-token prefixes. |
| Instrumentation | A CPU stub validated HIP launch-interposer forwarding, kernel name, geometry, dynamic LDS and error return. Offline disassembly and code-object notes are retained for the compiled Q4_K MMQ and MMVQ translation units. Device-wide VRAM, busy, clocks and temperature telemetry is readable. Target RADV lacks KHR_performance_query in the B0 physical query, and its package versions remain unchanged. No target rocprof frontend was found. External DRAM bytes and dynamic spill events remain unavailable. |
| Device measurements | Zero GPU submissions and zero Qwen inference runs. GPU correctness, resident weights/KV/state/scratch, peak worker VRAM, matched prefill/decode, GPU operator timing, selected kernels, sustained bandwidth and the 85% screen have no measurements. |
| Services | Both R9700 host Ollama units stayed active with unchanged activation timestamps and restart counts before/after preparation. Both model lists were empty at close. No service setting or lifecycle action was issued. |

## Build and transfer details

Clang 23.1.5 compiled the shared ggml source for both arms. HIP used pinned ROCm 7.2.1 source headers, the installed ROCm 7.2.1 bundle and its own COMGR-supplied device libraries. A private CMake import prefix identified the actual installed shared libraries. Vulkan used staged Khronos Vulkan/SPIR-V headers and installed glslc. All upstream inference kernels stayed unchanged. Builds ran with GPU nodes hidden. The working target runtime hashes match the development HIP, hipBLAS and rocBLAS libraries.

Plain SDK discovery failed. Building the legacy generic device libraries with the system Clang also failed. The successful route used the installed COMGR compiler's documented save-temporaries path to recover its matching device libraries. Explicit HIP version and matching upstream compiler-resource headers were necessary. An initial executable linked against a CachyOS startup object requiring x86-64-v4 failed to start on R9700 host. The working executables were relinked with checksum-verified R9700 host libc development startup objects. No ELF requirement was suppressed. Failed attempts and their costs are retained.

Full hashes, dependency pins, licensing receipts, build options and prefix identities are in the freeze, target checksum verification and target runtime hashes. The raw-logit controls, target CPU operator output, FA control, static kernel metadata and counter availability are distinct evidence.

## Execution checkpoint

Resume only with an explicit operator window for the CPU-attached R9700. Recheck PCI mapping, services and incoming demand, current maintenance, model identity, host and device headroom. Preserve the R9700 host 14% disk reserve (68,378,871,071 bytes on this filesystem), ≥2 GiB host MemAvailable and ≥512 MiB device reserve. Keep the second R9700 excluded. The installed executables and synthetic fixtures are already staged in the dedicated R9700 host research directory recorded by the stage receipt.

Start with small device correctness and a 4,096-token-capacity load; retain measured allocations and placements including recurrent state. Before performance interpretation, require the independent oracles, matched raw-ID model comparison, repeatability control, finite logits, EOS checks and inspection of any malformed continuation. Move toward 32,768 only if measured headroom supports it. Follow the B0 progress/engine-activity stall gate and the B1 priority order. Cancel only the research process on service demand, pressure or confirmed stall. Debit cumulative CPU and occupied GPU time on resumption.

The planned Q4_K streaming shape uses K=5,120 and M=248,320. Its 715,161,600-byte native matrix is 10.66 times the reported 64 MiB last-level cache. A separate small working-set control covers 5 and 8 columns. The read-only bandwidth instrument compiled. Its GPU checksum, throughput and kernel identity have yet to be observed. Report native weight bytes per synchronized graph time, explicit setup costs, variance and thermal state separately. The predeclared threshold and interleaving are in the freeze. Do not infer a bottleneck from the static ISA or CPU timings.

Issue #30884 reports a different environment, UD-Q4_K_M artifact and long failing prefixes, including 66,326 and 87,472 tokens. The authorized Linux Q8 panel through 32,768 can test related corruption and unexpected EOS. It cannot establish reproduction or clearance of that report. [Primary issue](https://github.com/ggml-org/llama.cpp/issues/30884)

## Spending decision

| Direction | Recommendation | Evidence needed |
|---|---|---|
| INT8 SWMMAC complementary sparse activation folding | DEFER PENDING EVIDENCE | Five-width GPU sweep, verified per-width dispatch, checked sustained read bandwidth and primary 5–8-column variability. |
| Hardware transpose loads | DEFER PENDING EVIDENCE | Attributed kernel access pattern and measured cost. |
| Native INT4 and FP8 computation | DEFER PENDING EVIDENCE | Identified live operands/instructions, fidelity and matched performance. |
| Compiler lowering and register pressure | DEFER PENDING EVIDENCE | Runtime dispatch linked to code object, resource notes, scratch instructions and timing. |
| Existing gfx12 chunked Gated DeltaNet | DEFER PENDING EVIDENCE | Correct state evolution, actual dispatch and measured graph contribution. |
| Quantized KV-cache optimization | DEFER PENDING EVIDENCE | Measured FP16 KV allocation and correct reference path. |
| Flash Attention correctness and dispatch | DEFER PENDING EVIDENCE | GPU operator oracle, paired logits, EOS disposition and effective backend dispatch. |

Delayed two-plane scale folding remains closed. Dynamic VGPR allocation, direct-dequantization matvec porting, multi-GPU optimization, pruning and further weight compression remain shelved. No optimization or subsequent stage was executed.

Machine-readable status and resource accounting · Evidence manifest
