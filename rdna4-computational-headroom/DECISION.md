# Final spending decisions

**Close delayed scale folding.** Distributivity establishes an identity on quantized operands. The range, extra contractions, recombination and per-group quantization corrections determine its cost. The review found insufficient grounds to buy an implementation.

**Shelve complementary sparse activation folding for the tested streaming workload.** The five- and eight-column times stayed nearly flat. The repaired read reference put their conservative logical bandwidth ratios above the 85% spending threshold. No counter established physical DRAM saturation. Sparse packing, selector metadata and recombination would also have to pay their way. Model-sized Q4_K projections remain untested.

**Record a successful reproduction of existing chunked GDN; defer further calibration and adoption.** Large observed operator gains, passed numerical controls and identification of the exact kernels support the reproduction. Different operating conditions, higher candidate error, and the absence of target-model measurements preclude a production decision. No new kernel was integrated.

This closes the experimental campaign. Hardware transpose loads, native INT4/FP8 arithmetic, two-tier KV caches, other quantized KV-cache designs, model-sized SWMMAC, host-memory-safe full-model residency, end-to-end GDN and outstanding Flash Attention correctness questions remain separate and unresolved.
