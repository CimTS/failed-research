# RDNA 4 Computational Headroom: Quantized Matrix Multiplication and Recurrent Kernel Validation

**Closed experimental campaign. Successful operator reproduction; production adoption deferred.**

Could an inexpensive software change make local inference faster on AMD gfx1201? We started with the instructions the silicon exposes, then checked what the installed backends actually dispatch. Two apparent opportunities led to different spending decisions.

| Candidate | Evidence | Decision |
|---|---|---|
| Delayed scale folding | An exact algebraic decomposition still has to pay for both integer planes and the quantizer's scale and offset corrections. | Closed before implementation. |
| Complementary sparse INT8 activation folding | On a 715 MB streaming matrix, existing five- and eight-column Q4_K paths achieved 588.91 and 581.06 logical GB/s against a checked read reference near 632 GB/s. | Shelved for this workload. |
| Chunked Gated DeltaNet | On the RX 9070 XT, the existing HIP implementation produced correct synthetic outputs and final state within frozen limits. At 2,048 tokens its median continuous-batch wall time was 0.4924 ms per graph, versus 1.8734 ms recurrent. | Reproduction completed. The observed 3.805× speedup survived both run orders. Memory clocks differed in both orders and the second temperature difference exceeded the limit. |

The campaign bought a reason to stop developing one kernel and a reason to credit an existing implementation. It yielded no qualified original optimization. It did not measure model accuracy, prefill speedup or decode throughput. This entry is separate from the repository's weight-compression studies.

Read the [technical report](REPORT.md), [measurements](RESULTS.md), [methodology](METHODOLOGY.md), [attribution](PRIOR-ART.md), [spending decisions](DECISION.md) and [reproduction instructions](REPRODUCIBILITY.md). The [evidence directory](evidence/) contains the underlying numerical records.
