# RDNA 4 Computational Headroom and Recurrent Kernel Validation

**Scientific disposition:** Mixed — folding proposals not admitted; existing operator reproduced.

**Engineering disposition:** Closed campaign — production adoption deferred.

> Editorial summary of the [original published README](../../rdna4-computational-headroom/README.md). The original study, evidence and corrections remain authoritative. This summary adds no experimental results or claims of independent replication.

## Abstract

Can an inexpensive software change deliver useful inference performance on AMD RDNA4, or does existing execution already leave too little headroom? No qualified original optimization was integrated. Credit the existing HIP chunked Gated DeltaNet implementation from the libr4d/radiance lineage, stew675 and contributors. Record successful operator reproduction without claiming production readiness or model-level speedup.

## Research question and hypothesis

Can an inexpensive software change deliver useful inference performance on AMD RDNA4, or does existing execution already leave too little headroom?

Separate scale-folding and sparse-activation spending decisions from reproduction of the existing chunked Gated DeltaNet operator. The chunked comparison used frozen numerical and operating-condition gates, including a 20% practical speed gate.

## Methodology

Arithmetic review; R9700 Q4_K streaming and checked read reference; RX 9070 XT synthetic recurrent versus existing HIP chunked Gated DeltaNet, with FP64 reference checks and both run orders.

## Results

| Candidate | Evidence | Decision |
| --- | --- | --- |
| Delayed scale folding | Both integer planes and quantizer corrections still incur costs | Closed before implementation |
| Sparse INT8 activation folding | Five/eight-column Q4_K: 588.91/581.06 logical GB/s, checked reference near 632 GB/s | Shelved for tested workload |
| Existing chunked Gated DeltaNet | 0.4924 ms vs 1.8734 ms median continuous-batch wall time per graph at 2,048 tokens; 3.805× observed speedup | Operator reproduced; adoption deferred |

B1–B3R accounted for 830.276807 occupied GPU-seconds and 1,841.194985 aggregate CPU-seconds.

## Limitations

Logical bandwidth is not proof of physical DRAM saturation. Both GDN implementations passed output and final-state limits, but the chunked path had higher error. Both run orders exceeded the memory-clock ratio limit; one temperature difference exceeded 5 °C. No model accuracy, prefill speedup or decode throughput measured.

## Verification and independent review

The published evidence includes numerical controls, measurements, exact kernel identities and protocols. CPU-side saved-evidence audit checks the read reference, Q4_K rates and GDN results. A full GPU rerun requires the specified pinned apparatus and local environment.

## Reproduction

From the original study directory:

```sh
sha256sum -c SHA256SUMS
python3 verify_results.py
```

See [reproduction instructions](../../rdna4-computational-headroom/REPRODUCIBILITY.md) and [public checksums](../../rdna4-computational-headroom/SHA256SUMS). A saved-evidence audit is not a full experimental replication.

## Final disposition

No qualified original optimization was integrated. Credit the existing HIP chunked Gated DeltaNet implementation from the libr4d/radiance lineage, stew675 and contributors. Record successful operator reproduction without claiming production readiness or model-level speedup.

## Attribution and references

CimTS and the human/AI contributions and prior work are credited in the original study. Consult the linked records for scope and licensing.

[Report](../../rdna4-computational-headroom/REPORT.md) · [Results](../../rdna4-computational-headroom/RESULTS.md) · [Methodology](../../rdna4-computational-headroom/METHODOLOGY.md) · [Decision](../../rdna4-computational-headroom/DECISION.md) · [Prior art and attribution](../../rdna4-computational-headroom/PRIOR-ART.md)
