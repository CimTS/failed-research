# failed-research
Well, there was an attempt. 

## Studies

- [What we learned from trying to compress Qwen weights](rdna4-weight-compression/README.md) — Closed CPU study of techniques inspired by spacecraft compression. Both lossless layouts grew their samples. A model-output test and a learned channel-pairing test missed their advancement rules.
- [Project 16: Fixed Orthogonal Preconditioning for Low-Bit LLM Inference Under a 16 GiB VRAM Constraint](project-16/README.md) — Closed CPU-only study. Fixed Hadamard preconditioning improved all four sampled tiles, but the best primary IQ4_XS arm reduced error by 7.69% against a 25% advancement requirement.
- [Project Cartography C0](project-cartography-c0/README.md) — Closed CPU study of native two-dimensional weight structure. Haar reduced held-out squared reconstruction error by 0.045% versus the strongest one-dimensional transform. None of three tensor roles cleared the 10% gate.
- [Project Antiquarian A1](project-antiquarian/README.md) — Closed CPU study of Mailman- and UCNN-style activation-group reuse in GGUF quantized weights. Real weight ordering gave no practically significant reuse beyond the value histograms (formation saving ≈ 0 against a 20% threshold), the pre-registered adjacent-layer transfer test failed, and every exact representation needed more storage than the native format (best 1.044×). GPU economics were modelled, not measured.

## RDNA 4 Computational Headroom and Recurrent Kernel Validation

**Closed experimental campaign — mixed findings, successful reproduction, adoption deferred.**

Could AMD gfx1201 deliver enough additional inference performance to justify a new kernel? A two-plane scale-folding idea stopped at arithmetic review. On the Radeon AI PRO R9700, streaming Q4_K measurements gave little reason to fund sparse INT8 activation folding. On the RX 9070 XT, an existing HIP chunked Gated DeltaNet implementation from the libr4d/radiance lineage, delivered by stew675 and contributors, ran **3.805× faster** than the recurrent operator on the 2,048-token continuous synthetic fixture.

Both implementations passed full output and final-state checks against FP64. The chunked path had higher numerical error. Both run orders cleared the 20% practical gate, but memory clocks differed beyond the allowed ratio and one junction-temperature difference exceeded 5 °C. Model-level benefit remains unknown. B1 through B3R accounted for **830.276807 occupied GPU-seconds and 1,841.194985 aggregate CPU-seconds**.

[Study](rdna4-computational-headroom/README.md) · [Technical report](rdna4-computational-headroom/REPORT.md) · [Methodology](rdna4-computational-headroom/METHODOLOGY.md) · [Evidence](rdna4-computational-headroom/evidence/)
