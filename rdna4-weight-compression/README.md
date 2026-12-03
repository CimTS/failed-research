# What we learned from trying to compress Qwen weights

**Status: CLOSED. No candidate advanced to AMD RDNA4 implementation.** Spacecraft transmit useful information under severe bandwidth and compute limits. Could some of the same mathematics help a local AI system store weights more compactly or preserve better outputs per byte? We tested small, prespecified comparisons on Qwen3.8-27B. The two lossless formats grew their samples. Giving one projection more bits improved its numerical accuracy on every development prompt, yet worsened next-token divergence on two. The most promising learned wavelet representation missed its strongest control comparison.

| Experiment | Finding on the measured sample | Decision |
|---|---|---|
| Tensor-static Huffman (CPU-C1B) | 294,912 native bytes became 297,824. Index savings did not cover block offsets and framing. | **Negative**, 0.99% growth against a 5% savings requirement. [Byte accounting](runs/c1b-s5/addendum.md) |
| Weight precision (CPU-C2) | The layer 63 attention-output projection led both row splits in error reduction per added byte for Q4_K → Q5_K. | **Positive for nomination only.** [Nine comparisons](runs/c2-decision/decision.md) |
| Projection upgrade (C3) | At 3,932,160 extra bytes, mean next-token KL fell 15.22%. Four of six development prompts improved. | **Inconclusive**, five wins required. [All six pairs](runs/c3-resumed/decision.md) |
| Adaptive predictive Rice (CPU-R1) | The same native bytes became 306,726. Raw escape won 86.05% of groups. | **Negative**, 4.01% growth against a 5% savings requirement. [Costs and residuals](runs/r1-screen/decision.md) |
| Wavelet mathematics (W1) | Integer lifting recovered its integer inputs exactly. Linear Haar passed separate inverse, energy and compensated-multiplication checks. | **Apparatus passed.** [Controls](runs/w1-apparatus/metrics.json) |
| Native adjacent-channel Haar ordering (W2) | Zero of three tensor roles met the prespecified band-energy criterion on 12 windows. | **Negative**, two roles required. [Role results](runs/w2-screen/decision.md) |
| Learned channel pairing + Haar (LP1) | Uniform learned Haar reduced reconstruction error 12.01% against native uniform Q5_K and 2.32% against the strongest control, signed permutation alone. | **Negative**, 10% against the strongest control required. [Eight arms and gates](runs/pair-eval/decision.md) |

One comparison cost exactly the same number of bytes: native Q5_K and adjacent Haar + Q5_K both occupied **361,492 bytes**, and Haar reduced reconstruction error **8.44%**. Signed permutation alone reduced error **9.92%** at 2,112 extra bytes. Calibration relationships weakened substantially on evaluation rows. Each of the four selective Q4_K/Q6_K arms produced higher pooled error than its uniform Q5_K counterpart. These are development observations from two tiles of one tensor. Task performance, GPU residency and inference speed remain unmeasured. [LP1 measurements](runs/pair-eval/metrics.json) · [Scope and deferred questions](LIMITATIONS.md)

## Read or verify the study

- [Technical report](REPORT.md) · [Chronological experiment ledger](EXPERIMENTS.md)
- [Reproducibility, commands and resource totals](REPRODUCIBILITY.md) · [References](REFERENCES.md)
- [Archive contents, omissions and licensing](ARCHIVE.md) · [Evidence checksums](SHA256SUMS)

From this study directory, run `python3 -IB verify_archive.py`. The audit uses the Python standard library and the published measurements. The model and a GPU are unnecessary. AI assistants supported the research, implementation, review and archive preparation. The study received no independent human peer review or independent replication.
