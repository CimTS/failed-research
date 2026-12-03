# Project 16: Fixed Orthogonal Preconditioning for Low-Bit LLM Inference Under a 16 GiB VRAM Constraint

**CLOSED / NEGATIVE.** A fixed signed Hadamard transform improved sampled weight reconstruction in all 32 candidate–tile comparisons. On the primary IQ4_XS format, the better transform, H32, reduced pooled error by **7.69%** and closed **9.93%** of the gap to native Q5_K. Advancement required **25%** and **50%**, respectively. None of the eight candidates qualified for independent confirmation.

The motivation came from a control in the earlier deep-space compression study. Adjacent Haar reduced sampled Q5_K reconstruction error by 8.44% at identical serialized cost. Project 16 asked a separate question: could an inexpensive fixed change of coordinates disperse large coefficients enough to improve existing four-bit quantizers? It used fresh weight-screen coordinates, fixed signs, uniform precision and no calibration data. The earlier study and its negative decisions remain closed. [Motivating LP1 comparison](../rdna4-weight-compression/runs/pair-eval/decision.md)

| Four-bit format | H32 pooled error reduction | H64 pooled error reduction | Q5_K gap closed by H32 |
|---|---:|---:|---:|
| **IQ4_XS** | **7.69%** | **7.34%** | **9.93%** |
| Q4_0 | 12.32% | 11.86% | 14.87% |
| Q4_K | 8.83% | 8.73% | 11.87% |
| IQ4_NL | 7.67% | 7.30% | 9.94% |

Each transformed file kept its native comparator’s payload size and added eight sign-mask bytes. The strongest relative gain was Q4_0 H32. Block statistics showed a positive association between reduced crest factor and reduced reconstruction error. These CPU measurements cover two projections of the official Qwen3.8-27B checkpoint. The intended deployment device was a 16 GiB Radeon RX 9070 XT. No GPU execution, model-output comparison or residency test took place. [Full results and limitations](REPORT.md)

## Read and verify

- [Frozen protocol and amendment history](PROTOCOL.md) · [Reviewer predictions](PREDICTIONS.md) · [Prior art](REFERENCES.md)
- [Reproduction instructions, environment and resources](REPRODUCIBILITY.md) · [All 13 arms and tile results](runs/h1h2/DECISION.md)
- [Machine-readable measurements](runs/h1h2/metrics.json) · [Block diagnostics](runs/h1h2/diagnostics.json) · [Group-level audit data](evidence/groups.csv.gz)
- [Published file inventory and SHA-256 checksums](SHA256SUMS) · [Original-to-public script and measurement digests](source-inventory.tsv)

From this directory, run `python3 -IB verify_archive.py` to check the archive and reproduce the decision from saved aggregate measurements. No model, quantizer or GPU is needed.
