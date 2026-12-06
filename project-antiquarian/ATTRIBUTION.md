# Attribution, prior art and licensing

## Contributors

| Contributor | Kind | Role |
|---|---|---|
| **CimTS** | Human | Research direction, experimental decisions, authorization and responsibility for the study and this record |
| **Gemini ("Neon")** | AI | Preliminary literature and mathematical investigation: the A0 analysis of the Mailman algorithm, finite-alphabet matrix arithmetic and their hardware economics, which preceded A1 |
| **ChatGPT** | AI | Research-direction assistance, methodological critique and review coordination |
| **Claude** (Anthropic, Opus 5.5) | AI | Experimental implementation, execution, analysis and documentation: the A1 code, runs, reports, corrections r1/r1.1, the post-hoc analyses and this public record |
| **Mark** | AI | Independent adversarial review and targeted reproduction: the final review and the r1 re-review ([REVIEW.md](REVIEW.md)) |

**About the review.** The independent review was done by an AI reviewer. **It was not human peer review**, and nothing in this record claims peer review.

**Credited to Mark:**
- the findings adopted in r1: the held-out parser exposure, the optimistic IQ4_XS ratios, proof-coverage scope, minimum storage, the ref-mode bound, byte-identical tensor copies, R3 exclusion, the `output.weight` metrics, the Q5_K interpretation and the split between mathematical and modelled results;
- the wording corrections in r1.1;
- an independent re-derivation of held-out record counts (125/125).

## Prior art

The representations tested here are applications of earlier ideas. A1's contribution is a measurement of how much of that idea survives on real GGUF weights; it claims no new reuse method. References are as recorded in the project's source documents.

| Work | Used for |
|---|---|
| E. Liberty and S. W. Zucker, *The Mailman algorithm: a note on matrix–vector multiplication*, 2009 | The original cross-row pattern-reuse algorithm for finite-alphabet matrices; the R2 tuple classes are its observed-pattern analogue |
| K. Hegde et al., *UCNN: Exploiting Computational Reuse in Deep Neural Networks via Weight Repetition*, 2018, arXiv:1804.06508 | Factorization by weight value (activation group reuse) and cross-filter reuse, the closest precedent; the R1 sorted storage is UCNN-style |
| J. Tapson, *Decode Late, Multiply Once*, 2026, arXiv:2610.31913v1 | Grouped accumulation under block scales, and the redundant-bin identity q₀ = T − Σ q_v, which is the "ref" factoring mode and is not counted as a new saving. Its point that reduced arithmetic does not by itself raise throughput in bandwidth-bound inference |
| C. Paar, 1997; J. Boyar and R. Peralta | Greedy common-subexpression elimination for constant-matrix multiplication (R4). Related work at other targets: arXiv:2303.16106; da4ml, arXiv:2507.04535 |
| V. L. Arlazarov, E. A. Dinic, M. A. Kronrod and I. A. Faradzev, 1970 ("Method of Four Russians") | The lookup-table idea underlying activation-LUT GEMM |
| T-MAC, arXiv:2407.00088; LUT-GEMM (Park et al.), arXiv:2206.09557 | Existing lookup-table GEMM approaches; basis of the B2 baseline and of the full-range LUT family in the prefill model |
| A. C. Cameron and D. L. Miller, 2015, practitioner's guide to cluster-robust inference | The small-cluster caution behind the post-hoc reliability rule |
| ggml / llama.cpp (The ggml authors) and gguf-py (Georgi Gerganov), revision `7258196bf3df9cd7d78e8a00111f5412cf8c55da` | GGUF format, block layouts, the IQ4_NL value table, reference dequantization, and the MMVQ/MMQ kernels used for the baseline counts. gguf-py was the independent decoding oracle |
| AMD, *RDNA4 Instruction Set Architecture* reference guide (7 April 2025) | Instruction semantics for the count model; consulted, not reproduced |

## Models and data

- **Mistral-7B-Instruct-v0.3** (Mistral AI), in GGUF quantizations published by bartowski (`bartowski/Mistral-7B-Instruct-v0.3-GGUF`, revision `61fd4167fff3ab01ee1cfe0da183fa27a944db48`).
- **Qwen2.5-1.5B-Instruct** (Qwen team), GGUF revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, used for the pilot only.
- **No model weights are redistributed here.** The files are identified by revision and SHA-256 in [code/manifests/](code/manifests/), and remain under their publishers' terms; see the respective model cards.
- The published derived results contain statistics and counts, not weight values. The tensor-identity file lists SHA-256 digests of whole tensors.

## Licensing

- This directory is contributed to a repository whose root [LICENSE](../LICENSE) is the MIT License. **No additional or different licence terms are introduced here.**
- **Third-party material keeps its own licence:**
  - [code/src/ggufraw.py](code/src/ggufraw.py) reproduces GGUF block layouts and the 16-entry IQ4_NL value table from ggml/llama.cpp. Its MIT licence notice is reproduced in [LICENSES/llama.cpp-MIT.txt](LICENSES/llama.cpp-MIT.txt).
  - No other third-party source is included. gguf-py and the llama.cpp sources must be obtained separately at the pinned revision for a full re-run; [REPRODUCE.md](REPRODUCE.md) explains how.
- **The owner's licence does not apply to third-party material.** The models, the AMD ISA guide and the cited papers remain under their own terms.
