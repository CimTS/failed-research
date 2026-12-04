# Project Cartography C0 | Native two-dimensional weight structure

A fixed two-dimensional Haar transform retained 25.08% of held-out native weight energy using 25% of its coefficients. The best one-dimensional transform retained 25.05%. Neither the native-coordinate advantage nor the error achievable at the Q4_K payload justifies advancing this representation.

## Prior art and source admission

The archived W2 study tested input-axis Haar, LP1 tested learned within-row pairs, and Project 16 tested signed within-row Hadamard transforms followed by quantization. Published work also applies two-axis Haar to language-model weights. The material reviewed within 20 external retrievals did not resolve the specific held-out native-coordinate comparison. This admitted C0 without reopening those studies or establishing novelty. [Prior-art report and sources](reports/Native%20weight%20geometry.md)

The source was the official local BF16 snapshot of **Qwen/Qwen3.8-27B**, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. Its text configuration identifies the 64-layer Qwen3.5 architecture. The metadata pass matched all 23 read-only assets against the previously publisher-verified staging record using sizes, inodes and nanosecond modification times. All assets had the same archived-to-current device ID mapping (56 to 60). C0 independently checked the config and index Git blob identities, selected shard headers and extents, and hashed every source tile. Full-shard SHA-256 values in the manifest come from the prior verified staging record. [Sampling manifest](sampling.json)

| Original [output, input] tensor | Dimensions | Tiles |
|---|---:|---:|
| Full-attention output, self_attn.o_proj.weight | 5,120 × 6,144 | 16 |
| FFN expansion, mlp.up_proj.weight | 17,408 × 5,120 | 16 |
| FFN contraction, mlp.down_proj.weight | 5,120 × 17,408 | 16 |

The three roles share layers by design. Layers 11 and 43 supplied development data, and 27 and 59 supplied evaluation data. Each role-layer contributed four disjoint 256 × 256 tiles, one per quadrant chosen by coordinate hash. All eligible layers had full attention, so the sampled FFN roles are also conditional on that layer type. Development median D was 0.750711 for Haar and 0.751012 for two-dimensional DCT. The gate, sampling manifest, method code and selection were frozen before the evaluation worker opened its first tile. [Protocol](protocol.md) · [Selection receipt](selection.json)

## Held-out reconstruction

D is squared Frobenius error divided by the original squared Frobenius norm. A positive gain means native Haar reduced median D. Each comparison uses exactly 16,384 fixed-mask coefficients and ideal FP64 reconstruction. The best one-dimensional reference is selected separately within each reported group.

| Evaluation group | Native Haar D | Gain vs best 1D | Gain vs row/column shuffle | Gain vs full shuffle |
|---|---:|---:|---:|---:|
| All 24 tiles | 0.749208 | +0.045% | +0.218% | +0.129% |
| Attention output | 0.749028 | +0.091% | +0.129% | +0.254% |
| FFN expansion | 0.749285 | +0.022% | +0.396% | +0.173% |
| FFN contraction | 0.749804 | −0.043% | +0.163% | −0.143% |

The pooled best one-dimensional reference was flattened DCT at D = 0.749546. Independent-axis and full shuffles gave Haar D = 0.750845 and 0.750174. The corresponding absolute reductions in D were 0.000337, 0.001637 and 0.000965. The six native fixed-mask median errors in protocol order A–F were 0.750831, 0.750030, 0.749933, 0.749546, 0.750131 and 0.749208. All fixed-mask curves tracked approximately the fraction discarded. [Reconstruction curves](curves.png) · [All coefficient counts, SSE and D](curves.csv)

| Evaluation role and layer | Gain vs best 1D | Gain vs row/column shuffle | Gain vs full shuffle |
|---|---:|---:|---:|
| Attention output · 27 | +0.284% | +0.441% | +0.487% |
| Attention output · 59 | +0.265% | −0.028% | +0.137% |
| FFN expansion · 27 | −0.019% | +0.221% | −0.031% |
| FFN expansion · 59 | +0.012% | +0.461% | +0.170% |
| FFN contraction · 27 | −0.171% | +0.366% | −0.183% |
| FFN contraction · 59 | −0.404% | −0.227% | −0.184% |

Zero of three roles met the 10% criteria. Each role also lost at least one comparison in one of its two layers. These are engineering thresholds. [Gate calculations](gate.json) · [Per-tile comparisons](per-tile.csv)

## Geometry and controls

The native lag-one median Pearson correlations were +0.00110 horizontally, −0.00055 vertically, −0.00018 on the diagonal and +0.00019 on the opposite diagonal. Clipping the largest 0.5% of magnitudes left all four within 0.0007 of zero. Removing row/column means and normalizing channel scales produced values between −0.00535 and +0.00012. The native mean DCT energy map shows little preference for low frequencies. [All lags and neighboring differences](correlations.csv) · [Weight heatmaps](heatmaps.png) · [Spectral energy](spectra.png)

There was measurable channel structure. Native median coefficients of variation for row and column variances were 0.188 and 0.144, compared with 0.093 and 0.095 after a full shuffle. Independent axis shuffling preserved those dispersions. The largest 1% of entries held a median 9.19% of the energy in all three orderings. The largest single entry held 0.0405%. Centered row and column means each accounted for less than 0.4% of tile energy at their respective medians.

The first 16 singular directions captured median energy fractions of 22.03% for both native and axis-shuffled weights and 21.13% for the full shuffle. The difference was most visible for attention output, at 28.80% native versus 21.07% fully shuffled. This supports a matrix-structure observation independent of local coordinate order. An explicit rank-16 U,S,V representation per tile uses 8,208 scalar slots before encoding. Its 16 singular values alone cannot reconstruct the tile. [Geometry summaries and SVD diagnostics](summary.json)

| Control receipt | Result |
|---|---:|
| FP64 round trips across all tiles, families and transforms | 1,440 passed, worst relative L2 1.69 × 10⁻¹⁵ |
| Parseval and direct primary error vs discarded energy | Worst relative energy discrepancy 3.11 × 10⁻¹⁴ and worst absolute D discrepancy 2.10 × 10⁻¹⁴ |
| Permutations | 96 exact value-multiset matches |
| Independent-axis permutations | 48 spectrum checks, worst singular-value change relative to leading value 3.93 × 10⁻¹⁵ |
| Three-mode cosine surface | Top three DCT coefficients left D = 4.75 × 10⁻³¹, fixed 25% DCT mask D = 2.44 × 10⁻³¹ |
| Gaussian noise, fixed masks B–F | D range 0.74395–0.75686 around expected 0.75 |
| Deliberately corrupted DCT DC coefficient | All 240 corruptions detected, relative L2 error 0.25 |
| Independent direct formulas | DCT vs explicit cosine matrix and 25% Haar vs 2 × 2 means agreed to < 8 × 10⁻¹⁵ maximum absolute error |

## Practical payload screen

Each tile used 256 native Q4_K blocks of 144 bytes, independently encoded and decoded through the installed ggml 0.19.0 reference library. At the same 36,864 bytes a hypothetical representation holds at most 18,432 FP16 coefficients. The optimistic screen gives it exact coefficient values, free positions, and a free per-tile choice of transform in the most favorable comparison.

| Median D | All 48 tiles | Evaluation only |
|---|---:|---:|
| Native Q4_K | 0.005191 | 0.005185 |
| Selected Haar, best 18,432 magnitudes | 0.233830 | 0.233281 |
| Best of all six magnitude bounds per tile | 0.228812 | 0.226038 |

Even the best bound on each individual tile incurred **33.08× to 46.28×** its native Q4_K squared error. The median paired ratio was 44.05× across all 48 tiles. This rules out an FP16 retained-coefficient implementation for the tested workload. Lower-precision coefficients and residual coding remain outside C0. [Per-tile errors](per-tile.csv)

## Resource and reproduction record

The successful measurement read 6,291,456 BF16 payload bytes plus 39,016 shard-header bytes in its metadata pass. One startup attempt read an extra 131,072 bytes from the first development tile and stopped before any score or selection because the loader had not reshaped the decoded values. The corrected run preserved the manifest, masks and gate. Total application-requested payload including that attempt was 6,422,528 bytes. Kernel block I/O includes filesystem pages and exceeds these application slice lengths. No full-model load, inference or GPU workload occurred.

Metered workers, including startup, aggregation and figure rendering, consumed 12.69 aggregate CPU-seconds. The numerical worker peaked at 68,116 KiB RSS and rendering at 112,068 KiB. Sampled numerical-worker swap was zero. The artifact directory occupies about 17 MB. The prior-art search, interactive metadata inspection and final packaging were outside the worker timer, so an exact all-session CPU figure is unavailable. [Worker usage](resources.json) · [Startup attempt](startup-attempt.json) · [Rendering usage](render-resources.json) · [Reproduction instructions and data dictionary](REPRODUCE.md) · [SHA-256 manifest](SHA256SUMS)

**CLOSE — insufficient useful structure or practical headroom.**
