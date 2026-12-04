# Archive admission

## What already ran?

### Takeaway

The Qwen3.8-27B archive records three nearby tests. None of the three measured fixed two-dimensional coefficient retention against the best one-dimensional transform and two coordinate-shuffle families on held-out layers. [Weight compression](https://github.com/CimTS/failed-research/blob/main/rdna4-weight-compression/README.md) · [Project 16](https://github.com/CimTS/failed-research/blob/main/project-16/README.md)

### Cited findings

- W2 evaluated adjacent pairs along the input axis, one Haar level, on 12 sampled row windows. Mean low-band energy ranged from 49.78% to 52.84% by role. Zero of three roles met its ordering criterion. [W2 decision](https://github.com/CimTS/failed-research/blob/main/rdna4-weight-compression/runs/w2-screen/decision.md)
- LP1 combined learned input-channel pairing, signs, Haar and uniform quantization. Uniform learned Haar improved error 2.32% against the strongest comparison, signed permutation alone. Its threshold was 10%. Adjacent Haar plus uniform Q5_K gained 8.44% against native Q5_K at equal bytes. [LP1](https://github.com/CimTS/failed-research/blob/main/rdna4-weight-compression/README.md)
- Project 16 used signed within-row Hadamard transforms in blocks of 32 and 64 before four-bit quantization. Every candidate improved all four sampled tiles. The strongest primary IQ4_XS candidate reduced pooled normalized squared error 7.69% and closed 9.93% of the native-to-Q5_K gap. Thresholds were 25% and 50%. [Project 16](https://github.com/CimTS/failed-research/blob/main/project-16/README.md)

## Is C0 admissible relative to the archive?

### Takeaway

Admit C0 for its distinct empirical comparison. C0 tests whether *native ordering on two axes* helps concentrate energy into a fixed coefficient budget beyond all specified one-dimensional transforms, required shuffles and held-out replication. The three cited archive studies leave that question open on the proposed sample. [Archived studies](https://github.com/CimTS/failed-research/blob/main/README.md)

### Inferences

- The archive provides context for the null, particularly the weak W2 ordering result. C0 adds an output-axis comparison and independent layer groups. A good archive preconditioner result could arise from distributing extremes across quantization blocks, which addresses a different mechanism from coefficient retention.
- Carry forward W2, LP1 and Project 16 closures. This disposition makes no claim to novelty.

## What was verified?

### Cited findings

- The GitHub connector retrieved the live default-branch study pages. Their Git blob IDs were 7d3f5f718a0a55cd587fcb01767efe1f7ba689c8 (weight compression) and 3b5a70e31685835128eb366347a97e3bc592d184 (Project 16). The root README was blob 48d020c47cc3347e8fa1e52820cc2061949e7224. [Root](https://github.com/CimTS/failed-research/blob/main/README.md) · [Weight compression](https://github.com/CimTS/failed-research/blob/main/rdna4-weight-compression/README.md) · [Project 16](https://github.com/CimTS/failed-research/blob/main/project-16/README.md)
- Local original W2, P16 H1/H2 decisions and the P16 publication audit were read in the local research archive. The publication audit identifies commit a5f0b408db46b5f68b43e7717e31b83f53cce9d9. [Publication snapshot](https://github.com/CimTS/failed-research/tree/a5f0b408db46b5f68b43e7717e31b83f53cce9d9)

### Gaps

- External request ledger totals six, including failures and duplicate requests. In order, gh repo view could not connect, web.open on the GitHub root failed, the GitHub connector read the default-branch README twice, then read each of the two study READMEs once. The direct study links above identify the reviewed sources.
- These archive notes cover the two requested studies. No complete repository download or archive modification occurred. Local stage-0 shell work was uninstrumented and subsecond by displayed command elapsed times. Exact CPU and peak RSS for this inspection are unavailable.
