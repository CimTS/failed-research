# Methodology

This page states the mathematics, controls, sampling and frozen admission rules of Project Antiquarian A1.

- The pre-registered protocol, as frozen before held-out data were analysed, is [PROTOCOL.md](PROTOCOL.md). It is a sanitized public copy; its original digest is in [source-inventory.tsv](source-inventory.tsv).
- Code references point to [code/src/](code/src/).
- Post-hoc additions made after independent review are marked **POST-HOC**.

## 1. Question

Block-quantized GGUF weights store small integer codes. Inside one scale block, every weight is an integer coefficient c times a shared scale. A row's integer dot product with an int8 activation vector x̂ can therefore be regrouped:
- by coefficient value, which is grouped accumulation (UCNN, Tapson);
- or across rows, by sharing partial sums of activations that several rows need, which is Mailman-style or UCNN-style cross-row reuse.

A1 asks three things:
1. Do **real** quantized weights contain more such reusable structure than their own value histograms imply?
2. Can any exact representation exploit that structure?
3. Would that representation be **economical** on AMD RDNA4 (gfx1201) against the existing llama.cpp kernels?

## 2. Numerical contract

1. **Exact decoded integer coefficients.**

   | Format | Coefficients |
   |---|---|
   | Q8_0 | int8 code, representable −128…127; the upstream quantizer emits −127…127 |
   | Q4_K | affine codes 0…15 (w = d·sc·q − dmin·m) |
   | Q5_K | affine codes 0…31 |
   | Q6_K | idx − 32, giving −32…31 |
   | IQ4_XS | `kvalues_iq4nl[idx]`: 16 non-linear levels from −127 to 113 |

   Decoding is proven by:
   - a bitwise repack of the raw fields;
   - an independent oracle decode using upstream gguf-py;
   - synthetic fixtures.

2. **Exact integer dot product** Σ_j c_j·x̂_j, with x̂ int8. The fixtures include −128.
3. **Floating-point scale and offset application** is outside every integer schedule. Each backend applies it in its own order.
4. **Analysis domains:**
   - **Domain A:** cells of B = 32 columns (Q6_K: 16, its scale sub-block). This matches MMQ's integer granularity.
   - **Domain MMVQ:** B = 8 (IQ4_XS: 32). This matches MMVQ's float-conversion granularity, so an exact schedule here can be bit-identical to MMVQ.

The pinned upstream sources are ggml-org/llama.cpp and gguf-py at `7258196bf3df9cd7d78e8a00111f5412cf8c55da`. They were read only, never built.

## 3. Representations

**Notation**
- A **tile-cell** X is Mt consecutive rows × one cell of B columns.
- For row r and value v, S_{r,v} = {j : X[r, j] = v}.
- σ(S) = Σ_{j∈S} x̂_j.
- T = σ(all columns).

**Factoring.** Each row is written as

  y_r = c*_r·T + Σ_{v ≠ c*_r} (v − c*_r)·σ(S_{r,v})

- **plain** mode: c* = 0. This is ordinary grouped accumulation, with no T term.
- **ref** mode: c* is the most frequent value in the row (ties go to 0, then to the smallest |v|). This is reference-coefficient factoring, and dropping the c* group is Tapson's redundant-bin elimination. T costs B − 1 adds per tile-cell and is charged to the representation.

**Targets.** The targets of row r are the sets S_{r,v} with v ≠ c*. Each target needs |S| − 1 additions if it is formed alone.

**Formation schedules.** These are add-only and form unweighted subset sums ([reuse.py](code/src/reuse.py)):

| Class | Definition |
|---|---|
| **R1** | Each target is summed independently: Σ(|S| − 1). No sharing. |
| **R2h** (h ∈ {2, 4, 8}) | Columns within each consecutive h-row group are partitioned by identical h-tuples (complete-group construction). Class sums are shared by the h rows, and each target is a union of class sums. |
| **R4** | Greedy common-subexpression elimination (Paar): repeatedly extract the most frequent column pair across all targets of the tile. Best of one deterministic and two random tie-breaking runs. Its lower bound LB is T_d, the number of distinct targets with \|S\| ≥ 2. |

- "best" = min{R1, R2h, R4} formation additions on the same tile-cell.
- Every count comes from one concrete schedule; overlapping opportunities are never summed.

**Combine stage.** Row-private. Per row it needs k_r − 1 adds, plus multiplies by coefficients |a| ∉ {1, powers of two}; shifts are counted separately.

**R3k (observed segment dictionary)**, k ∈ {2, 4, 8}:
1. Columns are cut into ⌊B/k⌋ segments of width k, plus a remainder segment.
2. For each segment position, the D distinct non-zero coefficient patterns that occur in the tile are produced once, as weighted sums: nnz − 1 adds plus the non-trivial multiplies.
3. Each row then adds its non-zero segment entries; the first one initializes the accumulator.

**Storage accounting.** This is deterministic for the stated encodings:

| Class | Encoding |
|---|---|
| R1 | UCNN-style sorted permutation plus transition bits |
| R2h | Class ids plus tuples |
| R4 | SLP operand ids plus per-row coefficient and node lists |
| R3k | Byte-padded indices plus dictionary plus a 16-bit header per position |

- Each also carries the native scale and min metadata.
- Each is compared with native bits per weight.

## 4. Controls

| Control | Construction | Preserves |
|---|---|---|
| real | Stored order | — |
| **C2** | Independent uniform permutation of each row's codes within each cell | Every row-cell value histogram, scales and mins |
| C1 | i.i.d. uniform code index over the format's alphabet | Nothing; used to check closed forms |

- C2 is the reference: structure "beyond histograms" means real does better than C2.
- Seeds: the census uses 8 C2 and 2 C1 seeds; schedules use 2 C2 and 1 C1 seed.
- Seeds are derived from crc32 of the tensor name.

**Closed-form checks**
- C1: E[distinct] and E[B − |O_h|].
- C2: the exact expected pair support. After correction F1 it is evaluated on the same sampled tiles, with a per-position z test of shuffle uniformity.

## 5. Stage A: census

The census covers every cell of every analysed tensor, in both domains. Per row-cell it records:
- distinct values;
- G′ (distinct non-zero values);
- k_ref;
- maximum run;
- zero count.

Per h-row group and cell (h = 2, 4, 8) it records **lost_h = B − |O_h|**, the columns saved by h-tuple grouping. The headline census statistic is the **excess lost_h2 versus C2**: (lost_real − lost_C2) / lost_C2, per tensor.

Pair support is measured on 16 sampled Mt = 64 tiles.

## 6. Stage B: exact schedules and proofs

**Sampling.** 8 cells × 8 tiles per tensor (seed crc32(tensor name)).
- Domain A: Mt ∈ {8, 32, 64, 128, 256}.
- Domain MMVQ: Mt = 64.
- Real data, 2 C2 seeds and 1 C1 seed.

**Executed proofs** ([sched.py](code/src/sched.py)). Each plain- or ref-mode record carries one `proof_ok` flag. It is the conjunction of:
- **coefficient-propagation proofs for R1, R2h2, R2h4, R2h8 and R4.** Every target must be a disjoint union of nodes, and each row's rebuilt coefficient vector must equal X[r] exactly. By linearity, this proves equality for every input;
- a **node-disjointness proof for R4.** Every Paar node must be the disjoint union of two earlier variables;
- an **int8 numeric check for R4 only,** on a seeded ≈ 2% of records. It uses 3 extreme and 16 random vectors, compares int64 against direct evaluation and checks the int32 range. The number of checks actually run was not recorded.

**R3k is not covered** by an executed proof in the frozen run. Its exactness follows from its construction (§7.2). A POST-HOC executed check is reported separately.

## 7. Exactness and ranges

### 7.1 Bound on every intermediate

**Assumptions:**
- activations satisfy |x̂| ≤ 128 (−128 is included);
- M_c = max|c| and Δ = max c − min c over the representable codes;
- the cell width is B.

**Bounds:**
- T and its partial sums are ≤ 128B.
- Every subset sum, class sum, Paar node and their partial sums are ≤ 128·|S| ≤ 128B, which is at most 4,096.
- **ref mode:**
  - |c*·T| ≤ M_c·128B;
  - |a_v·σ_v| ≤ Δ·128·|S_v|;
  - because Σ_v |S_v| ≤ B, every partial sum of a row accumulator, in any order, is ≤ **128B·(M_c + Δ)**.
- **plain mode and R3k:** ≤ 128B·M_c.

| Format (domain A) | Bound | Computation |
|---|---|---|
| Q8_0 | 1,568,768 | 128·32·(128 + 255) |
| IQ4_XS | 1,503,232 | 128·32·(127 + 240) |
| Q5_K | 253,952 | 128·32·(31 + 31) |
| Q6_K | 194,560 | 128·16·(32 + 63) |
| Q4_K | 122,880 | 128·32·(15 + 15) |

**Universal bound: 1,568,768 < 2²¹.** Consequences:
- int32 evaluation is safe;
- every intermediate, including the products a·σ (≤ 1,044,480), is exact in f32;
- packed i16 holds only for formation sums.

The final dot product is ≤ 32·128·128 = 524,288.

### 7.2 R3k correctness

1. **Partition.** The segments I₁…I_m partition the columns.
2. **Dictionary.** For each segment s, P_s is the set of distinct rows of X[:, I_s], taken over exact integers, with an index idx(r, s) such that P_s[idx(r, s)] = X[r, I_s].
3. **Production** computes π_s(p) = Σ_{j∈I_s} p_j·x̂_j for each non-zero pattern p.
4. **Consumption** computes y_r = Σ_{s : X[r, I_s] ≠ 0} π_s(X[r, I_s]).
5. Zero segments contribute 0 and the segments partition the columns, so y_r = Σ_j X[r, j]·x̂_j. This is an identity of linear forms, so it holds for every x̂.
6. Every intermediate is a partial sum of distinct terms, so it is bounded by 128B·M_c.

## 8. Effect sizes

All effect sizes below are at **Mt = 64, ref mode, best schedule** (frozen at the freeze).

**Formation saving**
- F_real is the best valid formation additions on real codes.
- F_C2 is the same quantity, averaged over the C2 seeds of the same tile-cell.
- **S_form = (F_C2 − F_real) / F_C2.** This is a fractional saving of formation additions only.
  - Per tensor it is the mean of the tile-cell ratios.
  - Tensors are combined with M·N weights.
  - S_form **excludes R3k**.
- The absolute saving is ΔF = (F_C2 − F_real) / Mt additions per row-cell.
- **S_total = (Tot_C2 − Tot_real) / Tot_C2,** where Tot = formation + combine adds + multiplies.

**Decode economics (T2 instruction-count model,** [costmodel.py](code/src/costmodel.py)**)**
- T2 counts per row-cell:
  - LDS loads, field unpacks, adds and multiply-adds;
  - shared-node stores, amortized over Mt.
- It is a **count model, not a timing model.** The RDNA4 ISA guide gives no rates. Latency, occupancy, bank conflicts, global-memory traffic and the float epilogue are excluded for every candidate alike.
- Two parameter sets bracket it:
  - **optimistic:** load, unpack and store 0.25; add 0.5; mad 1;
  - **realistic:** all 1.
- **Baselines:**
  - **B1** is the existing llama.cpp MMVQ path as compiled for RDNA4 (dp4a → V_DOT4_I32_IU8). Counts are taken from source expressions and reported as a [0.7×, 1.0×] range for the source-to-ISA uncertainty.
  - **B2** is an activation-LUT baseline in the style of T-MAC (bit planes, g = 4); its table builds are ignored, which favours B2.
  - **B1plus** is a hypothetical baseline that already shares the trivial whole-cell sum. It is reported so that the trivial sum is not credited to structure.
- **E = T2_realistic(frozen candidate) / min(B1_source, B2_realistic).**

**Prefill (MMQ + WMMA)** ([prefill.py](code/src/prefill.py)). Lane-op counts against:
- dense WMMA, with unknown issue cost c;
- dense dp4a (B/4).

**Rules:**
- Dense WMMA is cheaper than dense dp4a if and only if c < 32.
- A candidate whose break-even c\* > 32, and which costs more than dense dp4a, loses to min(dense WMMA, dense dp4a) **for every c**.
- Candidate costs are evaluated at bootstrap-low costs and at half count, which is the dual-issue (VOPD, exact-f32) optimistic case.
- These conclusions are **conditional on the instruction-count model**.

## 9. Frozen admission criteria and decision rules

These were fixed before held-out analysis and were not changed.

| Gate | Rule |
|---|---|
| Gate 0 | Parser, oracle, proof and control-analytic checks pass; otherwise "not measurable" |
| Gate 1 | A class is eliminated only by a defensible lower bound against its own criterion. T2 estimates are screening evidence, not impossibility proofs. |
| S, presence | One-sided (file, layer)-cluster bootstrap p for H0: S_form ≤ 0, Holm across the 5 formats, α = 0.05 |
| S, practical | Same, for H0: S_form ≤ 0.20 (practical threshold: ≥ 20% fewer formation adds than C2) |
| E, decode admission | One-sided upper 95% bound of E ≤ 0.67 **and** storage ≤ 1.00× native **and** 0 proof failures |
| Candidate rule | Per format: the lowest mean realistic T2 at Mt = 64 among {R1, R2h2, R2h4, R2h8, R4} × {plain, ref} and {R3k2, R3k4, R3k8}, selected on development data only |
| Generalization | ≥ 2 held-out model families × ≥ 2 formats, with ≥ 80% effect retention. Held-out A, being the same model, cannot establish it. |
| Held-out comparison (F6) | A gate-level contradiction is any gate decision that differs. An estimate-level discrepancy is a held-out 95% CI that excludes the development estimate. Both are reported; neither triggers re-tuning. |
| S-L1 (secondary) | "Transferred" if S_form ≥ 0.20 for both attn_q and attn_k in layer 1, in at least 4 of the 5 formats |

**Bootstrap.** 2,000 resamples, seed 0. The resampling unit is the (file, layer) cluster, as frozen. Its limits are given in §11.

## 10. Data and splits

**Model.** Mistral-7B-Instruct-v0.3 in five public GGUF quantizations: bartowski revision `61fd4167fff3ab01ee1cfe0da183fa27a944db48`, files Q4_K_M, IQ4_XS, Q5_K_M, Q6_K and Q8_0.
- Mixed files contain several formats: for example, Q4_K_M holds Q6_K tensors.
- File pins and SHA-256 values are in [code/manifests/](code/manifests/).

**Splits**

| Split | Census | Schedules | Other |
|---|---|---|---|
| Development | Even layers plus `output.weight` | Layers 2, 8, 14, 16, 22, 24 | — |
| Held-out A (same model) | Odd layers, 7 roles, 5 files; `output.weight` excluded (F3) | Layers 3, 7, 13, 15, 23, 25 | S-L1 on layer 1 |
| Pilot (Qwen2.5-1.5B Q4_K_M) | Apparatus qualification only | | Excluded from conclusions |

Held-out B and C (other model families) were specified but **not run**.

## 11. POST-HOC uncertainty analysis (after independent review)

**Why.** The frozen bootstrap counts byte-identical tensor copies in different files as separate observations. It also ignores dependence across files within one model layer, because all files quantize one model.

**Unit and weights.** The POST-HOC analysis:
- resamples by **trained-model layer** (`output.weight` is its own unit);
- keeps the frozen M·N weights.

**Schemes**
- **O:** reproduces the frozen numbers exactly.
- **L:** the same estimand, with layer clusters.
- **D:** a sensitivity estimand, in which each byte identity (the SHA-256 of the raw tensor bytes) is counted once.

**Intervals:** a percentile cluster bootstrap, plus a cluster-robust t interval with G − 1 degrees of freedom.

**Reliability rule.** Inference from fewer than 10 independent units is reported as descriptive only, after Cameron & Miller (2015).
- The schedule endpoints have only 6–7 layer units, so their corrected inference is descriptive.
- The author states that this rule was chosen before the corrected intervals were computed. That ordering cannot be independently verified, and the rule can only demote claims.

**Pooling.** Formats are never pooled, and agreement across formats is not counted as replication.
