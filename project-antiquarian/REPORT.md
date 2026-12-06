# Project Antiquarian A1: technical report

**Status: CLOSED.** This is the authoritative public report.

**Sources.** It consolidates:
- the original final report;
- correction revision r1, made after an independent AI review;
- errata r1.1, made after the AI reviewer's re-review.

Substantive corrections are listed in [ERRATA.md](ERRATA.md). Definitions are in [METHODOLOGY.md](METHODOLOGY.md).

| Dimension | Status |
|---|---|
| Scientific validity | **REAL**: the apparatus passed its own checks, and an independent AI reviewer reproduced the decision-driving numbers |
| Tested optimization hypothesis | **NEGATIVE** within the tested scope |
| Engineering recommendation | **CLOSED**: no physical implementation |
| Physical GPU performance | **UNMEASURED**: every GPU figure is a modelled instruction count |
| Cross-model generalization | **UNTESTED**: one trained model, five correlated quantizations |

---

## 1. Findings

1. **No practically significant model-scale structural advantage** was established under the tested activation-group reuse representations (R1, R2h, R4).
   - In every format and both domains, the formation saving against the histogram-preserving control is S_form ≈ 0.
   - Every frozen 95% CI lies within ±0.012 on held-out A, and within ±0.016 on development (the widest is development MMVQ Q5_K, [−0.0155, +0.0091]).
   - The mean of every one of the sampled primary schedule layers (development 2, 8, 14, 16, 22, 24 and `output.weight`; held-out 3, 7, 13, 15, 23, 25) lies within ±0.023, against a practical threshold of 0.20. This statement covers those sampled layers only; layers 0 and 1 were outside the primary sample, and their localized structure is reported separately (finding 2, §3.5).
   - In total operations, the one-sided 95% upper bound of S_total is ≤ 0.00033 under every uncertainty scheme.
   - This is the absence of a practically significant effect. It is **not** a proof that no structure exists.
2. **Localized exploratory structure exists in early attention projections.**
   - In layer 0, attn_q and attn_k show S_form between 0.1997 and 0.358 across the five formats. This was found during development, after the main analysis, and is exploratory.
   - Their within-cell pair support is strongly position-dependent: mean z² of about 400–660, against about 1 elsewhere.
   - These tensors hold about 0.3% of parameters, or about 0.6% for layers 0 and 1 together.
3. **The adjacent-layer transfer endpoint (S-L1) failed: 0 of 5 formats.**
   - In layer 1 (held-out), the effect persists at roughly half strength: S_form 0.099–0.207.
   - Only one tensor (Q6_K attn_q, 0.207) reaches 0.20.
   - In absolute terms: ΔF ≤ 1.13 additions per row-cell, and S_total ≤ 4.5%.
4. **No candidate is admitted.**
   - The frozen candidates' E ratios, under realistic costs, are 1.06–9.25. Their one-sided upper bound is ≥ 1.06, against the 0.67 admission bound.
5. **IQ4_XS achieves favourable computational economics under optimistic assumptions, but fails storage admission.**
   - Under the optimistic parameter set, divided by the low end of the existing-kernel baseline:
     - IQ4_XS R4/ref reaches **0.638 to 0.639**;
     - R4/plain reaches **0.662 to 0.663**.
   - Both **satisfy the ≤ 0.67 computational threshold.**
   - IQ4_XS is rejected by **storage**: every IQ4_XS class needs ≥ 1.147× native, and R4/ref needs 2.575×. It is also rejected by the **realistic** cost set (1.060–1.061).
   - Not every candidate loses under every decode cost assumption.
6. **Every tested representation exceeds native storage.**
   - The minimum over all classes, formats, domains and tile sizes is **1.044×** (Q8_0, domain MMVQ, R2h8).
   - In domain A, the minimum is 1.074× at the gate tile size and 1.070× over every tile size.
   - This is deterministic accounting of the stated encodings. Other encodings were not tested.
7. **The prefill rejection is conditional on the stated instruction-count model.**
   - Every class loses to the cheaper of dense WMMA and dense dp4a, for every WMMA issue cost c, even with optimistic dual-issue counts.
   - The thinnest margin is a break-even c\* of 35.07 (development) and 35.10 (held-out), against the dense crossover at c = 32.
8. **Held-out A reproduces development.**
   - There are 0 gate-level contradictions.
   - One frozen-rule estimate discrepancy was flagged: Q5_K E, off by 1.774 × 10⁻⁶. It is not meaningful (§3.2).

---

## 2. Scope and blindness

**What was studied**
- **Model:** one trained model, Mistral-7B-Instruct-v0.3, in five public quantizations. Formats are correlated observations of one set of weights, and some tensors are byte-identical across files. Agreement across formats is consistency, not replication.
- **Held-out A** is the same model's odd layers. It tests transfer within the model.
- **Representations:** R1, R2h, R4 and R3k, in plain and ref modes, on Mt = 8–256 tiles. Not tested:
  - optimal (non-greedy) CSE;
  - cross-tile, cross-tensor or lossy reuse;
  - other storage encodings.
- **Economics:** modelled instruction counts for RDNA4. No GPU was used.

**Blindness (corrected).** Held-out A was **blind with respect to every reuse statistic and to candidate selection**:
- no census, schedule, S, E or role statistic was computed on any odd layer before the freeze;
- the frozen candidates came from development aggregates only.

It was **not blind at the data-access level.**
- Parser qualification (Gate 0, `--rows 64 --all-tensors`) decoded rows 0–63 of every block-quantized tensor in all five files before the freeze, including all held-out tensors and layer 1.
- It retained, per tensor:
  - decode-check flags;
  - the coefficient minimum and maximum.
- The retained odd-layer ranges equal the even-layer ranges for the same tensor type, which is the type's observed code range. They carry no tensor-specific information.

**The AI reviewer's assessment.** The exposure was limited to parser qualification and did not warrant repeating the experiment. The project owner accepted that assessment.

---

## 3. Results

### 3.1 Primary endpoints, held-out A (frozen candidates, Mt = 64, domain A)

| Format | S_form dev | S_form held-out [95% CI] | Holm p(S > 0) | Candidate | E dev | E held-out [95% CI] | Storage |
|---|---|---|---|---|---|---|---|
| IQ4_XS | +0.0002 | −0.0001 [−0.0013, +0.0012] | 1.00 | R4/ref | 1.0600 | 1.0607 [1.059, 1.062] | 2.575× |
| Q4_K | −0.0002 | +0.0002 [−0.0005, +0.0009] | 1.00 | R4/plain | 2.4691 | 2.4710 [2.467, 2.475] | 2.570× |
| Q5_K | +0.0005 | +0.0005 [−0.0003, +0.0011] | 0.435 | R3k8 | 1.293129 | 1.293037 [1.292958, 1.293128] | 1.142× |
| Q6_K | −0.0006 | +0.0002 [−0.0035, +0.0036] | 1.00 | R3k8 | 1.2608 | 1.2612 [1.261, 1.262] | 1.157× |
| Q8_0 | +0.0004 | −0.0008 [−0.0022, +0.0013] | 1.00 | R3k8 | 9.2541 | 9.2541 [9.253, 9.256] | 1.092× |

**Domain MMVQ:**
- S_form held-out lies in [−0.0074, −0.0001], and every Holm p is 1.00.
- E is 1.061 (IQ4_XS), 2.447 (Q4_K), 1.240 (Q5_K), 1.225 (Q6_K) and 8.877 (Q8_0).
- Storage is 1.121–2.575×.

**Unfrozen candidates.** The unfrozen best candidate equals the frozen one in all 10 format × domain cells.

**Proof flags.** 1,274,880 proof flags across both splits, all true. Coverage is defined in §4.

### 3.2 Development versus held-out (frozen comparison rules)

- **Gate-level contradictions: 0.**
- **Estimate-level discrepancies: 1,** the Q5_K E ratio.
  - The development estimate is 1.293129343. The held-out CI is [1.292958046, 1.293127569], so the development value lies 1.774 × 10⁻⁶ outside it.
  - The CI reflects tile sampling only. It excludes cost-model uncertainty, and it is narrowed by pseudo-replicated byte-identical tensors.
  - With layer clusters (post-hoc), the development value lies inside the t intervals.
  - Not meaningful; reported, not acted on.

### 3.3 Corrected uncertainty (POST-HOC)

Byte-identical copies were counted as independent in the frozen bootstrap:
- 32 Q6_K tensors × 3 files;
- `output.weight` × 4;
- 16 Q5_K tensors × 2.

A re-analysis resamples trained-model layers, with a deduplicated sensitivity estimand alongside.

| Claim | Effect |
|---|---|
| Primary S ≈ 0 | Unchanged. Every corrected Holm p is ≥ 0.145, and every sampled primary-layer mean is within ±0.023. **Descriptive only** (G = 6–7 layers). |
| E: no admission | Unchanged. Every corrected bound or layer mean is ≥ 1.057. |
| MMVQ Q4_K/Q5_K S below zero | **Demoted to descriptive.** For Q4_K the layer-t interval includes 0; G = 6. |
| Census excess "detected" | **Withdrawn as a whole-model claim.** The layer-t interval includes 0 in every format (G = 16–17). |
| S-L1 0/5 | Unchanged |

Tables are in [results/posthoc/supplementary-tables.md](results/posthoc/supplementary-tables.md).

### 3.4 Census

Excess lost_h2 versus C2 (held-out A, domain A):

| Format | Frozen held-out [95% CI] | Layer-unit t interval, dedup (post-hoc) |
|---|---|---|
| IQ4_XS | +0.0046 [+0.0015, +0.0105] | [−0.0015, +0.0107] |
| Q4_K | +0.0048 [+0.0019, +0.0108] | [−0.0009, +0.0105] |
| Q5_K | +0.0121 [+0.0026, +0.0321] | [−0.0084, +0.0326] |
| Q6_K | +0.0227 [+0.0039, +0.0583] | [−0.0190, +0.0663] |
| Q8_0 | +0.0275 [−0.0005, +0.0812] | [−0.0281, +0.0831] |

- The excess concentrates in the first layer: layer 0 in development, layer 1 in held-out.
- **Descriptive, for a subset selected after seeing the data:** layers ≥ 2 show +0.0014 to +0.0037. That is 0.1–0.4% more h = 2 collisions than the histograms imply.
- **`output.weight`** (development) has a large census excess: 1.455 for Q6_K and 5.772 for Q8_0. It does not become schedule savings:

| Tensor | S_form | E (R3k8) | Storage |
|---|---|---|---|
| Q6_K | +0.0012 | 1.2604 | 1.157× |
| Q8_0 | +0.0084 | 9.2574 | 1.092× |

  The reviewer first computed these; [REVIEW.md](REVIEW.md) has the attribution.

**Control checks**
- C2 preserves every row-cell multiset: checks agree to ≤ 1.8 × 10⁻¹⁵.
- C2 per-position z² mean is 0.985–1.002.
- C1 matches its closed forms to ≤ 10⁻⁴.

### 3.5 Secondary endpoint S-L1

| Format | attn_q: layer 0 → 1 | attn_k: layer 0 → 1 | Best layer-1 E / storage |
|---|---|---|---|
| IQ4_XS | 0.358 → 0.166 | 0.313 → 0.156 | 0.86 / 2.01× (k) |
| Q4_K | 0.311 → 0.158 | 0.270 → 0.139 | 2.01 / 2.12× |
| Q5_K | 0.277 → 0.157 | 0.224 → 0.130 | 1.30 / 1.14× |
| Q6_K | 0.326 → **0.207** | 0.224 → 0.154 | 0.95 / 1.16× (q) |
| Q8_0 | 0.261 → 0.099 | 0.1997 → 0.114 | 7.44 / 1.09× |

- **Rule:** both projections ≥ 0.20 in at least 4 of 5 formats. **Result: 0 of 5.**
- Layer 0 would have met the rule in 4 of 5 formats.
- No layer-1 tensor reaches E ≤ 0.67 or storage ≤ 1.00×.
- **Held-out positional z² medians:**
  - layer 1: attn_q 358, attn_k 315, attn_v 31;
  - every role in layers 3–31: 0.86–1.67.

---

## 4. Exactness, proofs and ranges

**Proof coverage (corrected).** The 1,274,880 figure counts **records carrying a proof flag**, not individual proofs:
- 318,720 are real data, and 956,160 are control tiles;
- all are plain- or ref-mode records.

Each flag combines:
- executed coefficient-propagation proofs for **R1, R2h2, R2h4, R2h8 and R4**;
- a node-disjointness proof for **R4**;
- on a seeded ≈ 2% of records, an int8 numeric check for **R4 only**. The count actually run was not recorded.

**R3k.** The 1,912,320 R3k records carry no executed proof.
- R3k is exact by construction ([METHODOLOGY.md §7.2](METHODOLOGY.md)).
- A **post-hoc** check (not part of the frozen experiment) passed every held-out real-data R3k record at Mt = 64, 80,640 of 80,640:
  - the recorded counts were reproduced;
  - the tiles were rebuilt exactly;
  - the int64 evaluation was exact;
  - the largest intermediate was 193,647.

**Ranges.**
- The largest intermediate in any mode is ≤ 1,568,768, which is below 2²¹, so int32 and exact-f32 evaluation are valid.
- The often-quoted 32·128·128 = 524,288 bounds only the final dot product, plus plain-mode and R3k intermediates.

## 5. R3 dictionary statistics

**S_form excludes R3k.** Separately, from the frozen aggregates at Mt = 64:

| Class | D real | D C2 / C1 | Reading |
|---|---|---|---|
| R3k8 | 63.996–64.000 (Mt = 64) | C2 64.000 | Almost every segment pattern is distinct (at most 0.004 shared per position of 64), so it shares essentially nothing |
| R3k4 | 63.93–64.00 | 63.93–64.00 | Essentially no sharing |
| R3k2 | 54.17–63.93 | C2 54.23–63.93 | Real has at most 0.09 fewer distinct patterns than C2 |

- There is no R3 structure beyond the histograms.
- The frozen R3k8 candidates are dense evaluations with dictionary overhead. That is why their E is ≥ 1.22 and their storage ≥ 1.09×.

## 6. Mathematical elimination versus modelled screening

| Kind | Results |
|---|---|
| **Mathematical,** given the stated class definitions | Q8_0 decode for the row-private-combine classes: at least K − 1 ≈ 28 adds against 8 dot4 instructions. The prefill matrix-form bound: at least about 7× the dense MACs. The prefill c-free rule, given the lane-op count model. Storage above native for every tested class and encoding. |
| **Model-dependent** | Every other decode rejection (T2 model, realistic set). Under the optimistic set, IQ4_XS R4 passes the computational threshold. |

**What would reverse the disposition.** It would take a lossless encoding at or below native size combined with a realistic compute win.
- No tested class gets below 1.044× native.
- Every realistic E at Mt = 64 is ≥ 1.06.
- T2 also omits global-memory traffic, which would penalize larger representations in bandwidth-bound decode. That is a modelling argument, not a measurement.

## 7. Implications

- **For grouped or cross-row reuse on GGUF block formats:** the histogram already explains essentially all reuse available at the tested tile sizes. The real weights' ordering adds almost nothing outside the first layers' attention projections.
- **For future work:** a positive result would need structure that is broad (beyond layers 0–1), lossless at or below native bits, and measured on hardware. A1 found none of these.
- **Prior art:** the R2/R4 classes are applications of known ideas, namely Mailman and UCNN-style cross-row reuse, Tapson's grouped accumulation and common-subexpression elimination. A1 measured how much of that idea survives on real GGUF weights. See [ATTRIBUTION.md](ATTRIBUTION.md).

See [LIMITATIONS.md](LIMITATIONS.md) for the full limitations.
