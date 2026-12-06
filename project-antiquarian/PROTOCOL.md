# A1 Protocol (development draft; frozen before any held-out payload is parsed)

> **Public copy.** Sanitized derivative of the frozen protocol (host name and the name of a local scanning tool removed; original digest in `source-inventory.tsv`). Its statements about held-out blindness and proof coverage are corrected in [ERRATA.md](ERRATA.md) (E1, E3, E5); the text below is otherwise as frozen. Paths such as `src/` refer to `code/src/`.

Host: a shared Linux CPU workstation (CPU only). Owner decisions D1–D6 and the review corrections apply.

## 1. Pinned sources

| Item | Pin |
|---|---|
| llama.cpp sources (read only, never built) | ggml-org/llama.cpp @ 7258196bf3df9cd7d78e8a00111f5412cf8c55da (2026-12-05) |
| gguf-py oracle (constants, lazy, quants, gguf_reader; package `__init__` not executed) | same commit, MIT; passed a local static scan |
| AMD RDNA4 ISA reference guide (7 Apr 2025) | sha256 96dc97df…e25e0c |
| Weights | Repository revisions and file SHA-256 in `manifests/acquisition.json` and `manifests/staged.jsonl` |

A local static scan of the llama.cpp C/CUDA sources reported partial coverage (58%) and no blocking findings. They are only read, never compiled or executed.

## 2. Numerical contract (four separate levels)

1. **Exact decoded integer coefficients.**
   - Q8_0: int8 code −128..127, all representable. The upstream quantizer produces −127..127.
   - Q4_K: 0..15. Q5_K: 0..31. These are the affine codes; w = d·sc·q − dmin·m.
   - Q6_K: idx − 32, giving −32..31.
   - IQ4_XS: `kvalues_iq4nl[idx]`, 16 non-linear int8 levels from −127 to 113.
   - Proven by bitwise repack of the raw fields, an independent oracle decode, and synthetic fixtures.
2. **Exact integer dot product.** Σ_j c_j·x̂_j with x̂ int8.
   - The fixtures include −128, even though `quantize_q8_1` produces only −127..127.
   - |sum| ≤ 32·128·128 < 2^31.
   - Every schedule is proven by exact coefficient propagation. A 2% subsample is also evaluated on extreme and random int8 vectors, checking int64 against the int32 range.
3. **Floating-point scale and offset application.** Not part of any integer schedule. Each backend applies it in its own order:
   - **MMVQ** (vecdotq.cuh):
     - Q4_K and Q5_K: `sumf_d += d8[i]*(dot1*sc[i])` and `sumf_m += d8[i]*(dot2*m[i])`. Here dot2 is the activation sum, recomputed in each row with dp4a against 0x01010101. The stored Q8_1 sum is **not** used.
     - Q6_K: the −32 offset is applied with dp4a against 0xE0E0E0E0, inside each row.
     - The integer partials are converted to float every **8 columns** for Q4_K, Q5_K, Q6_K and Q8_0, and every **32 columns** for IQ4_XS.
   - **MMQ** (vec_dot_*_impl_mmq): Q4_K and Q5_K consume the stored Q8_1 `ds.y`. That value is `half(d·sum)`: scaled and rounded to fp16, not an exact integer sum. The integer partials span 32 columns.
4. **Bitwise equivalence to a backend's reduction order.** This holds only if a representation reproduces that backend's integer partials **at the backend's conversion granularity**, and then the same float expression order.
   - **Domain "MMVQ"** analyses cells of B = 8 (IQ4_XS: 32). Any exact schedule in this domain can be bit-identical to MMVQ.
   - **Domain "A"** analyses cells of B = 32 (Q6_K: 16, its scale sub-block). Results there are exact in integers and match MMQ's integer granularity. They are **not** bit-identical to MMVQ, and no such claim is made.

Dispatch, from the pinned source:
- On RDNA4, `ggml_cuda_should_use_mmq` returns true for every batch size.
- MMVQ is used for small batches.
- `ggml_cuda_dp4a` maps to `__builtin_amdgcn_sudot4(true, a, true, b, c, false)`, which is V_DOT4_I32_IU8.
- MMVQ on RDNA4 runs 1–2 rows per block when ncols_dst = 1. The present kernel therefore has **no cross-row sharing scope**, and any reuse kernel would need different tiling.

## 3. Representations (exact definitions in src/reuse.py)

**Factoring modes**
- *plain*: ordinary grouped accumulation. The targets are the non-zero code groups; there is no T term.
- *ref*: reference-coefficient factoring. c* is the most frequent value, with ties going to 0 and then to the smallest |v|. Then y = c*·T + Σ_{v≠c*}(v−c*)·σ(S_v).
  - Redundant-bin elimination is the dropped c* group.
  - T is formed once per tile-cell (B−1 adds) and charged to the representation.

**Formation schedules** (add-only, unweighted activation subset sums)
- R1: no sharing.
- R2h: complete-group h-tuple classes over consecutive h-row groups, with h ∈ {2, 4, 8}. Costs are recomputed under each factoring mode, never by the closed form alone.
- R4: greedy Paar pair extraction, best of one deterministic run and two runs with random tie-breaking.
- "best" = min{R1, R2h, R4}. The difference between R4 and R2 is reported; R4 is not required to beat R2.

**Combine stage.** Each row needs k_r terms. Counts are kept as adds, multiplies (|coefficient| ∉ {1, powers of two}) and shifts. The number of distinct non-zero coefficients is **not** used as a multiplication lower bound.

**R3k: observed segment dictionary**
- k ∈ {2, 4, 8}. There are ⌊B/k⌋ segments plus a remainder segment of width B mod k.
- Production is direct: nnz−1 adds and the non-trivial multiplies, per distinct non-zero pattern.
- Each row's first entry initializes its accumulator, so consumption is (non-zero segments − 1) adds.
- Storage: fixed-width indices per position, padded to whole bytes per row-cell, plus the dictionary and a 16-bit header per position.

**Storage**
- R1sorted (UCNN-style permutation plus transition bits), R2h (class ids plus tuples), R4 (SLP operands plus per-row coefficient and node lists) and R3k.
- Each adds the native metadata bits per weight (scales and mins kept verbatim).
- Compared with native bits per weight and with the measured code entropy.

## 4. Controls

| Control | Construction |
|---|---|
| C1 | i.i.d. uniform index over the representable alphabet |
| C2 | Independent uniform permutation of each row's codes within each analysis cell. Histograms, scales and mins are preserved |
| real | Native stored order |

Census: 8 C2 seeds and 2 C1 seeds. Schedules: 2 C2 seeds and 1 C1 seed.

Validated against analytic values: C1 E[distinct], C1 E[B−|O_h|], and the exact C2 expectation of pair support.

**Invariants tested.** Only invariants that follow from the algorithms are tested:
- tuple statistics are invariant to a common column permutation within a cell;
- full-matrix row-cell statistics are invariant to row permutation.

R3 and tile metrics are not assumed invariant.

## 5. Sampling

| Stage | Development scope |
|---|---|
| Census | Every cell of every even-numbered layer, 7 roles plus output, for all 5 files |
| Schedules | Stratified 2 even-numbered layers per depth third: [2, 8, 14, 16, 22, 24] (seed 20261205). 8 cells × 8 tiles per tensor (seed crc32(tensor name)); Mt ∈ {8, 32, 64, 128, 256} in domain A, 64 in domain MMVQ |
| Held-out A | Census: every cell of all 16 odd-numbered layers, 7 roles, 5 files (no output; see F3). Schedules: odd layers [3, 7, 13, 15, 23, 25] with the same procedure |
| Held-out B and C | All layers in the census; 6 stratified layers for schedules |

## 6. Hypotheses and gates (revised per owner review)

The two hypotheses are reported independently; neither depends on the other succeeding.
- **S:** real ordering contains more reusable structure than C2.
- **E:** a concrete representation's economics are favourable against the strongest applicable existing implementation.

**Gate 0.** All parser, oracle, proof and control-analytic checks must pass. Invalid apparatus counts as "not measurable".

**Gate 1.** A representation class is eliminated only by a defensible lower bound against its own economic criterion. T2 instruction estimates are screening evidence, not impossibility proofs.

**Gate 2 (S).**
- Practical threshold: S_form ≥ 0.20, meaning the best formation under real data needs at least 20% fewer adds than under C2.
- **Definition of S_form** (stated explicitly at the freeze; it is the quantity `aggregate.py` computed for every development result):
  - **Unit.** A tile-cell is Mt consecutive rows × one analysis cell of B columns. Mode is ref.
  - **F_real** = additions of the best valid formation schedule, the minimum over R1, R2h (h = 2, 4, 8) and R4, on the real codes.
  - **F_C2** = the mean of the same quantity over the C2 seeds of that tile-cell.
  - **S_form = (F_C2 − F_real) / F_C2.** The denominator is F_C2, the control's formation additions, which is > 0. S_form is a **fractional** saving of **formation additions only**.
  - **Aggregation.** Each tensor gets the mean of its tile-cell values (a mean of ratios). Tensors are combined with M·N weights. Uncertainty comes from a bootstrap over (file, layer) clusters.
  - **Not the same as absolute savings.**
    - Absolute savings are ΔF = (F_C2 − F_real)/Mt additions per row-cell.
    - Formation is only part of the work. S_total = (Tot_C2 − Tot_real)/Tot_C2, with Tot = formation + combine adds + multiplies per row-cell.
    - Both are reported alongside S_form. A large fractional saving on a small F_C2 can be a small absolute saving.
- Evaluated on a paired per-tile-cell basis, with a layer-cluster bootstrap 95% CI.
- The three-standard-deviation comparison is descriptive only.
- The searched choices (h, mode, Mt, schedule) are reported in full. The primary S claim is fixed in advance at Mt = 64, best schedule, ref mode, domain A, with Holm correction across the 5 formats.

**Gate 3 (E), decode.** Primary endpoint per format:
  ratio = realistic T2 of the frozen best representation at Mt = 64 / min(B1_source, B2_realistic).

Strong admission targets:
- the upper 95% CI of the ratio is ≤ 0.67;
- storage is ≤ 1.00× native bits per weight;
- every proof is exact.

Diagnostic only: scalar reduction ≥ 2×.

**Correlated formats.** The five formats of one trained model are correlated observations of the same weights, not independent model replications. Agreement across formats within one model is consistency, not replication. Holm correction across formats controls multiplicity; it does not create independence.

Broad generalization needs replication in ≥ 2 held-out families and ≥ 2 formats, with a held-out effect ≥ 80% of the development effect. A single-format result may support a narrow A2 proposal only.

The ratio against B1plus is also reported, so that the trivial shared whole-cell sum is not credited to structure.

Prefill (MMQ + WMMA) candidates are reported separately.

## 7. Frozen parameters (filled at freeze from development results only)

Frozen on 2026-12-05 after development analysis, before any held-out tensor data was parsed. Nothing in this section was changed in response to held-out data.

**Admission thresholds (unchanged from section 6 and the owner review)**
- S practical threshold: S_form_C2 ≥ 0.20.
- S tests: one-sided layer-cluster bootstrap p for H0: S ≤ 0 and H0: S ≤ 0.20, Holm across the 5 formats, α = 0.05.
- Primary S cell: best schedule, ref mode, Mt = 64, domain A.
- E decode admission:
  - the one-sided upper 95% bootstrap bound of T2_realistic(frozen candidate) / min(B1_source, B2_realistic) at Mt = 64 is ≤ 0.67;
  - storage is ≤ 1.00× native bits per weight;
  - there are 0 proof failures.
- Generalization: ≥ 2 held-out families × ≥ 2 formats with ≥ 80% retention. This does not apply to held-out A, which is the same family.

**Candidate selection rule (unchanged).** Per format, the representation with the lowest mean realistic T2 at Mt = 64 among {R1, R2h2, R2h4, R2h8, R4} × {plain, ref} and {R3k2, R3k4, R3k8}.

**Frozen candidates** (from development; `prereg/frozen-candidates-A.json`, `prereg/frozen-candidates-MMVQ.json`)

| Format | Domain A (primary) | Domain MMVQ (secondary) |
|---|---|---|
| IQ4_XS | R4/ref | R4/ref |
| Q4_K | R4/plain | R3k8 |
| Q5_K | R3k8 | R3k8 |
| Q6_K | R3k8 | R3k8 |
| Q8_0 | R3k8 | R3k8 |

**Frozen configuration**
- Census: 8 C2 seeds and 2 C1 seeds. h ∈ {2, 4, 8}. 16 support tiles at Mt = 64. rows_per_chunk = 512. Seed crc32(tensor) mod 1000.
- Schedules:
  - Domain A: Mt ∈ {8, 32, 64, 128, 256}. Domain MMVQ: Mt = 64.
  - 8 cells × 8 tiles. 2 C2 seeds and 1 C1 seed.
  - R4 takes the best of 1 deterministic run and 2 random runs.
  - Numeric checks on 2% of cells. Seed crc32(tensor) mod 100000.
- Cost model: `costmodel.py` as committed, with B1_SOURCE, B1 low = 0.7×, B2 g = 4, and PARAMS {optimistic, realistic}.
- Bootstrap: 2000 resamples of (file, layer) clusters, seed 0.

**Development results preserved (domain A, Mt = 64; full files in `results/dev/`)**

| Format | S_form_C2 [95% CI] | Holm p (S > 0) | Frozen candidate | E ratio (upper one-sided 95%) | Storage × native |
|---|---|---|---|---|---|
| IQ4_XS | +0.000 [−0.000, +0.001] | 0.99 | R4/ref | 1.06 (1.06) | 2.57 |
| Q4_K | −0.000 [−0.001, +0.000] | 1.00 | R4/plain | 2.47 (2.47) | 2.57 |
| Q5_K | +0.000 [−0.000, +0.001] | 0.24 | R3k8 | 1.29 (1.29) | 1.14 |
| Q6_K | −0.001 [−0.003, +0.001] | 1.00 | R3k8 | 1.26 (1.26) | 1.16 |
| Q8_0 | +0.000 [−0.001, +0.003] | 1.00 | R3k8 | 9.25 (9.26) | 1.09 |

- **Absolute formation additions per row-cell (same cell, real vs C2):**

| Format | F_real | F_C2 | ΔF | S_total |
|---|---|---|---|---|
| IQ4_XS | 8.66 | 8.66 | +0.002 | +0.0001 |
| Q4_K | 8.63 | 8.63 | −0.001 | −0.0000 |
| Q5_K | 6.27 | 6.28 | +0.004 | +0.0001 |
| Q6_K | 0.72 | 0.72 | +0.000 | +0.0000 |
| Q8_0 | 1.28 | 1.28 | +0.001 | +0.0000 |

  Every S_total 95% CI lies within ±0.0002.
- Proofs: 535,040 in domain A and 110,080 in domain MMVQ, with 0 failures.
- No format meets any S or E admission criterion.
- Disposition: provisionally NEGATIVE within the tested scope (owner, 2026-12-05).

## 8. Methodological corrections and additions made before the freeze

None of these changes an admission threshold, a candidate-selection rule or any development result. The original outputs are preserved unchanged in `results/dev/`.

**Before the development runs (apparatus qualification on synthetic fixtures and the pilot)**
- P1: `rep_cost` divided shared costs by Mt twice. It now takes tile totals and returns cost per row-cell.
- P2: seeds used Python `hash()`, which is randomized per process. They now use crc32.
- P3: R4 pair counts are updated incrementally. Results are identical to recomputing them in full.
- P4: the Gate 0 corruption control now picks the first row that has two distinct codes. A row of identical codes made the swap a no-op.
- P5: the census uses `census_chunked` and `tuple_stats_fast`. Re-running a stored tensor reproduced its record exactly (but see F2).

**At the development disposition (owner instructions of 2026-12-05)**

**F1: census control check.**
- **Original:** `analytic_c2_support_mean` was a whole-tensor expectation, compared against the empirical support over 16 sampled tiles. The two differ by tile-sampling error: 1.2–2.0 × 10⁻³ relative on average, and up to 4.2% on `blk.0.attn_q` in every development file. That comparison is preserved unchanged in the census records and in `C2_support_minus_analytic_maxabs`.
- **Correction:** `census_chunked` adds `analytic_c2_support_sampled`, the closed form on the same sampled tiles. The pair mean of a row-cell is a function of its value multiset, so:
  - for the real data the two must agree to rounding (this validates the support computation);
  - for every C2 seed they must equal the real data's value (this validates that C2 preserves the multisets).
- **Development data:** checked without re-running the census by `census_c2_check.py`. It rebuilds the census's tiles and its C2/C1 draws exactly, and adds a per-position uniformity test of C2 (z per within-cell pair position; mean z² ≈ 1 under a uniform shuffle).
- **Results:** in `results/dev/census-c2check-summary.json`.

**F2: optimized census equivalence across every supported format.**
- `verify_census_equiv.py` covers 24 development tensors × 2 domains: all 9 (file, format) combinations, including Q5_K and Q6_K inside mixed files, and the smallest, a 4096-row and the largest tensor of each.
- Checks:
  - `tuple_stats_fast` equals `tuple_stats` element-wise (h = 2, 4, 8; real, C2 and C1 inputs);
  - real-data records equal the original `census()` at rows_per_chunk 512 and 128;
  - control records equal `census()` applied to the exact control matrix `census_chunked` drew.
- **Result:** 48/48 pass, with largest relative difference 9.8 × 10⁻¹⁶ (float summation order).
- P5's earlier claim of identity covered real data only. Controls are equal in distribution to `census()` and, as F2 shows, identical draw for draw once the per-block generator sequence is reproduced.

**F3: held-out A excludes `output.weight`.** It belongs to no layer and was analysed in development. Held-out A now has 560 census tensors (16 odd layers × 7 roles × 5 files) and 210 schedule tensors.

**F4: resource accounting.**
- Records now carry measured per-job CPU time: `cpu_seconds`, `job_cpu_seconds` (`time.process_time`).
- Each run prints its campaign wall time.
- Pool workers are forkserver children, so the parent's RUSAGE_CHILDREN does not include them. The 30 s CPU figure printed by the F2 run is therefore wrong and is not used.
- For development, CPU time was **not** measured. Two quantities are available, and neither is a CPU-time measurement:
  - summed per-tensor elapsed time: 6.21 h for the census and 9.9 h for the schedules. These jobs are single-process, so each sum is an upper bound on their CPU time;
  - campaign wall time: 2026-12-05 17:20:37–20:11:31.
- The census summary field formerly labelled `cpu_seconds` is renamed `elapsed_seconds_summed`.

**F5: prefill economics.** `prefill.py` adds a count model at MMQ granularity. It is an analysis of the development aggregates, not a measurement. See `results/dev/prefill.json` and the final report.

**F6: held-out comparison rules.** `compare.py` fixes the comparison before any held-out data is parsed:
- a gate-level contradiction is any gate decision that differs;
- an estimate-level discrepancy is a held-out 95% CI that excludes the development estimate.

Both are reported, and neither triggers re-tuning.

**F7: exploratory finding, layer-0 attention (post hoc, development data).**
- **What the corrected check showed** (F1, per-position test): the real data's within-cell pair support is strongly position-dependent in layer-0 `attn_q` (mean z² 400–660) and `attn_k` (≈ 420), in every file. Elsewhere the median z² is 1.0–1.2. These are the same row-heterogeneous tensors that produced the original tile-sampling mismatch.
- **Coverage gap:** the stratified development schedule layers do not include layer 0.
- **Follow-up:** `layer_sched.py dev 0` ran the frozen schedule configuration on dev layer 0 (35 tensors), and `role_s.py` analysed it. S_form_C2 at Mt = 64 (ref, best schedule):

| Format | `attn_q` | `attn_k` |
|---|---|---|
| IQ4_XS | 0.358 | 0.313 |
| Q4_K | 0.311 | 0.270 |
| Q5_K | 0.277 | 0.224 |
| Q6_K | 0.326 | 0.224 |
| Q8_0 | 0.261 | 0.200 (0.1997) |

- **In absolute terms** (`role_s.py`):
  - the saving is ΔF = 0.18–1.53 formation additions per row-cell, out of F_C2 = 0.56–5.34;
  - total operations fall by S_total = 1.5–7.0%.
- Tile-cell CIs are about ±0.02. They are descriptive only: they ignore within-tensor dependence, and the five files are correlated quantizations of one trained model.
- Every other layer-0 role lies in [−0.015, +0.028].
- **E on these tensors (point estimates):**
  - frozen-candidate ratios 0.66–7.60;
  - storage 1.09–1.84× native, so none meets storage ≤ 1.00;
  - the lowest ratios are IQ4_XS `attn_q` R4/ref at 0.66 (storage 1.48×) and Q6_K `attn_q` R3k8 at 0.68 (1.11×). Most of the Q6_K R3 gain is zero-skipping, which is a histogram property.
- **Share of the model:** layer-0 `attn_q` and `attn_k` hold ≈ 21M of ≈ 7.25B parameters (≈ 0.3%).
- **Status:**
  - This is an exploratory, development-only observation, made after the development analysis.
  - It changes no threshold, frozen candidate or primary endpoint.
  - It qualifies the S conclusion: the primary null holds for the sampled layers and **does not** establish that no structure exists.

## 9. Held-out A procedure (frozen)

Runs only after the owner authorizes the freeze commit. `prereg/FROZEN` then records that commit, and the split guard requires it.

1. **Census:**
   ```
   run.py census heldout-A heldout-A-census.jsonl
   census_summary.py heldout-A-census.jsonl ...
   census_c2_check.py
   ```
2. **Schedules:**
   ```
   run.py sched heldout-A heldout-A-sched.jsonl
   ```
   Layers [3, 7, 13, 15, 23, 25].
3. **Aggregation and gates:**
   ```
   aggregate.py ... --domain A
   aggregate.py ... --domain MMVQ
   gates.py ... --use-frozen prereg/frozen-candidates-{A,MMVQ}.json
   prefill.py
   ```
4. **Comparison:** `compare.py` between development and held-out A.
4b. **Secondary endpoint S-L1** (prospectively specified at the freeze; retained by the owner on 2026-12-05). It is an **adjacent-layer transfer test** of the exploratory layer-0 finding: does the effect carry over to the next layer of the **same trained model**? It is **not** an independent replication, because it uses the same model, and the five formats are correlated quantizations of it.
    - **Data:** held-out A layer 1, which is odd-numbered and was never parsed.
    - **Run:**
      ```
      layer_sched.py heldout-A 1 heldout-A-L1-sched.jsonl
      role_s.py heldout-A-L1-sched.jsonl heldout-A-L1-role-s.json
      ```
    - **Rule, fixed now:** "transferred" iff S_form_C2 (Mt = 64, ref, best schedule) ≥ 0.20 for both `attn_q` and `attn_k` in ≥ 4 of the 5 formats.
    - **Descriptive alongside:**
      - absolute ΔF and S_total;
      - E and storage for those tensors;
      - the held-out census per-position z² by layer and role (`census_c2_check.py`).
    - **What a positive result would mean:** structure confined to the early-layer query/key projections, which hold ≲ 1% of parameters. By itself it is not an admission of any format.
5. **Reporting:**
   - Everything is reported whatever the outcome.
   - A contradiction is reported, never tuned away.
   - The unfrozen best held-out candidate is shown for information only.
6. **Shared-host policy applies.**
   - 4 census workers and 6 schedule workers at nice 10, capped by `work/MAX_WORKERS`.
   - All timings are contended and are not isolated performance results.

