# Errata

This page lists every substantive correction made to Project Antiquarian A1's claims after its original final report.

**How the corrections were made**
- They came in three revisions, after an independent AI review (see [REVIEW.md](REVIEW.md)):
  - **r1:** the response to the final review;
  - **r1.1:** wording, attribution and reproduction fixes after the re-review;
  - **r1.2 (P1–P4):** precision corrections found while this public record was verified and qualified.
- The original report, the frozen protocol and the raw results were not edited; corrections were recorded separately.
- The public [REPORT.md](REPORT.md) incorporates all of them.

**Effect on the dispositions:** no correction changed them. The scientific disposition is NEGATIVE within the tested scope, and the engineering disposition is CLOSED.

## Blocking corrections (r1)

### E1. Held-out blindness

**Originally claimed**
- "Frozen before any held-out tensor data was parsed."
- "Layer 1 … was never parsed."

**Correction.** Parser qualification (Gate 0) decoded rows 0–63 of every block-quantized tensor in all five files before the freeze. That included all 560 held-out tensors and layer 1. It retained decode-check flags and coefficient ranges.
- The retained odd-layer ranges equal the even-layer ranges for the same type, which is the type's observed code range (r1.1 wording, W1). They carry no tensor-specific information.
- No reuse statistic and no candidate selection touched held-out data before the freeze.

**Corrected claim:** blind to every reuse statistic and to candidate selection, but **not** blind at the data-access level. The reviewer judged that the exposure did not warrant a re-run.

**Reproduction command.** The README of the time omitted `--rows 64`. The command actually used was:

```
gate0_parser.py <file> --rows 64 --all-tensors
```

### E2. "No candidate passes, even with optimistic modelling"

**Correction.** This was false for decode economics. Under the optimistic set, divided by the low baseline:
- IQ4_XS R4/ref is **0.6381 (dev) and 0.6385 (held-out)**;
- R4/plain is **0.6622 and 0.6626**.

Both **satisfy the ≤ 0.67 computational threshold.**
- IQ4_XS is rejected by storage (≥ 1.147× for every class) and by the realistic set (1.060).
- Q5_K R4/plain also beats the baseline under optimistic costs (0.969), but stays above 0.67.
- The prefill rejection is unaffected.

## Required corrections (r1)

**E3. Proof coverage.** "0 failures in 1,274,880 proofs" is corrected to **1,274,880 proof flags**: 318,720 on real data and 956,160 on controls.
- Each flag combines coefficient-propagation proofs for R1, R2h and R4 with a node-disjointness proof for R4.
- An R4-only numeric check ran on about 2% of records; the count actually run was not recorded.
- The 1,912,320 R3k records had **no executed proof**. A correctness argument was added, plus a post-hoc executed check: 80,640 of 80,640 held-out records pass.

**E4. Minimum storage.**
- "1.09×" is corrected to **1.044×** overall (Q8_0, MMVQ, R2h8).
- In domain A it is **1.074×** at the gate tile size, and 1.070× across all tile sizes.
- Nothing stores at or below native size.

**E5. Arithmetic bound.**
- "|sum| ≤ 32·128·128" bounds only the final dot product. The project's prefill notes had wrongly applied it to every intermediate.
- In ref mode, intermediates reach up to **1,568,768** (Q8_0), which is still below 2²¹, so the int32 and exact-f32 claims hold.
- The derivation is in [METHODOLOGY.md §7.1](METHODOLOGY.md).

**E6. Cluster counts and pseudo-replication.**
- "6–12 clusters" is corrected to **6–16** (census 16–40).
- Byte-identical tensor copies had been counted as independent:
  - 32 Q6_K × 3;
  - `output.weight` × 4;
  - 16 Q5_K × 2.
- A post-hoc layer-unit re-analysis was added. With 6–7 units, schedule-level inference is descriptive only.

**E7. S_form excludes R3k.** The "structure beyond histograms" claim covers R1, R2h and R4 only.
- R3k dictionary statistics were added: at Mt = 64, R3k8 has D ≈ Mt = 64 for real and control data alike, so it shares essentially nothing (see P2 for the exact values).

**E8. `output.weight` schedule metrics.** These were previously unreported. They are S_form +0.0012 (Q6_K) and +0.0084 (Q8_0), with E 1.26 and 9.26. The large census excess does not become schedule savings. The reviewer was first to compute these.

**E9. The Q5_K held-out discrepancy.** It is now reported to full precision:
- the development value is 1.293129343;
- the held-out CI is [1.292958046, 1.293127569];
- so the development value lies 1.774 × 10⁻⁶ outside it.

It is not meaningful. The CI reflects tile sampling only, and it was narrowed by pseudo-replicated byte-identical tensors.

**E10. Demoted and withdrawn secondary claims.**
- **Withdrawn:** "MMVQ Q4_K/Q5_K S entirely below zero" is demoted to descriptive. For Q4_K, the layer-unit interval includes 0.
- **Withdrawn:** "small census effects were detected" is withdrawn as a whole-model claim. The layer-unit t intervals include 0 in every format.

**E11. Layer-0 range.** "0.20–0.36" is corrected to **0.1997–0.358**. Layer 0 would have met the S-L1 rule in 4 of 5 formats, not 5 of 5.

**E12. Resource-accounting gaps and the thermal-monitoring lapse** were restated unchanged. See [RESOURCES.md](RESOURCES.md).

## Corrections found during publication verification and qualification (r1.2: P1–P4)

**P1. Scope of "every 95% CI within ±0.012."** The r1 report stated, without naming a split, that every frozen S_form 95% CI lies within ±0.012. The published verifier found that this holds for **held-out A only**. Development reaches ±0.016: development MMVQ Q5_K is [−0.0155, +0.0091]. This record states both. No conclusion changes: the practical threshold is 0.20.

**P2. R3k8 dictionary size.** The r1 report and the review both stated "D = 64.00 = Mt; every 8-wide segment is distinct", which was rounded. The exact means at Mt = 64 are 63.996–64.000 for real data and 64.000 for C2. A very few repeated patterns occur, at most 0.004 per position, so R3k8 shares *essentially* nothing rather than nothing. No conclusion changes.

**P3. Temperature.** The r1 report, and the earlier version of this record, said that because results are bit-exact integer counts, temperature "cannot" bias them. That categorical claim is withdrawn. The narrower observation is:
- **no evidence of temperature-related computational corruption was observed**;
- the held-out census values were independently recomputed by the control check (≤ 1.8 × 10⁻¹⁵);
- every schedule proof flag passed;
- held-out A agreed with development;
- the post-hoc reruns were byte-identical.

The thermal-monitoring lapse is unchanged.

**P4. Scope of "every layer mean within ±0.023".** This covers the **sampled primary schedule layers** only:
- development: 2, 8, 14, 16, 22, 24 and `output.weight`;
- held-out: 3, 7, 13, 15, 23, 25.

Layers 0 and 1 were outside that sample, and their localized structure (S_form up to 0.358) is reported separately.

## Wording corrections (r1.1)

**W1. "Full code range."** For Q8_0 the observed range is [−127, 127], not the representable [−128, 127]. The corrected wording is "the same range as the even layers, which is the type's observed code range".

**W2. R3k8 E.** "E is at least 1.09" mislabelled the storage figure. The frozen R3k8 candidates have **E ≥ 1.225** and **storage ≥ 1.092×**.

**W3. What the reviewer verified for prefill.** The reviewer reviewed the prefill decision logic, and rechecked the flags and break-even values in the result files. The reviewer **did not re-derive** the prefill counts.

**W4. The reliability rule.** "Fixed before the numbers were computed" is the author's statement and cannot be verified. The rule can only demote inference.

**W5. Reproduction instructions.** Checking out the freeze commit in the live tree detaches its HEAD. Use a separate clone or worktree instead; see [REPRODUCE.md](REPRODUCE.md).

**A1. Attribution.** Contributor roles are stated explicitly. "Independent review" means review by an AI reviewer, not human peer review. See [ATTRIBUTION.md](ATTRIBUTION.md).
