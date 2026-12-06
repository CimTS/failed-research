# Limitations

## Experimental scope

1. **One trained model.**
   - All evidence comes from Mistral-7B-Instruct-v0.3. Its five GGUF quantizations are correlated observations of one set of weights, and some tensors are byte-identical across files.
   - Held-out A is the same model's odd layers, so it tests transfer within the model only.
   - The planned held-out B and C splits (OLMo-2, Granite, Qwen2.5-7B) were **not run**. Cross-model generalization is untested.
2. **Formats.** Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS, as produced by one public quantizer. Other GGUF types, quantizers and importance-matrix settings were not examined.
3. **Representation space.**
   - Tested: R1, R2h (h = 2, 4, 8), greedy R4 (Paar) and R3k (k = 2, 4, 8), in plain and ref modes, on tiles of Mt = 8–256 rows inside one scale block.
   - Not tested:
     - optimal (non-greedy) common-subexpression elimination;
     - cross-tile, cross-block or cross-tensor dictionaries;
     - lossy or approximate reuse;
     - other storage encodings.
   - The R4 lower bound (distinct targets) is weak.
4. **The primary S endpoint excludes R3k.** R3k is described separately: it shows no structure beyond the histograms.
5. **Localized structure.** Layers 0–1 attention q/k hold real, localized structure. Whether a layer-specific scheme could use it was outside the frozen question.

## Architectural and economic

6. **The GPU economics are modelled, not measured.**
   - T2 is an instruction-count model. The RDNA4 ISA guide states no per-instruction rates.
   - Latency, occupancy, LDS bank conflicts, global-memory traffic and the float epilogue are not modelled.
   - The existing-kernel baseline is derived from source expressions, with a [0.7×, 1.0×] range for source-to-ISA uncertainty.
   - **No GPU was used.**
7. **The decode conclusion depends on the parameter set.**
   - Under the optimistic set, IQ4_XS R4 meets the ≤ 0.67 computational threshold. It is rejected by storage and by the realistic set.
   - Ignoring memory traffic favours the candidates. It is a modelling omission, not a measured effect.
8. **Prefill.**
   - The WMMA issue cost c is unknown.
   - The all-c rejection rests on the lane-op count model, on treating VOPD dual issue optimistically, and on bootstrap-low candidate costs.
   - The thinnest margin is about 10% (c\* ≈ 35.1 against 32).
9. **Scope of the bounds.**
   - The Q8_0 analytic lower bound holds only for the row-private-combine classes and their arithmetic assumptions.
   - Every other decode rejection is modelled screening, not impossibility.

## Statistical

10. **Few independent units.**
    - The frozen bootstrap resamples (file, layer) clusters: 6–16 for the schedule endpoints and 16–40 for the census. These counted byte-identical copies as independent:
      - 32 Q6_K tensors × 3 files;
      - `output.weight` × 4;
      - 16 Q5_K tensors × 2.
    - With the trained-model layer as the unit, the schedule endpoints have only 6–7 units, so their corrected inference is **descriptive only**. The negative conclusion rests on effect magnitudes, not on p-values.
11. **The uncertainty model.**
    - S_form is a mean of tile-cell ratios.
    - The E confidence intervals reflect tile sampling only, not cost-model uncertainty, which is bracketed separately.
    - A percentile bootstrap is unreliable with few or skewed clusters.
12. **Post-hoc analyses.**
    - The layer-unit re-analysis, the deduplicated estimand, the "layers ≥ 2" census subset and the R3k executed check were all done after the held-out results and the review.
    - The reliability rule (G ≥ 10) is stated by the author as chosen before the corrected intervals were computed. That ordering is not independently verifiable, and the rule can only demote claims.
13. **Multiplicity and pooling.** Holm correction across the five formats controls multiplicity, not dependence. Formats were never pooled.

## Evidentiary

14. **Held-out data access.**
    - Parser qualification (Gate 0) decoded rows 0–63 of every held-out tensor, including layer 1, before the freeze. It retained decode-check flags and coefficient ranges.
    - No reuse statistic or candidate selection used held-out data before the freeze.
15. **Proof coverage.**
    - Executed proofs cover R1, R2h and R4. The int8 numeric check covers R4 only, and how many of those checks ran was not recorded.
    - R3k had no executed proof in the frozen run. Its exactness rests on its construction, plus a post-hoc held-out check.
    - The proofs do not cross-check the counted additions against the schedules; that agreement holds by construction.
16. **Order of events.**
    - The order (development, freeze, held-out, review) is documented by file times, a freeze marker, run logs, raw-output hashes and a local git history.
    - The held-out results were committed to that history only at archival closure. Before that point, the order is consistent but not tamper-evident.
    - The private git history is not published.
17. **Unpublished raw outputs.**
    - The raw per-tile schedule records (about 2.5 GB) are not published. They are identified by SHA-256 in [evidence/raw-outputs.SHA256SUMS](evidence/raw-outputs.SHA256SUMS).
    - The published derived results cannot be checked against them without re-running the experiment.
18. **Public reproduction not executed end to end.**
    - The audit (`verify_archive.py`) and the synthetic fixtures were run on the exact publication tree, in a clean checkout.
    - The full re-run pipeline in [REPRODUCE.md](REPRODUCE.md) has **not** been executed from the public tree: no new experimental run was authorized. Of level 3, only workspace preparation and weight-identity verification were exercised, against the originally staged files.
    - Full public reproduction therefore remains **unverified**.
19. **Scope of the archive verifier.**
    - `verify_archive.py` validates the published files against their public hashes, and the public side of the recorded original-to-public correspondence (`source-inventory.tsv`).
    - It cannot confirm the recorded original digests. That needs access to the private originals; only the independent AI reviewer has checked them.
20. **Resource monitoring.**
    - Some CPU time was not measured; see [RESOURCES.md](RESOURCES.md).
    - On a shared host, one memory-module sensor exceeded its 55 °C warning threshold (critical 85 °C) during the census.
    - Temperatures were not rechecked during the following schedule stage, despite an intention to do so.
    - **No evidence of temperature-related computational corruption was observed.** For the held-out census (the stage during which the alarm occurred), the control check independently recomputed the stored pair-support values of every census tensor from re-decoded coefficients: they agreed to ≤ 1.8 × 10⁻¹⁵, and the rebuilt control draws matched exactly. For the schedule stage, all executed proof flags passed. Held-out A agreed with development, and the post-hoc reruns reproduced their outputs byte for byte. This is an observation, not a guarantee that temperature could not have affected a computation.
    - Contention on the shared host changes timings, not the deterministic computation. Timings are contended and are not isolated measurements.
