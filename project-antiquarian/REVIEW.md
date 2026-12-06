# Independent review and resolution history

**This was not human peer review.** It was independent adversarial review by an AI reviewer, "Mark".
- Mark was given read-only access to the project tree and worked on CPU only.
- No GPU or inference was used, and nothing in the live tree was modified.
- The review reports below are summarized and sanitized: local paths and host names are removed. The original reports are kept in the private archive.

## Timeline

| Date (2026, America/Denver) | Event |
|---|---|
| 12-05 | Development analysis; protocol and candidates frozen; held-out A run overnight |
| 12-06 | Original final report |
| 12-06 | **Final review** by Mark (private report digest `250b981d…f7ac93`) |
| 12-06 | Correction revision **r1**: errata E1–E12, post-hoc statistics, executed R3 check; sealed package |
| 12-06 | **Re-review** of r1 by Mark (private report digest `af0a81bd…151bb4`) |
| 12-06 | Errata **r1.1**; private archival closure; this public record prepared |

## Final review: verdicts

| Dimension | Verdict |
|---|---|
| Scientific validity | REAL |
| Experimental integrity | REAL, with a required disclosure correction |
| Mathematical correctness | REAL |
| Statistical interpretation | REAL for the primary endpoint; secondary claims weak |
| Engineering recommendation ("negative, no physical A2") | SUPPORTED within scope |
| Publication | REVISE |

**Blocking findings**
- **B1.** The held-out blindness statement was false as written, because Gate 0 decoded rows 0–63 of held-out tensors. The reviewer judged the real leakage negligible and asked for wording plus disclosure, not a re-run.
- **B2.** "Even with optimistic modelling" was false for decode economics: IQ4_XS R4 is about 0.638 under the optimistic set.

**Required corrections**
- the proof-coverage scope;
- minimum storage (1.044 / 1.074);
- the ref-mode intermediate bound;
- cluster counts and byte-identical tensor copies, which cause pseudo-replication;
- the S endpoint's exclusion of R3, with the R3 dictionary observation;
- the per-tensor `output.weight` metrics;
- the interpretation of the Q5_K discrepancy.

## What the reviewer reproduced

- **Decoding and counts.** The reviewer wrote an independent GGUF reader and decoders for all five formats. From held-out tiles, it re-derived the record counts for K, R1, the lower bound, combine adds, R2h adds and storage, and the R3k production, consumption and storage figures: **125 of 125 matched exactly.**
- **Statistics.**
  - It recomputed S_form and the E numerators from the raw held-out schedule records.
  - It recomputed the Holm adjustments.
  - It recomputed the candidate-selection argmin, reproducing both frozen candidate files.
- **Integrity.** It verified the freeze manifest (56/56), the raw-output hashes (7/7) and the order of events.
- **Identity.** By hashing tensor bytes, it independently found the byte-identical tensor copies.
- **Not re-derived:**
  - the prefill counts (logic, flags and break-even values reviewed only);
  - the Paar (R4) counts (bounds checked);
  - the baseline instruction counts.

## Resolution r1

| Finding | Resolution |
|---|---|
| B1 | Disclosed. Parser exposure is separated from reuse-statistic and selection exposure. "Complete blindness" was withdrawn. The reproduction command was corrected. |
| B2 | IQ4_XS 0.638–0.639 / 0.662–0.663 reported as meeting ≤ 0.67. The rejection is attributed to storage and the realistic cost set. |
| Proof coverage | Restated as 1,274,880 proof flags, with per-class coverage. A correctness argument was added for R3k, plus a post-hoc executed check (80,640 / 80,640). |
| Storage, bound, clusters | Corrected: 1.044 / 1.074; 1,568,768 < 2²¹; 6–16 clusters |
| Pseudo-replication | Post-hoc re-analysis by trained-model layer, with a deduplicated sensitivity estimand. Schedule-level inference was demoted to descriptive (G = 6–7). Two secondary claims were withdrawn or demoted. |
| R3, `output.weight`, Q5_K | Documented, with attribution and full precision |

## Re-review of r1: verdicts

| Dimension | Verdict |
|---|---|
| Scientific validity | REAL |
| Experimental integrity | REAL |
| Mathematical correctness | REAL |
| Statistical interpretation | REAL for the primary endpoint; demoted secondaries correctly labelled |
| Engineering recommendation | SUPPORTED within scope |
| Publication readiness | APPROVE, with three non-blocking wording nits |

**What the re-review checked**
- It confirmed every package hash and the seal, and that no file had been edited in place.
- It confirmed both post-hoc reruns byte for byte.
- It re-checked the R3 exactness argument and the bound derivation.
- It recomputed the headline post-hoc numbers:
  - minimum Holm p 0.145;
  - maximum |layer mean| 0.0225;
  - minimum E bound 1.0575.

**Nits, resolved in r1.1** ([ERRATA.md](ERRATA.md) W1–W5):
- the wording "full code range";
- the mislabelled R3k8 E;
- over-attribution of prefill verification to the reviewer;
- the unverifiable "fixed before" statement;
- reproduction from a separate worktree.

## Owner dispositions

- **After the final review:** NEGATIVE within the tested scope; no physical A2; publication REVISE.
- **After the re-review:**
  - scientific disposition NEGATIVE within the tested scope;
  - engineering CLOSED;
  - publication readiness APPROVED for archival preparation.
