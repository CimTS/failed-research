# Project Antiquarian A1 — Activation-Group Reuse

**Scientific disposition:** Negative within tested scope.

**Engineering disposition:** Closed — no physical implementation.

> Editorial summary of the [original published README](../../project-antiquarian/README.md). The original study, evidence and corrections remain authoritative. This summary adds no experimental results or claims of independent replication.

## Abstract

Does real GGUF weight ordering support enough activation-group reuse beyond histogram-preserving controls to justify RDNA4 implementation? No practically significant model-scale structure or admitted exact representation was established under the tested conditions. No physical A2 is warranted on this evidence.

## Research question and hypothesis

Does real GGUF weight ordering support enough activation-group reuse beyond histogram-preserving controls to justify RDNA4 implementation?

Test structure (S) and economics (E) separately: 0.20 practical formation-saving threshold; favourable compute ratio at most 0.67 with no storage growth, under the frozen admission rules.

## Methodology

CPU-only analysis of Mistral-7B-Instruct-v0.3 in five correlated quantizations. Four representation classes; per-row within-block shuffled controls; development and held-out layers; RDNA4 instruction-count modelling against existing kernels.

## Results

| Endpoint | Result |
| --- | --- |
| Primary S formation saving beyond histograms | Approximately zero; held-out frozen 95% intervals within ±0.012, development within ±0.016 |
| Sampled primary schedule layers | Mean within ±0.023; exploratory layers 0–1 separate |
| Early attention q/k exploratory result | S_form 0.1997–0.358 in layer 0; adjacent-layer transfer failed in all five formats |
| IQ4_XS optimistic compute economics | Ratio about 0.64; fails storage (at least 1.147× native) |
| Minimum storage, all tested representations | 1.044× native |
| Prefill | Lost to dense kernels within the specified instruction-count model |

No candidate passed frozen admission. Localized early-layer structure is not a model-scale practical advantage.

## Limitations

One trained model, correlated quantizations, partial held-out parser exposure, statistical dependence and limited review scope. GPU figures are modelled, not measured. Full experimental reproduction from the public tree remains unverified. See the limitations and errata.

## Verification and independent review

Independent AI review checked key held-out results and selected arithmetic/counting checks. Prefill decision logic was reviewed; prefill counts were not independently re-derived. The archive verifier checks public hashes and recorded correspondence, not private originals. Review scope is detailed in REVIEW.md; no human peer review is claimed.

## Reproduction

From the original study directory:

```sh
sha256sum -c SHA256SUMS
python3 -IB verify_archive.py
```

See [reproduction instructions](../../project-antiquarian/REPRODUCE.md) and [public checksums](../../project-antiquarian/SHA256SUMS). A saved-evidence audit is not a full experimental replication.

## Final disposition

No practically significant model-scale structure or admitted exact representation was established under the tested conditions. No physical A2 is warranted on this evidence.

## Attribution and references

CimTS and the human/AI contributions and prior work are credited in the original study. Consult the linked records for scope and licensing.

[Corrected report](../../project-antiquarian/REPORT.md) · [Methodology](../../project-antiquarian/METHODOLOGY.md) · [Protocol](../../project-antiquarian/PROTOCOL.md) · [Limitations](../../project-antiquarian/LIMITATIONS.md) · [Errata](../../project-antiquarian/ERRATA.md) · [Review](../../project-antiquarian/REVIEW.md) · [Attribution](../../project-antiquarian/ATTRIBUTION.md)
