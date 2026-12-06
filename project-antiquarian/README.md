# Project Antiquarian A1: activation-group reuse in GGUF quantized weights

**CLOSED / NEGATIVE.** Grouped and cross-row reuse of activation partial sums is a known idea: Mailman, UCNN, Tapson's grouped accumulation and common-subexpression elimination. This study asked whether real block-quantized LLM weights contain enough of it to pay off on AMD RDNA4.
- The idea can save arithmetic in principle.
- But on real GGUF weights, the value histograms explain essentially all of the available reuse.
- The weights' actual ordering adds no practically significant advantage at model scale.
- Every exact representation tested needs more storage than the native format.

| Dimension | Status |
|---|---|
| Scientific validity | **REAL**: apparatus checks passed, and the decision-driving numbers were independently reproduced by an AI reviewer |
| Tested optimization hypothesis | **NEGATIVE** within the tested scope |
| Engineering recommendation | **CLOSED**: no physical implementation |
| Physical GPU performance | **UNMEASURED**: all GPU figures are modelled instruction counts, not measurements |
| Cross-model generalization | **UNTESTED**: one trained model (Mistral-7B-Instruct-v0.3) in five correlated quantizations |

## Abstract

A1 was a CPU-only, pre-registered feasibility study.
- **Data:** five public GGUF quantizations of Mistral-7B-Instruct-v0.3: Q4_K_M, IQ4_XS, Q5_K_M, Q6_K and Q8_0.
- **Representations:** four exact classes of activation-group reuse inside the integer scale blocks:
  - per-row grouping;
  - cross-row h-tuple classes;
  - greedy common-subexpression elimination;
  - a segment dictionary.
- **Comparison:** real weights against a control that shuffles each row's codes inside each block. The control keeps every value histogram.
- **Cost model:** the representations were costed with an instruction-count model of RDNA4 (gfx1201), against the existing llama.cpp kernels.
- **Freeze and held-out test:** the protocol, admission thresholds and per-format candidates were frozen after development on the even layers. The odd layers were then analysed as held-out data.

**Findings**
- **Primary effect.** The fractional formation saving beyond histograms was **S_form ≈ 0** in every format: the frozen 95% CIs are within ±0.012 on held-out A and ±0.016 on development, and the mean of every one of the sampled primary schedule layers (development 2, 8, 14, 16, 22, 24 and `output.weight`; held-out 3, 7, 13, 15, 23, 25) is within ±0.023, against a 0.20 practical threshold. Layers 0 and 1 were not in that sample; their localized structure is reported separately below. No candidate met the frozen admission rule.
- **Localized exploratory structure** appeared in the first layer's attention query/key projections (S_form 0.1997–0.358). It weakened to roughly half in the adjacent layer, so the pre-registered transfer endpoint failed (0 of 5 formats).
- **IQ4_XS** reached a favourable **optimistic** compute ratio of about 0.64, below the 0.67 threshold. It failed storage admission: every representation needs ≥ 1.147× native.
- **Storage.** No tested representation of any format stored at or below native size; the best was 1.044×.
- **Prefill.** Every class lost to the dense kernels for every assumed WMMA cost, conditional on the instruction-count model.

## Research question

Do public GGUF block-quantized weights contain reusable activation-group structure, of the kind UCNN exploits through cross-row activation group reuse, that would justify an RDNA4 implementation?

Two hypotheses were tested independently:
- **S (structure):** does real weight ordering need fewer formation additions than histogram-preserving shuffles?
- **E (economics):** is any exact representation cheaper than the strongest existing kernel, without storage growth?

## Read

| Document | Contents |
|---|---|
| [REPORT.md](REPORT.md) | Authoritative corrected report: results, held-out comparison, corrected uncertainty |
| [METHODOLOGY.md](METHODOLOGY.md) | Mathematics, controls, proofs, cost model, frozen admission criteria |
| [PROTOCOL.md](PROTOCOL.md) | The pre-registered protocol as frozen (sanitized public copy) |
| [LIMITATIONS.md](LIMITATIONS.md) | Experimental, statistical, architectural and evidentiary limits |
| [ERRATA.md](ERRATA.md) | Every substantive correction to earlier claims |
| [REVIEW.md](REVIEW.md) | Independent AI review findings and resolution history |
| [ATTRIBUTION.md](ATTRIBUTION.md) | Human and AI contributions, prior art, licences |
| [RESOURCES.md](RESOURCES.md) | Measured resource use and accounting gaps |
| [REPRODUCE.md](REPRODUCE.md) | Audit, fixtures and full re-run instructions |

## Verify

From this directory, using only Python's standard library and the published files:

```sh
sha256sum --quiet -c SHA256SUMS
python3 -IB verify_archive.py
```

The verifier checks:
- the file inventory against its public hashes, and the public side of the recorded original-to-public correspondence;
- the gate decisions, Holm adjustments and admission booleans;
- the minimum storage figures and the optimistic IQ4_XS ratios;
- the proof-flag totals, the S-L1 rule and the held-out comparison;
- the post-hoc uncertainty claims and the arithmetic bounds.

It needs no model, GPU or third-party package.

**What the verification does not cover**
- The original digests in `source-inventory.tsv` cannot be confirmed from this repository: that needs access to the private originals.
- The audit and the synthetic fixtures are complete. The **full experimental pipeline has not been executed end to end from this public tree**, so full reproduction remains unverified ([REPRODUCE.md](REPRODUCE.md), [LIMITATIONS.md](LIMITATIONS.md) items 18–19).

Separately, `python3 -IB fixtures/verify_fixtures.py` exercises the exact schedules, proofs, R3 dictionaries, controls and range bounds on synthetic integer tiles. It needs NumPy.
