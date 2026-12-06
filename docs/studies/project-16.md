# Project 16 — Fixed Orthogonal Preconditioning

**Scientific disposition:** Negative at the admission gates.

**Engineering disposition:** Closed — no nominee.

> Editorial summary of the [original published README](../../project-16/README.md). The original study, evidence and corrections remain authoritative. This summary adds no experimental results or claims of independent replication.

## Abstract

Can a fixed orthogonal transform improve low-bit LLM weight reconstruction under an intended 16 GiB VRAM deployment constraint? Reconstruction improved on the sampled tiles, but the prespecified practical gains were insufficient. No nominee or active experiment remains.

## Research question and hypothesis

Can a fixed orthogonal transform improve low-bit LLM weight reconstruction under an intended 16 GiB VRAM deployment constraint?

On primary IQ4_XS, require at least 25% pooled error reduction and 50% closure of the gap to native Q5_K before advancement.

## Methodology

CPU-only weight screens of two projections from the official Qwen3.8-27B checkpoint. Fixed signed H32/H64 Hadamard transforms, four low-bit formats, fresh coordinates, uniform precision and no calibration data.

## Results

| Format | H32 error reduction | H64 error reduction | H32 Q5_K gap closed |
| --- | ---: | ---: | ---: |
| IQ4_XS (primary) | 7.69% | 7.34% | 9.93% |
| Q4_0 | 12.32% | 11.86% | 14.87% |
| Q4_K | 8.83% | 8.73% | 11.87% |
| IQ4_NL | 7.67% | 7.30% | 9.94% |

All 32 candidate–tile comparisons improved reconstruction, but none of the eight candidates met the admission rules. Each added eight sign-mask bytes to its native comparator's payload size.

## Limitations

Two projections of one checkpoint. No GPU execution, model-output comparison or residency test. The RX 9070 XT was the intended deployment device, not a measured target.

## Verification and independent review

The original README provides frozen protocol, reviewer predictions and an archive verifier that recomputes the decision from saved aggregates. No candidate qualified for independent confirmation.

## Reproduction

From the original study directory:

```sh
sha256sum -c SHA256SUMS
python3 -IB verify_archive.py
```

See [reproduction instructions](../../project-16/REPRODUCIBILITY.md) and [public checksums](../../project-16/SHA256SUMS). A saved-evidence audit is not a full experimental replication.

## Final disposition

Reconstruction improved on the sampled tiles, but the prespecified practical gains were insufficient. No nominee or active experiment remains.

## Attribution and references

CimTS and the human/AI contributions and prior work are credited in the original study. Consult the linked records for scope and licensing.

[Report](../../project-16/REPORT.md) · [Protocol](../../project-16/PROTOCOL.md) · [Reviewer predictions](../../project-16/PREDICTIONS.md) · [Decision](../../project-16/runs/h1h2/DECISION.md) · [Prior art](../../project-16/REFERENCES.md)
