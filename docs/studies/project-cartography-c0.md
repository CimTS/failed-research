# Project Cartography C0 — Native Weight Geometry

**Scientific disposition:** Negative within tested scope.

**Engineering disposition:** Closed — no role admitted.

> Editorial summary of the [original published README](../../project-cartography-c0/README.md). The original study, evidence and corrections remain authoritative. This summary adds no experimental results or claims of independent replication.

## Abstract

Does native two-dimensional weight ordering offer a meaningful compression advantage over one-dimensional transforms and shuffled controls? None of the three roles met the practical gates. The C0 investigation is closed.

## Research question and hypothesis

Does native two-dimensional weight ordering offer a meaningful compression advantage over one-dimensional transforms and shuffled controls?

Three tensor roles were tested against 10% advancement criteria.

## Methodology

CPU-only comparison of 48 tiles from the Qwen3.8-27B BF16 checkpoint, including 24 held-out tiles. Compared native ordering, row/column permutations, full shuffles and six transforms under fixed and optimistic coefficient budgets.

## Results

| Endpoint | Result |
| --- | --- |
| Held-out 2D Haar vs strongest 1D transform | 0.045% lower median squared reconstruction error |
| Native vs independent row/column shuffle | 0.218% gain |
| Native vs full shuffle | 0.129% gain |
| Role admission | 0/3 at 10% gates |
| Optimistic 18,432-coefficient comparison | 33.08–46.28× native Q4_K squared error on 48 tiles |

Channel-scale variation and singular-value structure were visible but did not establish a useful local ordering advantage.

## Limitations

The scope is sampled tiles and tested transforms from one checkpoint, not end-to-end inference. The optimistic comparison assumes free coefficient locations, exact values and per-tile transform selection.

## Verification and independent review

The saved-evidence verifier recomputes the held-out gate. Reproduction instructions specify the pinned checkpoint, provenance receipts and CPU libraries; environment differences may require tolerance comparisons.

## Reproduction

From the original study directory:

```sh
sha256sum -c SHA256SUMS
python3 -B verify_archive.py
```

See [reproduction instructions](../../project-cartography-c0/REPRODUCE.md) and [public checksums](../../project-cartography-c0/SHA256SUMS). A saved-evidence audit is not a full experimental replication.

## Final disposition

None of the three roles met the practical gates. The C0 investigation is closed.

## Attribution and references

CimTS and the human/AI contributions and prior work are credited in the original study. Consult the linked records for scope and licensing.

[Full report](../../project-cartography-c0/C0-report.md) · [Protocol](../../project-cartography-c0/protocol.md) · [Prior art](../../project-cartography-c0/reports/Native%20weight%20geometry.md)
