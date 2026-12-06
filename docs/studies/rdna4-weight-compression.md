# RDNA 4 Weight Compression

**Scientific disposition:** Mixed findings; no candidate met the final implementation admission rules.

**Engineering disposition:** Closed — no RDNA4 implementation.

> Editorial summary of the [original published README](../../rdna4-weight-compression/README.md). The original study, evidence and corrections remain authoritative. This summary adds no experimental results or claims of independent replication.

## Abstract

Can coding methods inspired by spacecraft compression, selective precision, or channel transforms improve storage efficiency or preserve output quality? The lossless and learned-transform hypotheses did not meet their practical gates; the precision-output comparison was inconclusive. No candidate advanced to AMD RDNA4 implementation.

## Research question and hypothesis

Can coding methods inspired by spacecraft compression, selective precision, or channel transforms improve storage efficiency or preserve output quality?

Candidates were assessed against prespecified storage, numerical and model-output criteria; the final learned Haar comparison required a 10% improvement against the strongest control.

## Methodology

Qwen3.8-27B sampled weights, lossless layouts, precision allocation, development prompts, and Haar/channel-order experiments. Integer lifting and Haar controls passed. See the experiment ledger and technical report.

## Results

| Endpoint | Finding | Decision |
| --- | --- | --- |
| Tensor-static Huffman | 294,912 bytes → 297,824 (0.99% growth) | Negative; 5% savings required |
| Predictive Rice | 294,912 bytes → 306,726 (4.01% growth) | Negative; 5% savings required |
| Precision screening | Layer 63 attention-output projection led both row splits | Nomination only |
| Projection upgrade | Mean next-token KL fell 15.22% at 3,932,160 extra bytes; 4/6 prompts improved | Inconclusive; 5 wins required |
| Adjacent-channel Haar ordering | 0/3 roles met the prespecified band-energy criterion | Negative; 2 roles required |
| Learned Haar | 12.01% improvement vs uniform Q5_K; 2.32% vs strongest signed-permutation control | Negative; 10% against strongest control required |

The same-byte adjacent-Haar comparison (361,492 bytes) reduced reconstruction error by 8.44%. This was a development observation, not a qualified deployment result.

## Limitations

The comparisons cover limited samples and development prompts. The adjacent-Haar result comes from two tiles of one tensor; calibration relationships weakened on evaluation rows. Task performance, GPU residency and inference speed were not measured.

## Verification and independent review

The published verifier audits saved measurements using only the Python standard library. The original record states that there was no independent human peer review or independent replication.

## Reproduction

From the original study directory:

```sh
sha256sum -c SHA256SUMS
python3 -IB verify_archive.py
```

See [reproduction instructions](../../rdna4-weight-compression/REPRODUCIBILITY.md) and [public checksums](../../rdna4-weight-compression/SHA256SUMS). A saved-evidence audit is not a full experimental replication.

## Final disposition

The lossless and learned-transform hypotheses did not meet their practical gates; the precision-output comparison was inconclusive. No candidate advanced to AMD RDNA4 implementation.

## Attribution and references

CimTS and the human/AI contributions and prior work are credited in the original study. Consult the linked records for scope and licensing.

[Technical report](../../rdna4-weight-compression/REPORT.md) · [Experiment ledger](../../rdna4-weight-compression/EXPERIMENTS.md) · [Limitations](../../rdna4-weight-compression/LIMITATIONS.md) · [References](../../rdna4-weight-compression/REFERENCES.md) · [Archive and licensing](../../rdna4-weight-compression/ARCHIVE.md)
