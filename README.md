# Failed Research

An open archive of independent computational research into numerical representations, model compression, inference efficiency and GPU execution. The archive records hypotheses that did not meet their admission criteria, inconclusive comparisons, and useful results that did not justify further engineering.

## Research philosophy

A failed hypothesis is not a failed investigation. Negative results help identify where additional computation or engineering effort is unlikely to be justified. Results are retained with their controls, assumptions, limitations and evidence so that others can evaluate them without repeating unnecessary work.

Findings apply to the tested workloads and stated assumptions. A negative result is not a universal impossibility claim; an inconclusive result is not evidence of equivalence. Reproducing an existing technique is not a claim of novelty.

## Research index

All five campaigns are closed. Each summary uses the same editorial structure and links to the unchanged published research record. Engineering decisions are reported separately from scientific findings.

| Study | Research question and scope | Principal finding | Scientific / engineering disposition |
| --- | --- | --- | --- |
| [RDNA 4 Weight Compression](docs/studies/rdna4-weight-compression.md) · [Original](rdna4-weight-compression/README.md) | Can spacecraft-inspired coding and precision allocation improve storage or output fidelity? Qwen3.8-27B, prespecified samples and development prompts. | Huffman and Rice increased storage by 0.99% and 4.01%; learned Haar gained 2.32% against the strongest control (10% required). Projection-output test inconclusive. | Mixed; no candidate admitted to RDNA4 implementation. |
| [Project 16](docs/studies/project-16.md) · [Original](project-16/README.md) | Can fixed signed Hadamard preconditioning improve low-bit reconstruction under a 16 GiB deployment constraint? CPU weight screens. | Primary IQ4_XS H32 reduced pooled error by 7.69% (25% required), closing 9.93% of the Q5_K gap (50% required). | Negative at the admission gates; no candidate advanced. |
| [Project Cartography C0](docs/studies/project-cartography-c0.md) · [Original](project-cartography-c0/README.md) | Does native two-dimensional weight geometry offer a compression advantage? 48 CPU-tested tiles; 24 held out. | 2D Haar reduced median held-out squared error by 0.045% versus the strongest 1D transform. Zero of three roles passed the 10% gates. | Negative within the tested transforms and samples; closed. |
| [Project Antiquarian A1](docs/studies/project-antiquarian.md) · [Original](project-antiquarian/README.md) | Is activation-group reuse in real GGUF codes sufficient to justify an RDNA4 implementation? CPU analysis, five quantizations of one trained model. | Formation savings beyond histograms were approximately zero versus a 20% practical threshold. Adjacent-layer transfer failed; minimum storage was 1.044× native. | Negative within tested scope; no physical GPU implementation. |
| [RDNA 4 Computational Headroom](docs/studies/rdna4-computational-headroom.md) · [Original](rdna4-computational-headroom/README.md) | Do scale folding, sparse activation folding or existing chunked recurrent kernels justify additional engineering? Arithmetic review and synthetic GPU fixtures. | Folding candidates closed or shelved. Existing chunked Gated DeltaNet ran 3.805× faster on the 2,048-token continuous synthetic fixture, with operating-condition confounds. | Mixed; operator reproduced, production adoption deferred. |

### Experimental limitations

| Study | Main limitations |
| --- | --- |
| Weight Compression | Small samples and development prompts; task performance, GPU residency and inference speed unmeasured. |
| Project 16 | Two projections of one checkpoint; no GPU execution, model-output comparison or residency test. |
| Cartography C0 | Sampled tiles from one checkpoint; optimistic coefficient accounting; no model-level or GPU validation. |
| Antiquarian A1 | One trained model across correlated quantizations; partial held-out parser exposure; GPU costs modelled, not measured; full public rerun unverified. |
| Computational Headroom | Synthetic operator fixtures, higher chunked numerical error, unmatched memory clocks and one thermal-limit miss; no model-level throughput or accuracy result. |

## Research methodology and verification

Where applicable, the studies use prespecified hypotheses and advancement rules, matched controls, development and held-out measurements, pinned inputs, numerical checks, and recorded computational costs. Study-specific protocols define the actual scope. Not every investigation includes all of these elements.

The archive separates measured results from analytical estimates, apparatus checks from scientific findings, and successful reproductions from new engineering proposals. Review findings, corrections and exclusions are recorded with the underlying study. Independent AI review is not human peer review.

The original study directories contain the authoritative reports, reproduction guidance and checksums. The summaries linked above are editorial derivatives, not new research or replacements for those records. Historical files and manifests must remain unchanged when documentation is updated.

## Reproduction

Begin with the study-specific instructions. From the corresponding study directory in a local checkout, verify the published bytes with:

```sh
sha256sum -c SHA256SUMS
```

| Study | Instructions | Saved-evidence audit |
| --- | --- | --- |
| Weight Compression | [Reproducibility](rdna4-weight-compression/REPRODUCIBILITY.md) | `python3 -IB verify_archive.py` |
| Project 16 | [Reproducibility](project-16/REPRODUCIBILITY.md) | `python3 -IB verify_archive.py` |
| Cartography C0 | [Reproduce](project-cartography-c0/REPRODUCE.md) | `python3 -B verify_archive.py` |
| Antiquarian A1 | [Reproduce](project-antiquarian/REPRODUCE.md) | `python3 -IB verify_archive.py` |
| Computational Headroom | [Reproducibility](rdna4-computational-headroom/REPRODUCIBILITY.md) | `python3 verify_results.py` |

Saved-evidence audits are not full independent experimental replications. Some raw artifacts, model weights, third-party code and private originals are intentionally excluded; consult each study's documented requirements and provenance records. Use a separate clone or worktree for experimental reruns. Do not overwrite published evidence.

## Attribution and AI disclosure

Research direction and experimental decisions are led by CimTS. AI assistants contribute to research, implementation, analysis, documentation and review as recorded in each study. Contributions and review scope vary by study. Prior work and implementations retain their original attribution; in particular, the reproduced chunked Gated DeltaNet implementation is credited to the libr4d/radiance lineage, stew675 and contributors.

The archive does not claim independent human peer review. Readers should evaluate the methods, evidence and limitations directly.

## Licensing

The repository's [MIT license](LICENSE) governs its own licensed software and documentation. Referenced models, publications, libraries and external code remain subject to their respective terms; the repository license does not relicense them. See study-level notices and attribution for details.

## Documentation standard

Future entries should follow the [documentation standard](docs/README-STANDARD.md) and [README template](docs/README-TEMPLATE.md). Corrections to sealed records must be separately identified and traceable.
