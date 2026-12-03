# Scope of the public archive

The public record covers the seven accepted decisions in the study README. It includes the prespecified thresholds, aggregate and per-sample measurements, source and sample identities, synthetic fixture definitions, controls, and the principal implementation used for each result. A historical config marked “proposed” records what was frozen before scoring. The decision and measured results describe what happened.

## What is available

- **Storage comparisons.** The GGUF pin, directory-only selection, byte windows, complete file sizes, sample and output digests, and serialized-byte accounting allow a reader to check the two published storage decisions. C1B and R1 used the same native inputs. [C1B accounting](runs/c1b-s5/resources.json) · [R1 accounting](runs/r1-screen/resources.json)
- **Numerical comparisons.** The archive gives the official checkpoint revision, shard identities, tensor keys, row coordinates, byte ranges, quantizer ABI and binary identity, and per-row energy and error sums. C3 includes its six development prompts, control, candidate divergences, and digests for the local captures. [Quantizer provenance](runs/c2-provenance/metrics.json) · [Sample pins](runs/c2-gates/input-pins.json) · [C2 resources](runs/c2-decision/resources.json) · [C3 resources](runs/c3-resumed/resources.json) · [Checkpoint staging](runs/c3-staging/resources.json)
- **Wavelet screen.** The W0 card records the five primary-source leads and the prospective gate. W1 includes the synthetic apparatus. W2 includes the original and shuffled row statistics, SSE components, and identities of its diagnostic streams. [Pilot](runs/w2-pilot/metrics.json) · [Full sample](runs/w2-screen/metrics.json) · [Resources](runs/w2-screen/resources.json)
- **Learned pairing.** LP1 includes the fixed row lists, apparatus and score implementations, calibration orientation measurements and lock, evaluation start record, per-tile errors, serialized component counts, input/output digests and resources. [Frozen plan](runs/pair-apparatus/plan.json) · [Calibration](runs/pair-cal/metrics.json) · [Evaluation](runs/pair-eval/metrics.json)

## What stays local

| Material | Public replacement |
|---|---|
| Official checkpoint, tokenizer/template files and publisher GGUF contents, including the binary directory | Public model and revision identifiers, publisher hashes, sizes and relevant directory facts. [Official file identities](runs/c3-preflight/expected.json) · [GGUF selection](runs/c1b-directory/metrics.json) |
| Sampled BF16, native quantized blocks, derived Haar and integer streams, Huffman and Rice files, LP01 files and calibration-derived map binaries | Coordinates, format specifications, historical file hashes, lengths, controls and metrics. The byte patterns in the format fixtures are synthetic. [C1B](runs/c1b-screen/metrics.json) · [R1](runs/r1-screen/metrics.json) · [W2](runs/w2-screen/metrics.json) |
| Activations, residuals, projections, logits and full-tensor quantized C3 payloads | Per-prompt scores, the exact-replay result, and file sizes and hashes. [C3 artifact identities](runs/c3-resumed/omitted-artifacts.json) |
| Third-party source trees, extracted headers, binaries, papers and private working notes | Public source links, implementation revisions and instrument checks. Upstream assets retain their own licenses. [Q4_K field layout](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/ggml/src/ggml-common.h#L324) · [Wavelet sources](runs/w0-wavelet/card.md) |
| Transport and shell logs, raw HTTP responses, host inventories, mount records, original administrative ledgers and acquisition state | Selected frozen configs, original study scripts, sanitized resource summaries and result records. The experiment ledger identifies blocked steps and their reasons. |

The historical scripts document the original methods and entry points. Several originally used a staged snapshot, machine-specific admission records, expired run deadlines, or vendor files kept in a private working directory. For the public audit, use the top-level verifier. It checks saved measurements without invoking those scripts.

## File provenance

The source inventory lists each direct file export, its original SHA-256 and its public SHA-256. Different digests identify editorial or privacy changes. Host identifiers and machine-specific paths were replaced with generic values. The C3 runtime probe is a public extract with package-relative identifiers, and its source lookup uses the same published model-implementation hash. One machine-specific cgroup field was removed. The RC01 protocol’s links were repaired for the archive layout, with pinned upstream links for the omitted C source. The original freeze records keep their historical hashes. [Source inventory](source-inventory.tsv)

LP1 freeze records continue to identify the historical originals, including private mount state. The staging request and S0 accounting are public extracts. Only the study-authored documents, evidence records and implementations cleared for release are included. The repository’s existing [MIT license](../LICENSE) governs the study publication. Model assets, proprietary or uncleared datasets, sealed material, vendor implementations and source papers are excluded. Upstream rights are separate. No permission to redistribute ICER flight code, LIFTPACK, HBLLM or STaMP code was assumed.

The overview, consolidated report, ledger, reproducibility guide, limitations, references, scope note and archive verifier were prepared for publication. The C3 omitted-artifact index combines recorded hashes with local file lengths. The public checksum list covers all distributed study files except itself. [Public checksums](SHA256SUMS)
