# Reproducibility and resource accounting

## Audit the published result

Run from a clean checkout of the repository. These commands use only saved evidence and standard tools.

```sh
cd project-16
sha256sum --quiet -c SHA256SUMS
python3 -IB verify_archive.py
```

The verifier checks the public file set, original-to-public digests and pre-score implementation lock. It recomputes original-coordinate errors at all seven aggregation levels, both reference comparisons, the encoded byte extents, the crest/error correlations, and the decision. It imports no model, quantizer or experiment module. Payload hash checks against the complete local artifacts were performed before export. The public verifier can check the records of omitted payloads; readers need the pinned checkpoint and library for independent remeasurement. [Public inventory](SHA256SUMS) · [Source correspondence](source-inventory.tsv) · [Historical run inventory](evidence/historical-h1h2.SHA256SUMS)

## Inputs, environment and sample

- **Model.** Official BF16 Qwen/Qwen3.8-27B at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The earlier verified snapshot had 23 files. The H2 reader checked the read-only mount, historical content identities, file stat identities, configuration, shard index, tensor keys and headers before reading windows. Input stream SHA-256 was `ebf5712b24132b3b4c664e6e8ff59534085aca372e3aaad1ae429208cacb304f`. [Immutable checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) · [Asset identities](../rdna4-weight-compression/runs/c3-preflight/expected.json) · [Pilot and expansion hashes](runs/h1h2/metrics.json)
- **Coordinates.** Layer 63 full-attention output has shape [5120,6144], shard 17, and column starts 0 and 5632. Layer 32 FFN down has shape [5120,17408], shard 10, and starts 0 and 16896. For each tensor use its sorted eligible rows, taking rank floor((2j+1) × eligible_count / 512) for j=0…255. Attention excludes 648 rows from earlier C2, W2 and LP1 samples, including LP1 calibration. Each contiguous 512-value read starts at the recorded tensor origin plus 2 × (row × input_width + column). Both tiles of a role share rows. All 512 row IDs, their digests, and both shard digests and byte extents are recorded. [Input freeze](runs/h0/freeze.json)
- **CPU instrument.** ggml 0.19.0, embedded commit `0b1bad14f`, source revision `0b1bad14ff204627636aeb1de22ddcd5acb859d4`, ELF build ID `ae854fee6571778e50df4760a25b72f368882fbb`, SHA-256 `3e9d33d6f2a3df69c23556b2b4f219bdc33902b03a45f3f3e65f275ed9381b2e`. Use the Q4_0, Q4_K and Q5_K reference row encoders, IQ4_NL and IQ4_XS bulk encoders with NULL imatrix, and the respective native row decoders. H0 records the exact signatures, alignment, 256- or 32-value extents, initialization and compiled null-weight branches. The selected IQ encoders derive fitting weights from squared input values. [ABI and binary audit](runs/h0/static-audit.json) · [Instrument checks](runs/h1h2/h1.json)
- **Transform.** For absolute input channel i use bit zero of the first SHA-256 digest byte of ASCII `Project16-v1|sign|j`, where j = i mod 64 as unpadded decimal. A set bit gives −1. The packed mask is `b0c789340b43abe9`; its SHA-256 is `ddb5eb5dd2d51874123c7836fca85310b110174e4bbf8b34ff50f8b2045d159f`. Apply signs then stride-doubling sum/difference butterflies in natural order, normalized once by 1/√N. Invert with butterflies followed by signs. H64 spans two native blocks only in the 32-weight formats. No transform crosses a tile or row. [Original specification](H0.md) · [Implementation](runs/h1h2/common.py)
- **Machine.** CachyOS 7.3.7-1-cachyos, Ryzen 7 9700X (8 cores / 16 threads, 8 MiB L2, 32 MiB L3), approximately 60.48 GiB physical RAM. Owner hardware inventory included ASUS B650E MAX GAMING WIFI W, Samsung 990 PRO 2 TB, Radeon 610M integrated graphics and the intended RX 9070 XT (Navi 48, gfx1201, 16 GiB). No GPU was queried or used. Linux CPU workers ran Python/NumPy in a Bubblewrap namespace with networking isolated, a read-only root, one CPU affinity, thread-library limits of one and a 512 MiB address-space cap. Python 3.14.10 and NumPy 2.5.5 were found on the publication host; the scientific manifests did not independently record those package versions. [Launch wrapper](runs/h1h2/launch.sh) · [Runner](runs/h1h2/runner.py)

## Instructions for a future remeasurement

The publication audit above is directly runnable. To independently remeasure, supply the official snapshot locally under its applicable terms, with files read-only, and the exact verified ggml CPU library. The earlier sibling study supplies its publicly archived native binding and coordinate evidence. The preparation helper creates a **new workspace outside the checkout**, hashes assets, regenerates machine-local file identities, and stages the original scientific code. It does not download data. The public runner parameterizes the original private hostname guard. Use a Linux CPU environment providing Bubblewrap, Python and NumPy.

```sh
# From project-16, with SNAPSHOT and GGML_LIBRARY set to your verified local inputs:
archive_dir="$PWD"
workspace=/path/to/new-reproduction
python3 -IB prepare_reproduction.py prepare "$workspace" "$SNAPSHOT" "$GGML_LIBRARY"
export PROJECT16_APPROVED_HOST="$(uname -n)"
cd "$workspace/project16/runs/h1h2"
bash launch.sh fixtures &&
python3 -IB "$archive_dir/prepare_reproduction.py" lock "$PWD" &&
bash launch.sh pilot &&
bash launch.sh expansion &&
bash launch.sh summary
```

A new run receives its own clock, host binding and pre-score implementation lock. Preserve its fixture logs, check the pilot’s resource admission, and compare the artifact digests, tile/role sums, threshold booleans and nominee against the archived records. Local acquisition, setup and a fresh scientific run were outside publication. The preserved closure script is historical bookkeeping and includes assertions about the observed outcome; the scoring and decision code is in the summary script. [Frozen lock](runs/h1h2/implementation-lock.json) · [Scoring](runs/h1h2/score.py) · [Aggregation and selection](runs/h1h2/summary.py)

## Diagnostic data and exclusions

The gzipped CSV has 16,384 rows in tensor, tile, evaluation-row and 32-value group order. Each row contains reference energy, native/H32/H64 crest factors, and original- and operand-coordinate SSE for all 13 arms. A 256-value crest is stored once at each eight-group boundary. Native block statistics for 32-value formats use the 32-value columns. The CSV was exported from retained summary arrays. It contains no individual coefficients, quantizer indices or sign-aligned weight samples. Published diagnostic JSON also gives scale/minimum field summaries and nearest-rank percentiles. [Group data](evidence/groups.csv.gz) · [Export code](evidence/export_groups.py) · [Diagnostics](runs/h1h2/diagnostics.json)

Original and transformed model payloads, encoded .p16 samples, individual block wire fields, original working arrays containing signed extrema, local mount state, host identifiers and environment secrets are excluded. Sealed material and third-party checkpoint, binary and source distributions are outside this archive. The complete research artifacts remain local. Historical manifests preserve digests for omitted files; the publication manifest covers the released set. [Local artifact identities](evidence/local-artifact-identities.json)

## Measured resources

| Account | Recorded use |
|---|---|
| H0 readiness | 501.90 seconds observed wall. One separately measured static-audit worker used 0.016725 CPU seconds. Total H0 CPU and peak RSS were unmetered. |
| H1/H2 implementation through closure record | 406.02 seconds (6.77 active minutes); conservative bound including final checks 411.02 seconds. |
| Four H1/H2 workers | 1.231118 CPU seconds and 1.450842 aggregate wall seconds for fixtures, pilot, expansion and summary. Their wall time is inside the 406.02 seconds. The remaining 404.57 seconds include implementation, orchestration and closure; that is elapsed time, not an orchestration CPU measurement. |
| Memory and paging | Peak worker RSS 50,844 KiB. Sampled worker swap peak zero. 45,139 minor and four major worker faults. Host swap counters measure system-wide activity. |
| Disk and data | Read 1,048,576 original weight bytes. The 13 encodings totaled 3,864,136 bytes. The peak-new-and-retained conservative disk bound was 9,995,318 bytes. |
| Total covered clocks | H0 plus H1/H2 through the closure record sum to 907.92 seconds (15.13 minutes). Instrumented process CPU sums to 1.247843 seconds across the H0 audit worker and four H1/H2 workers. |
| Experimental exclusions and unknowns | Zero network transfer, model inference, GPU queries/use, installations or builds during H0/H1/H2. Whole-study CPU, AI tokens and cost, energy, publication time and whole-study peak memory were not metered. |

[H0 resources](runs/h0/resources.json) · [H0 measured worker](runs/h0/metadata-worker.json) · [H1/H2 resources](runs/h1h2/resources.json)
