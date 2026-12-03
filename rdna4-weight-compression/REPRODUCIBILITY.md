# Reproducing the evidence

## Audit from a clean checkout

From the repository root, the following commands require only Python 3.10+ and a SHA-256 utility. They read the distributed files. They perform no downloads, quantization or inference.

```sh
cd rdna4-weight-compression
sha256sum --quiet -c SHA256SUMS
python3 -IB verify_archive.py
```

The verifier checks complete file coverage and the public export digests, then recomputes storage deltas, split rankings, the six-prompt KL decision, W2 role decisions, LP1 pooled errors, both LP1 gates and resource subtotals. For omitted payloads the archive attests to recorded hashes, byte lengths and historical control results. A reader needs separately obtained inputs to remeasure those quantities. The source inventory distinguishes original run hashes from public copies with portable path placeholders. [Export inventory](source-inventory.tsv) · [Archive scope](ARCHIVE.md)

## Identify inputs and measuring instruments

| Use | Identity and acquisition |
|---|---|
| Native Q4_K samples | Unsloth publisher variant `Qwen3.8-27B-UD-Q4_K_M.gguf`, 16,564,259,744 bytes. Publisher SHA-256 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`. The researchers verified partial HTTP 206 ranges, content-range extents and sample digests. The full-file digest is publisher metadata. The directory parser and sample mapping specify exactly which blocks to obtain. [Immutable artifact directory](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) · [Range client](runs/c1b-directory/remote.py) · [GGUF definitions](runs/c1a-source/definitions.md) · [Coordinates](runs/c1b-directory/sample.json) |
| Original weights and tokenizer | Official BF16 checkpoint `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The expected manifest lists 23 assets with sizes and identity kinds. Verify LFS payloads by SHA-256 and Git blobs by their typed blob identity. For C2/W2/LP1, read only the recorded bytes at the named tensor's safetensors data origin plus its tensor and row offsets. The full C3 run required the text checkpoint and matching tokenizer/template, exposed read-only. [Immutable snapshot](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) · [File manifest](runs/c3-preflight/expected.json) · [Tensor keys and ranges](runs/c2-gates/input-pins.json) · [Historical staging implementation](runs/c3-staging/stage.py) |
| Quantizer | Unweighted ggml reference encoders and decoders, 256 values per block. Q4_K/Q5_K/Q6_K IDs are 12/13/14 and sizes are 144/176/210 bytes. Instrument `libggml-base.so.0.19.0`, SHA-256 `3e9d33d6f2a3df69c23556b2b4f219bdc33902b03a45f3f3e65f275ed9381b2e`, with source revision `0b1bad14ff204627636aeb1de22ddcd5acb859d4`. Check signatures, guard bytes, independent known answers and encoded fixture digests before scoring. A library exporting the same names alone is insufficient. [Provenance](runs/c2-provenance/metrics.json) · [ABI binding](runs/c2-format/native.py) · [Instrument checks](runs/c2-format/metrics.json) |
| Execution | Linux CPU. C3 used Python 3.12.15, PyTorch 2.14.1+cu130 on CPU, Transformers 5.20.2, safetensors 0.8.0 and tokenizers 0.23.3. Its text model followed the pinned implementation, CPU fallback, four-thread limit and offline sandbox. LP1 used Python 3.14.10, NumPy, native ggml and one CPU thread. The LP1 manifest records the interpreter, thread controls and address-space ceiling. [C3 versions and source hashes](runs/c3-preflight/runtime-probe.json) · [Actual C3 execution path](runs/c3-resumed/runtime.json) · [LP1 environment](runs/pair-eval/manifest.json) |

## Historical remeasurement sequence

Use a **separate working copy and new output directories** for a remeasurement. The original wrappers have expired deadlines, write-once outputs, and host or mount admission checks. Supply host-local paths, deadlines and new execution manifests. Preserve the original scientific parameters, input identities and thresholds. Hash the exact implementation and config used before evaluation, documenting path-only changes against the export inventory. Do not present a regenerated implementation lock as the original lock.

| Stage | Entry points and checks |
|---|---|
| C1B and R1 | From each stage directory, use the command in its config. C1B runs `python3 -IB directory.py`, then `python3 -IB ../c1b-directory/experiment.py` from pilot and screen. Validate the pinned GGUF header and directory, selected native types, first 64 calibration blocks and four scored windows per tensor. R1 runs `python3 -IB fixtures.py` from its fixture directory, then `python3 -IB screen.py` on the matched C1B bytes. Check randomized access, full-byte equality, deliberate mutations and every file length. [C1B scoring config](runs/c1b-screen/config.json) · [R1 protocol](runs/r1-fixtures/protocol.md) |
| C2 and W1/W2 | Use `python3 -IB check.py` from C2 format, then `python3 -IB ../../scripts/c2_measure.py` from pilot and expansion. Pin every original BF16 window, retain the pilot, then aggregate in original coordinates. For wavelets, run `python3 -IB ../w1-apparatus/fixtures.py` from W1 and `python3 -IB ../w1-apparatus/screen.py` from each W2 stage. Use the frozen SHA-derived shuffles, integer rounding rules and odd-tail handling. [C2 windows](runs/c2-sizing/windows.json) · [W2 inputs](runs/w0-wavelet/sizing.json) · [W2 per-row results](runs/w2-screen/rows.json) |
| C3 | Verify the separate local 23-file snapshot, rebuild its local stat/identity records, expose it read-only and check actual loader headroom. From a clean C3 run directory, the offline wrapper used `bash offline.sh admission.py` before `bash offline.sh run.py`. Admission fixes token IDs, masks, positions and the replay cut. Preserve one six-item original reference and the three suffixes (original, Q4_K, Q5_K), shared FP32 projection operands and cast, eager attention and disabled cache. Score only the final real position. [Frozen prompts and thresholds](runs/c3-sizing/config.json) · [Sandbox](runs/c3-resumed/offline.sh) · [Model runner](runs/c3-resumed/run.py) · [Saved controls](runs/c3-resumed/verification.json) |
| LP1 | Preserve the row lists, tile starts, excluded rows and eight arms in the plan. The historical command in each of `pair-apparatus`, `pair-cal` and `pair-eval` was `bash ../pair-apparatus/launch.sh`. After fixtures pass, freeze the input identities, numerical code and local bindings. Generate both maps and all selectors on calibration rows only. Verify the lock and its timestamp before opening evaluation weights. Compare map, BF16 input and output digests with the records. Decode and invert each arm before pooling SSE and reference energy. [Plan](runs/pair-apparatus/plan.json) · [Historical freeze](runs/pair-apparatus/freeze.json) · [Calibration lock](runs/pair-cal/lock.json) · [Evaluation start](runs/pair-eval/started.json) · [Closure checks](runs/pair-eval/close.py) |

The staging script shows how the original run verified the publisher identities and produced device, inode, size and mtime records. Those fields describe the new verified mount on any reproducer's machine. Obtain the two publisher metadata files named in the staging request before running that procedure. Omitted instrument source extracts can be recreated from the cited ggml revisions. The public audit above is directly runnable. Scientific remeasurement requires this local setup and was not performed during publication. [Staging request extract](runs/c3-resume/checkpoint.json) · [Historical acquisition config](runs/c3-staging/config.json) · [Format sources](REFERENCES.md)

## Resource accounting

The nonoverlapping exploration and execution clocks below mix observed active wall time and conservative upper bounds. They describe recorded phases, excluding gaps between grants, unmetered planning, publication and user time. C2 already includes both C1 continuations. C3's execution subtotal includes its blocked preflight. Staging has its own account.

| Account | Recorded seconds | Scope |
|---|---:|---|
| C1 through C2 | 1,044.75 | C1 family 754.30 plus C2 290.45. [C1B](runs/c1b-s5/resources.json) · [C2 cumulative](runs/c2-decision/resources.json) |
| C3 preflight and execution | 644.50 | Cumulative upper bound, one reference batch and three suffix replays. Peak model-worker RSS 4,114,374,656 bytes. [C3](runs/c3-resumed/resources.json) |
| R1 | 209.16 | Upper bound, fixtures and one scoring launch. [R1](runs/r1-screen/resources.json) |
| W0 | 257.85 | Observed investigation, five source lookups. [W0](runs/w0-wavelet/resources.json) |
| W1/W2 | 231.58 | Combined upper bound, fixtures, pilot and expansion. [W1/W2](runs/w2-screen/resources.json) |
| LP1 | 273.81 | Upper bound, three launches, 1,310,720 local BF16 bytes read, 2,908,584 bytes encoded across eight alternatives. [LP1](runs/pair-eval/resources.json) |
| Checkpoint staging, separate | 1,035.72 | 21 files fetched, two reused, 55,575,951,612 verified snapshot bytes. Peak staging disk upper bound 55,577,264,128 bytes. [Staging](runs/c3-staging/resources.json) |

Using unrounded entries, the six non-staging accounts sum to **2,661.65 seconds**; adding recorded staging elapsed time gives **3,697.37 seconds (61.62 minutes)** of phase accounting. Metered response bodies sum to **55,588,537,124 bytes (51.77 GiB)**, comprising 12,228,894 through C2 and 55,576,308,230 in staging including redirects. W0 lookup traffic and transport overhead have no byte meter in these figures.

Recorded child CPU time for C1/C1A/C1B, C2, R1, W1/W2 and LP1 sums to **4.276957 CPU seconds**. A separate S0 bookkeeping invocation reported 0.030368 self CPU seconds. C3 model CPU time, whole-project CPU and wall time, total disk high-water mark, simultaneous system RSS, energy, interactive AI tokens and total cost are unknown. Per-stage limits, per-process peaks and proposed budgets cannot supply those totals. No GPU experiment ran. [C1](runs/s5-decision/resources.json) · [C1A](runs/c1a-s5/resources.json) · [S0 extract](setup-accounting.json) · [Arithmetic](verify_archive.py)
