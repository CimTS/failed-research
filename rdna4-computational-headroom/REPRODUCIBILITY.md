# Reproducing the analysis

From this directory, check the published files and recalculate the B1–B3R totals with standard tools.

```sh
sha256sum --check --quiet SHA256SUMS
python3 reconcile.py
```

To recompute the pooled synchronized-wall speedup from every B3R batch:

```python
import json
from pathlib import Path
from statistics import median
rows = [json.loads(s) for s in Path("evidence/B3R/observations.jsonl").read_text().splitlines()]
def per_graph(arm):
    return [r["wall_us"] / 16 for r in rows if r["phase"] == "scored" and r["arm"] == arm]
assert len(per_graph("recurrent")) == len(per_graph("chunked")) == 10
print(median(per_graph("recurrent")) / median(per_graph("chunked")))
```

Filter the same observations by order (0 or 1) and compute (maximum − minimum) / median for each arm. Pool both sensor endpoints before taking each clock or temperature median. Divide device_us by 16 for device batch means. launch_event_us holds the 16 unsmoothed intervals. See [the frozen gates](METHODOLOGY.md).

## Reconstructing the apparatus

- B1–B2 used llama.cpp 74e7f44650e264c311e777cd894e24f9847dc050, matched Release HIP gfx1201 and Vulkan builds, Clang 23.1.5 and ROCm 7.2 interfaces. RADV was 26.0.8 on the R9700 and 26.3.1 on the RX 9070 XT. [B1 identities and matrix contract](evidence/B1/freeze.json)
- B1R's [Q4_K harness](evidence/B1R/fixture/q4.cpp) generates native 144-byte blocks and deterministic activations. Its independent decoder and dot reference check 32 rows per column. The [HIP read kernel](evidence/B1R/fixture/reference.hip) checks its reduction and times reads of the same footprint. B1R_HWMON identifies the telemetry directory.
- Compile the [B2 fixture](evidence/B2/fixture/gdn.cpp) against the pinned ggml, ggml-base and OpenSSL crypto libraries. Historical host flags included `-O3 -march=x86-64-v3 -ffp-contract=off -std=c++17`. In a working directory with scratch and results subdirectories, `gdn oracle 2048` generates the CPU reference; `gdn check 2048 PLUGIN DEVICE` runs qualification. Match input and FP64 reference hashes before timing. Set B2_HWMON to the selected device's hwmon directory. The [stage protocol](evidence/B2/protocol.md) describes admission and repetition counts.
- B3 and B3R used the [distinct upstream base and release pin](PRIOR-ART.md). The fixture-specific adapter selects the release's gfx12 BF16 source and launch header for the 2,032-token prefix, then invokes the recurrent kernel for the 16-token tail. A compile-only adapter bitcasts same-width intrinsic operands for Clang 23. The recurrent arm disables chunking. The entire external fork is a different comparator. [B3 identities](evidence/B3/identities.json)
- The [B3R harness](evidence/B3R/fixture/gdn.cpp) additionally needs the matching private ggml event header and HIP runtime. Its relative paths refer to the original stage layout. Qualified digests are in [B3R identities](evidence/B3R/identities.json). Set GGML_CUDA_DISABLE_GRAPHS on both arms. Independent GPU runs require local device discovery, compatible runtime and verification of the selected launches. Clock and thermal state affect timing.

## Integrity and exclusions

The private originals are authoritative. [Original seals](evidence/original-seals.json) identify seven verified manifests, including the B1 preparation checkpoint. Portable text manifests are retained; JSON inventories have digest-only views. [Extract origins](evidence/extract-origins.json) records original hashes and whether the published bytes match. The public manifest covers the actual published files and excludes itself. Stage-specific reports and prospective protocols are historical records.

This package contains research fixtures, measurements, and summaries. Third-party libraries, kernel code and publications are identified by references under their respective licenses. The repository license does not relicense those works. Model weights, generated binary buffers, executables, build trees, private infrastructure records and agent conversations were excluded.

Run `python3 verify_results.py` to check the read reference, Q4_K rates, three-length B2 panel, B3 reduction and B3R wall/event ratios directly from observations. These scripts perform CPU-side arithmetic only.
