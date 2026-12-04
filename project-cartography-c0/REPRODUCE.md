# Reproduce C0

To verify this publication and recompute the held-out decision from the saved measurements, run `python3 -B verify_archive.py` from this directory. This check uses only the Python standard library.

To repeat the weight-slice experiment, run from this evidence directory on the original Linux host. The checkpoint, archived publisher and staging identity receipts, and the exact CPU ggml shared library must already exist at the paths in sample.py. The measurement uses Python 3.14.10, NumPy 2.5.5 and Pillow 13.0.0. The figures also use Matplotlib 3.11.2. No package installation, network access, model manager, inference engine or GPU is needed. Keep the host's existing resource and filesystem restrictions.

Verify the delivered evidence and replay into a fresh directory. The original evidence directory stays available for comparison.

```bash
set -eu
# Start in the project-cartography-c0 directory of the checkout.
sha256sum -c SHA256SUMS
evidence_dir=$PWD
replay_dir=$(mktemp -d)
cp protocol.md sample.py geometry.py run.py launch.py decision.py summarize.py render.sh "$replay_dir/"
cd "$replay_dir"
bwrap --ro-bind / / --dev /dev --proc /proc --bind "$PWD" "$PWD" python3 -B launch.py
bash render.sh
for result in dev.json eval.json gate.json per-tile.csv summary.json correlations.csv curves.csv; do
    cmp "$evidence_dir/$result" "$result"
done
```

C0_SNAPSHOT can point to the local pinned revision directory. C0_RECEIPTS can point to the historical staging receipt directory. The original selection.json records the on-host hashes of sample.py and sampling.json. The public copies generalize local paths, so a scientific rerun produces fresh path-dependent manifest and freeze hashes. source-inventory.tsv maps original SHA-256 values to the public files.

Use the same Python, numerical libraries and hardware for bytewise comparison. On another machine identity admission requires equivalent independently verified local source provenance, and floating-point results may need a tolerance comparison. The runner compares local inode, mtime, size, read-only permissions, prior publisher identities and an across-files consistent device mapping. This evidence is specific to the verified snapshot on this host. The protected prior staging run performed full shard hashing. C0 opens only shard headers and tile payloads.

The launcher starts the metadata pass, development worker, evaluation worker and gate calculator sequentially. It fails if a prior selection or results file is already present. The development worker writes its chosen method, method-defining file hashes and development-output hash before it exits. The evaluation worker verifies these before opening any evaluation payload. Workers run single-threaded under an address-space cap of 2 GiB and a monitored 1 GiB resident-memory threshold. Any sampled worker swap aborts the run. A 480-second cumulative worker allowance and 60-second render cap leave room inside the 600-second project budget.

## Reading the evidence

- sampling.json contains the source pin, selected layer and absolute offsets, quadrant and tile coordinates, prior shard digests and locally verified header digests.
- selection.json records the development choice. gate.json records pooled, by-role and by-role-layer evaluation results. per-tile.csv has fixed-mask results, candidate SSE, relative gains, native Q4_K errors, and independent oracle bounds for all six methods.
- curves.csv stores fixed and best-magnitude errors, as both D and SSE, for every tile, family, transform and tested coefficient count. The native Q4_K payload is 36,864 bytes. At two bytes per coefficient this permits 18,432 coefficients, or 28.125%, with free support and exact values in the optimistic comparison.
- correlations.csv contains signed non-wrapping Pearson correlations and absolute/squared neighboring differences by distance and direction. dev.json and eval.json contain all geometry, squared errors, control receipts, tile hashes, Q4_K payload hashes and plotting scales. summary.json reports aggregates and independent formula checks.
- dev-geometry.npz and eval-geometry.npz use keys of the form tileID.family.field, for example attn_out-L27-Q0.native.singular. Fields row_mean, col_mean, row_var and col_var store all 256 population statistics on each axis. singular contains all 256 singular values. spectral_bins contains normalized energy for each 16 × 16 region of the DCT frequency plane. Inspect with numpy.load(..., allow_pickle=False).
- maps contains all 48 triptychs, one file per original tile. From left to right, each shows native weights, independent row/column permutations and the complete element permutation. Black is negative and white positive. Each triptych uses the native 99th percentile absolute value as its symmetric display limit. heatmaps.png shows a deterministic crop of the first evaluation tile in each role.
- startup-attempt.json, resources.json and render-resources.json retain measured resource receipts. Startup used one extra development-tile read and stopped before recording any transform or Q4_K score. The corrected loader reshaped the unchanged 65,536 BF16 values to the prescribed 256 × 256 tile.
