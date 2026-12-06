# Reproduction

There are three levels, from cheapest to most complete:
1. **Audit:** checks the published record. Standard library only; seconds.
2. **Fixtures:** exercise the mathematics on synthetic tiles. Needs NumPy; seconds.
3. **Re-run:** regenerates the results from the public weights. Hours of CPU and about 28 GB of downloads.

**Verification status**

| Level | Status |
|---|---|
| 1. Audit | Executed on the exact publication tree, in a clean checkout |
| 2. Fixtures | Executed on the exact publication tree, in a clean checkout |
| 3. Full re-run | **Not executed end to end from this public tree; full public reproduction remains unverified.** No new experimental run was authorized |

Of level 3, only two steps were exercised: workspace preparation (`reproduce/workspace.py init`) and weight-identity verification (`reproduce/workspace.py verify-weights`, against the originally staged files). The original experiment ran the same code from the private archive.

Do every level from a **separate clone or worktree**, never inside a working copy you care about.

```sh
git clone https://github.com/CimTS/failed-research.git antiquarian-audit
cd antiquarian-audit/project-antiquarian
```

## 1. Audit the published record

```sh
sha256sum --quiet -c SHA256SUMS
python3 -IB verify_archive.py
```

`verify_archive.py` imports no scientific code and needs no model. It:
- checks that `SHA256SUMS` covers every published file;
- checks the original-to-public digests in `source-inventory.tsv`.

It recomputes from the saved results:
- the S and E gate decisions, Holm adjustments and admission booleans;
- the proof-flag totals and failures;
- the minimum storage ratios (1.044 / 1.074 / 1.070);
- the optimistic IQ4_XS ratios;
- the held-out comparison (0 contradictions, 1 discrepancy);
- the S-L1 rule (0/5; layer 0 4/5);
- the R3k8 dictionary size D ≥ 63.99 of Mt = 64;
- the prefill all-c flags;
- the post-hoc uncertainty claims;
- the per-format arithmetic bounds.

**What the audit establishes, and what it does not**
- It validates every published file against its public hash.
- It validates the **public side** of the recorded original-to-public correspondence in `source-inventory.tsv`:
  - each public digest matches the file;
  - files marked as verbatim copies record the same original and public digest;
  - derived files record different ones.
- The recorded **original** digests describe private files that are not published. Independent confirmation against those originals requires access to them. Only the independent AI reviewer has checked this correspondence.
- Sanitized files (`PROTOCOL.md`, and three code files with private paths removed) have new digests. They are **not** byte-identical to the private originals and do not carry their hashes.

## 2. Mathematical fixtures

```sh
python3 -IB fixtures/verify_fixtures.py
```

Requires Python 3 and NumPy (tested with Python 3.14.10 and NumPy 2.5.5). The script runs the published schedule code on synthetic integer tiles for every format and domain, and checks:
- R1, R2h and R4 schedules with their coefficient-propagation, node-disjointness and numeric proofs;
- R3k dictionary reconstruction and exact evaluation;
- that the C2 control preserves row-cell histograms;
- that observed intermediates stay within the bound of [METHODOLOGY.md §7.1](METHODOLOGY.md);
- that a deliberately corrupted schedule is rejected.

## 3. Full re-run from public inputs

**Requirements**
- Linux, Python 3 and NumPy.
- About 30 GB of free disk, with the staging tool's 20% free-space reserve on top.
- Network access to Hugging Face, `curl` (used by `stage.py`), and git to fetch llama.cpp.

Run the following block in **bash**: the Gate 0 loop relies on word splitting.

**Cost.** The original held-out run took 14.7 CPU-hours (3.2 h wall with 4–6 workers); development was similar. Timings were taken on a shared host and are indicative only.

**Workspace and weights.** Three steps are required, in this order:

1. **Initialize a fresh workspace** with `reproduce/workspace.py init`. It:
   - copies `code/` to `$WORK/a1`;
   - creates `staging/.partial`, `staging/payloads` and `staging/ref-src`. `stage.py` fails on a fresh workspace unless `staging/.partial` exists;
   - moves the published acquisition records to `a1/manifests/staged.published.jsonl`, and starts an empty `a1/manifests/staged.jsonl`. `stage.py` appends one record per downloaded file, so this avoids duplicate acquisition records.
2. **Stage the weights** with `stage.py`. It needs `curl`. It checks each download against the size and SHA-256 that the Hugging Face API reports for the pinned revision. A file that already exists in `staging/payloads` is **skipped without re-verification**.
3. **Verify the weight identities** with `reproduce/workspace.py verify-weights`. This step is **mandatory**. It hashes every weight file, **including any that `stage.py` skipped**, and requires its size and SHA-256 to equal the published records. It also checks that the new acquisition records have no duplicates and agree with the published ones. Do not continue if it fails.

```sh
WORK=/path/to/new-workspace                          # new and empty, outside this checkout
python3 -IB reproduce/workspace.py init "$WORK"      # run from project-antiquarian/
export A1_ROOT="$WORK"

# Pinned public weights (pilot: add "pilot"; the heldout-B/C sets are listed but were never run)
python3 -I "$WORK/a1/tools/stage.py" "$WORK/a1/manifests/acquisition.json" dev

# Mandatory: every weight file must match the published size and SHA-256
python3 -IB reproduce/workspace.py verify-weights "$WORK" dev

# gguf-py oracle (Gate 0 only), at the pinned llama.cpp revision; read, never built
git clone https://github.com/ggml-org/llama.cpp "$WORK/staging/ref-src/llama.cpp"
git -C "$WORK/staging/ref-src/llama.cpp" checkout 7258196bf3df9cd7d78e8a00111f5412cf8c55da
cp -r "$WORK/staging/ref-src/llama.cpp/gguf-py" \
      "$WORK/staging/ref-src/gguf-py-7258196bf3df9cd7d78e8a00111f5412cf8c55da"

cd "$WORK/a1" && mkdir -p work && cd work
# Gate 0 (the exact command used: note --rows 64)
for f in "$WORK"/staging/payloads/bartowski__Mistral-7B-Instruct-v0.3-GGUF/*/*.gguf; do
  python3 -I ../src/gate0_parser.py "$f" --rows 64 --all-tensors > "gate0-parser-$(basename "$f" .gguf).json"
done
P="$WORK/staging/payloads/bartowski__Mistral-7B-Instruct-v0.3-GGUF/61fd4167fff3ab01ee1cfe0da183fa27a944db48/Mistral-7B-Instruct-v0.3"
for ft in "Q4_K_M blk.2.attn_q.weight" "Q4_K_M blk.2.ffn_down.weight" "Q5_K_M blk.2.attn_q.weight" \
          "Q6_K blk.2.attn_q.weight" "Q8_0 blk.2.attn_q.weight" "IQ4_XS blk.2.attn_q.weight"; do
  set -- $ft; python3 -I ../src/gate0_invariants.py "$P-$1.gguf" "$2" >> gate0-invariants.jsonl
done

# Development
A1_WORKERS=4 python3 -I ../src/run.py census dev dev-census.jsonl
python3 -I ../src/census_summary.py dev-census.jsonl dev-census-summary.json
python3 -I ../src/census_c2_check.py dev-census.jsonl dev-census-c2check.jsonl 3
A1_WORKERS=6 python3 -I ../src/run.py sched dev dev-sched.jsonl
python3 -I ../src/aggregate.py dev-sched.jsonl dev-agg-A.json --domain A
python3 -I ../src/aggregate.py dev-sched.jsonl dev-agg-MMVQ.json --domain MMVQ
python3 -I ../src/gates.py dev-agg-A.json --use-frozen ../prereg/frozen-candidates-A.json > dev-gates-A.json
python3 -I ../src/gates.py dev-agg-MMVQ.json --use-frozen ../prereg/frozen-candidates-MMVQ.json > dev-gates-MMVQ.json
python3 -I ../src/prefill.py dev-agg-A.json dev-prefill.json
python3 -I ../src/layer_sched.py dev 0 dev-L0-sched.jsonl 5 && python3 -I ../src/role_s.py dev-L0-sched.jsonl dev-L0-role-s.json

# Held-out A: the split guard requires ../prereg/FROZEN, which is included
A1_WORKERS=4 python3 -I ../src/run.py census heldout-A heldout-A-census.jsonl
python3 -I ../src/census_c2_check.py heldout-A-census.jsonl heldout-A-census-c2check.jsonl 3
A1_WORKERS=6 python3 -I ../src/run.py sched heldout-A heldout-A-sched.jsonl
python3 -I ../src/layer_sched.py heldout-A 1 heldout-A-L1-sched.jsonl 5
bash ../tools/heldout_a_analysis.sh

# Post-hoc review analyses
cd ../review-r1 && mkdir -p results
python3 -I scripts/tensor_identity.py results/tensor-identity.jsonl \
    "$WORK"/staging/payloads/bartowski__Mistral-7B-Instruct-v0.3-GGUF/*/*.gguf
python3 -I scripts/posthoc_stats.py census ../work/heldout-A-census.jsonl results/tensor-identity.jsonl results/posthoc-census-heldout-A.json
python3 -I scripts/posthoc_stats.py sched ../work/heldout-A-sched.jsonl results/tensor-identity.jsonl \
    ../prereg/frozen-candidates-A.json ../prereg/frozen-candidates-MMVQ.json \
    ../work/heldout-A-agg-A.json ../work/heldout-A-agg-MMVQ.json results/posthoc-sched-heldout-A.json
python3 -I scripts/r3_check.py ../work/heldout-A-sched.jsonl results/r3-check-heldout-A.jsonl 3
```

**Notes on the original run**
- The original passed `--freeze` to `gates.py` on development, to write the frozen candidate files. The published files are those outputs.
- The development pipeline used the analysis order in [PROTOCOL.md](PROTOCOL.md).
- `run.py` caps workers through `work/MAX_WORKERS`, if that file is present.
- The original ran at `nice -n 10`.

**What should match**
- Seeds are fixed: crc32 of the tensor name, bootstrap seed 0. A re-run should reproduce every record's scientific fields.
- Records also carry timing fields and are written in completion order, so file hashes will differ. Compare the derived JSON files in [results/](results/) instead. Gate decisions and counts should match exactly; floating-point aggregates should match up to summation-order rounding.
- The hashes of the original raw outputs are in [evidence/raw-outputs.SHA256SUMS](evidence/raw-outputs.SHA256SUMS), for identity only.

**Bit-for-bit claims, verified by the independent reviewer**
- The post-hoc scripts reproduce their published outputs byte for byte from the original raw records.
- Scheme O reproduces the frozen estimates and intervals exactly.
