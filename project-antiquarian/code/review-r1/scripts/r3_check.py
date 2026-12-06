"""POST-HOC supplementary executed check of R3k (review resolution r1, 2026-12-06).
Not part of the frozen A1 experiment: the frozen run executed coefficient-propagation
proofs only for R1/R2h/R4 (plus an R4-only numeric check). R3k is exact by construction;
this script executes that construction on the held-out A tiles actually sampled at
Mt = 64 (real data, both domains) and checks it.

For every real R3k record (k in {2,4,8}) at Mt = 64 it rebuilds the tile from the decoded
coefficients (frozen run.load_coef) and checks:
  counts      reuse.r3 (frozen code) on the rebuilt tile reproduces every recorded field
              (prod_adds, prod_muls, cons_adds, cons_loads, storage_bits, D_mean, D_max);
  partition   the segments (floor(B/k) of width k, then the remainder) partition 0..B-1;
  dictionary  an independent dictionary (np.unique on each segment, this script) and its
              per-row indices reconstruct the tile exactly, and every dictionary pattern
              occurs in the tile (observed dictionary);
  evaluation  the dictionary schedule (one partial dot per non-zero pattern, each row adds
              its non-zero segment partials) equals X @ x exactly in int64 for 3 extreme
              and 16 seeded random int8 vectors (range -128..127);
  magnitude   the largest |intermediate| seen (pattern prefix sums, row prefix sums) is
              recorded and checked against the analytic bound 128*B*max|c| and 2^24.

Usage: r3_check.py <sched.jsonl> <out.jsonl> [workers]
"""
from __future__ import annotations

import collections, json, os, sys, time, zlib
from multiprocessing import Pool

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
sys.path.insert(0, SRC)
import reuse as R
import run as RUN
from sched import CODE_BITS

MT = 64
FIELDS = ("prod_adds", "prod_muls", "cons_adds", "cons_loads", "storage_bits", "D_mean", "D_max")


def check_tile(X, k, rec, rng):
    Mt, B = X.shape
    out = {"counts_ok": True, "partition_ok": True, "dict_ok": True, "eval_ok": True}
    r = R.r3(X, k, CODE_BITS[rec["fmt"]])
    bad = [f for f in FIELDS if r[f] != rec[f]]
    if bad:
        out["counts_ok"] = False; out["count_mismatch"] = bad
    widths = [k] * (B // k) + ([B % k] if B % k else [])
    cols = np.concatenate([np.arange(o, o + w) for o, w in zip(np.cumsum([0] + widths[:-1]), widths)])
    out["partition_ok"] = bool(np.array_equal(np.sort(cols), np.arange(B)) and len(cols) == B)
    xs = [np.full(B, -128), np.full(B, 127), np.where(np.arange(B) % 2, 127, -128)]
    xs += [rng.integers(-128, 128, B) for _ in range(16)]
    Xv = np.stack(xs, 1).astype(np.int64)                      # B x nv
    y = np.zeros((Mt, Xv.shape[1]), np.int64)
    first = np.ones(Mt, bool)
    maxabs = 0
    o = 0
    for w in widths:
        seg = X[:, o:o + w].astype(np.int64)
        pats, inv = np.unique(seg, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        if not np.array_equal(pats[inv], seg) or len(np.unique(inv)) != len(pats):
            out["dict_ok"] = False
        nz = np.any(pats != 0, axis=1)
        pre = np.cumsum(pats[:, :, None] * Xv[o:o + w][None, :, :], axis=1)   # pattern prefix sums
        P = pre[:, -1, :]
        maxabs = max(maxabs, int(np.abs(pre[nz]).max()) if nz.any() else 0)
        use = nz[inv]
        y[use] += P[inv[use]]
        maxabs = max(maxabs, int(np.abs(y).max()))             # row accumulator after each add
        first &= ~use
        o += w
    direct = X.astype(np.int64) @ Xv
    out["eval_ok"] = bool(np.array_equal(y, direct))
    out["max_abs_intermediate"] = maxabs
    out["bound"] = 128 * B * int(np.abs(X).max()) if X.size else 0
    out["within_bound"] = maxabs <= max(out["bound"], 0) and maxabs < 2 ** 24
    return out


def job(args):
    path, name, recs = args
    os.nice(10)
    t0, c0 = time.time(), time.process_time()
    fmt, C = RUN.load_coef(path, name)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    res = collections.Counter()
    worst = 0
    mism = []
    for rec in recs:
        B = rec["B"]
        X = C[rec["tile"] * MT:(rec["tile"] + 1) * MT, rec["cell"] * B:(rec["cell"] + 1) * B]
        k = int(rec["mode"][3:])
        o = check_tile(X, k, rec, rng)
        res["n"] += 1
        for f in ("counts_ok", "partition_ok", "dict_ok", "eval_ok", "within_bound"):
            res[f] += int(o[f])
        worst = max(worst, o["max_abs_intermediate"])
        if not o["counts_ok"] and len(mism) < 5:
            mism.append(o.get("count_mismatch"))
    return {"file": os.path.basename(path), "tensor": name, "fmt": fmt, **res, "max_abs_intermediate": worst,
            "count_mismatch_examples": mism, "seconds": round(time.time() - t0, 1),
            "cpu_seconds": round(time.process_time() - c0, 1)}


if __name__ == "__main__":
    inp, out_path = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    keep = ("file", "tensor", "fmt", "domain", "B", "cell", "tile", "mode") + FIELDS
    by = collections.defaultdict(list)
    for line in open(inp):
        if '"control": "real"' not in line or '"mode": "R3k' not in line or f'"Mt": {MT},' not in line:
            continue
        d = json.loads(line)
        if d["Mt"] == MT and d["control"] == "real" and d["mode"].startswith("R3k"):
            by[(d["file"], d["tensor"])].append({k: d[k] for k in keep})
    paths = {os.path.basename(p): p for p in RUN.SPLITS["dev"]["files"]()}
    jobs = sorted(((paths[f], t, v) for (f, t), v in by.items()), key=lambda j: -len(j[2]))
    print(f"[r3check] {len(jobs)} tensors, {sum(len(j[2]) for j in jobs)} R3k records, {workers} workers", flush=True)
    t0 = time.time()
    tot = collections.Counter()
    with Pool(workers, maxtasksperchild=4) as pool, open(out_path, "w") as fo:
        for i, r in enumerate(pool.imap_unordered(job, jobs), 1):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            for f in ("n", "counts_ok", "partition_ok", "dict_ok", "eval_ok", "within_bound", "cpu_seconds"):
                tot[f] += r.get(f, 0)
            tot["max"] = max(tot["max"], r["max_abs_intermediate"])
            if i % 25 == 0 or i == len(jobs):
                print(f"[r3check] {i}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print(f"[r3check] records {tot['n']}: counts {tot['counts_ok']} partition {tot['partition_ok']} dict {tot['dict_ok']} "
          f"eval {tot['eval_ok']} within-bound {tot['within_bound']}; max |intermediate| {tot['max']}; "
          f"wall {time.time()-t0:.0f}s, measured worker CPU {tot['cpu_seconds']:.0f}s", flush=True)
