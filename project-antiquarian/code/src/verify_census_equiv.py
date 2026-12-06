"""Equivalence of the optimized census (census_chunked + tuple_stats_fast) with the
original census(), across every supported quantization format present in the
development files. Development tensors only (even-numbered layers and output).

Usage: verify_census_equiv.py <out.jsonl> [workers]

Per tested tensor and analysis domain (A and MMVQ):
  1. tuple_stats_fast == tuple_stats, element-wise, for h in {2,4,8}, on the real
     matrix and on one C2 and one C1 realization (exact integer/float equality).
  2. real data: census_chunked(real) vs census(real), every field; chunk sizes 512
     (production) and 128.
  3. controls draw-for-draw: census_chunked draws controls per row block, so it is
     not draw-identical to census(). The exact control matrix census_chunked used is
     rebuilt here with the same generator sequence and passed to census() as data;
     every shared field must then agree.
Floating fields are compared exactly and by max relative difference (summation
order differs between the whole-matrix and blocked means).
"""
from __future__ import annotations

import json, os, sys, time, zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import census as CN
import ggufraw as G
import run as RUN

KINDS = [("real", 0), ("C2", 0), ("C2", 7), ("C1", 0), ("C1", 1)]


def chunked_control(C, fmt, B, kind, seed, seed0, rows_per_chunk):
    """Rebuild the control matrix census_chunked draws (same generator sequence)."""
    rng = np.random.default_rng(seed0 * 1000 + seed)
    M, N = C.shape
    parts = []
    for r0 in range(0, M, rows_per_chunk):
        X = C[r0:r0 + rows_per_chunk]
        if kind == "C2":
            m = X.shape[0]
            X = rng.permuted(X.reshape(m, N // B, B), axis=2).reshape(m, N)
        elif kind == "C1":
            X = G.idx_to_coef(fmt, rng.integers(0, G.ALPHABET[fmt], size=X.shape)).astype(np.int16)
        parts.append(X)
    return np.concatenate(parts)


def compare(a, b, skip=()):
    exact, maxrel, mism = 0, 0.0, []
    for k in a:
        if k in skip or k not in b:
            continue
        x, y = a[k], b[k]
        if isinstance(x, list):
            ok = x == y
            exact += ok
            if not ok:
                mism.append(k)
            continue
        if x == y:
            exact += 1
            continue
        rel = abs(x - y) / max(abs(x), abs(y), 1e-300)
        maxrel = max(maxrel, rel)
        if rel > 1e-9:
            mism.append(k)
    return exact, maxrel, mism


def job(args):
    path, name = args
    os.nice(10)
    t0 = time.time()
    fmt, C = RUN.load_coef(path, name)
    seed0 = zlib.crc32(name.encode()) % 1000
    out = []
    for dom, B in RUN.domains(fmt).items():
        rec = {"file": os.path.basename(path), "tensor": name, "fmt": fmt, "domain": dom, "B": B,
               "M": int(C.shape[0]), "N": int(C.shape[1])}
        # 1. tuple_stats_fast vs tuple_stats on identical inputs
        ts_ok = True
        for kind, seed in [("real", 0), ("C2", 0), ("C1", 0)]:
            X = chunked_control(C, fmt, B, kind, seed, seed0, 512) if kind != "real" else C
            for h in (2, 4, 8):
                O1, p1 = CN.tuple_stats(X, B, h)
                O2, p2 = CN.tuple_stats_fast(X, B, h)
                ts_ok &= bool(np.array_equal(O1, O2) and np.array_equal(p1, p2))
        rec["tuple_stats_fast_identical"] = ts_ok
        # 2. real data, two chunk sizes
        ref = CN.census(C, fmt, B, [("real", 0)], seed0=seed0)["real:0"]
        for rpc in (512, 128):
            ch = CN.census_chunked(C, fmt, B, [("real", 0)], seed0=seed0, rows_per_chunk=rpc)["real:0"]
            e, mr, mm = compare(ref, ch, skip=("analytic_c2_support_sampled",))
            rec[f"real_rpc{rpc}"] = {"fields_exact": e, "max_rel": mr, "mismatch": mm}
        # 3. controls, draw-for-draw via the rebuilt control matrix
        ch = CN.census_chunked(C, fmt, B, KINDS[1:], seed0=seed0)
        ctl = {}
        for kind, seed in KINDS[1:]:
            X = chunked_control(C, fmt, B, kind, seed, seed0, 512)
            ref = CN.census(X, fmt, B, [("real", 0)], seed0=seed0)["real:0"]
            real_only = ("analytic_c2_support_mean", "analytic_c2_support_sampled", "entropy_bits",
                         "coef_min", "coef_max", "n_distinct_coef")
            e, mr, mm = compare(ch[f"{kind}:{seed}"], ref, skip=real_only)
            ctl[f"{kind}:{seed}"] = {"fields_exact": e, "max_rel": mr, "mismatch": mm}
        rec["controls"] = ctl
        rec["pass"] = bool(ts_ok and not rec["real_rpc512"]["mismatch"] and not rec["real_rpc128"]["mismatch"]
                           and all(not v["mismatch"] for v in ctl.values()))
        out.append(rec)
    for r in out:
        r["seconds"] = round(time.time() - t0, 1)
    return out


def pick_tensors():
    """Per (file, supported type): smallest, a 4096-row and a largest tensor among
    development-scope tensors (even-numbered layers, 7 roles, output)."""
    sel = []
    for path, name, role, layer, depth in RUN.tensor_jobs("dev"):
        sel.append((path, name))
    by = {}
    for path, name in sel:
        g = G.GGUF(path)
        t = g.tensors[name]
        by.setdefault((path, t["type"]), []).append((t["M"] * t["N"], t["M"], name))
    jobs = []
    for (path, typ), items in sorted(by.items()):
        items.sort()
        chosen = {items[0][2], items[-1][2]}
        mid = [x for x in items if x[1] == 4096]
        if mid:
            chosen.add(mid[len(mid) // 2][2])
        jobs += [(path, n) for n in sorted(chosen)]
    return jobs


if __name__ == "__main__":
    out_path = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = pick_tensors()
    print(f"[equiv] {len(jobs)} tensors, {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers, maxtasksperchild=2) as pool, open(out_path, "w") as fo:
        for recs in pool.imap_unordered(job, sorted(jobs, key=lambda j: -os.path.getsize(j[0]))):
            for r in recs:
                fo.write(json.dumps(r) + "\n")
                print(f'[equiv] {r["fmt"]:7s} {r["domain"]:4s} {r["tensor"]:28s} pass={r["pass"]} '
                      f'real_maxrel={r["real_rpc512"]["max_rel"]:.1e} {time.time()-t0:.0f}s', flush=True)
            fo.flush()
    ru = __import__("resource")
    s, c = ru.getrusage(ru.RUSAGE_SELF), ru.getrusage(ru.RUSAGE_CHILDREN)
    print(f"[equiv] wall {time.time()-t0:.0f}s cpu {s.ru_utime+s.ru_stime+c.ru_utime+c.ru_stime:.0f}s", flush=True)
