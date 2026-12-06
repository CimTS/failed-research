"""Corrected census control check (2026-12-05): closed-form pair-support
expectations evaluated on the SAME sampled tiles as the empirical support.

Usage: census_c2_check.py <census.jsonl> <out.jsonl> [workers]

Background. census_chunked records support_mean over 16 sampled Mt=64 tiles but
analytic_c2_support_mean over the whole tensor, so the two differ by tile-sampling
error (max 4.2% relative, on blk.0.attn_q in every development file). That
original comparison is preserved unchanged in the census records; this script adds
the corrected one without re-running the census.

Per (tensor, domain) it rebuilds the census's tile choice and its C2/C1 draws (the
generator sequence of census_chunked, verified draw-for-draw by
verify_census_equiv.py) and reports:
  identity:   |support_mean(real) - E_tiles(real)|. The mean over all pairs of a
              row-cell is a function of its value multiset, so these agree up to
              float rounding; this validates the support computation itself.
  C2 multiset:|support_mean(C2:s) - E_tiles(real)| for each stored seed; C2 keeps
              every row-cell multiset, so these also agree up to rounding.
  rebuild:    the rebuilt draws reproduce each stored C2/C1 support_mean.
  C2 position uniformity (the substantive control test): for each within-cell pair
              position (i,j), the support count summed over sampled row-cells has
              mean sum(p_rc) and variance sum(p_rc(1-p_rc)) under a uniform
              shuffle. z per position; mean z^2 should be ~1 and max|z| consistent
              with the number of positions. Reported for every C2 seed and,
              descriptively, for the real data (positional structure).
  C1:         stored support_mean vs the closed form Mt * sum_{v!=0} q_v^2.
"""
from __future__ import annotations

import json, os, sys, time, zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import census as CN
import ggufraw as G
import run as RUN
from verify_census_equiv import chunked_control

MT, NTILES = 64, 16


def tile_rows(M, seed0):
    nt = M // MT
    return sorted(np.random.default_rng(seed0 * 7 + 1).choice(nt, size=min(NTILES, nt), replace=False).tolist())


def tile_stats(X, tiles, B):
    """Per position support sums, expectation and variance over the sampled tiles."""
    iu, ju = np.triu_indices(B, 1)
    obs = np.zeros(len(iu))
    mean_sup, e_sum, v_sum, nrc, ncell = 0.0, 0.0, 0.0, 0, 0
    for t in tiles:
        Xt = X[t * MT:(t + 1) * MT]
        Y = Xt.reshape(MT, -1, B)
        a, b = Y[:, :, iu], Y[:, :, ju]
        s = ((a == b) & (a != 0))
        obs += s.sum((0, 1))
        mean_sup += s.sum(0).sum()          # sum over cells and pairs of per-tile support
        ncell += Y.shape[1]
        S = np.sort(Xt.reshape(-1, B), axis=1)
        F = np.ones_like(S, dtype=bool); F[:, 1:] = S[:, 1:] != S[:, :-1]
        st = np.flatnonzero(F.ravel()); ln = np.diff(np.append(st, S.size)); vals = S.ravel()[st]
        w = np.where(vals != 0, ln * (ln - 1), 0)
        p = np.bincount(st // B, weights=w, minlength=S.shape[0]) / (B * (B - 1))
        e_sum += p.sum(); v_sum += (p * (1 - p)).sum(); nrc += S.shape[0]
    support_mean = mean_sup / (ncell * len(iu))
    expect_tiles = e_sum / nrc * MT
    z = (obs - e_sum) / np.sqrt(v_sum) if v_sum > 0 else np.zeros_like(obs)
    return support_mean, expect_tiles, z


def job(args):
    path, name, doms, stored = args
    os.nice(10)
    t0 = time.time()
    fmt, C = RUN.load_coef(path, name)
    seed0 = zlib.crc32(name.encode()) % 1000
    tiles = tile_rows(C.shape[0], seed0)
    A = G.ALPHABET[fmt]
    vals = G.idx_to_coef(fmt, np.arange(A)).astype(np.int64)
    q_nz = float(sum((vals == v).sum() ** 2 for v in np.unique(vals) if v != 0)) / A ** 2
    out = []
    for dom in doms:
        B = RUN.domains(fmt)[dom]
        cen = stored[dom]
        sm_r, e_r, z_r = tile_stats(C, tiles, B)
        rec = {"file": os.path.basename(path), "tensor": name, "fmt": fmt, "domain": dom, "B": B,
               "tiles": tiles, "expect_tiles_real": e_r,
               "orig_analytic_whole_tensor": cen["real:0"]["analytic_c2_support_mean"],
               "orig_rel_diff": abs(cen["real:0"]["support_mean"] - cen["real:0"]["analytic_c2_support_mean"])
               / cen["real:0"]["analytic_c2_support_mean"],
               "identity_absdiff_stored_real": abs(cen["real:0"]["support_mean"] - e_r),
               "identity_absdiff_recomputed_real": abs(sm_r - e_r),
               "real_z2_mean": float((z_r ** 2).mean()), "real_zmax": float(np.abs(z_r).max()),
               "n_positions": int(z_r.size), "C2": {}, "C1": {}}
        for k, v in cen.items():
            kind, seed = k.split(":")
            seed = int(seed)
            if kind == "C2":
                X = chunked_control(C, fmt, B, "C2", seed, seed0, 512)
                sm, e, z = tile_stats(X, tiles, B)
                rec["C2"][k] = {"multiset_absdiff": abs(v["support_mean"] - e_r),
                                "rebuild_absdiff": abs(v["support_mean"] - sm),
                                "z2_mean": float((z ** 2).mean()), "zmax": float(np.abs(z).max())}
            elif kind == "C1":
                X = chunked_control(C, fmt, B, "C1", seed, seed0, 512)
                sm, _, _ = tile_stats(X, tiles, B)
                e1 = MT * q_nz
                rec["C1"][k] = {"closed_form": e1, "stored": v["support_mean"],
                                "rel_diff": (v["support_mean"] - e1) / e1 if e1 else 0.0,
                                "rebuild_absdiff": abs(v["support_mean"] - sm)}
        rec["seconds"] = round(time.time() - t0, 1)
        out.append(rec)
    return out


def summarize(path, out_path):
    """Per (format, domain): original vs corrected discrepancy, identity and multiset
    maxima, rebuild maxima, C2 position-uniformity (mean z^2, max|z| with the
    expected max for that many positions), real-data positional z^2, C1 closed form."""
    import collections, math
    G_ = collections.defaultdict(list)
    for line in open(path):
        d = json.loads(line)
        G_[(d["fmt"], d["domain"], d["B"])].append(d)
    res = {}
    for (fmt, dom, B), items in sorted(G_.items()):
        c2 = [v for d in items for v in d["C2"].values()]
        c1 = [v for d in items for v in d["C1"].values()]
        npos = items[0]["n_positions"]
        res[f"{fmt}|{dom}|B{B}"] = {
            "n_tensors": len(items), "n_positions": npos,
            "orig_rel_diff_max": max(d["orig_rel_diff"] for d in items),
            "orig_rel_diff_mean": float(np.mean([d["orig_rel_diff"] for d in items])),
            "corrected_identity_maxabs": max(max(d["identity_absdiff_stored_real"], d["identity_absdiff_recomputed_real"])
                                             for d in items),
            "corrected_C2_multiset_maxabs": max(v["multiset_absdiff"] for v in c2),
            "rebuild_C2_maxabs": max(v["rebuild_absdiff"] for v in c2),
            "rebuild_C1_maxabs": max(v["rebuild_absdiff"] for v in c1),
            "C2_z2_mean": float(np.mean([v["z2_mean"] for v in c2])),
            "C2_z2_mean_range": [float(min(v["z2_mean"] for v in c2)), float(max(v["z2_mean"] for v in c2))],
            "C2_zmax_median": float(np.median([v["zmax"] for v in c2])),
            "expected_max_abs_z_for_npos": float(math.sqrt(2 * math.log(npos))),
            "real_z2_mean": float(np.mean([d["real_z2_mean"] for d in items])),
            "real_z2_mean_range": [float(min(d["real_z2_mean"] for d in items)), float(max(d["real_z2_mean"] for d in items))],
            "C1_rel_diff_mean": float(np.mean([v["rel_diff"] for v in c1])),
            "C1_rel_diff_maxabs": float(max(abs(v["rel_diff"]) for v in c1)),
        }
    json.dump(res, open(out_path, "w"), indent=1)
    for k, o in res.items():
        print(f"{k:18s} orig max {o['orig_rel_diff_max']:.4f} | corrected id {o['corrected_identity_maxabs']:.1e} "
              f"C2 {o['corrected_C2_multiset_maxabs']:.1e} rebuild {o['rebuild_C2_maxabs']:.1e}/{o['rebuild_C1_maxabs']:.1e} "
              f"| C2 z2 {o['C2_z2_mean']:.3f} {o['C2_z2_mean_range']} | real z2 {o['real_z2_mean']:.2f} "
              f"| C1 rel {o['C1_rel_diff_mean']:+.4f}")


if __name__ == "__main__" and sys.argv[1] == "summary":
    summarize(sys.argv[2], sys.argv[3])
    sys.exit(0)

if __name__ == "__main__":
    inp, out_path = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    paths = {os.path.basename(p): p for p in RUN.SPLITS["dev"]["files"]()}
    recs = {}
    for line in open(inp):
        d = json.loads(line)
        recs.setdefault((d["file"], d["tensor"]), {})[d["domain"]] = d["census"]
    jobs = [(paths[f], t, sorted(v), v) for (f, t), v in recs.items()]
    jobs.sort(key=lambda j: -G.GGUF(j[0]).tensors[j[1]]["M"] * G.GGUF(j[0]).tensors[j[1]]["N"])
    print(f"[c2check] {len(jobs)} tensors, {workers} workers", flush=True)
    t0 = time.time()
    n = 0
    with Pool(workers, maxtasksperchild=8) as pool, open(out_path, "w") as fo:
        for rs in pool.imap_unordered(job, jobs):
            for r in rs:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            n += 1
            if n % 25 == 0 or n == len(jobs):
                print(f"[c2check] {n}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    import resource as ru
    s, c = ru.getrusage(ru.RUSAGE_SELF), ru.getrusage(ru.RUSAGE_CHILDREN)
    print(f"[c2check] wall {time.time()-t0:.0f}s cpu {s.ru_utime+s.ru_stime+c.ru_utime+c.ru_stime:.0f}s", flush=True)
