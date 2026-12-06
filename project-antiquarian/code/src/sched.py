"""Stage B: exact schedules on sampled tile-cells, with proofs, storage and T2.

One record per (tile-cell, control, seed, mode). Formation counts are exact
scalar adds from executed-and-proven schedules; R4 keeps the best of one
deterministic and `r4_tries` randomized tie-breaking runs; "best" is the
minimum valid formation over {R1, R2h, R4} (overlapping opportunities are never
summed: every count comes from one concrete schedule).
"""
from __future__ import annotations

import math
import numpy as np

import census as CN
import costmodel as CM
import ggufraw as G
import reuse as R

CODE_BITS = {"Q8_0": 8, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "IQ4_XS": 4}
META_BPW = {"Q8_0": 0.5, "Q4_K": 0.5, "Q5_K": 0.5, "Q6_K": 0.5625, "IQ4_XS": 0.25}


def native_bpw(fmt):
    return CODE_BITS[fmt] + META_BPW[fmt]


def tile_cell(X, fmt, mode, hs, r4_tries, rng, proof_numeric):
    Mt, B = X.shape
    cb = CODE_BITS[fmt]
    rows = R.row_terms(X, mode)
    K = sum(len(t) + (1 if c != 0 else 0) for c, t in rows)
    uses_T = any(c != 0 for c, _ in rows)
    T_adds, T_nodes = (B - 1, 1) if uses_T else (0, 0)
    comb = R.combine_ops(rows)
    rec = {"K": K, "uses_T": uses_T, "comb_adds": comb[0], "comb_muls": comb[1], "comb_shifts": comb[2]}
    ok = True
    # R1
    f1 = R.r1(rows)
    ok &= R.prove(X, rows, lambda r, tm: [tm])
    excl = sum(int(np.count_nonzero(X[r] == c)) for r, (c, _) in enumerate(rows))
    act_loads = Mt * B - excl
    rec["R1"] = f1
    nT = sum(1 for c, _ in rows if c != 0)          # rows that read the shared T
    rec["T2_R1"] = {p: CM.rep_cost(p, shared_adds=T_adds, shared_nodes=T_nodes, Mt=Mt, loads=act_loads + nT,
                                   unpacks=act_loads + K, adds=f1, mads=K) for p in CM.PARAMS}
    rec["bits_R1sorted"] = R.storage_r1_sorted(rows, B, cb)
    # R2
    best = ("R1", f1)
    for h in hs:
        a2, nodes, reps = R.r2(X, rows, h)
        okh = R.prove(X, rows, lambda r, tm, reps=reps: reps[(r, tm)])
        ok &= okh
        sh = sum(R.popc(m) - 1 for m in nodes)
        priv_adds = a2 - sh
        loads = sum(len(v) for v in reps.values())
        rec[f"R2h{h}"] = a2
        rec[f"T2_R2h{h}"] = {p: CM.rep_cost(p, shared_adds=sh + T_adds, shared_nodes=len(nodes) + T_nodes, Mt=Mt,
                                            loads=loads + nT, unpacks=loads + K,
                                            adds=priv_adds, mads=K) for p in CM.PARAMS}
        rec[f"bits_R2h{h}"] = R.storage_r2(X, h, cb)
        if a2 < best[1]:
            best = (f"R2h{h}", a2)
    # R4
    bestr4 = None
    for i in range(1 + r4_tries):
        out = R.r4(rows, B, rng=None if i == 0 else rng)
        if bestr4 is None or out[0] < bestr4[0]:
            bestr4 = out
    a4, nnew, T, lb, (nodes4, rep4) = bestr4
    ok &= R.prove(X, rows, lambda r, tm: rep4.get(tm, [tm])) and R.prove_nodes(nodes4, B)
    if proof_numeric:
        ok &= R.numeric_check(X, rows, lambda r, tm: rep4.get(tm, [tm]), rng, nvec=16)
    rec["R4"] = a4
    rec["R4_new"] = nnew
    rec["LB"] = lb
    rec["distinct_targets"] = T
    # R4 as shared target sums: every distinct target (|S|>=2) is a shared node
    rec["T2_R4"] = {p: CM.rep_cost(p, shared_adds=a4 + T_adds, shared_nodes=nnew + T + T_nodes, Mt=Mt,
                                   loads=K, unpacks=2 * K, adds=0, mads=K) for p in CM.PARAMS}
    rec["bits_R4"] = R.storage_r4(rows, nnew, B, cb, rep4)
    if a4 < best[1]:
        best = ("R4", a4)
    rec["best"] = best[0]
    rec["best_formation"] = best[1]
    rec["proof_ok"] = bool(ok)
    return rec


def run_tensor(C, fmt, meta, *, B, Mts, n_cells, n_tiles, controls, hs=(2, 4, 8), r3_ks=(2, 4, 8),
               modes=("plain", "ref"), r4_tries=2, seed=0, numeric_frac=0.02):
    """C: full coefficient matrix. Returns list of records."""
    M, N = C.shape
    rng = np.random.default_rng(seed)
    cells = np.sort(rng.choice(N // B, size=min(n_cells, N // B), replace=False))
    recs = []
    for kind, s in controls:
        Xall = CN.control(C, kind, B, fmt, seed * 1000 + 17 * s + 1) if kind != "real" else C
        for Mt in Mts:
            nt = M // Mt
            tiles = np.sort(np.random.default_rng(seed + Mt).choice(nt, size=min(n_tiles, nt), replace=False))
            for c in cells:
                for t in tiles:
                    X = Xall[t * Mt:(t + 1) * Mt, c * B:(c + 1) * B].astype(np.int64)
                    base = dict(meta, B=B, Mt=int(Mt), cell=int(c), tile=int(t), control=kind, seed=int(s))
                    for mode in modes:
                        r = tile_cell(X, fmt, mode, hs, r4_tries, rng, rng.random() < numeric_frac)
                        recs.append(dict(base, mode=mode, **r))
                    for k in r3_ks:
                        if k > B:
                            continue
                        r3 = R.r3(X, k, CODE_BITS[fmt])
                        cost = {p: CM.rep_cost(p, shared_adds=r3["prod_adds"], shared_mads=r3["prod_muls"],
                                               shared_nodes=r3["D_mean"] * math.ceil(B / k), Mt=Mt,
                                               loads=r3["cons_loads"], unpacks=r3["cons_loads"],
                                               adds=r3["cons_adds"], mads=0) for p in CM.PARAMS}
                        recs.append(dict(base, mode=f"R3k{k}", T2_R3=cost, **r3))
    return recs
