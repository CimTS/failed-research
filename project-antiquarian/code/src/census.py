"""Stage A census over every cell of a tensor (vectorized, bounded memory).

For a coefficient matrix C (M x N) and cell width B, per row-cell:
  distinct values, G' (distinct non-zero values), k_ref (terms under
  reference-coefficient factoring, including the T term), largest group,
  zero count; per consecutive h-row group and cell: |O_h| (distinct column
  h-tuples) and tuple pair collisions sum C(m,2); per Mt-row tile and cell:
  support of every column pair (rows in which both columns share a non-zero
  value). Controls are generated here: C2 (independent permutation of each
  row-cell), C1 (i.i.d. uniform code index over the format's alphabet).
"""
from __future__ import annotations

import collections

import numpy as np

import ggufraw as G


def control(C: np.ndarray, kind: str, B: int, fmt: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "real":
        return C
    if kind == "C2":
        M, N = C.shape
        return rng.permuted(C.reshape(M, N // B, B), axis=2).reshape(M, N)
    if kind == "C1":
        idx = rng.integers(0, G.ALPHABET[fmt], size=C.shape)
        return G.idx_to_coef(fmt, idx).astype(np.int16)
    raise ValueError(kind)


def rowcell_stats(C: np.ndarray, B: int):
    M, N = C.shape
    S = np.sort(C.reshape(-1, B), axis=1)
    R = S.shape[0]
    F = np.ones_like(S, dtype=bool)
    F[:, 1:] = S[:, 1:] != S[:, :-1]
    distinct = F.sum(1)
    starts = np.flatnonzero(F.ravel())
    lengths = np.diff(np.append(starts, R * B))
    first = np.flatnonzero(starts % B == 0)
    maxrun = np.maximum.reduceat(lengths, first)
    nzero = (S == 0).sum(1)
    has0 = nzero > 0
    gprime = distinct - has0
    cstar_zero = has0 & (nzero == maxrun)
    k_ref = np.where(cstar_zero, distinct - 1, distinct)
    return {"distinct": distinct, "gprime": gprime, "k_ref": k_ref, "maxrun": maxrun, "nzero": nzero}


def tuple_stats(C: np.ndarray, B: int, h: int):
    """Distinct h-tuples per (h-row group, cell) and pair collisions."""
    M, N = C.shape
    Mh = M // h * h
    U = (C[:Mh].astype(np.int64) + 128).astype(np.uint64)  # 0..255
    U = U.reshape(Mh // h, h, N)
    key = np.zeros((Mh // h, N), np.uint64)
    for i in range(h):
        key = (key << np.uint64(8)) | U[:, i, :]
    key = np.sort(key.reshape(-1, B), axis=1)
    F = np.ones_like(key, dtype=bool)
    F[:, 1:] = key[:, 1:] != key[:, :-1]
    O = F.sum(1)
    starts = np.flatnonzero(F.ravel())
    lengths = np.diff(np.append(starts, key.size))
    rowid = starts // B
    pairs = np.bincount(rowid, weights=lengths * (lengths - 1) / 2, minlength=key.shape[0])
    return O, pairs


def pair_support(C: np.ndarray, B: int, Mt: int, max_tiles: int, rng):
    """Support of each column pair within Mt-row tiles: number of rows where the
    two columns hold the same non-zero value. Returns support values (flattened
    over sampled tile-cells and the B(B-1)/2 pairs)."""
    M, N = C.shape
    nt = M // Mt
    tiles = rng.choice(nt, size=min(max_tiles, nt), replace=False)
    iu, ju = np.triu_indices(B, 1)
    out = []
    for t in tiles:
        X = C[t * Mt:(t + 1) * Mt].reshape(Mt, N // B, B)          # (Mt, cells, B)
        a = X[:, :, iu]
        b = X[:, :, ju]
        s = ((a == b) & (a != 0)).sum(0)                             # (cells, pairs)
        out.append(s.ravel())
    return np.concatenate(out)


def analytic_c2_support(C: np.ndarray, B: int, Mt: int):
    """Exact E[pair support] under C2: sum over tile rows of
    sum_{v!=0} n_v(n_v-1)/(B(B-1)), averaged over pairs = mean over row-cells * Mt."""
    S = np.sort(C.reshape(-1, B), axis=1)
    R = S.shape[0]
    F = np.ones_like(S, dtype=bool)
    F[:, 1:] = S[:, 1:] != S[:, :-1]
    starts = np.flatnonzero(F.ravel())
    lengths = np.diff(np.append(starts, R * B))
    vals = S.ravel()[starts]
    rowid = starts // B
    w = np.where(vals != 0, lengths * (lengths - 1), 0)
    p = np.bincount(rowid, weights=w, minlength=R) / (B * (B - 1))
    return float(p.mean() * Mt)


def analytic_c1(fmt: str, B: int, h: int):
    """E[G] (distinct values) and E[B - |O_h|] for i.i.d. uniform codes."""
    A = G.ALPHABET[fmt]
    eg = A * (1 - (1 - 1 / A) ** B)
    Ah = float(A) ** h
    eo = B - Ah * (1 - (1 - 1 / Ah) ** B)
    return eg, eo


def census(C: np.ndarray, fmt: str, B: int, kinds, hs=(2, 4, 8), Mt_support=64, support_tiles=16, seed0=0):
    out = {}
    for kind, seed in kinds:
        X = control(C, kind, B, fmt, seed0 * 1000 + seed)
        rs = rowcell_stats(X, B)
        rec = {f"{k}_mean": float(v.mean()) for k, v in rs.items()}
        rec["gprime_hist"] = np.bincount(rs["gprime"], minlength=B + 1).tolist()
        rec["k_ref_hist"] = np.bincount(rs["k_ref"], minlength=B + 2).tolist()
        for h in hs:
            O, pairs = tuple_stats(X, B, h)
            rec[f"lost_h{h}_mean"] = float((B - O).mean())
            rec[f"pairs_h{h}_mean"] = float(pairs.mean())
            rec[f"r2_saving_h{h}_per_row"] = float(((h - 1) * (B - O)).mean() / h)
        sup = pair_support(X, B, Mt_support, support_tiles, np.random.default_rng(seed0 * 7 + 1))
        rec["support_mean"] = float(sup.mean())
        rec["support_ge2_frac"] = float((sup >= 2).mean())
        rec["support_q99"] = float(np.quantile(sup, 0.99))
        rec["support_max"] = int(sup.max())
        if kind == "real":
            rec["analytic_c2_support_mean"] = analytic_c2_support(X, B, Mt_support)
            vals, cnt = np.unique(X, return_counts=True)
            p = cnt / cnt.sum()
            rec["entropy_bits"] = float(-(p * np.log2(p)).sum())
            rec["coef_min"] = int(vals.min())
            rec["coef_max"] = int(vals.max())
            rec["n_distinct_coef"] = int(len(vals))
        out[f"{kind}:{seed}"] = rec
    return out


def census_chunked(C: np.ndarray, fmt: str, B: int, kinds, hs=(2, 4, 8), Mt_support=64, support_tiles=16,
                   seed0=0, rows_per_chunk=512):
    """Same statistics as census(), computed over cache-sized row blocks.

    Real-data statistics are identical to census() (up to float summation order).
    Controls are drawn per block from one generator per control, so they are
    equal in distribution, not draw-for-draw, to census(). The support tiles are
    the same tiles census() selects."""
    M, N = C.shape
    assert rows_per_chunk % Mt_support == 0 and all(rows_per_chunk % h == 0 for h in hs)
    nt = M // Mt_support
    tiles = set(np.random.default_rng(seed0 * 7 + 1).choice(nt, size=min(support_tiles, nt), replace=False).tolist())
    out = {}
    for kind, seed in kinds:
        rng = np.random.default_rng(seed0 * 1000 + seed)
        acc = collections.defaultdict(float)
        cnt_rc = 0
        hist_g = np.zeros(B + 1, np.int64)
        hist_k = np.zeros(B + 2, np.int64)
        lost = {h: [0.0, 0.0, 0] for h in hs}
        sup = []
        vcount = np.zeros(256, np.int64)
        an_sum = 0.0
        an_tile, n_tile = 0.0, 0
        for r0 in range(0, M, rows_per_chunk):
            X = C[r0:r0 + rows_per_chunk]
            if kind == "C2":
                m = X.shape[0]
                X = rng.permuted(X.reshape(m, N // B, B), axis=2).reshape(m, N)
            elif kind == "C1":
                X = G.idx_to_coef(fmt, rng.integers(0, G.ALPHABET[fmt], size=X.shape)).astype(np.int16)
            rs = rowcell_stats(X, B)
            for k, v in rs.items():
                acc[k] += float(v.sum())
            cnt_rc += rs["distinct"].size
            hist_g += np.bincount(rs["gprime"], minlength=B + 1)
            hist_k += np.bincount(rs["k_ref"], minlength=B + 2)
            for h in hs:
                if X.shape[0] >= h:
                    O, pairs = tuple_stats_fast(X, B, h)
                    lost[h][0] += float((B - O).sum()); lost[h][1] += float(pairs.sum()); lost[h][2] += O.size
            for t in range(r0 // Mt_support, (r0 + X.shape[0]) // Mt_support):
                if t in tiles:
                    Xt = X[(t * Mt_support - r0):(t + 1) * Mt_support - r0]
                    sup.append(pair_support(Xt, B, Mt_support, 1, np.random.default_rng(0)))
                    nrc = Xt.size // B
                    an_tile += analytic_c2_support(Xt, B, Mt_support) * nrc
                    n_tile += nrc
            if kind == "real":
                vcount += np.bincount((X.astype(np.int64) + 128).ravel(), minlength=256)
                an_sum += analytic_c2_support(X, B, Mt_support) * rs["distinct"].size
        rec = {f"{k}_mean": acc[k] / cnt_rc for k in ("distinct", "gprime", "k_ref", "maxrun", "nzero")}
        rec["gprime_hist"] = hist_g.tolist()
        rec["k_ref_hist"] = hist_k.tolist()
        for h in hs:
            s, p, n = lost[h]
            rec[f"lost_h{h}_mean"] = s / n
            rec[f"pairs_h{h}_mean"] = p / n
            rec[f"r2_saving_h{h}_per_row"] = (h - 1) * s / n / h
        sup = np.concatenate(sup)
        rec["support_mean"] = float(sup.mean())
        rec["support_ge2_frac"] = float((sup >= 2).mean())
        rec["support_q99"] = float(np.quantile(sup, 0.99))
        rec["support_max"] = int(sup.max())
        # Closed-form C2 expectation on the SAME sampled tiles as support_mean (correction
        # 2026-12-05). For this realization it equals support_mean identically; for C2 it
        # must equal the real record's value (C2 preserves each row-cell's multiset).
        rec["analytic_c2_support_sampled"] = an_tile / n_tile
        if kind == "real":
            # whole-tensor expectation (original field; differs from the sampled-tile
            # support by tile-sampling error, kept for continuity)
            rec["analytic_c2_support_mean"] = an_sum / cnt_rc
            nz = np.flatnonzero(vcount)
            p = vcount[nz] / vcount.sum()
            rec["entropy_bits"] = float(-(p * np.log2(p)).sum())
            rec["coef_min"] = int(nz.min() - 128)
            rec["coef_max"] = int(nz.max() - 128)
            rec["n_distinct_coef"] = int(len(nz))
        out[f"{kind}:{seed}"] = rec
    return out


_KEYDT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def tuple_stats_fast(C: np.ndarray, B: int, h: int):
    """Identical results to tuple_stats(): keys are the h codes' bytes packed by a
    transpose and dtype view (a bijection of the h-tuple), so |O| and the pair
    collisions per (group, cell) are unchanged."""
    M, N = C.shape
    Mh = M // h * h
    U8 = (C[:Mh] + 128).astype(np.uint8)          # coefficients are within [-128, 127]
    T = np.ascontiguousarray(U8.reshape(Mh // h, h, N).transpose(0, 2, 1))
    key = T.view(_KEYDT[h]).reshape(Mh // h, N)
    key = np.sort(key.reshape(-1, B), axis=1)
    F = np.ones_like(key, dtype=bool)
    F[:, 1:] = key[:, 1:] != key[:, :-1]
    O = F.sum(1)
    starts = np.flatnonzero(F.ravel())
    lengths = np.diff(np.append(starts, key.size))
    rowid = starts // B
    pairs = np.bincount(rowid, weights=lengths * (lengths - 1) / 2, minlength=key.shape[0])
    return O, pairs
