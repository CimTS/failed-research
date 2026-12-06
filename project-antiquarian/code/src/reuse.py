"""Exact reuse schedules for one tile-cell, with proofs and storage accounting.

A tile-cell X is an (Mt, B) int array of exact integer coefficients: Mt
consecutive rows of one weight matrix over one cell of B columns (cell = the
domain inside which integer partial sums may be shared; see the A1 contract).
Row r's integer output is y_r = sum_j X[r, j] * x_j for int8 activations x.

Factoring. Each row r has a reference coefficient c*_r. Its output is
    y_r = c*_r * T + sum_{v != c*_r} (v - c*_r) * sigma(S_{r,v}),
where S_{r,v} = {j : X[r,j] = v} and T = sum_j x_j (computed once per
tile-cell, shared by all rows). Mode "plain" fixes c*_r = 0 (ordinary grouped
accumulation, no T). Mode "ref" picks the most frequent value (reference-
coefficient factoring; Tapson's redundant-bin elimination is the case where the
reference group is dropped). The targets of row r are the sets S_{r,v}, v != c*_r.

Schedules (all add-only formation of unweighted activation subset sums):
  R1  each target summed independently
  R2h columns partitioned by identical h-tuples within consecutive h-row groups
      (complete-group construction); class sums shared by the h rows
  R4  greedy most-frequent-pair extraction (Paar) over all targets of the tile
Every schedule is proven by exact coefficient propagation (set algebra on
column bitmasks): nodes are disjoint unions of two operands, each target is a
disjoint union of nodes, and each row's reconstructed coefficient vector equals
X[r] exactly. Since the computation is linear, this proves equality for all
inputs; overflow is bounded separately.
  R3k observed segment dictionary on raw coefficients (no factoring).
"""
from __future__ import annotations

import math
import numpy as np


def _popcount(a: np.ndarray) -> np.ndarray:
    return np.unpackbits(a.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1).sum(1).reshape(a.shape)


def row_terms(X: np.ndarray, mode: str):
    """Per row: reference value and list of (coef, mask) targets."""
    Mt, B = X.shape
    bits = (np.uint64(1) << np.arange(B, dtype=np.uint64))
    rows = []
    for r in range(Mt):
        vals, cnt = np.unique(X[r], return_counts=True)
        if mode == "plain":
            cstar = 0
        else:
            best = cnt.max()
            cand = vals[cnt == best]
            cstar = 0 if 0 in cand else int(cand[np.argmin(np.abs(cand))])
        terms = []
        for v in vals:
            v = int(v)
            if v == cstar:
                continue
            m = int(bits[X[r] == v].sum())
            terms.append((v - cstar, m))
        rows.append((cstar, terms))
    return rows


def combine_ops(rows):
    """Row-private combine stage: adds and multiplies by non-trivial constants."""
    adds = muls = shifts = 0
    for cstar, terms in rows:
        k = len(terms) + (1 if cstar != 0 else 0)
        adds += max(k - 1, 0)
        coefs = [a for a, _ in terms] + ([cstar] if cstar != 0 else [])
        for a in coefs:
            aa = abs(a)
            if aa == 1:
                continue
            if aa & (aa - 1) == 0:
                shifts += 1
            else:
                muls += 1
    return adds, muls, shifts


def popc(m: int) -> int:
    return bin(m).count("1")


# ------------------------------------------------------------------ R1
def r1(rows):
    return sum(popc(m) - 1 for _, t in rows for _, m in t)


# ------------------------------------------------------------------ R2
def r2(X: np.ndarray, rows, h: int):
    """Complete-group tuple construction. Returns (formation adds, schedule)."""
    Mt, B = X.shape
    adds = 0
    nodes = []          # (mask) of class sums that are built
    reps = {}           # (r, target_mask) -> list of class masks
    for g0 in range(0, Mt, h):
        G = X[g0:g0 + h]
        keys = [tuple(int(v) for v in G[:, j]) for j in range(B)]
        classes = {}
        for j, k in enumerate(keys):
            classes[k] = classes.get(k, 0) | (1 << j)
        needed = {}
        for i in range(G.shape[0]):
            cstar, terms = rows[g0 + i]
            for a, tm in terms:
                parts = [cm for cm in classes.values() if cm & tm]
                reps[(g0 + i, tm)] = parts
                adds += len(parts) - 1
                for cm in parts:
                    needed[cm] = True
        for cm in needed:
            adds += popc(cm) - 1
            nodes.append(cm)
    return adds, nodes, reps


# ------------------------------------------------------------------ R4 (Paar)
def r4(rows, B: int, rng=None, max_vars=4096):
    """Greedy pair extraction over the distinct targets of the tile.

    Returns (adds, n_new_vars, distinct_targets, lower_bound, proof_data)."""
    targets = sorted({m for _, t in rows for _, m in t if popc(m) >= 2})
    if not targets:
        return 0, 0, 0, 0, ([], {})
    T = len(targets)
    hard = B + min(max_vars, sum(popc(m) - 1 for m in targets))
    cap = min(hard, B + 128)
    A = np.zeros((T, cap), dtype=np.float32)
    bitv = (np.array(targets, dtype=np.uint64)[:, None] >> np.arange(B, dtype=np.uint64)) & np.uint64(1)
    A[:, :B] = bitv
    var_mask = [1 << j for j in range(B)]
    nv = B
    new_nodes = []
    P = A.T @ A                                   # pair counts, maintained incrementally
    np.fill_diagonal(P, 0)
    while nv < hard:
        if nv == cap:                             # grow by doubling
            ncap = min(hard, 2 * cap)
            A2 = np.zeros((T, ncap), np.float32); A2[:, :cap] = A; A = A2
            P2 = np.zeros((ncap, ncap), np.float32); P2[:cap, :cap] = P; P = P2
            cap = ncap
        Pv = P[:nv, :nv]
        best = Pv.max()
        if best < 2:
            break
        if rng is None:
            a, b = np.unravel_index(np.argmax(Pv), Pv.shape)
        else:
            ii, jj = np.nonzero(Pv == best)
            sel = ii < jj
            k = rng.integers(sel.sum())
            a, b = ii[sel][k], jj[sel][k]
        both = np.flatnonzero((A[:, a] > 0) & (A[:, b] > 0))
        old = A[both].copy()
        A[both, a] = 0
        A[both, b] = 0
        A[both, nv] = 1
        new = A[both]
        P += new.T @ new - old.T @ old            # exact: only these rows changed
        np.fill_diagonal(P, 0)
        mk = var_mask[a] | var_mask[b]
        assert var_mask[a] & var_mask[b] == 0
        var_mask.append(mk)
        new_nodes.append((int(a), int(b), mk))
        nv += 1
    rows_nz = [np.flatnonzero(A[i, :nv]) for i in range(T)]
    rep = {targets[i]: [var_mask[v] for v in rows_nz[i]] for i in range(T)}
    adds = len(new_nodes) + sum(len(r) - 1 for r in rep.values())
    return adds, len(new_nodes), T, T, (new_nodes, rep)


# ------------------------------------------------------------------ proofs
def prove(X, rows, rep_of):
    """Exact coefficient propagation: rebuild every row's coefficient vector."""
    Mt, B = X.shape
    full = (1 << B) - 1
    for r, (cstar, terms) in enumerate(rows):
        coef = np.full(B, cstar, dtype=np.int64)
        for a, tm in terms:
            parts = rep_of(r, tm)
            u = 0
            for p in parts:
                if u & p:
                    return False            # overlapping parts
                u |= p
            if u != tm:
                return False
            for j in range(B):
                if tm >> j & 1:
                    coef[j] += a
        if not np.array_equal(coef, X[r].astype(np.int64)):
            return False
    return True


def prove_nodes(new_nodes, B):
    """Every Paar node is the disjoint union of two earlier variables."""
    masks = [1 << j for j in range(B)]
    for a, b, mk in new_nodes:
        if masks[a] & masks[b] or (masks[a] | masks[b]) != mk:
            return False
        masks.append(mk)
    return True


def numeric_check(X, rows, rep_of, rng, nvec=64):
    """Evaluate the schedule on int8 vectors incl. extrema; int64 vs int32 wrap."""
    Mt, B = X.shape
    xs = [np.full(B, -128), np.full(B, 127), np.where(np.arange(B) % 2, 127, -128)]
    xs += [rng.integers(-128, 128, B) for _ in range(nvec)]
    for x in xs:
        x = x.astype(np.int64)
        direct = X.astype(np.int64) @ x
        T = x.sum()
        for r, (cstar, terms) in enumerate(rows):
            acc = cstar * T
            for a, tm in terms:
                s = 0
                for p in rep_of(r, tm):
                    s += sum(int(x[j]) for j in range(B) if p >> j & 1)
                acc += a * s
            if acc != direct[r] or not (-2**31 <= acc < 2**31):
                return False
    return True


# ------------------------------------------------------------------ R3
def r3(X: np.ndarray, k: int, code_bits: int):
    """Observed segment dictionary on raw coefficients.

    Segments: floor(B/k) of width k, then one remainder segment of width B mod k.
    Each distinct non-zero pattern at a position is produced once as a
    weighted sum (direct: nnz-1 adds, one multiply per coefficient not in {0,+-1});
    each row adds its non-zero segment entries (first entry initializes the
    accumulator). Storage: per position fixed-width indices
    ceil(log2(D_all)) bits (D_all includes the all-zero pattern if present),
    dictionary D_all*w*code_bits, 16-bit header per position; each row-cell's
    index bits padded to a whole byte."""
    Mt, B = X.shape
    widths = [k] * (B // k) + ([B % k] if B % k else [])
    prod_adds = prod_muls = cons_adds = 0
    idx_bits_row = 0
    dict_bits = 0
    nz_segments_per_row = np.zeros(Mt, dtype=np.int64)
    o = 0
    Dlist = []
    for w in widths:
        seg = X[:, o:o + w]
        pats, inv = np.unique(seg, axis=0, return_inverse=True)
        nz = np.any(pats != 0, axis=1)
        Dlist.append(int(nz.sum()))
        for p in pats[nz]:
            nnz = int(np.count_nonzero(p))
            prod_adds += nnz - 1
            prod_muls += int(np.sum((np.abs(p) > 1)))
        nz_segments_per_row += nz[inv.reshape(-1)]
        D_all = len(pats)
        idx_bits_row += math.ceil(math.log2(D_all)) if D_all > 1 else 0
        dict_bits += D_all * w * code_bits + 16
        o += w
    cons_adds = int(np.maximum(nz_segments_per_row - 1, 0).sum())
    idx_bits = Mt * (math.ceil(idx_bits_row / 8) * 8)
    return {"prod_adds": prod_adds, "prod_muls": prod_muls, "cons_adds": cons_adds,
            "cons_loads": int(nz_segments_per_row.sum()), "storage_bits": idx_bits + dict_bits,
            "D_mean": float(np.mean(Dlist)), "D_max": int(max(Dlist))}


# ------------------------------------------------------------------ storage of R1/R2/R4
def storage_r1_sorted(rows, B, code_bits):
    """UCNN-style per-row sorted representation: column permutation (B*ceil(log2 B)),
    one transition bit per entry, one coefficient per group (+ c* per row)."""
    lb = math.ceil(math.log2(B))
    bits = 0
    for cstar, terms in rows:
        bits += B * lb + B + (len(terms) + 1) * code_bits
    return bits


def storage_r2(X, h, code_bits):
    """Per h-row group: class id per column + class tuples."""
    Mt, B = X.shape
    bits = 0
    for g0 in range(0, Mt, h):
        G = X[g0:g0 + h]
        O = len({tuple(int(v) for v in G[:, j]) for j in range(B)})
        bits += B * (math.ceil(math.log2(O)) if O > 1 else 0) + O * G.shape[0] * code_bits
    return bits


def storage_r4(rows, n_new, B, code_bits, rep):
    """Shared SLP (2 operand ids per new node) + per row: (coef, node list) per target."""
    V = B + n_new
    lv = math.ceil(math.log2(max(V, 2)))
    bits = n_new * 2 * lv
    for cstar, terms in rows:
        bits += code_bits  # c*
        for a, tm in terms:
            parts = rep.get(tm, [tm]) if popc(tm) >= 2 else [tm]
            bits += code_bits + lv * len(parts) + 8  # coef, node ids, term length
    return bits
