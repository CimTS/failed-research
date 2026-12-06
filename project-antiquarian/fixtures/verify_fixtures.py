"""Mathematical verification fixtures for Project Antiquarian A1 (synthetic data only).

Runs the published schedule code (code/src) on synthetic integer tiles for every
format and both analysis domains, and checks:
  1. R1, R2h (h = 2, 4, 8) and R4 schedules pass their executed proofs
     (coefficient propagation, Paar node disjointness, int8 numeric check), in plain
     and ref modes, and R4 lies between its lower bound and R1;
  2. a corrupted schedule is rejected by the coefficient-propagation proof;
  3. R3k (k = 2, 4, 8) dictionaries rebuild the tile exactly and evaluate exactly in
     int64 on extreme and random int8 vectors (published check_tile);
  4. the C2 control preserves every row-cell value histogram;
  5. every intermediate of the ref-mode evaluation stays within 128*B*(M_c + Delta)
     (METHODOLOGY.md section 7.1), including adversarial worst-case tiles.
No model weights are used. Requires NumPy. Run: python3 -IB fixtures/verify_fixtures.py
"""
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "code", "src"))
sys.path.insert(0, os.path.join(BASE, "code", "review-r1", "scripts"))
import census as CN       # noqa: E402
import ggufraw as G       # noqa: E402
import reuse as R         # noqa: E402
import sched as SC        # noqa: E402
from r3_check import check_tile   # noqa: E402

DOMAINS = {"A": dict(G.SUBBLOCK), "MMVQ": {"Q8_0": 8, "Q4_K": 8, "Q5_K": 8, "Q6_K": 8, "IQ4_XS": 32}}
n_checks = 0


def ok(cond, what):
    global n_checks
    if not cond:
        raise SystemExit(f"FAIL: {what}")
    n_checks += 1


def coef_range(fmt):
    v = G.idx_to_coef(fmt, np.arange(G.ALPHABET[fmt])).astype(np.int64)
    return int(v.min()), int(v.max())


def tiles(fmt, B, rng):
    """Peaked (many repeats), uniform, identical-row, all-zero and worst-case tiles."""
    A = G.ALPHABET[fmt]
    p = np.exp(-0.5 * ((np.arange(A) - A / 2) / (A / 10 + 0.5)) ** 2)
    p /= p.sum()
    out = []
    for Mt in (8, 64):
        out.append(G.idx_to_coef(fmt, rng.choice(A, size=(Mt, B), p=p)).astype(np.int64))
        out.append(G.idx_to_coef(fmt, rng.integers(0, A, size=(Mt, B))).astype(np.int64))
    row = G.idx_to_coef(fmt, rng.integers(0, A, size=B)).astype(np.int64)
    out.append(np.tile(row, (16, 1)))
    out.append(np.zeros((8, B), np.int64))
    lo, hi = coef_range(fmt)
    # worst case for ref mode: the most frequent value at one extreme, the rest at the other
    w = np.full((8, B), lo, np.int64)
    w[:, : B // 2 - 1] = hi
    out.append(w)
    w2 = np.full((8, B), hi, np.int64)
    w2[:, : B // 2 - 1] = lo
    out.append(w2)
    return out


def ref_eval_max(X, rows, x):
    """Evaluate y = c*T + sum_v a_v sigma(S_v) term by term; return max |partial| seen."""
    T = int(x.sum())
    m = abs(T)
    for cstar, terms in rows:
        acc = cstar * T
        m = max(m, abs(acc))
        for a, mask in terms:
            s = 0
            for j in range(X.shape[1]):
                if mask >> j & 1:
                    s += int(x[j])
                    m = max(m, abs(s))
            m = max(m, abs(a * s))
            acc += a * s
            m = max(m, abs(acc))
    return m


def main():
    rng = np.random.default_rng(20261206)
    for dom, widths in DOMAINS.items():
        for fmt in G.SUPPORTED:
            B = widths[fmt]
            lo, hi = coef_range(fmt)
            Mc, D = max(abs(lo), abs(hi), 128 if fmt == "Q8_0" else 0), hi - lo
            if fmt == "Q8_0":
                D = 255                       # representable -128..127 (contract)
            bound = 128 * B * (Mc + D)
            for X in tiles(fmt, B, rng):
                for mode in ("plain", "ref"):
                    rec = SC.tile_cell(X, fmt, mode, (2, 4, 8), 2, rng, True)
                    ok(rec["proof_ok"], f"{dom} {fmt} {mode}: executed proofs pass")
                    ok(rec["LB"] <= rec["R4"] <= rec["R1"], f"{dom} {fmt} {mode}: LB <= R4 <= R1")
                    ok(rec["best_formation"] == min(rec["R1"], rec["R2h2"], rec["R2h4"], rec["R2h8"], rec["R4"]),
                       f"{dom} {fmt} {mode}: best = min over classes")
                    rows = R.row_terms(X, mode)
                    if any(t for _, t in rows):
                        bad = lambda r, tm: [tm & (tm - 1)] if tm & (tm - 1) else []   # drop one column
                        ok(not R.prove(X, rows, bad), f"{dom} {fmt} {mode}: corrupted schedule rejected")
                    xs = [np.full(B, -128), np.full(B, 127), np.where(np.arange(B) % 2, 127, -128),
                          np.where(X[0] >= 0, 127, -128), np.where(X[0] >= 0, -128, 127)]
                    for x in xs:
                        m = ref_eval_max(X, rows, x.astype(np.int64))
                        ok(m <= bound and m < 2 ** 21, f"{dom} {fmt} {mode}: intermediates within bound")
                for k in (2, 4, 8):
                    if k > B:
                        continue
                    r3 = dict(R.r3(X, k, SC.CODE_BITS[fmt]), fmt=fmt)
                    o = check_tile(X, k, r3, rng)
                    ok(o["partition_ok"] and o["dict_ok"] and o["eval_ok"] and o["within_bound"],
                       f"{dom} {fmt} R3k{k}: dictionary exact and within bound")
            C = G.idx_to_coef(fmt, rng.integers(0, G.ALPHABET[fmt], size=(64, 4 * B))).astype(np.int16)
            P = CN.control(C, "C2", B, fmt, 7)
            ok(np.array_equal(np.sort(C.reshape(-1, B), 1), np.sort(P.reshape(-1, B), 1)) and not np.array_equal(C, P),
               f"{dom} {fmt}: C2 preserves every row-cell histogram")
    print(f"OK: {n_checks} fixture checks passed.")


if __name__ == "__main__":
    main()
