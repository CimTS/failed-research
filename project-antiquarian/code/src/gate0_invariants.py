"""Gate 0: invariants that follow from the algorithms, plus non-invariance controls.

  - tuple statistics (|O_h|, pair collisions) and every row-cell statistic are
    invariant to ONE common column permutation applied within each cell;
  - full-matrix row-cell statistic distributions are invariant to a row permutation;
  - R1/R2/R4 formation counts on a tile-cell are invariant to a common column
    permutation within the cell (unsegmented grouping);
  - R3 (fixed segments) is NOT assumed invariant: its change is reported;
  - C2 preserves every row-cell histogram exactly (so R1 and k_ref are identical).
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import census as CN
import reuse as R
import run


def main(path, name):
    fmt, C = run.load_coef(path, name)
    C = C[:2048].astype(np.int16)
    B = 32 if fmt != "Q6_K" else 16
    rng = np.random.default_rng(1)
    M, N = C.shape
    perm = rng.permutation(B)
    Cp = C.reshape(M, N // B, B)[:, :, perm].reshape(M, N)
    out = {}
    a, b = CN.rowcell_stats(C, B), CN.rowcell_stats(Cp, B)
    out["rowcell_colperm"] = all(np.array_equal(a[k], b[k]) for k in a)
    for h in (2, 4, 8):
        o1, p1 = CN.tuple_stats(C, B, h)
        o2, p2 = CN.tuple_stats(Cp, B, h)
        out[f"tuple_h{h}_colperm"] = bool(np.array_equal(o1, o2) and np.allclose(p1, p2))
    rp = rng.permutation(M)
    c = CN.rowcell_stats(C[rp], B)
    out["rowcell_rowperm_distribution"] = all(np.array_equal(np.sort(a[k]), np.sort(c[k])) for k in a)
    C2 = CN.control(C, "C2", B, fmt, 3)
    d = CN.rowcell_stats(C2, B)
    out["C2_preserves_histograms"] = bool(np.array_equal(np.sort(C.reshape(-1, B), 1), np.sort(C2.reshape(-1, B), 1)))
    out["C2_rowcell_stats_equal"] = all(np.array_equal(a[k], d[k]) for k in a)
    # schedule-level invariance on tile-cells
    sched_ok, r3_changed = True, 0
    for t in range(8):
        X = C[t * 64:(t + 1) * 64, 5 * B:6 * B].astype(np.int64)
        Xp = X[:, perm]
        for mode in ("plain", "ref"):
            r, rp_ = R.row_terms(X, mode), R.row_terms(Xp, mode)
            same = R.r1(r) == R.r1(rp_) and all(R.r2(X, r, h)[0] == R.r2(Xp, rp_, h)[0] for h in (2, 4, 8))
            same &= R.r4(r, B)[2] == R.r4(rp_, B)[2]   # distinct targets invariant
            sched_ok &= same
        r3_changed += int(R.r3(X, 4, 4)["storage_bits"] != R.r3(Xp, 4, 4)["storage_bits"])
    out["R1_R2_targets_colperm_invariant"] = bool(sched_ok)
    out["R3_tilecells_changed_by_colperm_of_8"] = r3_changed
    out["note"] = "R4 greedy counts may differ under column relabelling (tie order); only its target set is invariant."
    print(json.dumps({"file": os.path.basename(path), "tensor": name, "fmt": fmt, **out}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
