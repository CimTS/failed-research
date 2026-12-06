"""Aggregate Stage B records into per-format/tile-size estimates with cluster bootstrap.

Usage: aggregate.py <sched.jsonl> <out.json> [--domain A]

Unit of analysis: tile-cell. Real and control records are paired on
(tensor, domain, Mt, cell, tile, mode); control values are averaged over seeds.
Tensor means are combined with parameter-count weights (M*N). Uncertainty:
percentile bootstrap resampling LAYERS (the output matrix is its own cluster),
because tensors in one layer are not independent. This is sampling
uncertainty only; T2 parameter uncertainty is reported separately as the
optimistic/realistic bracket and the B1 [0.7x, 1.0x] range.

Effect definitions (direction and denominator fixed):
  S_form  = (F_C2 - F_real) / F_C2       F = best valid formation adds; >0 means real
            data needs fewer adds than histogram-preserving shuffles. F_C2 >= LB > 0.
  S_total = (Tot_C2 - Tot_real) / Tot_C2  Tot = formation + combine adds + muls.
  A_ratio = Tot_real / Dense              Dense = B muls + (B-1) adds per row-cell.
  T2 ratio = rep / B1 (and / B1plus, / B2); storage ratio = rep bpw / native bpw.
"""
from __future__ import annotations

import collections, json, math, sys
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import costmodel as CM
from sched import native_bpw, META_BPW

REPS_RC = ["R1", "R2h2", "R2h4", "R2h8", "R4"]


def load(path, domain):
    real, ctrl, r3 = {}, collections.defaultdict(list), {}
    for line in open(path):
        d = json.loads(line)
        if d.get("domain") != domain:
            continue
        key = (d["file"], d["tensor"], d["Mt"], d["cell"], d["tile"], d["mode"])
        if d["control"] == "real":
            real[key] = d
        else:
            ctrl[(d["control"],) + key].append(d)
    return real, ctrl


def per_row_cell(d, fmt, B):
    Mt = d["Mt"]
    out = {}
    if d["mode"].startswith("R3"):
        k = d["mode"]
        out[f"{k}_T2"] = d["T2_R3"]
        out[f"{k}_bpw"] = d["storage_bits"] / (Mt * B) + META_BPW[fmt]
        out[f"{k}_tot"] = (d["prod_adds"] + d["prod_muls"] + d["cons_adds"]) / Mt
        out[f"{k}_D"] = d["D_mean"]
        return out
    comb = d["comb_adds"] + d["comb_muls"]
    out["K"] = d["K"] / Mt
    out["form_R1"] = d["R1"] / Mt
    out["form_best"] = d["best_formation"] / Mt
    out["LB"] = d["LB"] / Mt
    out["tot_R1"] = (d["R1"] + comb) / Mt
    out["tot_best"] = (d["best_formation"] + comb) / Mt
    out["muls"] = d["comb_muls"] / Mt
    out["best"] = d["best"]
    for r in REPS_RC:
        out[f"{r}_T2"] = d[f"T2_{r}"]
    for r, key in (("R1sorted", "bits_R1sorted"), ("R2h2", "bits_R2h2"), ("R2h4", "bits_R2h4"),
                   ("R2h8", "bits_R2h8"), ("R4", "bits_R4")):
        out[f"{r}_bpw"] = d[key] / (Mt * B) + META_BPW[fmt]
    out["proof_ok"] = d["proof_ok"]
    return out


def boot(groups, weights, values, reps=2000, seed=0):
    """Weighted mean and 95% percentile CI resampling clusters."""
    rng = np.random.default_rng(seed)
    ug = sorted(set(groups))
    gi = {g: i for i, g in enumerate(ug)}
    g = np.array([gi[x] for x in groups])
    w = np.asarray(weights, float)
    v = np.asarray(values, float)
    sw = np.bincount(g, weights=w, minlength=len(ug))
    swv = np.bincount(g, weights=w * v, minlength=len(ug))
    est = swv.sum() / sw.sum()
    bs = []
    for _ in range(reps):
        s = rng.integers(0, len(ug), len(ug))
        bs.append(swv[s].sum() / sw[s].sum())
    bs = np.asarray(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # one-sided bootstrap p-values for H0: mean <= t (used for S, Holm-corrected later)
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "n_clusters": len(ug),
            "p_le_0": float((bs <= 0).mean()), "p_le_0.20": float((bs <= 0.20).mean()),
            "hi_one_sided_95": float(np.percentile(bs, 95))}


def main(path, out_path, domain="A"):
    real, ctrl = load(path, domain)
    # tensor-level means
    T = collections.defaultdict(lambda: collections.defaultdict(list))
    info = {}
    proofs = [0, 0]
    for key, d in real.items():
        file, tensor, Mt, cell, tile, mode = key
        fmt, B = d["fmt"], d["B"]
        info[(file, tensor)] = (fmt, B, d["layer"], d["M"] * d["N"], d["role"])
        pr = per_row_cell(d, fmt, B)
        tk = (file, tensor, Mt, "R3" if mode.startswith("R3") else mode)
        for k, v in pr.items():
            if k == "proof_ok":
                proofs[0] += 1
                proofs[1] += int(not v)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                T[tk][k].append(v)
            elif isinstance(v, dict):
                for p, x in v.items():
                    T[tk][f"{k}:{p}"].append(x)
        for cname in ("C2", "C1"):
            cs = ctrl.get((cname,) + key, [])
            if not cs:
                continue
            prs = [per_row_cell(c, fmt, B) for c in cs]
            for c in cs:
                if "proof_ok" in c:
                    proofs[0] += 1
                    proofs[1] += int(not c["proof_ok"])
            if mode.startswith("R3"):
                k = mode
                T[tk][f"{cname}_{k}_D"].append(np.mean([p[f"{k}_D"] for p in prs]))
                T[tk][f"{cname}_{k}_bpw"].append(np.mean([p[f"{k}_bpw"] for p in prs]))
                continue
            fb = np.mean([p["form_best"] for p in prs])
            tb = np.mean([p["tot_best"] for p in prs])
            T[tk][f"{cname}_form_best"].append(fb)
            T[tk][f"{cname}_tot_best"].append(tb)
            T[tk][f"S_form_{cname}"].append((fb - pr["form_best"]) / fb if fb > 0 else 0.0)
            T[tk][f"S_total_{cname}"].append((tb - pr["tot_best"]) / tb if tb > 0 else 0.0)
            T[tk][f"{cname}_R4_T2:realistic"].append(np.mean([p["R4_T2"]["realistic"] for p in prs]))
    # combine across tensors
    res = {"proofs_checked": proofs[0], "proof_failures": proofs[1], "by": {}}
    keys = collections.defaultdict(list)
    for tk, vals in T.items():
        file, tensor, Mt, mode = tk
        fmt, B, layer, w, role = info[(file, tensor)]
        keys[(fmt, Mt, mode)].append((tk, vals, layer, w, role, B))
    for (fmt, Mt, mode), items in sorted(keys.items()):
        B = items[0][5]
        metrics = sorted({k for _, v, *_ in items for k in v})
        out = {"n_tensors": len(items), "B": B}
        for m in metrics:
            groups, weights, values = [], [], []
            for tk, vals, layer, w, role, _ in items:
                if m in vals and len(vals[m]):
                    groups.append(f"{tk[0]}:{layer}")
                    weights.append(w)
                    values.append(float(np.mean(vals[m])))
            if values:
                out[m] = boot(groups, weights, values)
        out["B1_source"] = CM.b1(fmt, B)
        out["B1_low"] = CM.b1(fmt, B, 0.7)
        out["B1plus"] = CM.b1plus(fmt, Mt, B)
        out["B2_realistic"] = CM.b2_lut(fmt, B, "realistic")
        out["B2_optimistic"] = CM.b2_lut(fmt, B, "optimistic")
        out["native_bpw"] = native_bpw(fmt)
        out["dense_scalar"] = 2 * B - 1
        res["by"][f"{fmt}|Mt{Mt}|{mode}"] = out
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"records proofs: {proofs[0]} checked, {proofs[1]} failures; groups {len(res['by'])}")


if __name__ == "__main__":
    dom = sys.argv[sys.argv.index("--domain") + 1] if "--domain" in sys.argv else "A"
    main(sys.argv[1], sys.argv[2], dom)
