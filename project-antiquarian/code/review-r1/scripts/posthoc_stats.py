"""POST-HOC supplementary uncertainty analysis (review resolution r1, 2026-12-06).
Not part of the frozen A1 experiment. The frozen results are unchanged and remain the
primary record; nothing here re-selects a candidate or changes a threshold.

Problem (Mark's review §3.4): the frozen aggregation resamples (file, layer) clusters and
counts byte-identical tensor copies in different files as separate tensors and separate
clusters. All five files are quantizations of one trained model, so tensors of the same
model layer are dependent across files as well (correlated quantizations).

Schemes, all M*N-weighted tensor means of the same tensor-level values as the frozen run:
  O  frozen:         cluster = (file, layer), every copy counted. Recomputed only as a
                     check that this script reproduces the frozen numbers exactly.
  L  layer-cluster:  same estimand as O (copies keep their weight), resampling unit =
                     trained-model layer (output.weight is its own unit), so copies and all
                     cross-file quantizations of one layer are resampled together.
  D  deduplicated:   a sensitivity estimand: each byte identity (SHA-256 of the raw tensor
                     bytes, tensor_identity.py) counted once, weight M*N, unit = layer.
For L and D two intervals are given:
  boot  95% percentile cluster bootstrap, 2000 resamples, seed 0 (as frozen);
  crt   cluster-robust linearized ratio-estimator SE with small-sample factor G/(G-1)
        and Student t with G-1 df (a standard small-G cross-check).
Reliability rule (fixed here, before these numbers were computed): cluster-based
inference with G < 10 independent units is not treated as reliable (Cameron & Miller
2015); such intervals and p-values are reported as descriptive only, and the per-cluster
range (min/max of layer means) is given as an assumption-free description.
The formats are never pooled, and agreement across formats is not counted as replication.

Usage:
  posthoc_stats.py sched <sched.jsonl> <identity.jsonl> <frozen-A.json> <frozen-MMVQ.json>
                         <agg-A.json> <agg-MMVQ.json> <out.json>
  posthoc_stats.py census <census.jsonl> <identity.jsonl> <out.json>
"""
from __future__ import annotations

import collections, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from aggregate import boot, per_row_cell  # frozen code, imported read-only

MT = 64
REPS = 2000


# ----------------------------------------------------------------- Student t (no scipy)
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    p = 0.5 * betainc(df / 2, 0.5, x)
    return 1 - p if t > 0 else p


def t_ppf(q, df):
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


assert abs(t_ppf(0.975, 5) - 2.5706) < 1e-3 and abs(t_ppf(0.975, 15) - 2.1314) < 1e-3


def crt(groups, weights, values):
    """Cluster-robust ratio estimator with t(G-1)."""
    ug = sorted(set(groups)); gi = {g: i for i, g in enumerate(ug)}
    g = np.array([gi[x] for x in groups]); w = np.asarray(weights, float); v = np.asarray(values, float)
    W = np.bincount(g, weights=w, minlength=len(ug)); A = np.bincount(g, weights=w * v, minlength=len(ug))
    G = len(ug); est = A.sum() / W.sum()
    u = (A - est * W) / (W.sum() / G)
    se = math.sqrt(G / (G - 1) * (u ** 2).sum() / G ** 2) if G > 1 else float("nan")
    tq = t_ppf(0.975, G - 1) if G > 1 else float("nan")
    tstat = est / se if se > 0 else float("inf") * np.sign(est)
    return {"est": float(est), "lo": float(est - tq * se), "hi": float(est + tq * se), "se": se, "G": G,
            "p_le_0": float(1 - t_cdf(tstat, G - 1)) if se > 0 else float(est <= 0),
            "hi_one_sided_95": float(est + t_ppf(0.95, G - 1) * se) if G > 1 else float("nan"),
            "cluster_means_min": float((A / W).min()), "cluster_means_max": float((A / W).max())}


def schemes(items, ident):
    """items: list of dicts with file, tensor, layer, w, v. Returns O, L, D results."""
    def unit(d):
        return "output" if d["layer"] is None or d["tensor"].startswith("output") else f"L{d['layer']}"
    out = {}
    gO = [f"{d['file']}:{d['lraw']}" for d in items]     # frozen labels, so the bootstrap draws match
    out["O_frozen_boot"] = boot(gO, [d["w"] for d in items], [d["v"] for d in items], REPS, 0)
    gL = [unit(d) for d in items]
    out["L_layer_boot"] = boot(gL, [d["w"] for d in items], [d["v"] for d in items], REPS, 0)
    out["L_layer_crt"] = crt(gL, [d["w"] for d in items], [d["v"] for d in items])
    seen, dd, spread = {}, [], 0.0
    for d in items:
        k = ident[(d["file"], d["tensor"])]
        if k in seen:
            spread = max(spread, abs(seen[k] - d["v"]))
            continue
        seen[k] = d["v"]; dd.append(d)
    gD = [unit(d) for d in dd]
    out["D_dedup_boot"] = boot(gD, [d["w"] for d in dd], [d["v"] for d in dd], REPS, 0)
    out["D_dedup_crt"] = crt(gD, [d["w"] for d in dd], [d["v"] for d in dd])
    out["n_tensors"] = len(items)
    out["n_unique_identities"] = len(dd)
    out["copies_value_maxabsdiff"] = spread          # copies must give identical values
    out["G_frozen_clusters"] = len(set(gO))
    out["G_layer_units"] = len(set(gL))
    out["inference_reliable_G_ge_10"] = len(set(gL)) >= 10
    return out


def load_identity(path):
    ident = {}
    for line in open(path):
        d = json.loads(line)
        ident[(d["file"], d["tensor"])] = d["sha256"]
    return ident


# ----------------------------------------------------------------- schedules
def sched_main(sched, idp, frzA, frzM, aggA, aggM, out_path):
    ident = load_identity(idp)
    frozen = {"A": json.load(open(frzA)), "MMVQ": json.load(open(frzM))}
    agg = {"A": json.load(open(aggA))["by"], "MMVQ": json.load(open(aggM))["by"]}
    real, ctrl = {}, collections.defaultdict(list)
    for line in open(sched):
        if f'"Mt": {MT},' not in line:
            continue
        d = json.loads(line)
        if d["Mt"] != MT:
            continue
        key = (d["domain"], d["file"], d["tensor"], d["cell"], d["tile"], d["mode"])
        if d["control"] == "real":
            real[key] = d
        elif d["control"] == "C2":
            ctrl[key].append(d)
    # tensor-level means, exactly as aggregate.main
    T = collections.defaultdict(lambda: collections.defaultdict(list))
    info = {}
    for key, d in real.items():
        dom, file, tensor, cell, tile, mode = key
        info[(dom, file, tensor)] = (d["fmt"], d["layer"], d["M"] * d["N"])
        pr = per_row_cell(d, d["fmt"], d["B"])
        mk = "R3" if mode.startswith("R3") else mode
        tk = (dom, file, tensor, mk)
        for k, v in pr.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                T[tk][k].append(v)
            elif isinstance(v, dict):
                for p, x in v.items():
                    T[tk][f"{k}:{p}"].append(x)
        cs = ctrl.get(key, [])
        if cs and not mode.startswith("R3"):
            prs = [per_row_cell(c, d["fmt"], d["B"]) for c in cs]
            fb = np.mean([p["form_best"] for p in prs]); tb = np.mean([p["tot_best"] for p in prs])
            T[tk]["S_form_C2"].append((fb - pr["form_best"]) / fb if fb > 0 else 0.0)
            T[tk]["S_total_C2"].append((tb - pr["tot_best"]) / tb if tb > 0 else 0.0)
    res = {"Mt": MT, "S": {}, "E": {}, "per_tensor_output_weight": {}}
    for dom in ("A", "MMVQ"):
        fmts = sorted({info[k][0] for k in info if k[0] == dom})
        for f in fmts:
            def items_for(mode, metric, scale=1.0):
                it = []
                for (dm, file, tensor, mk), vals in T.items():
                    if dm != dom or mk != mode or info[(dm, file, tensor)][0] != f or metric not in vals:
                        continue
                    _, layer, w = info[(dm, file, tensor)]
                    it.append({"file": file, "tensor": tensor, "layer": None if tensor.startswith("output") else layer,
                               "lraw": layer, "w": w, "v": float(np.mean(vals[metric])) * scale})
                return it
            s_items = items_for("ref", "S_form_C2")
            r = {"S_form_C2": schemes(s_items, ident), "S_total_C2": schemes(items_for("ref", "S_total_C2"), ident)}
            r["S_form_C2"]["frozen_agg_est"] = agg[dom][f"{f}|Mt{MT}|ref"]["S_form_C2"]["est"]
            r["S_form_C2"]["frozen_agg_ci"] = [agg[dom][f"{f}|Mt{MT}|ref"]["S_form_C2"][k] for k in ("lo", "hi")]
            res["S"][f"{dom}|{f}"] = r
            cand = frozen[dom][f]
            o = agg[dom].get(f"{f}|Mt{MT}|ref") or agg[dom][f"{f}|Mt{MT}|plain"]
            denom = min(o["B1_source"], o["B2_realistic"])
            if cand.startswith("R3"):
                mode, metric = "R3", f"{cand}_T2:realistic"
            else:
                rep, mode = cand.split("/"); metric = f"{rep}_T2:realistic"
            e = schemes(items_for(mode, metric, 1.0 / denom), ident)
            fz = agg[dom][f"{f}|Mt{MT}|{mode}"][metric]
            e["frozen_agg_ratio"] = {k: fz[k] / denom for k in ("est", "lo", "hi", "hi_one_sided_95")}
            e["candidate"] = cand; e["denominator"] = denom
            res["E"][f"{dom}|{f}"] = e
            # per-tensor output.weight metrics (Mark's §4 F3 finding), development only
            for d in s_items:
                if d["tensor"].startswith("output"):
                    ev = [x for x in items_for(mode, metric, 1.0 / denom) if x["file"] == d["file"] and x["tensor"] == d["tensor"]]
                    st = [x for x in items_for("ref", "S_total_C2") if x["file"] == d["file"] and x["tensor"] == d["tensor"]]
                    bk = f"{cand}_bpw" if cand.startswith("R3") else ("R1sorted_bpw" if cand.startswith("R1/") else f"{cand.split('/')[0]}_bpw")
                    bp = [x for x in items_for(mode, bk) if x["file"] == d["file"] and x["tensor"] == d["tensor"]]
                    res["per_tensor_output_weight"][f"{dom}|{d['file']}"] = {
                        "fmt": f, "S_form_C2": d["v"], "S_total_C2": st[0]["v"] if st else None,
                        "frozen_candidate": cand, "E_ratio": ev[0]["v"] if ev else None,
                        "storage_ratio": bp[0]["v"] / o["native_bpw"] if bp else None,
                        "identity": ident[(d["file"], d["tensor"])][:16]}
    # Holm over formats per domain, for the corrected schemes (descriptive if G < 10)
    for dom in ("A", "MMVQ"):
        for sch in ("O_frozen_boot", "L_layer_boot", "L_layer_crt", "D_dedup_boot", "D_dedup_crt"):
            ps = {k: v["S_form_C2"][sch]["p_le_0"] for k, v in res["S"].items() if k.startswith(dom + "|")}
            order = sorted(ps, key=ps.get); m = len(order); run = 0.0
            for i, k in enumerate(order):
                run = max(run, min(1.0, (m - i) * ps[k]))
                res["S"][k]["S_form_C2"][sch]["holm_p_S_gt_0"] = run
    json.dump(res, open(out_path, "w"), indent=1)
    for k, v in res["S"].items():
        s = v["S_form_C2"]
        print(f"S {k:12s} frozen {s['frozen_agg_est']:+.6f} O {s['O_frozen_boot']['est']:+.6f} "
              f"[{s['O_frozen_boot']['lo']:+.4f},{s['O_frozen_boot']['hi']:+.4f}] G{s['G_frozen_clusters']} | "
              f"L boot [{s['L_layer_boot']['lo']:+.4f},{s['L_layer_boot']['hi']:+.4f}] crt [{s['L_layer_crt']['lo']:+.4f},{s['L_layer_crt']['hi']:+.4f}] G{s['G_layer_units']} | "
              f"D {s['D_dedup_boot']['est']:+.5f} boot [{s['D_dedup_boot']['lo']:+.4f},{s['D_dedup_boot']['hi']:+.4f}] "
              f"crt [{s['D_dedup_crt']['lo']:+.4f},{s['D_dedup_crt']['hi']:+.4f}] n {s['n_tensors']}->{s['n_unique_identities']} "
              f"copydiff {s['copies_value_maxabsdiff']:.1e}")
    for k, e in res["E"].items():
        print(f"E {k:12s} {e['candidate']:8s} frozen {e['frozen_agg_ratio']['est']:.6f} O {e['O_frozen_boot']['est']:.6f} "
              f"L crt [{e['L_layer_crt']['lo']:.6f},{e['L_layer_crt']['hi']:.6f}] D {e['D_dedup_boot']['est']:.6f} "
              f"crt [{e['D_dedup_crt']['lo']:.6f},{e['D_dedup_crt']['hi']:.6f}] layer means [{e['L_layer_crt']['cluster_means_min']:.4f},{e['L_layer_crt']['cluster_means_max']:.4f}]")
    for k, v in res["per_tensor_output_weight"].items():
        print("output.weight", k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})


# ----------------------------------------------------------------- census
def census_main(path, idp, out_path):
    ident = load_identity(idp)
    G_ = collections.defaultdict(list)
    for line in open(path):
        d = json.loads(line)
        G_[(d["fmt"], d["domain"], d["B"])].append(d)
    res = {}
    for (fmt, dom, B), rows in sorted(G_.items()):
        it_ex, it_diff = [], []
        for d in rows:
            R = d["census"]["real:0"]
            c2 = float(np.mean([v["lost_h2_mean"] for k, v in d["census"].items() if k.startswith("C2")]))
            base = {"file": d["file"], "tensor": d["tensor"],
                    "layer": None if d["tensor"].startswith("output") else d["layer"], "lraw": d["layer"],
                    "w": d["M"] * d["N"]}
            if c2 > 1e-9:
                it_ex.append(dict(base, v=(R["lost_h2_mean"] - c2) / c2))
            it_diff.append(dict(base, v=R["lost_h2_mean"] - c2))
        rest = [d for d in it_ex if d["layer"] is not None and d["layer"] > 1]
        res[f"{fmt}|{dom}|B{B}"] = {"lost_h2_excess_vs_C2": schemes(it_ex, ident),
                                    "lost_h2_diff_vs_C2": schemes(it_diff, ident),
                                    # descriptive only: a different estimand (layers >= 2, no output.weight)
                                    "lost_h2_excess_vs_C2_layers_ge2_descriptive": schemes(rest, ident)}
    json.dump(res, open(out_path, "w"), indent=1)
    for k, v in res.items():
        s = v["lost_h2_excess_vs_C2"]
        print(f"census {k:16s} O {s['O_frozen_boot']['est']:+.4f} [{s['O_frozen_boot']['lo']:+.4f},{s['O_frozen_boot']['hi']:+.4f}] G{s['G_frozen_clusters']} | "
              f"L boot [{s['L_layer_boot']['lo']:+.4f},{s['L_layer_boot']['hi']:+.4f}] crt [{s['L_layer_crt']['lo']:+.4f},{s['L_layer_crt']['hi']:+.4f}] G{s['G_layer_units']} | "
              f"D {s['D_dedup_boot']['est']:+.4f} boot [{s['D_dedup_boot']['lo']:+.4f},{s['D_dedup_boot']['hi']:+.4f}] crt [{s['D_dedup_crt']['lo']:+.4f},{s['D_dedup_crt']['hi']:+.4f}] "
              f"n {s['n_tensors']}->{s['n_unique_identities']} copydiff {s['copies_value_maxabsdiff']:.1e}")
        r = v["lost_h2_excess_vs_C2_layers_ge2_descriptive"]
        print(f"    layers>=2 only (descriptive): D {r['D_dedup_crt']['est']:+.4f} crt [{r['D_dedup_crt']['lo']:+.4f},{r['D_dedup_crt']['hi']:+.4f}] "
              f"boot [{r['D_dedup_boot']['lo']:+.4f},{r['D_dedup_boot']['hi']:+.4f}] G{r['G_layer_units']}")


if __name__ == "__main__":
    if sys.argv[1] == "sched":
        sched_main(*sys.argv[2:9])
    elif sys.argv[1] == "census":
        census_main(*sys.argv[2:5])
