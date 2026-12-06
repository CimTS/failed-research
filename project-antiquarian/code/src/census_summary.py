"""Summarize Stage A census JSONL per (format, domain) with layer-cluster bootstrap.

Paired structural effects (real vs mean of C2 seeds, same tensor):
  lost_h{h} excess  = (lost_real - lost_C2) / lost_C2     tuple collisions beyond histograms
  r2 saving excess  = same on (h-1)(B-|O_h|)/h per row
  support tail      = q99 and P(support>=2) real vs C2 (the MEAN is identical by construction)
C1 rows are checked against the closed forms (control validation).
"""
import collections, json, sys
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from aggregate import boot


def main(path, out):
    rows = [json.loads(l) for l in open(path)]
    G = collections.defaultdict(list)
    for d in rows:
        G[(d["fmt"], d["domain"], d["B"])].append(d)
    res = {}
    for (fmt, dom, B), items in sorted(G.items()):
        o = {"n_tensors": len(items), "B": B}
        def col(f):
            g, w, v = [], [], []
            for d in items:
                x = f(d)
                if x is None or not np.isfinite(x):
                    continue
                g.append(f'{d["file"]}:{d["layer"]}'); w.append(d["M"] * d["N"]); v.append(x)
            return boot(g, w, v) if v else None
        c2m = lambda d, k: np.mean([v[k] for kk, v in d["census"].items() if kk.startswith("C2")])
        c1m = lambda d, k: np.mean([v[k] for kk, v in d["census"].items() if kk.startswith("C1")])
        R = lambda d: d["census"]["real:0"]
        for k in ("gprime_mean", "k_ref_mean", "distinct_mean", "maxrun_mean", "nzero_mean", "entropy_bits"):
            o[k] = col(lambda d, k=k: R(d)[k])
        for h in (2, 4, 8):
            o[f"lost_h{h}_real"] = col(lambda d, h=h: R(d)[f"lost_h{h}_mean"])
            o[f"lost_h{h}_C2"] = col(lambda d, h=h: c2m(d, f"lost_h{h}_mean"))
            o[f"lost_h{h}_C1"] = col(lambda d, h=h: c1m(d, f"lost_h{h}_mean"))
            o[f"lost_h{h}_excess_vs_C2"] = col(
                lambda d, h=h: (R(d)[f"lost_h{h}_mean"] - c2m(d, f"lost_h{h}_mean")) / c2m(d, f"lost_h{h}_mean")
                if c2m(d, f"lost_h{h}_mean") > 1e-9 else None)
            o[f"lost_h{h}_diff_vs_C2"] = col(lambda d, h=h: R(d)[f"lost_h{h}_mean"] - c2m(d, f"lost_h{h}_mean"))
            o[f"r2_saving_h{h}_per_row_real"] = col(lambda d, h=h: R(d)[f"r2_saving_h{h}_per_row"])
            o[f"r2_saving_h{h}_per_row_C2"] = col(lambda d, h=h: c2m(d, f"r2_saving_h{h}_per_row"))
        o["support_q99_real"] = col(lambda d: R(d)["support_q99"])
        o["support_q99_C2"] = col(lambda d: c2m(d, "support_q99"))
        o["support_ge2_real"] = col(lambda d: R(d)["support_ge2_frac"])
        o["support_ge2_C2"] = col(lambda d: c2m(d, "support_ge2_frac"))
        o["support_max_real"] = max(R(d)["support_max"] for d in items)
        o["support_max_C2"] = max(max(v["support_max"] for kk, v in d["census"].items() if kk.startswith("C2")) for d in items)
        # control validation: C1 vs closed form
        o["C1_distinct_minus_analytic_maxabs"] = float(max(abs(c1m(d, "distinct_mean") - d["analytic_c1_distinct"]) for d in items))
        o["C1_lost_h2_minus_analytic_maxabs"] = float(max(abs(c1m(d, "lost_h2_mean") - d["analytic_c1_lost_h2"]) for d in items))
        o["C2_support_minus_analytic_maxabs"] = float(max(abs(c2m(d, "support_mean") - R(d)["analytic_c2_support_mean"]) for d in items))
        # corrected check (F1, 2026-12-05): same sampled tiles; present in records from the
        # corrected census onward. The original whole-tensor comparison above is kept.
        if all("analytic_c2_support_sampled" in R(d) for d in items):
            o["C2_sampled_identity_real_maxabs"] = float(max(
                abs(R(d)["support_mean"] - R(d)["analytic_c2_support_sampled"]) for d in items))
            o["C2_sampled_multiset_maxabs"] = float(max(
                abs(v["support_mean"] - R(d)["analytic_c2_support_sampled"])
                for d in items for kk, v in d["census"].items() if kk.startswith("C2")))
        if all("cpu_seconds" in d for d in items):
            o["cpu_seconds_measured"] = float(sum(d["cpu_seconds"] for d in items) / 2)
        o["coef_range"] = [min(R(d)["coef_min"] for d in items), max(R(d)["coef_max"] for d in items)]
        o["elapsed_seconds_summed"] = float(sum(d["seconds"] for d in items) / 2)  # per-job wall, summed; two domains share one job
        o["maxrss_mb"] = max(d["maxrss_kb"] for d in items) // 1024
        res[f"{fmt}|{dom}|B{B}"] = o
    json.dump(res, open(out, "w"), indent=1)
    for k, o in res.items():
        e2 = o["lost_h2_excess_vs_C2"]
        print(f'{k:20s} n={o["n_tensors"]:3d} Gp {o["gprime_mean"]["est"]:.2f} kref {o["k_ref_mean"]["est"]:.2f} '
              f'H {o["entropy_bits"]["est"]:.2f} lost_h2 real {o["lost_h2_real"]["est"]:.3f} C2 {o["lost_h2_C2"]["est"]:.3f} '
              f'C1 {o["lost_h2_C1"]["est"]:.3f} excess {e2["est"]:+.3f} [{e2["lo"]:+.3f},{e2["hi"]:+.3f}] '
              f'q99 sup {o["support_q99_real"]["est"]:.1f}/{o["support_q99_C2"]["est"]:.1f} '
              f'ctrl-check {o["C1_distinct_minus_analytic_maxabs"]:.3f},{o["C1_lost_h2_minus_analytic_maxabs"]:.3f},{o["C2_support_minus_analytic_maxabs"]:.3f}')


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
