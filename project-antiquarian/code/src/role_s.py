"""Per (format, role) S_form and E for a single-layer schedule file (domain A, Mt=64).

Usage: role_s.py <layer-sched.jsonl> <out.json>

With one layer per file, the layer-cluster bootstrap of aggregate.py has 1-3
clusters and no usable variability. Here the unit is the tile-cell; the CI is a
percentile bootstrap over tile-cells within the tensor (seed 0, 2000 resamples).
It ignores dependence between tile-cells of one tensor and is DESCRIPTIVE. The five
files quantize the same underlying weights, so formats are not independent
replications.
S_form (ref mode, best schedule, C2 mean over seeds) as in aggregate.py. E: realistic
T2 / min(B1_source, B2_realistic) for the frozen candidate and for the best candidate
(unfrozen, information only); storage / native bits per weight. Point estimates.
Secondary endpoint S-L1 (adjacent-layer transfer test of the exploratory layer-0
finding; NOT an independent replication, since it uses the same trained model):
"transferred" iff S_form >= 0.20 for attn_q AND attn_k in >= 4 of 5 formats. The five
formats are quantizations of one trained model, i.e. correlated observations.

Definitions (per tile-cell = Mt rows x B columns, ref mode, Mt = 64):
  F_real = additions of the best valid formation schedule (min over R1, R2h, R4) on the
           real codes; F_C2 = mean of the same over the C2 seeds.
  S_form = (F_C2 - F_real) / F_C2: the FRACTION of formation additions saved relative
           to the histogram-preserving control (denominator F_C2 > 0).
  Absolute: dF = (F_C2 - F_real) / Mt additions per row-cell; Tot = formation + combine
           adds + multiplies per row-cell; S_total = (Tot_C2 - Tot_real) / Tot_C2;
           dF / (2B - 1) relates the saving to a dense scalar row-cell dot product.
"""
import collections, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregate as AG
import costmodel as CM
from sched import native_bpw

FROZEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prereg", "frozen-candidates-A.json")


def main(path, out):
    fz = json.load(open(FROZEN))
    real, c2 = {}, collections.defaultdict(list)
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(path):
        d = json.loads(line)
        if d["domain"] != "A" or d["Mt"] != 64:
            continue
        key = (d["file"], d["tensor"], d["cell"], d["tile"])
        tk = (d["file"], d["fmt"], d["role"])
        if d["control"] == "real":
            pr = AG.per_row_cell(d, d["fmt"], d["B"])
            if d["mode"].startswith("R3"):
                acc[tk][d["mode"] + "|T2"].append(pr[d["mode"] + "_T2"]["realistic"])
                acc[tk][d["mode"] + "|bpw"].append(pr[d["mode"] + "_bpw"])
            else:
                for r in AG.REPS_RC:
                    acc[tk][f"{r}/{d['mode']}|T2"].append(pr[r + "_T2"]["realistic"])
                    acc[tk][f"{r}/{d['mode']}|bpw"].append(pr[("R1sorted" if r == "R1" else r) + "_bpw"])
                if d["mode"] == "ref":
                    real[key] = (tk, d["best_formation"], pr["tot_best"], d["Mt"])
        elif d["control"] == "C2" and d["mode"] == "ref":
            c2[key].append((d["best_formation"], AG.per_row_cell(d, d["fmt"], d["B"])["tot_best"]))
    S = collections.defaultdict(list)
    ABS = collections.defaultdict(lambda: collections.defaultdict(list))
    for key, (tk, fr, tot, Mt) in real.items():
        c = float(np.mean([x[0] for x in c2[key]]))
        ct = float(np.mean([x[1] for x in c2[key]]))
        S[tk].append((c - fr) / c if c > 0 else 0.0)
        ABS[tk]["F_real"].append(fr / Mt); ABS[tk]["F_C2"].append(c / Mt)
        ABS[tk]["Tot_real"].append(tot); ABS[tk]["Tot_C2"].append(ct)
        ABS[tk]["S_total"].append((ct - tot) / ct if ct > 0 else 0.0)
    rng = np.random.default_rng(0)
    res = {}
    for tk in sorted(S):
        file, fmt, role = tk
        v = np.array(S[tk])
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        B = 16 if fmt == "Q6_K" else 32
        den = min(CM.b1(fmt, B), CM.b2_lut(fmt, B, "realistic"))
        a = acc[tk]
        c = {k[:-3]: float(np.mean(x)) for k, x in a.items() if k.endswith("|T2")}
        best = min(c, key=c.get)
        f = fz[fmt]
        ab = {k: float(np.mean(x)) for k, x in ABS[tk].items()}
        res[f"{file}|{fmt}|{role}"] = {
            "S_form_C2": float(v.mean()),
            "F_real_adds_per_rowcell": ab["F_real"], "F_C2_adds_per_rowcell": ab["F_C2"],
            "dF_adds_per_rowcell": ab["F_C2"] - ab["F_real"],
            "Tot_real_ops_per_rowcell": ab["Tot_real"], "Tot_C2_ops_per_rowcell": ab["Tot_C2"],
            "S_total_C2": ab["S_total"], "dF_over_dense_scalar": (ab["F_C2"] - ab["F_real"]) / (2 * B - 1), "S_ci_tilecell": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n_tilecells": int(len(v)), "frozen": f, "E_ratio_frozen": c[f] / den,
            "storage_frozen": float(np.mean(a[f + "|bpw"])) / native_bpw(fmt),
            "best_unfrozen": best, "E_ratio_best": c[best] / den,
            "storage_best": float(np.mean(a[best + "|bpw"])) / native_bpw(fmt)}
    fmts = sorted({k.split("|")[1] for k in res if k.split("|")[2] in ("attn_q", "attn_k")})
    met = {fm: all(o["S_form_C2"] >= 0.20 for k, o in res.items()
                   if k.split("|")[1] == fm and k.split("|")[2] in ("attn_q", "attn_k")) for fm in fmts}
    summary = {"qk_S_ge_0.20_by_format": met, "n_formats_met": sum(met.values()),
               "S_L1_rule_transferred": sum(met.values()) >= 4,
               "note": "formats are correlated quantizations of one trained model"}
    json.dump({"by_tensor": res, "summary": summary}, open(out, "w"), indent=1)
    for k, o in res.items():
        print(f"{k.split('-v0.3-')[-1]:32s} S {o['S_form_C2']:+.3f} [{o['S_ci_tilecell'][0]:+.3f},{o['S_ci_tilecell'][1]:+.3f}] "
              f"dF {o['dF_adds_per_rowcell']:.2f}/{o['F_C2_adds_per_rowcell']:.2f} adds Stot {o['S_total_C2']:+.3f} "
              f"E frozen {o['frozen']} {o['E_ratio_frozen']:.2f}/{o['storage_frozen']:.2f}x  best {o['best_unfrozen']} "
              f"{o['E_ratio_best']:.2f}/{o['storage_best']:.2f}x")
    print(summary)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
