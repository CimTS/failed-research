"""Evaluate hypotheses S and E from aggregated schedules (domain A unless stated).

Usage: gates.py <agg.json> [--freeze frozen.json] [--use-frozen frozen.json] > gates.json

Development: chooses, per format, the representation with the lowest mean
realistic T2 at Mt=64 among {R1,R2h2,R2h4,R2h8,R4} x {plain,ref} and
{R3k2,R3k4,R3k8}; with --freeze writes that choice (the frozen candidate).
Held-out: --use-frozen evaluates exactly the frozen choice.

S primary (fixed in protocol): S_form_C2, best schedule, ref mode, Mt=64.
  present-at-all: Holm over formats on one-sided bootstrap p (H0: S<=0)
  practical:      Holm over formats on one-sided bootstrap p (H0: S<=0.20)
E primary: ratio = T2_realistic(frozen) / min(B1_source, B2_realistic) at Mt=64,
  admission if one-sided 95% upper bound <= 0.67 AND storage <= 1.00x native AND proofs exact.
"""
import json, sys

REPS = ["R1", "R2h2", "R2h4", "R2h8", "R4"]


def holm(pvals):
    order = sorted(pvals, key=lambda k: pvals[k])
    m = len(order)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def candidates(by, fmt, Mt):
    out = {}
    for mode in ("plain", "ref"):
        o = by.get(f"{fmt}|Mt{Mt}|{mode}")
        if not o:
            continue
        for r in REPS:
            bk = "R1sorted_bpw" if r == "R1" else f"{r}_bpw"
            out[f"{r}/{mode}"] = {"T2r": o[f"{r}_T2:realistic"], "T2o": o[f"{r}_T2:optimistic"], "bpw": o[bk]}
    o = by.get(f"{fmt}|Mt{Mt}|R3")
    if o:
        for k in (2, 4, 8):
            if f"R3k{k}_T2:realistic" in o:
                out[f"R3k{k}"] = {"T2r": o[f"R3k{k}_T2:realistic"], "T2o": o[f"R3k{k}_T2:optimistic"], "bpw": o[f"R3k{k}_bpw"]}
    return out


def main(path, freeze=None, use_frozen=None):
    agg = json.load(open(path))
    by = agg["by"]
    fmts = sorted({k.split("|")[0] for k in by})
    res = {"proofs_checked": agg["proofs_checked"], "proof_failures": agg["proof_failures"], "S": {}, "E": {}}
    p0, p20 = {}, {}
    for f in fmts:
        o = by.get(f"{f}|Mt64|ref")
        if not o:
            continue
        s = o["S_form_C2"]
        res["S"][f] = {"S_form_C2": s, "S_total_C2": o["S_total_C2"], "S_form_C1": o.get("S_form_C1"),
                       "by_Mt": {Mt: by[f"{f}|Mt{Mt}|ref"]["S_form_C2"]["est"] for Mt in (8, 32, 64, 128, 256)
                                 if f"{f}|Mt{Mt}|ref" in by}}
        p0[f], p20[f] = s["p_le_0"], s["p_le_0.20"]
    h0, h20 = holm(p0), holm(p20)
    for f in res["S"]:
        res["S"][f]["holm_p_S_gt_0"] = h0[f]
        res["S"][f]["holm_p_S_ge_0.20"] = h20[f]
        res["S"][f]["structure_detected"] = h0[f] < 0.05
        res["S"][f]["practical_threshold_met"] = h20[f] < 0.05
    frozen = json.load(open(use_frozen)) if use_frozen else {}
    chosen = {}
    for f in fmts:
        o = by.get(f"{f}|Mt64|ref") or by.get(f"{f}|Mt64|plain")
        cands = candidates(by, f, 64)
        if not cands:
            continue
        name = frozen.get(f) or min(cands, key=lambda k: cands[k]["T2r"]["est"])
        chosen[f] = name
        c = cands[name]
        denom = min(o["B1_source"], o["B2_realistic"])
        ratio = {k: c["T2r"][k] / denom for k in ("est", "lo", "hi", "hi_one_sided_95")}
        res["E"][f] = {
            "frozen_candidate": name,
            "T2_realistic": c["T2r"], "T2_optimistic": c["T2o"],
            "B1_source": o["B1_source"], "B1_low": o["B1_low"], "B1plus": o["B1plus"],
            "B2_realistic": o["B2_realistic"], "B2_optimistic": o["B2_optimistic"],
            "ratio_vs_strongest_existing": ratio,
            "ratio_optimistic_vs_B1_low": c["T2o"]["est"] / o["B1_low"],
            "ratio_vs_B1plus": c["T2r"]["est"] / o["B1plus"],
            "bpw": c["bpw"], "native_bpw": o["native_bpw"], "storage_ratio": c["bpw"]["est"] / o["native_bpw"],
            "scalar_ratio_best_vs_dense": o["tot_best"]["est"] / o["dense_scalar"],
            "scalar_ratio_R1_vs_dense": o["tot_R1"]["est"] / o["dense_scalar"],
            "all_candidates_T2r": {k: round(v["T2r"]["est"], 2) for k, v in cands.items()},
            "all_candidates_bpw": {k: round(v["bpw"]["est"], 3) for k, v in cands.items()},
        }
        e = res["E"][f]
        e["admit_decode"] = bool(ratio["hi_one_sided_95"] <= 0.67 and e["storage_ratio"] <= 1.0
                                 and agg["proof_failures"] == 0)
        e["any_candidate_beats_existing_optimistic"] = bool(
            min(v["T2o"]["est"] for v in cands.values()) < o["B1_low"])
        e["any_candidate_storage_le_native"] = bool(min(v["bpw"]["est"] for v in cands.values()) <= o["native_bpw"])
    if freeze:
        json.dump(chosen, open(freeze, "w"), indent=1)
    json.dump(res, sys.stdout, indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    fz = a[a.index("--freeze") + 1] if "--freeze" in a else None
    uf = a[a.index("--use-frozen") + 1] if "--use-frozen" in a else None
    main(a[0], fz, uf)
