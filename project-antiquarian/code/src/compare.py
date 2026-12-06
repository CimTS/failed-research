"""Development vs held-out comparison, fixed at the freeze (written before any
held-out data was parsed).

Usage: compare.py <dev-gates.json> <ho-gates.json> <dev-prefill.json> <ho-prefill.json>
                  <dev-census-summary.json> <ho-census-summary.json> > compare.json

Two levels, both reported; neither triggers re-tuning:
  gate-level contradiction: any gate decision differs between development and held-out
    S: structure_detected, practical_threshold_met (Holm, one-sided, as in gates.py)
    E: admit_decode, any_candidate_storage_le_native, any_candidate_beats_existing_optimistic
    prefill: every loses_to_min_dense_for_all_c flag (Mt 64/128/256)
  estimate-level discrepancy: the held-out 95% CI of S_form_C2 (best schedule, ref,
    Mt=64) or of the frozen candidate's E ratio excludes the development estimate.
    Reported with both estimates; with tight CIs this flags small shifts, which are
    described, not acted on.
Generalization (protocol section 6): held-out effect retention = ho/dev for any
quantity that met an admission or practical threshold in development; none did, so
retention is reported as not applicable unless the held-out data meet one.
"""
import json, sys


def main(dg, hg, dp, hp, dc, hc):
    dg, hg, dp, hp, dc, hc = (json.load(open(x)) for x in (dg, hg, dp, hp, dc, hc))
    out = {"gate_contradictions": [], "estimate_discrepancies": [], "S": {}, "E": {}, "prefill": {},
           "census": {}, "proofs": {"dev": [dg["proofs_checked"], dg["proof_failures"]],
                                    "heldout": [hg["proofs_checked"], hg["proof_failures"]]}}
    for f in sorted(set(dg["S"]) | set(hg["S"])):
        a, b = dg["S"].get(f), hg["S"].get(f)
        if not a or not b:
            out["gate_contradictions"].append(f"S {f}: present in only one split")
            continue
        row = {"dev": a["S_form_C2"], "heldout": b["S_form_C2"]}
        for k in ("structure_detected", "practical_threshold_met"):
            row[k] = [a[k], b[k]]
            if a[k] != b[k]:
                out["gate_contradictions"].append(f"S {f} {k}: dev {a[k]} heldout {b[k]}")
        e = a["S_form_C2"]["est"]
        if not (b["S_form_C2"]["lo"] <= e <= b["S_form_C2"]["hi"]):
            out["estimate_discrepancies"].append(
                f"S {f}: dev est {e:+.4f} outside heldout CI [{b['S_form_C2']['lo']:+.4f},{b['S_form_C2']['hi']:+.4f}]")
        out["S"][f] = row
    for f in sorted(set(dg["E"]) | set(hg["E"])):
        a, b = dg["E"].get(f), hg["E"].get(f)
        if not a or not b:
            out["gate_contradictions"].append(f"E {f}: present in only one split")
            continue
        if a["frozen_candidate"] != b["frozen_candidate"]:
            out["gate_contradictions"].append(f"E {f}: candidate differs ({a['frozen_candidate']} vs {b['frozen_candidate']})")
        row = {"candidate": b["frozen_candidate"], "ratio_dev": a["ratio_vs_strongest_existing"],
               "ratio_heldout": b["ratio_vs_strongest_existing"], "storage_dev": a["storage_ratio"],
               "storage_heldout": b["storage_ratio"],
               "heldout_best_candidate_unfrozen": min(b["all_candidates_T2r"], key=b["all_candidates_T2r"].get)}
        for k in ("admit_decode", "any_candidate_storage_le_native", "any_candidate_beats_existing_optimistic"):
            row[k] = [a[k], b[k]]
            if a[k] != b[k]:
                out["gate_contradictions"].append(f"E {f} {k}: dev {a[k]} heldout {b[k]}")
        e = a["ratio_vs_strongest_existing"]["est"]
        lo, hi = b["ratio_vs_strongest_existing"]["lo"], b["ratio_vs_strongest_existing"]["hi"]
        if not (lo <= e <= hi):
            out["estimate_discrepancies"].append(f"E {f}: dev ratio {e:.3f} outside heldout CI [{lo:.3f},{hi:.3f}]")
        out["E"][f] = row
    for k in sorted(dp):
        if "LUT" in k:
            continue
        a, b = dp[k]["loses_to_min_dense_for_all_c"], hp.get(k, {}).get("loses_to_min_dense_for_all_c")
        out["prefill"][k] = {"dev": a, "heldout": b,
                             "grouped_bound_c_star_dual": [dp[k]["valu_grouped_bound"]["c_star_lo_dual"],
                                                           hp.get(k, {}).get("valu_grouped_bound", {}).get("c_star_lo_dual")]}
        if a != b:
            out["gate_contradictions"].append(f"prefill {k}: dev {a} heldout {b}")
    for k in sorted(dc):
        if k in hc:
            out["census"][k] = {m: [dc[k][m]["est"], hc[k][m]["est"], hc[k][m]["lo"], hc[k][m]["hi"]]
                                for m in ("lost_h2_excess_vs_C2", "lost_h2_diff_vs_C2", "support_ge2_real", "support_ge2_C2")
                                if isinstance(dc[k].get(m), dict) and isinstance(hc[k].get(m), dict)}
    out["n_gate_contradictions"] = len(out["gate_contradictions"])
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:7])
