"""POST-HOC (review resolution r1): render the supplementary tables from the JSON results.
Usage (from review-r1/): python3 -I scripts/make_tables.py > results/supplementary-tables.md
"""
import json

R = "results"


def ci(x, d=4):
    return f"[{x['lo']:+.{d}f}, {x['hi']:+.{d}f}]"


def ci6(x):
    return f"[{x['lo']:.6f}, {x['hi']:.6f}]"


print("## Table S1. S_form_C2 (Mt = 64, ref, best schedule): frozen vs post-hoc uncertainty\n")
print("Schemes: O = frozen (file, layer) clusters; L = trained-model layer clusters, same estimand; "
      "D = byte-identity deduplicated estimand, layer clusters. boot = percentile cluster bootstrap "
      "(2000, seed 0); t = cluster-robust t(G-1). Holm over the five formats per domain and split.\n")
print("| Split | Domain | Format | Frozen est (O) | O 95% CI | G (O) | L boot | L t | G (L) | D est | D t | Tensors → identities | Holm p(S>0): O / L t / D t | Layer-mean range |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for sp in ("dev", "heldout-A"):
    r = json.load(open(f"{R}/posthoc-sched-{sp}.json"))
    for k, v in r["S"].items():
        dom, f = k.split("|")
        s = v["S_form_C2"]
        O, Lb, Lt, Dt = s["O_frozen_boot"], s["L_layer_boot"], s["L_layer_crt"], s["D_dedup_crt"]
        print(f"| {sp} | {dom} | {f} | {O['est']:+.6f} | {ci(O)} | {s['G_frozen_clusters']} | {ci(Lb)} | {ci(Lt)} | "
              f"{s['G_layer_units']} | {Dt['est']:+.6f} | {ci(Dt)} | {s['n_tensors']} → {s['n_unique_identities']} | "
              f"{O['holm_p_S_gt_0']:.3f} / {Lt['holm_p_S_gt_0']:.3f} / {Dt['holm_p_S_gt_0']:.3f} | "
              f"[{Lt['cluster_means_min']:+.4f}, {Lt['cluster_means_max']:+.4f}] |")

print("\n## Table S2. S_total_C2: one-sided 95% upper bounds\n")
print("| Split | Domain | Format | O (frozen) | L boot | L t | D boot | D t |")
print("|---|---|---|---|---|---|---|---|")
for sp in ("dev", "heldout-A"):
    r = json.load(open(f"{R}/posthoc-sched-{sp}.json"))
    for k, v in r["S"].items():
        dom, f = k.split("|")
        s = v["S_total_C2"]
        print(f"| {sp} | {dom} | {f} | " + " | ".join(f"{s[x]['hi_one_sided_95']:.5f}" for x in
              ("O_frozen_boot", "L_layer_boot", "L_layer_crt", "D_dedup_boot", "D_dedup_crt")) + " |")

print("\n## Table S3. Frozen-candidate E ratio (Mt = 64): frozen vs post-hoc uncertainty\n")
print("| Split | Domain | Format | Candidate | Frozen est | Frozen 95% CI | L boot | L t | D est | D t | Max one-sided 95% upper (all schemes) | Layer-mean range |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for sp in ("dev", "heldout-A"):
    r = json.load(open(f"{R}/posthoc-sched-{sp}.json"))
    for k, e in r["E"].items():
        dom, f = k.split("|")
        fz = e["frozen_agg_ratio"]
        ups = [e[x]["hi_one_sided_95"] for x in ("O_frozen_boot", "L_layer_boot", "L_layer_crt", "D_dedup_boot", "D_dedup_crt")]
        print(f"| {sp} | {dom} | {f} | {e['candidate']} | {fz['est']:.6f} | {ci6(fz)} | {ci6(e['L_layer_boot'])} | "
              f"{ci6(e['L_layer_crt'])} | {e['D_dedup_crt']['est']:.6f} | {ci6(e['D_dedup_crt'])} | {max(ups):.6f} | "
              f"[{e['L_layer_crt']['cluster_means_min']:.4f}, {e['L_layer_crt']['cluster_means_max']:.4f}] |")

print("\n## Table S4. Census excess lost_h2 vs C2: frozen vs post-hoc uncertainty\n")
print("| Split | Format/domain | Frozen est [CI] (O) | G (O) | L boot | L t | G (L) | D est | D boot | D t | Tensors → identities | Layers ≥ 2 only, D t (descriptive) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for sp in ("dev", "heldout-A"):
    r = json.load(open(f"{R}/posthoc-census-{sp}.json"))
    for k, v in r.items():
        if k.startswith("IQ4_XS|MMVQ"):
            continue                                  # identical to IQ4_XS|A (B = 32 in both domains)
        s = v["lost_h2_excess_vs_C2"]; g2 = v["lost_h2_excess_vs_C2_layers_ge2_descriptive"]
        O = s["O_frozen_boot"]
        print(f"| {sp} | {k} | {O['est']:+.4f} {ci(O)} | {s['G_frozen_clusters']} | {ci(s['L_layer_boot'])} | "
              f"{ci(s['L_layer_crt'])} | {s['G_layer_units']} | {s['D_dedup_crt']['est']:+.4f} | {ci(s['D_dedup_boot'])} | "
              f"{ci(s['D_dedup_crt'])} | {s['n_tensors']} → {s['n_unique_identities']} | "
              f"{g2['D_dedup_crt']['est']:+.4f} {ci(g2['D_dedup_crt'])} |")

print("\n## Table S5. output.weight per-tensor schedule metrics (development, Mt = 64)\n")
print("| Domain | File | Format | Identity (sha256 prefix) | S_form_C2 | S_total_C2 | Frozen candidate | E ratio | Storage |")
print("|---|---|---|---|---|---|---|---|---|")
r = json.load(open(f"{R}/posthoc-sched-dev.json"))
for k, v in sorted(r["per_tensor_output_weight"].items()):
    dom, file = k.split("|")
    print(f"| {dom} | {file.replace('Mistral-7B-Instruct-v0.3-', '')} | {v['fmt']} | {v['identity']} | {v['S_form_C2']:+.4f} | "
          f"{v['S_total_C2']:+.5f} | {v['frozen_candidate']} | {v['E_ratio']:.4f} | {v['storage_ratio']:.4f} |")

print("\n## Table S6. R3k dictionary size D (mean distinct non-zero patterns per segment position; maximum = Mt)\n")
print("| Split | Domain | Format | Mt | k | D real [95% CI] | D C2 | D C1 | Storage (real) |")
print("|---|---|---|---|---|---|---|---|---|")
d = json.load(open(f"{R}/r3-dictionary-stats.json"))
for k, v in d.items():
    sp, dom, f, Mt, kk = k.split("|")
    if Mt != "Mt64":
        continue
    print(f"| {sp} | {dom} | {f} | {Mt[2:]} | {kk[1:]} | {v['D_real']:.2f} [{v['D_real_ci'][0]:.2f}, {v['D_real_ci'][1]:.2f}] | "
          f"{v['D_C2']:.2f} | {v['D_C1']:.2f} | {v['storage_real']:.3f} |")
