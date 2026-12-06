"""POST-HOC (review resolution r1): extract R3k dictionary statistics from the frozen aggregates.
Usage (from review-r1/): python3 -I scripts/extract_r3_stats.py results/r3-dictionary-stats.json
"""
import json, sys

out = {}
for sp, d in (("dev", "../results/dev"), ("heldout-A", "../results/heldout-A")):
    for dom in ("A", "MMVQ"):
        a = json.load(open(f"{d}/{sp}-agg-{dom}.json"))["by"]
        for key, o in sorted(a.items()):
            f, Mt, mode = key.split("|")
            if mode != "R3":
                continue
            for k in (2, 4, 8):
                m = f"R3k{k}_D"
                if m not in o:
                    continue
                out[f"{sp}|{dom}|{f}|{Mt}|k{k}"] = {
                    "B": o["B"], "D_real": o[m]["est"], "D_real_ci": [o[m]["lo"], o[m]["hi"]],
                    "D_C2": o.get(f"C2_{m}", {}).get("est"), "D_C1": o.get(f"C1_{m}", {}).get("est"),
                    "bpw_real": o[f"R3k{k}_bpw"]["est"], "storage_real": o[f"R3k{k}_bpw"]["est"] / o["native_bpw"]}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out), "rows")
