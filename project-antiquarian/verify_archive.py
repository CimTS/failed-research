"""Audit the published Project Antiquarian A1 record with the Python standard library.

Scope: this validates the published files against their public hashes and the public
side of the recorded original-to-public correspondence (source-inventory.tsv). It
cannot confirm the recorded ORIGINAL digests: that requires access to the private
originals. It also does not reproduce the experiment (see REPRODUCE.md).

No scientific module, model, GPU or third-party package is used. Every check
recomputes a published claim from the saved result files and fails loudly if
it does not hold. Run from this directory: python3 -IB verify_archive.py
"""
import csv
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
R = BASE / "results"
FORMATS = ["IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
DOMAINS = ["A", "MMVQ"]
SPLITS = {"dev": R / "dev", "heldout-A": R / "heldout-A"}
NATIVE = {"Q8_0": 8.5, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "IQ4_XS": 4.25}   # code bits + metadata bits
checks = []


def check(ok, what):
    if not ok:
        raise SystemExit(f"FAIL: {what}")
    checks.append(what)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- inventory
def inventory():
    names = set()
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        h, p = line.split("  ", 1)
        check(not Path(p).is_absolute() and ".." not in Path(p).parts and p not in names, f"manifest path {p}")
        check(h == sha(BASE / p), f"digest {p}")
        names.add(p)
    files = {p.relative_to(BASE).as_posix() for p in BASE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    check(names == files - {"SHA256SUMS"}, "SHA256SUMS covers exactly the published files")
    with (BASE / "source-inventory.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        check(r["public_sha256"] == sha(BASE / r["path"]), f"source inventory public digest {r['path']}")
        if r["transform"] == "copy":
            check(r["public_sha256"] == r["original_sha256"], f"verbatim copy {r['path']}")
        else:
            check(r["public_sha256"] != r["original_sha256"], f"derived file is marked as changed {r['path']}")
    return len(names), len(rows)


# ---------------------------------------------------------------- gates
def holm(p):
    order = sorted(p, key=p.get)
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def gates():
    flags = 0
    for sp, d in SPLITS.items():
        for dom in DOMAINS:
            g = read(d / f"{sp}-gates-{dom}.json")
            flags += g["proofs_checked"]
            check(g["proof_failures"] == 0, f"{sp} {dom}: 0 proof failures")
            h0 = holm({f: s["S_form_C2"]["p_le_0"] for f, s in g["S"].items()})
            h20 = holm({f: s["S_form_C2"]["p_le_0.20"] for f, s in g["S"].items()})
            for f, s in g["S"].items():
                check(math.isclose(s["holm_p_S_gt_0"], h0[f]) and math.isclose(s["holm_p_S_ge_0.20"], h20[f]),
                      f"{sp} {dom} {f}: Holm recomputed")
                check(s["structure_detected"] is False and s["practical_threshold_met"] is False,
                      f"{sp} {dom} {f}: no S gate met")
                lim = 0.012 if sp == "heldout-A" else 0.016
                check(abs(s["S_form_C2"]["lo"]) <= lim and abs(s["S_form_C2"]["hi"]) <= lim,
                      f"{sp} {dom} {f}: S_form CI within +-{lim}")
            for f, e in g["E"].items():
                admit = e["ratio_vs_strongest_existing"]["hi_one_sided_95"] <= 0.67 and e["storage_ratio"] <= 1.0
                check(not admit and e["admit_decode"] is False, f"{sp} {dom} {f}: not admitted")
                check(e["ratio_vs_strongest_existing"]["hi_one_sided_95"] >= 1.06, f"{sp} {dom} {f}: realistic E bound >= 1.06")
                check(e["any_candidate_storage_le_native"] is False, f"{sp} {dom} {f}: no class at or below native storage")
            iq = g["E"]["IQ4_XS"]
            check(iq["frozen_candidate"] == "R4/ref" and 0.638 <= iq["ratio_optimistic_vs_B1_low"] < 0.6390,
                  f"{sp} {dom}: IQ4_XS R4/ref optimistic ratio 0.638-0.639 (meets <= 0.67)")
            check(iq["any_candidate_beats_existing_optimistic"] is True, f"{sp} {dom}: IQ4_XS beats baseline under optimistic costs")
    check(flags == 1274880, "proof-flag records total 1,274,880")
    rc = read(R / "posthoc/record-counts.json")
    real = sum(v for c in rc.values() for k, v in c.items() if k.endswith("True") and "|real|" in k)
    r3 = sum(v for c in rc.values() for k, v in c.items() if "R3k" in k)
    check(real == 318720 and r3 == 1912320 and all("R3k|proof_ok=True" not in k for c in rc.values() for k in c),
          "318,720 real-data proof flags; 1,912,320 R3k records carry no proof flag")


# ---------------------------------------------------------------- storage and optimistic ratios
def candidates(by, fmt, Mt):
    out = {}
    for mode in ("plain", "ref"):
        o = by.get(f"{fmt}|Mt{Mt}|{mode}")
        if o:
            for r in ("R1", "R2h2", "R2h4", "R2h8", "R4"):
                bk = "R1sorted_bpw" if r == "R1" else f"{r}_bpw"
                out[f"{r}/{mode}"] = (o[f"{r}_T2:optimistic"]["est"], o[bk]["est"])
    o = by.get(f"{fmt}|Mt{Mt}|R3")
    if o:
        for k in (2, 4, 8):
            if f"R3k{k}_T2:optimistic" in o:
                out[f"R3k{k}"] = (o[f"R3k{k}_T2:optimistic"]["est"], o[f"R3k{k}_bpw"]["est"])
    return out


def storage():
    mins = {}
    for sp, d in SPLITS.items():
        for dom in DOMAINS:
            by = read(d / f"{sp}-agg-{dom}.json")["by"]
            for key in by:
                f, Mt, _ = key.split("|")
                Mt = int(Mt[2:])
                for name, (t2o, bpw) in candidates(by, f, Mt).items():
                    r = bpw / NATIVE[f]
                    for scope in ("all", f"{dom}", f"{dom}|Mt{Mt}", f"{f}"):
                        mins[scope] = min(mins.get(scope, 9), r)
                    if f == "IQ4_XS" and Mt == 64 and name == "R4/plain":
                        o = by["IQ4_XS|Mt64|ref"]
                        check(0.6620 <= t2o / o["B1_low"] < 0.6630, f"{sp} {dom}: IQ4_XS R4/plain optimistic 0.662-0.663")
    check(round(mins["all"], 4) == 1.0441, "minimum storage over all classes 1.044x")
    check(round(mins["A|Mt64"], 4) == 1.0735, "minimum storage, domain A, Mt 64: 1.074x")
    check(round(mins["A"], 4) == 1.0698, "minimum storage, domain A, all tile sizes: 1.070x")
    check(round(mins["IQ4_XS"], 3) == 1.147, "minimum IQ4_XS storage over all classes 1.147x")
    check(mins["all"] > 1.0, "no tested class at or below native storage")


# ---------------------------------------------------------------- comparison, prefill, S-L1, R3
def comparison():
    for dom in DOMAINS:
        c = read(R / f"heldout-A/compare-heldout-A-domain{dom}.json")
        check(c["n_gate_contradictions"] == 0, f"held-out comparison {dom}: 0 gate contradictions")
        check(len(c["estimate_discrepancies"]) == (1 if dom == "A" else 0), f"held-out comparison {dom}: discrepancies")
    e = read(R / "dev/dev-gates-A.json")["E"]["Q5_K"]["ratio_vs_strongest_existing"]["est"]
    h = read(R / "heldout-A/heldout-A-gates-A.json")["E"]["Q5_K"]["ratio_vs_strongest_existing"]
    check(abs((e - h["hi"]) - 1.774e-6) < 5e-9, "Q5_K discrepancy is 1.774e-6 above the held-out CI")
    for sp, d in SPLITS.items():
        p = read(d / f"{sp}-prefill.json")
        for k, v in p.items():
            if "LUT" in k:
                continue
            check(all(v["loses_to_min_dense_for_all_c"].values()), f"{sp} prefill {k}: loses for every c")
            check(v["valu_grouped_bound"]["c_star_lo_dual"] > 35.0, f"{sp} prefill {k}: break-even c* > 35")


def sl1():
    def count(path):
        t = read(path)["by_tensor"]
        met = []
        for f in FORMATS:
            q = [v["S_form_C2"] for k, v in t.items() if k.split("|")[1] == f and k.endswith("|attn_q")]
            kk = [v["S_form_C2"] for k, v in t.items() if k.split("|")[1] == f and k.endswith("|attn_k")]
            met.append(bool(q and kk and q[0] >= 0.20 and kk[0] >= 0.20))
        return sum(met)
    check(count(R / "heldout-A/heldout-A-L1-role-s.json") == 0, "S-L1: 0 of 5 formats transferred")
    check(count(R / "dev/dev-L0-role-s.json") == 4, "layer 0 would meet the rule in 4 of 5 formats")


def r3():
    d = read(R / "posthoc/r3-dictionary-stats.json")
    for k, v in d.items():
        sp, dom, f, Mt, kk = k.split("|")
        if Mt == "Mt64" and kk == "k8":
            check(63.99 <= v["D_real"] <= 64 and 63.99 <= v["D_C2"] <= 64, f"R3k8 D >= 63.99 of Mt = 64 ({sp} {dom} {f})")
    for sp, d in SPLITS.items():
        for dom in DOMAINS:
            g = read(d / f"{sp}-gates-{dom}.json")
            for f, e in g["E"].items():
                if e["frozen_candidate"] == "R3k8":
                    check(e["ratio_vs_strongest_existing"]["est"] >= 1.225 and e["storage_ratio"] >= 1.0919,
                          f"{sp} {dom} {f}: R3k8 E >= 1.225, storage >= 1.092")
    lines = [json.loads(l) for l in (R / "posthoc/r3-check-heldout-A.jsonl").read_text().splitlines()]
    n = sum(x["n"] for x in lines)
    check(n == 80640 and all(x[k] == x["n"] for x in lines for k in ("counts_ok", "partition_ok", "dict_ok", "eval_ok", "within_bound")),
          "post-hoc R3k check: 80,640 / 80,640 pass")
    check(max(x["max_abs_intermediate"] for x in lines) == 193647, "post-hoc R3k largest intermediate 193,647")


# ---------------------------------------------------------------- post-hoc statistics
def posthoc():
    minp, maxlayer, minE = 1.0, 0.0, 99.0
    for sp, d in SPLITS.items():
        r = read(R / f"posthoc/posthoc-sched-{sp}.json")
        for dom in DOMAINS:
            agg = read(d / f"{sp}-agg-{dom}.json")["by"]
            for f in FORMATS:
                s = r["S"][f"{dom}|{f}"]["S_form_C2"]
                fz = agg[f"{f}|Mt64|ref"]["S_form_C2"]
                check(all(s["O_frozen_boot"][k] == fz[k] for k in ("est", "lo", "hi")), f"{sp} {dom} {f}: scheme O reproduces frozen S")
                check(s["copies_value_maxabsdiff"] == 0.0, f"{sp} {dom} {f}: byte-identical copies give identical values")
                for x in ("L_layer_boot", "L_layer_crt", "D_dedup_boot", "D_dedup_crt"):
                    minp = min(minp, s[x]["holm_p_S_gt_0"])
                for x in ("L_layer_crt", "D_dedup_crt"):
                    maxlayer = max(maxlayer, abs(s[x]["cluster_means_min"]), abs(s[x]["cluster_means_max"]))
                    check(s[x]["G"] <= 7, f"{sp} {dom} {f}: schedule layer units G <= 7 (descriptive)")
                e = r["E"][f"{dom}|{f}"]
                for x in ("L_layer_boot", "L_layer_crt", "D_dedup_boot", "D_dedup_crt"):
                    minE = min(minE, e[x]["lo"])
                minE = min(minE, e["L_layer_crt"]["cluster_means_min"], e["D_dedup_crt"]["cluster_means_min"])
    check(minp >= 0.145, f"smallest corrected Holm p(S>0) {minp:.3f} >= 0.145")
    check(maxlayer <= 0.023, f"largest |sampled primary-layer mean S_form| {maxlayer:.4f} <= 0.023")
    check(minE >= 1.057, f"smallest corrected E bound or layer mean {minE:.4f} >= 1.057")
    for sp in SPLITS:
        c = read(R / f"posthoc/posthoc-census-{sp}.json")
        for k, v in c.items():
            t = v["lost_h2_excess_vs_C2"]["L_layer_crt"]
            check(t["lo"] < 0 < t["hi"], f"{sp} census {k}: layer-unit t interval includes 0 (claim withdrawn)")
    q4 = read(R / "posthoc/posthoc-sched-heldout-A.json")["S"]["MMVQ|Q4_K"]["S_form_C2"]["L_layer_crt"]
    check(q4["lo"] < 0 < q4["hi"], "held-out MMVQ Q4_K: layer-unit t interval includes 0 (demoted)")
    ids = [json.loads(l) for l in (R / "posthoc/tensor-identity.jsonl").read_text().splitlines()]
    check(len(ids) == 1455 and len({d["sha256"] for d in ids}) == 1112, "1,455 tensors, 1,112 byte identities")


# ---------------------------------------------------------------- arithmetic bounds
def bounds():
    fmt = {"Q8_0": (32, 128, 255), "IQ4_XS": (32, 127, 240), "Q5_K": (32, 31, 31), "Q6_K": (16, 32, 63), "Q4_K": (32, 15, 15)}
    want = {"Q8_0": 1568768, "IQ4_XS": 1503232, "Q5_K": 253952, "Q6_K": 194560, "Q4_K": 122880}
    for f, (B, Mc, D) in fmt.items():
        check(128 * B * (Mc + D) == want[f], f"ref-mode bound {f} = {want[f]:,}")
    check(max(want.values()) < 2 ** 21 and 255 * 4096 == 1044480 < 2 ** 24 and 32 * 128 * 128 == 524288,
          "universal bound < 2^21; products < 2^24; final dot <= 524,288")


if __name__ == "__main__":
    n_files, n_src = inventory()
    gates(); storage(); comparison(); sl1(); r3(); posthoc(); bounds()
    print(f"OK: {len(checks)} checks passed ({n_files} published files; public side of {n_src} recorded "
          f"original-to-public correspondences). Original digests and full reproduction are not verified here.")
