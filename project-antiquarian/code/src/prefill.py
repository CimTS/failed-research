"""Prefill (batched, MMQ-granularity) economics: an analytic count model on the
development aggregates (domain A). Not a measurement.

Usage: prefill.py <agg-A.json> <out.json>

Baseline actually used on RDNA4 (pinned llama.cpp 7258196b, mmq.cuh):
ggml_cuda_mmq_get_util_funcs() takes the *_mma vec-dot path whenever the config's
use_mma_data_layout() is true, which is the case when AMD_WMMA_AVAILABLE is defined
(common.cuh: RDNA4 -> AMD_WMMA_128B_AVAILABLE -> AMD_WMMA_AVAILABLE). The dp4a MMQ
path is NOT the RDNA4 path; it is reported only as a reference formulation.
The matrix-instruction mapping lives in mma.cuh / mmq-vec-dot.cuh, which were not
staged; the ISA guide lists V_WMMA_I32_16X16X16_IU8 but states no issue cost.
Hence the WMMA cost c (in single-VALU-instruction issue slots per wave32
WMMA) is a free parameter and every comparison is reported as the break-even c*.

Unit: lane-ops per (row-cell, token); one wave32 VALU instruction = 32 lane-ops.
Per-token work in prefill: activations change per token, so formation and combine
(grouped) or segment products and their consumption (R3) repeat per token; weight
unpacking and index decoding are taken as free (amortized over tokens), which
favours the candidates. The float scale application is the same for candidate and
baseline and cancels.

  dense, WMMA:        c * B / 128      (B MACs; 16*16*16 = 4096 MACs per wave instr)
  dense, dp4a (ref):  B / 4
  VALU grouped (R1/R2/R4), measured:  formation + combine ops of the best schedule
  VALU grouped, bound: LB + (K - 1), LB = distinct multi-element targets per row-cell
                       (each needs >= 1 two-input add), K - 1 = combine adds per row
                       (row-private combine, as the classes are defined)
  VALU R3k, measured: production + consumption ops
  matrix-form grouped: formation as a 0/1 matrix (T x B) times activations, combine
                       as an Mt x (inputs) matrix; MACs per row-cell >= LB*B + K, vs B
                       dense. Ratio >= LB + K/B, independent of c. (Group sums are
                       wider than int8, so the combine is not even IU8-expressible;
                       ignored, which favours the candidate.)
  matrix-form R3k:    production via WMMA, (D/Mt)*B MACs per row-cell, plus
                       ceil(B/k) loads and ceil(B/k)-1 adds of consumption per token.
                       c* = 128*(2*ceil(B/k)-1) / (B*(1-D/Mt)); none if D >= Mt.
  full-range LUT (R3 with Mt = M, i.e. the T-MAC/LUT-GEMM family; prior art and
                       independent of row ordering): D <= min(M, A^k), M = 4096.
Dual rate (optimistic for candidates): every intermediate of an exact grouped or
R3 schedule is an integer of magnitude <= 32*128*128 < 2^24, so it can run exactly in
f32, where V_DUAL_FMAC_F32 / V_DUAL_ADD_F32 pair in VOPD (integer V_DUAL_ADD_NC_U32
exists only as the Y operation, so two integer adds cannot pair), and formation sums
(|s| <= 4096) also fit V_PK_ADD_I16. Candidates are therefore also reported at half
their count. dp4a is not VOPD-eligible; its f32 alternative V_DUAL_DOT2ACC_F32_F16
gives the same 4 MACs per issue, so the dense reference stays B/4.
Decision rule independent of c: dense WMMA is cheaper than dense dp4a iff c < 32.
If a candidate's break-even c* > 32 AND it costs more than dense dp4a, it loses to
min(dense WMMA, dense dp4a) for every value of c.
Uncertainty: candidates are evaluated at the bootstrap lower 2.5% bound of their
cost (most favourable to the candidate) as well as at the estimate.
"""
import json, math, sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ggufraw as G

REPS = ["R1", "R2h2", "R2h4", "R2h8", "R4"]


def main(path, out):
    by = json.load(open(path))["by"]
    fmts = sorted({k.split("|")[0] for k in by})
    res = {}
    for f in fmts:
        A = G.ALPHABET[f]
        for Mt in (64, 128, 256):
            modes = [by.get(f"{f}|Mt{Mt}|{m}") for m in ("plain", "ref")]
            modes = [m for m in modes if m]
            r3 = by.get(f"{f}|Mt{Mt}|R3")
            if not modes:
                continue
            B = modes[0]["B"]
            o = {}
            # VALU grouped: measured (best schedule) and bound, min over factoring modes
            g_est = min(m["tot_best"]["est"] for m in modes)
            g_lo = min(m["tot_best"]["lo"] for m in modes)
            bnd_est = min(m["LB"]["est"] + m["K"]["est"] - 1 for m in modes)
            bnd_lo = min(m["LB"]["lo"] + m["K"]["lo"] - 1 for m in modes)
            mf_est = min(m["LB"]["est"] + m["K"]["est"] / B for m in modes)
            mf_lo = min(m["LB"]["lo"] + m["K"]["lo"] / B for m in modes)
            o["dense_dp4a_lane_ops"] = B / 4
            o["dense_wmma_lane_ops_per_unit_c"] = B / 128
            o["valu_grouped_measured"] = {"est": g_est, "lo": g_lo, "c_star_est": 128 * g_est / B,
                                          "c_star_lo": 128 * g_lo / B, "vs_dp4a_est": g_est / (B / 4)}
            o["valu_grouped_bound"] = {"est": bnd_est, "lo": bnd_lo, "c_star_lo": 128 * bnd_lo / B,
                                       "vs_dp4a_lo": bnd_lo / (B / 4)}
            o["matrix_form_grouped_MAC_ratio_bound"] = {"est": mf_est, "lo": mf_lo}
            if r3:
                ks = [k for k in (2, 4, 8) if f"R3k{k}_tot" in r3]
                best = min(ks, key=lambda k: r3[f"R3k{k}_tot"]["est"])
                v = r3[f"R3k{best}_tot"]
                o["valu_R3_measured"] = {"k": best, "est": v["est"], "lo": v["lo"],
                                         "c_star_lo": 128 * v["lo"] / B, "vs_dp4a_lo": v["lo"] / (B / 4)}
                mf = {}
                for k in ks:
                    D = r3[f"R3k{k}_D"]["lo"]
                    frac = D / Mt
                    cons = 2 * math.ceil(B / k) - 1
                    mf[f"k{k}"] = {"D_over_Mt_lo": frac, "C2_D_over_Mt": r3[f"C2_R3k{k}_D"]["est"] / Mt,
                                   "consumption_lane_ops": cons,
                                   "c_star": (128 * cons / (B * (1 - frac))) if frac < 1 else None}
                o["matrix_form_R3"] = mf
            # verdict independent of the WMMA issue cost c, at the dual-rate bound (most
            # favourable to the candidate): VALU grouped (bound), VALU R3 (measured)
            vg = o["valu_grouped_bound"]
            vg["c_star_lo_dual"] = vg["c_star_lo"] / 2
            vg["vs_dp4a_lo_dual"] = vg["vs_dp4a_lo"] / 2
            o["valu_grouped_measured"]["c_star_lo_dual"] = o["valu_grouped_measured"]["c_star_lo"] / 2
            if "valu_R3_measured" in o:
                r = o["valu_R3_measured"]
                r["c_star_lo_dual"] = r["c_star_lo"] / 2
                r["vs_dp4a_lo_dual"] = r["vs_dp4a_lo"] / 2
            o["loses_to_min_dense_for_all_c"] = {
                "valu_grouped": bool(vg["c_star_lo_dual"] > 32 and vg["vs_dp4a_lo_dual"] > 1),
                "valu_R3": bool("valu_R3_measured" in o and o["valu_R3_measured"]["c_star_lo_dual"] > 32
                                and o["valu_R3_measured"]["vs_dp4a_lo_dual"] > 1),
                "matrix_form_grouped": bool(o["matrix_form_grouped_MAC_ratio_bound"]["lo"] > 1),
                # matrix-form R3: cost(c) = c*f*B/128 + cons vs min(c*B/128, B/4) with
                # f = D/Mt. Loses for every c iff cons > (B/4)*(1-f) (worst case c = 32).
                # cons at dual rate (halved), the favourable case.
                "matrix_form_R3": bool(all(v["consumption_lane_ops"] / 2 > (B / 4) * (1 - v["D_over_Mt_lo"])
                                           for v in o.get("matrix_form_R3", {}).values())),
            }
            res[f"{f}|Mt{Mt}"] = o
        # full-range LUT family (ordering-independent; prior art)
        lut = {}
        for k in (1, 2, 4):
            frac = min(4096, A ** k) / 4096
            cons = 2 * math.ceil(B / k) - 1
            adds = math.ceil(B / k) - 1          # if the table loads overlap fully with VALU
            lut[f"k{k}"] = {"D_over_M_max": frac, "consumption_lane_ops": cons,
                            "c_star": (128 * cons / (B * (1 - frac))) if frac < 1 else None,
                            "adds_only_dual": adds / 2, "vs_dp4a_adds_only_dual": adds / 2 / (B / 4),
                            "c_star_adds_only_dual": (128 * adds / 2 / (B * (1 - frac))) if frac < 1 else None,
                            # same all-c rule as matrix-form R3, two load assumptions
                            "loses_all_c_loads_counted_dual": bool(cons / 2 > (B / 4) * (1 - frac)),
                            "loses_all_c_loads_free_dual": bool(adds / 2 > (B / 4) * (1 - frac)),
                            "margin_loads_free_dual": adds / 2 - (B / 4) * (1 - frac)}
        res[f"{f}|full_range_LUT_M4096"] = lut
    json.dump(res, open(out, "w"), indent=1)
    for k, o in res.items():
        if "LUT" not in k:
            print(k, "dual-rate grouped bound c*=%.0f x dp4a=%.2f | R3 c*=%.0f x dp4a=%.2f | loses for all c:" % (
                o["valu_grouped_bound"]["c_star_lo_dual"], o["valu_grouped_bound"]["vs_dp4a_lo_dual"],
                o["valu_R3_measured"]["c_star_lo_dual"], o["valu_R3_measured"]["vs_dp4a_lo_dual"]),
                o["loses_to_min_dense_for_all_c"])
        else:
            print(k, {kk: (v["loses_all_c_loads_counted_dual"], v["loses_all_c_loads_free_dual"],
                           round(v["margin_loads_free_dual"], 2)) for kk, v in o.items()})
    print(f"{'format|Mt':16s} {'VALU grp c*':>11s} {'bound c*':>9s} {'vs dp4a':>8s} {'MF-grp MAC':>10s} "
          f"{'R3 c*':>7s} {'MF-R3 best c*':>13s}")
    for k, o in res.items():
        if "LUT" in k:
            print(f"{k:28s} " + "  ".join(f"{kk}: c*={v['c_star']:.0f}" if v["c_star"] else f"{kk}: none"
                                          for kk, v in o.items()))
            continue
        mfr = [v["c_star"] for v in o.get("matrix_form_R3", {}).values() if v["c_star"]]
        print(f"{k:16s} {o['valu_grouped_measured']['c_star_lo']:11.0f} {o['valu_grouped_bound']['c_star_lo']:9.0f} "
              f"{o['valu_grouped_bound']['vs_dp4a_lo']:8.2f} {o['matrix_form_grouped_MAC_ratio_bound']['lo']:10.2f} "
              f"{o['valu_R3_measured']['c_star_lo']:7.0f} {min(mfr) if mfr else float('nan'):13.0f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
