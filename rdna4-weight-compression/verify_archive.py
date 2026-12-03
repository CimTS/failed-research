"""Read-only audit of published records. Run with standard Python 3.10+."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent


def read(run, name="metrics.json"):
    return json.loads((BASE / "runs" / run / name).read_text())


def check(condition, description):
    if not condition:
        raise ValueError(description)


def verify_files():
    names = set()
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        check(name not in names and not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        names.add(name)
        check(hashlib.sha256((BASE / name).read_bytes()).hexdigest() == expected, name)
    actual = {p.relative_to(BASE).as_posix() for p in BASE.rglob("*") if p.is_file()}
    check(names == actual - {"SHA256SUMS"}, "checksum coverage of study directory")
    with (BASE / "source-inventory.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            check(hashlib.sha256((BASE / row["path"]).read_bytes()).hexdigest()
                  == row["public_sha256"], row["path"])


def verify_storage():
    huffman = read("c1b-screen")
    rows = huffman["tensors"]
    native = sum(r["baseline_bytes"] for r in rows)
    huff = sum(r["coded_bytes"] for r in rows)
    check(native == 294912 and huff-native == 2912, "C1B total size")
    check(sum(r["baseline_index_bytes"]-r["coded_index_bytes"] for r in rows) == 5336,
          "C1B index savings")
    rice = read("r1-screen")
    r = rice["pooled"]
    check([t["native_sha256"] for t in rice["tensors"]] ==
          [t["baseline_sha256"] for t in rows], "matched storage inputs")
    check(r["actual_bytes"]-native == 11814, "R1 total size")
    overhead = r["header_bytes"]+r["offset_bytes"]+r["stream_bits"]["tag_bits"]//8
    savings = native-(r["actual_bytes"]-overhead)
    check(overhead == 12312 and savings == 498 and round(100*savings/native,3) == .169,
          "R1 overhead-free arithmetic")
    check(round(100*r["mode_counts"]["raw"]/r["group_modes_matched"], 2) == 86.05,
          "R1 raw escape frequency")
    check(round(100*(huff/native-1), 2) == 0.99, "Huffman percentage")
    check(round(100*(r["actual_bytes"]/native-1), 2) == 4.01, "Rice percentage")
    print("C1B +2,912 bytes (+0.99%); R1 +11,814 bytes (+4.01%)")


def verify_precision():
    rows = read("c2-pilot")["rows"]+read("c2-expansion")["rows"]
    decisions = read("c2-decision")["decisions"]
    roles = sorted({r["role"] for r in rows})
    check(len(rows) == 24 and len(roles) == 3, "C2 sample")
    for lower, higher in (("Q4_K","Q5_K"),("Q5_K","Q6_K")):
        winners = []
        for parity in (0,1):
            rates = {}
            for role in roles:
                group = [r for r in rows if r["role"] == role and r["j"] % 2 == parity]
                energy = math.fsum(r["energy"] for r in group)
                delta = math.fsum(r["formats"][lower]["sse"]-r["formats"][higher]["sse"]
                                  for r in group)
                cost = sum(r["formats"][higher]["bytes"]-r["formats"][lower]["bytes"]
                           for r in group)
                rates[role] = delta / energy / cost
            winner = max(rates, key=rates.get)
            check(rates[winner]>0 and list(rates.values()).count(rates[winner]) == 1, "C2 split")
            winners.append(winner)
        nominee = winners[0] if winners[0]==winners[1] else None
        check(nominee == decisions[f"{lower} to {higher}"]["eligible_for_later_sensitivity_measurement"],
              "C2 nomination")
        check(nominee == ("blk.63.attn_output.weight" if lower=="Q4_K" else None), "C2 decision")

    c = read("c3-resumed")
    a,b = (c["outcomes"][fmt]["KL"] for fmt in ("Q4_K","Q5_K"))
    check(len(a)==len(b)==6 and sum(x>y for x,y in zip(a,b))==4, "C3 pairs")
    check(round(100*(1-mean(b)/mean(a)),2)==15.22, "C3 mean reduction")
    check(c["native_bytes"]["Q5_K"]["bytes"]-c["native_bytes"]["Q4_K"]["bytes"]==3932160,
          "C3 cost")
    check(read("c3-resumed","verification.json")["original_logits_exact"] and not c["advance"],
          "C3 replay and decision")
    for row in read("c3-resumed", "verification.json")["rows"]:
        check(row["Q5_K_projection_relative_squared_error"] < row["Q4_K_projection_relative_squared_error"],
              "per-prompt projection improvement")
    print("C2 nominated layer 63; C3 KL fell 15.22%, four of six strict wins")


def verify_wavelets():
    f = read("w1-apparatus")
    check(f["fixture_status"]=="PASS" and f["integer_pairs_exhaustive"]==256
          and max(f["maximum_relative_errors"].values())<=f["tolerance"]
          and f["odd_tail_identity_and_perturbation"] and f["fp32_overflow_rejections"]==2,
          "W1 controls")
    rows = read("w2-pilot","rows.json")+read("w2-screen","rows.json")
    decisions = read("w2-screen")["roles"]
    check(len(rows)==12 and len(decisions)==3, "W2 sample")
    for role in decisions:
        selected = [r for r in rows if r["role"]==role]
        check(sorted(r["stratum"] for r in selected)==[0,2,5,7], "W2 strata")
        def fractions(order):
            values = []
            for row in selected:
                bands = row[order]["bands"]
                low,detail = (bands[key]["energy"] for key in ("linear_low","linear_detail"))
                values.append(low/(low+detail))
            return values
        native, shuffled = fractions("native"), fractions("shuffled")
        n = mean(native)
        sign = 1 if n>=0.5 else -1
        wins = sum(sign*(a-b)>=0.05 for a,b in zip(native,shuffled))
        qualifies = abs(n-0.5)>=0.05 and wins>=3
        check(math.isclose(n, decisions[role]["mean_native"], abs_tol=1e-14)
              and wins==decisions[role]["qualifying_rows"]
              and qualifies==decisions[role]["passed"]==False, role)
        print(f"W2 {role}: {n:.2%} native low-band energy, {wins}/4 qualifying rows")


def verify_pairing():
    plan = read("pair-apparatus", "plan.json")
    apparatus = read("pair-apparatus")
    cal, result = read("pair-cal"), read("pair-eval")
    lock = read("pair-cal", "lock.json")
    started = read("pair-eval", "started.json")
    check(apparatus["status"] == "PASS" and apparatus["repair_count"] == 0, "LP1 apparatus")
    check(set(plan["cal"]).isdisjoint(plan["eval"] + plan["old_rows"])
          and set(plan["eval"]).isdisjoint(plan["old_rows"]), "LP1 split")
    check((len(set(plan["cal"])), len(set(plan["eval"])), plan["starts"]) == (128, 512, [1536, 4608]),
          "LP1 sample coordinates")
    check((128+512)*512*2*2 == cal["read_bytes"]+result["read_bytes"] == 1310720, "BF16 input bytes")
    for filename, digest in [("pair-cal/metrics.json", lock["calibration_metrics_sha256"]),
                             ("pair-cal/lock.json", started["lock_sha256"]),
                             ("pair-apparatus/freeze.json", lock["implementation"])]:
        check(hashlib.sha256((BASE/"runs"/filename).read_bytes()).hexdigest() == digest, filename)
    check(started["first_access_after_lock"] >= lock["frozen_epoch"], "LP1 ordering")
    arms = result["arms"]
    check(set(arms) == {a+p for a in "ABCD" for p in "US"}, "eight arms")
    pooled = {}
    for arm, record in arms.items():
        tiles = record["tiles"]
        for tile in tiles:
            check(math.isclose(tile["D"], tile["SSE"]/tile["energy"], rel_tol=1e-14), arm)
        pooled[arm] = sum(t["SSE"] for t in tiles)/sum(t["energy"] for t in tiles)
        check(math.isclose(pooled[arm], record["D"], rel_tol=1e-14), arm)
        check(sum(record["components"].values()) == record["actual_bytes"] == plan["expected_sample_sizes"][arm], arm)
    ref = min((a for a in pooled if a[0] != "D"), key=pooled.get)
    check(ref == result["strongest_control"] == "BU", "strongest control")
    for policy in "US":
        arm = "D"+policy
        price = arms[arm]["actual_bytes"]/arms["AU"]["actual_bytes"]
        gain = 1-pooled[arm]/pooled[ref]
        tile_wins = all(candidate["D"] < control["D"] for a in "AB"
                        for candidate, control in zip(arms[arm]["tiles"], arms[a+policy]["tiles"]))
        gate = result["gates"][arm]
        check((price <= 1.015, gain >= 0.10, tile_wins, False) ==
              (gate["storage_pass"], gate["primary_pass"], gate["within_tile_pass"], gate["qualified"])
              and gain < 0.10, arm+" gate")
    for a,b,percent in [("DU","AU",12.01),("DU","BU",2.32),("BU","AU",9.92),("CU","AU",8.44)]:
        check(round(100*(1-pooled[a]/pooled[b]),2) == percent, a+" vs "+b)
    check(arms["CU"]["actual_bytes"] == arms["AU"]["actual_bytes"] == 361492, "identical storage")
    check(all(pooled[a+"S"] > pooled[a+"U"] for a in "ABCD"), "selective comparisons")
    for i,(a,b,agree) in enumerate([(0.2620,0.0247,140),(0.2731,0.0537,155)]):
        check(round(cal["tiles"][i]["pairing"]["mean_aligned_cosine"],4) == a
              and round(result["tiles"][i]["mean_aligned_cosine"],4) == b
              and result["tiles"][i]["sign_agreements"] == agree, "pair generalization")
    check(result["outcome"] == "NEGATIVE" and result["nominated"] is None, "LP1 closure")
    print("LP1 learned Haar: 12.01% vs native, 2.32% vs strongest control; both candidates stopped")


def verify_resources():
    def value(run, key):
        return read(run, "resources.json")[key]

    # C2 closes the cumulative C1/C1A/C1B/C2 account. Staging has its own clock.
    timed = [("c2-decision", "cumulative_active_wall_seconds"),
             ("c3-resumed", "cumulative_active_seconds_upper_bound"),
             ("r1-screen", "active_wall_seconds_upper"), ("w0-wavelet", "observed_wall_seconds"),
             ("w2-screen", "active_wall_seconds_upper"), ("pair-eval", "elapsed_active_wall_upper_seconds")]
    covered = math.fsum(value(*field) for field in timed)
    staging = value("c3-staging","elapsed_seconds")
    transfer = value("c2-decision","cumulative_transfer_bytes") + value("c3-staging","network_response_body_bytes")
    cpu_fields = [("s5-decision", "child_cpu_seconds_sum"), ("c1a-s5", "wrapped_child_cpu_s"),
                  ("c1b-s5", "wrapped_child_CPU_seconds"), ("c2-decision", "wrapped_child_CPU_seconds"),
                  ("r1-screen", "worker_total_cpu_seconds"), ("w2-screen", "science_child_cpu_seconds"),
                  ("pair-eval", "worker_cpu_seconds")]
    measured_cpu = math.fsum(value(*field) for field in cpu_fields)
    check(round(covered,2)==2661.65 and round(staging,2)==1035.72 and transfer==55588537124,
          "covered phase totals")
    check(round(measured_cpu,6)==4.276957, "instrumented child CPU time")
    print(f"Phase clocks {covered:.2f} s + staging {staging:.2f} s = {(covered+staging)/60:.2f} min; "
          f"metered body bytes {transfer:,}; covered child CPU {measured_cpu:.6f} s")


if __name__ == "__main__":
    verify_files()
    verify_storage()
    verify_precision()
    verify_wavelets()
    verify_pairing()
    verify_resources()
    print("Public file digests and seven recorded decisions verified.")
