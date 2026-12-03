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
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        check(hashlib.sha256((BASE / name).read_bytes()).hexdigest() == expected, name)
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
    print("C1B +2,912 bytes; R1 +11,814 bytes")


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


if __name__ == "__main__":
    verify_files()
    verify_storage()
    verify_precision()
    verify_wavelets()
    print("Public file digests and all six recorded decisions verified.")
