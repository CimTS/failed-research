"""Independently check final-position KL from archived FP32 logits. No model loading."""
import array
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_text())

def sha(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()

def logits(file):
    with zipfile.ZipFile(file) as archive:
        member, = (n for n in archive.namelist() if n.endswith("/data/0"))
        order, = (n for n in archive.namelist() if n.endswith("/byteorder"))
        x = array.array("f")
        x.frombytes(archive.read(member))
        if archive.read(order).decode() != sys.byteorder:
            x.byteswap()
    return x

metrics = read("metrics.json")
plan = read("../c3-sizing/config.json")
assert sha("../c3-sizing/config.json") == read("../c3-resume/checkpoint.json")["frozen_sha256"]
assert metrics["prompts"] == plan["development_inputs"]
assert metrics["counter"] == read("counter.json") == {"reference": 1, "suffix": ["reference", "Q4_K", "Q5_K"]}
assert metrics["outcomes"] == read("branches.json")
for name, digest in read("capture-hashes.json").items():
    assert sha(name + ".pt") == digest
for fmt, record in metrics["native_bytes"].items():
    p = Path(fmt + ".native")
    assert p.stat().st_size == record["bytes"] and sha(p) == record["sha256"]
refs = logits("logits.pt")
assert logits("reference-logits.pt") == refs
n = len(metrics["prompts"])
width, rem = divmod(len(refs), n)
assert rem == 0 and width == 248320
def norm(x):
    m = max(x)
    return m + math.log(math.fsum(math.exp(v-m) for v in x))
largest_difference = 0.0
rows = [{"prompt": p} for p in metrics["prompts"]]
for fmt in ("Q4_K","Q5_K"):
    cand = logits(fmt + "-logits.pt")
    assert len(cand) == len(refs)
    obs = metrics["outcomes"][fmt]
    for i, row in enumerate(rows):
        a = refs[i*width:(i+1)*width]
        b = cand[i*width:(i+1)*width]
        za, zb = norm(a), norm(b)
        kl = math.fsum(math.exp(x-za)*((x-za)-(y-zb)) for x,y in zip(a,b))
        largest_difference = max(largest_difference, abs(kl-obs["KL"][i]))
        assert abs(kl-obs["KL"][i]) < 1e-12
        row[fmt+"_KL_nats"] = obs["KL"][i]
        row[fmt+"_projection_relative_squared_error"] = obs["projection_sse"][i]/obs["projection_energy"][i]
for row in rows:
    row["paired_gain_nats"] = row["Q4_K_KL_nats"] - row["Q5_K_KL_nats"]
wins = sum(r["paired_gain_nats"] > 0 for r in rows)
rel = math.fsum(r["paired_gain_nats"] for r in rows) / math.fsum(r["Q4_K_KL_nats"] for r in rows)
assert rel > plan["decision"]["min_relative_mean_KL_reduction"] and wins < plan["decision"]["min_strict_positive_pairs"]
assert metrics["research_outcome"] == "INCONCLUSIVE" and metrics["advance"] is False
Path("verification.json").write_text(json.dumps({"all_capture_and_native_digests_pass":True,"original_logits_exact":True,"max_abs_independent_KL_difference":largest_difference,"wins":wins,"rows":rows},indent=2)+"\n")
lines = ["# C3 development decision", "", "DONE / INCONCLUSIVE. Do not advance the layer 63 attention output upgrade on this screen.", "", "End-to-end next-token KL against the original BF16 projection, in nats. Positive gain means lower drift with Q5_K. Prompt order and exact text are frozen in config.", "", "| Development input | Q4_K | Q5_K | Paired gain |", "|---|---:|---:|---:|"]
names = ["Python slice","Empty input guard","Binary search","Denver JSON","List directory","Calendar date"]
for name,row in zip(names,rows):
    lines.append(f'| {name} | {row["Q4_K_KL_nats"]:.9g} | {row["Q5_K_KL_nats"]:.9g} | {row["paired_gain_nats"]:+.9g} |')
lines += ["",f'Mean KL fell from {metrics["Q4_mean"]:.9g} to {metrics["Q5_mean"]:.9g} nats ({rel:.2%}). The rule required five strict wins and observed {wins}. The original-weight suffix reproduced every reference logit exactly.',"",f'Full 5120 × 6144 tensor payloads occupied {metrics["native_bytes"]["Q4_K"]["bytes"]:,} and {metrics["native_bytes"]["Q5_K"]["bytes"]:,} bytes, respectively. The upgrade costs {metrics["additional_bytes"]:,} additional bytes. The separate projected-output relative squared error fell from {metrics["outcomes"]["Q4_K"]["projection_relative_squared_error"]:.8g} to {metrics["outcomes"]["Q5_K"]["projection_relative_squared_error"]:.8g}.', "", "Scope is the six final development positions and the frozen CPU weight-only comparison. Task accuracy, GPU memory savings and inference acceleration were unmeasured."]
Path("decision.md").write_text("\n".join(lines)+"\n")
print(wins, rel, largest_difference)
