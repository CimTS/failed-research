"""Recompute reported ratios and rankings offline, including the three saved pilot rows."""
import json,math,hashlib,struct
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,s):Path(p).write_text(s+"\n")
g=read("../c2-sizing/config.json");w=read("../c2-sizing/windows.json");pins=read("../c2-gates/input-pins.json");freeze=read("../c2-gates/freeze.json")
formats=list(g["formats"]); upgrades=list(zip(formats,formats[1:]))
rows=[]
for phase in ("pilot","expansion"):
    folder=Path("../c2-"+phase); m=read(folder/"metrics.json");assert m["valid"]
    successful=[r for r in map(json.loads,(folder/"ranges.jsonl").read_text().splitlines()) if r.get("status")==206]
    assert len(m["rows"])==len(successful)
    for row,request in zip(m["rows"],successful,strict=True):
        role=row["role"];j=row["j"];win=pins[role]["windows"][j]; native=folder/row["BF16_path"]
        assert (j==0)==(phase=="pilot") and [row[k] for k in ("row","column","range")]==[win[k] for k in ("row","column","range")]
        assert [row[k] for k in ("row","column")]==[w[role][j][k] for k in ("row","column")]
        assert request["range"]==win["range"] and request["bytes"]==native.stat().st_size==2048
        a,b=win["range"];assert request["content_range"]==f"bytes {a}-{b-1}/{pins[role]['shard_pin']['size']}"
        raw=native.read_bytes();assert request["sha256"]==row["BF16_sha256"]==sha(raw)
        ordered=b"".join(b"\0\0"+raw[idx:idx+2] for idx in range(0,len(raw),2))
        assert sha(ordered)==row["FP32_sha256"]
        assert math.fsum(x*x for x in struct.unpack("<1024f",ordered))==row["energy"]
        for q in formats:
            f=row["formats"][q];encoded=folder/f["file"]
            assert sha(encoded.read_bytes())==f["sha256"] and f["input_fp32_sha256"]==sha(ordered)
            assert encoded.stat().st_size==f["bytes"]==4*sum(g["formats"][q].values())
        rows.append(row)
assert len({(x["role"],x["j"]) for x in rows})==len(rows)==24
roles=[k for k,_ in g["roles"]];labels=dict(zip(roles,["FFN gate · L3","Linear-attention output · L32","Full-attention output · L63"],strict=True))
def aggregate(subset):
    energy=math.fsum(r["energy"] for r in subset); cells={}
    for q in formats:
        sse=math.fsum(r["formats"][q]["sse"] for r in subset)
        n=sum(r["formats"][q]["bytes"] for r in subset)
        cells[q]={"sse":sse,"energy":energy,"bytes":n,"D":sse/energy if energy else None,"bytes_per_weight":n/(len(subset)*1024)}
    gains={}
    for lo,hi in upgrades:
        diff=cells[hi]["bytes"]-cells[lo]["bytes"];assert diff>0
        delta=cells[lo]["D"]-cells[hi]["D"] if energy else None
        gains[lo+" to "+hi]={"delta_normalized_error":delta,"additional_bytes":diff,"gain_per_byte":delta/diff if energy else None}
    return {"rows":len(subset),"weights":len(subset)*1024,"formats":cells,"upgrades":gains}
allgroups={}
for role in roles:
    sub=sorted((x for x in rows if x["role"]==role),key=lambda x:x["j"])
    allgroups[role]={label:aggregate(rs) for label,rs in [("all",sub),("even",sub[::2]),("odd",sub[1::2])]}
ranks={}
for lo,hi in upgrades:
    step=lo+" to "+hi;winners={}
    for part in ("even","odd","all"):
        vals={role:allgroups[role][part]["upgrades"][step]["gain_per_byte"] for role in roles}
        if None in vals.values():winners[part]=None;continue
        best=max(vals.values());tops=[k for k,v in vals.items() if v==best]
        winners[part]=tops[0] if len(tops)==1 else None
    role=winners["even"]
    nominee=role if role and role==winners["odd"] and allgroups[role]["all"]["upgrades"][step]["gain_per_byte"]>0 else None
    ranks[step]={"unique_leader":winners,"eligible_for_later_sensitivity_measurement":nominee}
def fmt(n):return "indeterminate" if n is None else f"{n:.7g}"
def delta(c,q):
    return None if q==formats[0] else c["upgrades"][formats[formats.index(q)-1]+" to "+q]["gain_per_byte"]
tab=["| Tensor | Format | Native bytes | D | Reduction in D per added byte¹ |","|---|---|---:|---:|---:|"]
for role in roles:
    c=allgroups[role]["all"]
    for q in formats:
        tab.append(f"| {labels[role]} | {q} | {c['formats'][q]['bytes']:,} | {fmt(c['formats'][q]['D'])} | {fmt(delta(c,q)) if q!=formats[0] else '—'} |")
txt=["# CPU-C2 · E.1 Stage A","",*tab,"","¹ Q5_K compares with Q4_K. Q6_K compares with Q5_K. D is total squared error divided by total original BF16 weight energy across eight row windows per tensor. All three formats encoded the same 8,192 weights per tensor, in the same order. Native byte counts include block scales, codes and high bits. The sample files contain only native blocks. GGUF container overhead incurred was zero.","","## Funding decision",""]
for step,decision in ranks.items():
    leader=decision["unique_leader"];nom=decision["eligible_for_later_sensitivity_measurement"]
    txt.append(f"- **{step}**. Even-row leader: {labels.get(leader['even'],'tie or indeterminate')}. Odd-row leader: {labels.get(leader['odd'],'tie or indeterminate')}. "+(f"Nominate {labels[nom]} for a later sensitivity measurement." if nom else "No role qualifies for a later sensitivity measurement on this comparison."))
txt+=["","The deterministic sample covers one tensor per role and eight windows per tensor. It measures uncalibrated weight reconstruction. Activation sensitivity, task performance and the value of a mixed-precision allocation remain unmeasured. The funding decision extends only to the listed follow-up hypotheses.","","The CPU library was hash-pinned, identified as ggml 0.19.0, checked against its upstream MIT-licensed ABI and qualified with native block fixtures. Each recorded BF16 payload has a verified range and hash. The publisher’s whole-shard digests identify the files; local verification covers the selected slices. The pilot contributed stratum 0 once. No sample or ranking rule was changed.","","[Per-row results](per-row.md) · [Exact sums, rates and split rankings](metrics.json) · [Input pins](../c2-gates/input-pins.json) · [Instrument checks](../c2-format/metrics.json) · [Resources](resources.json)"]
write("decision.md","\n".join(txt))
out=["# CPU-C2 row-window results","","Each row covers 1,024 original BF16 values, four consecutive native blocks. The three packed byte counts are 576, 704 and 840 for Q4_K, Q5_K and Q6_K. Marginals are signed reductions in row-normalized squared error per added byte.","","| Tensor | Stratum | Row | Column start | Q4_K D | Q5_K D | Q6_K D | Q4→Q5 / byte | Q5→Q6 / byte |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for role in roles:
    for row in sorted((r for r in rows if r["role"]==role),key=lambda r:r["j"]):
        c=aggregate([row])
        out.append("| "+" | ".join([labels[role],str(row["j"]),str(row["row"]),str(row["column"])]+[fmt(c["formats"][q]["D"]) for q in formats]+[fmt(delta(c,q)) for q in formats[1:]])+" |")
write("per-row.md","\n".join(out))
metrics={"work_status":"DONE","research_outcome":"POSITIVE" if any(v["eligible_for_later_sensitivity_measurement"] for v in ranks.values()) else "INCONCLUSIVE","outcome_scope":"eligibility for a future measured sensitivity check only","role_aggregates":allgroups,"decisions":ranks,"reference_bytes":sum((b-a) for r in rows for a,b in [r["range"]]),"encoded_bytes":sum(f["bytes"] for r in rows for f in r["formats"].values()),"rows":24,"distinct_blocks":96,"sample_values":24576,"model_evaluations":0}
write("metrics.json",json.dumps(metrics,indent=2))
print("\n".join(tab));print(json.dumps(ranks))
