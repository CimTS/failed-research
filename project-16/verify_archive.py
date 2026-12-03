"""Audit published measurements with the Python standard library; no scientific code is imported."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUN = BASE / "runs/h1h2"
def read(path):
    return json.loads(path.read_bytes())
def check(ok, explanation):
    if not ok:
        raise ValueError(explanation)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def close(x,y):
    return math.isclose(x,y,rel_tol=2e-12,abs_tol=1e-15)
def inventory():
    names=set()
    for line in (BASE/"SHA256SUMS").read_text().splitlines():
        h,p=line.split("  ",1)
        check(not Path(p).is_absolute() and ".." not in Path(p).parts and p not in names,p)
        check(h==sha(BASE/p),p)
        names.add(p)
    check(names=={p.relative_to(BASE).as_posix() for p in BASE.rglob("*") if p.is_file()}-{"SHA256SUMS"}, "manifest coverage")
    with (BASE/"source-inventory.tsv").open() as f:
        src={r["path"]:r for r in csv.DictReader(f,delimiter="\t")}
    for p,r in src.items():
        check(r["public_sha256"]==sha(BASE/p),p)
    lock=read(RUN/"implementation-lock.json")
    for p,h in lock["sha256"].items():
        rel=(RUN/p).resolve().relative_to(BASE).as_posix()
        check(src[rel]["original_sha256"]==h,"historical lock: "+p)
    return len(names)
def ranks(a):
    indices=sorted(range(len(a)),key=a.__getitem__)
    r=[0.]*len(a)
    i=0
    while i<len(indices):
        j=i+1
        while j<len(indices) and a[indices[i]]==a[indices[j]]: j+=1
        for k in range(i,j):r[indices[k]]=(i+j-1)/2
        i=j
    return r
def spearman(a,b):
    x,y=ranks(a),ranks(b)
    m=(len(x)-1)/2
    return math.fsum((u-m)*(v-m) for u,v in zip(x,y))/math.sqrt(math.fsum((u-m)**2 for u in x)*math.fsum((v-m)**2 for v in y))
def audit():
    m=read(RUN/"metrics.json")
    plan=read(BASE/"runs/h0/freeze.json")
    doc=m["metrics"];arms=list(m["raw_schema"]["arms"])
    di=read(RUN/"diagnostics.json");blocks=plan["instrument"]["formats"]
    with gzip.open(BASE/"evidence/groups.csv.gz","rt",encoding="ascii",newline="") as f:
        rr=csv.DictReader(f)
        rows=[]
        for i,r in enumerate(rr):
            check([int(r[x]) for x in ("tile","row_in_tile","group32")]==[i//4096,(i//16)%256,i%16],"group coordinates")
            rows.append({key:float(value) for key,value in r.items() if value and key not in ("tile","row_in_tile","group32")})
    check(len(rows)==16384 and len(arms)==13,"complete sample")
    levels={f"tile{i}":(4096*i,4096*(i+1)) for i in range(4)}
    levels.update(attention=(0,8192),ffn_down=(8192,16384),pooled=(0,16384))
    D={};actual_sizes={}
    parts=[read(RUN/(s+".json")) for s in ("pilot","expansion")]
    check(parts[0]["admitted"] and [(p["first"],p["stop"]) for p in parts]==[(0,1),(1,256)],"included pilot")
    check(read(RUN/"h1.json")["status"]=="PASS","apparatus")
    for arm in arms:
        q,mode=arm.split("/")
        D[arm]={}
        for level,(a,b) in levels.items():
            sample=rows[a:b];v=doc[arm][level]
            en=math.fsum(r["original_energy"] for r in sample)
            ss=math.fsum(r["original_SSE_"+arm] for r in sample)
            ds=math.fsum(r["operand_SSE_"+arm] for r in sample)
            D[arm][level]=ss/en
            check(all(close(x,y) for x,y in [(v["reference_energy"],en),(ss,v["SSE"]),(ds,v["operand_SSE"]),(v["D"],ss/en)]),arm+" "+level)
        costs=m["files"][arm]
        pos=costs["metadata_bytes"]
        extent=plan["sizing"]["input_weights"]//blocks[q]["values"]*blocks[q]["bytes"]
        for r in sorted((r for p in parts for r in p["encode_receipts"][arm]), key=lambda x:x["offset"]):
            check(r["offset"]==pos,"receipt coverage "+arm)
            pos+=r["length"]
        check(costs["payload_bytes"]==extent and pos==costs["serialized_bytes"]==extent+1064+(8 if mode!="N" else 0),arm+" size")
        actual_sizes[arm]=pos
    wins=0
    for arm in arms:
        q,mode=arm.split("/")
        if mode=="N":continue
        native=q+"/N"
        for level in levels:
            d0=D[native][level];delta=d0-D[arm][level];gap=d0-D["Q5_K/N"][level]
            check(gap>0 and close(delta/d0,doc[arm][level]["R"]) and close(delta/gap,doc[arm][level]["G"]),arm+" "+level+" gain")
        wins+=sum(D[arm]["tile"+str(i)]<D[native]["tile"+str(i)] for i in range(4))
        for role in ("attention","ffn_down"):
            sample=rows[slice(*levels[role])]
            for group,k in (("scale_group",1),("native_block",blocks[q]["values"]//32)):
                measure=f"crest{32*k}_"
                x=[sample[i][measure+"N"]-sample[i][measure+mode] for i in range(0,len(sample),k)]
                y=[sum(r["original_SSE_"+native] for r in sample[i:i+k])-sum(r["original_SSE_"+arm] for r in sample[i:i+k]) for i in range(0,len(sample),k)]
                recorded=di[arm][role][group]["paired_crest_SSE_decreases"]
                check(recorded["pairs"]==len(x) and close(spearman(x,y),recorded["spearman"]),arm+" "+role+" "+group)
        v=doc[arm]["pooled"];g=m["gates"][arm]
        check(g["controls"] and g["payload"] and g["both_roles"]==all(D[arm][role]<D[native][role] for role in ("attention","ffn_down")),arm+" gates")
        check((v["R"]>=.25)==g["pooled_25"]==False and (v["G"]>=.5)==g["gap_50"]==False,arm+" thresholds")
    check(wins==32 and all(D[q+"/H32"]["pooled"]<D[q+"/H64"]["pooled"] for q in blocks if q!="Q5_K"),"comparisons")
    check(round(100*doc["IQ4_XS/H32"]["pooled"]["R"],2)==7.69 and round(100*doc["IQ4_XS/H32"]["pooled"]["G"],2)==9.93,"primary")
    check(round(100*max(doc[a]["pooled"]["R"] for a in arms),2)==12.32 and sum(actual_sizes.values())==3864136,"maximum and total bytes")
    check(m["outcome"]=="NEGATIVE" and not m["all_qualifying"] and m["nominee"] is None,"closure")
    print("13 arms, 32 candidate–tile comparisons, 32 crest/error correlations, byte counts and frozen gates verified.")
if __name__=="__main__":
    print(f"{inventory()} archive digests verified.")
    audit()
