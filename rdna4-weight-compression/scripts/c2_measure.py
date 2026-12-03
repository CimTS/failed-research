from datetime import datetime
import json,math,resource,time,sys,struct
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"runs/c2-format"),str(root/"runs/c1b-directory")]
from native import Native,FORMATS,bf16,sha,read
from remote import Ranges
cfg=read("config.json")
grant=read("../c2-sizing/config.json"); pins=read("../c2-gates/input-pins.json"); freeze=read("../c2-gates/freeze.json")
assert read("../c2-format/metrics.json")["valid"]
for path,h in freeze["sample_and_caps"].items():
    assert sha((Path("../c2-gates")/path).read_bytes())==h
windows=read("../c2-sizing/windows.json")
pilot=cfg["phase"]=="pilot"
budget=grant["response_KiB"]["BF16_payload_and_retry"]<<10
if not pilot:
    previous=read("../c2-pilot/metrics.json")
    assert previous["valid"] and previous["expand"]
    budget-=previous["weight_bytes"]
engine=Native()
start=time.monotonic()
rows=[]
left=budget
def estimate_disk():
    files=[p for d in (root/"runs").glob("c2-*") if d.name!="c2-sizing" for p in d.rglob("*") if p.is_file()]
    files+=list((root/"scripts").glob("c2_*.py"))
    return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in files)
for i,(role,_) in enumerate(grant["roles"]):
    pin=pins[role]
    net=Ranges(pin["shard_pin"],"BF16_payload_and_retry",left)
    for j in ([0] if pilot else range(1,8)):
        window=pin["windows"][j]
        assert {k:window[k] for k in ("row","column","weights")}==windows[role][j]
        lo,hi=window["range"]; n=window["weights"]
        assert n==1024 and hi-lo==2*n and window["column"]%256==0
        path=Path(f"r{i}-s{j}.bf16")
        assert not path.exists()
        net.fetch(lo,hi,path)
        raw=path.read_bytes(); arr=bf16(raw)
        words=struct.unpack("<1024H",raw)
        def exact(w):
            exp=(w>>7)&255; frac=w&127
            if exp==255:raise ValueError("nonfinite BF16 input")
            return math.copysign(math.ldexp(frac if not exp else 128+frac, -133 if not exp else exp-134),-1 if w&32768 else 1)
        reference=[exact(w) for w in words]
        assert list(arr)==reference and bytes(arr)==struct.pack("<1024f",*reference)
        raw_hash,fp_hash=sha(raw),sha(bytes(arr))
        energy=math.fsum(v*v for v in reference)
        cell={"role":role,"key":pin["tensor"],"j":j,"row":window["row"],"column":window["column"],"range":[lo,hi],"BF16_path":str(path),"BF16_sha256":raw_hash,"FP32_sha256":fp_hash,"energy":energy,"formats":{}}
        for q,(_,width) in FORMATS.items():
            assert sha(bytes(arr))==fp_hash
            dest=path.with_suffix("."+q)
            encoded=engine.encode(q,arr)
            assert sha(bytes(arr))==fp_hash
            dest.write_bytes(encoded)
            saved=dest.read_bytes()
            assert len(saved)==dest.stat().st_size==4*width
            out=engine.decode(q,saved)
            sse=math.fsum((r-y)**2 for r,y in zip(reference,out,strict=True))
            assert math.isfinite(sse)
            cell["formats"][q]={"bytes":len(saved),"file":str(dest),"sha256":sha(saved),"input_fp32_sha256":fp_hash,"sse":sse,"D":sse/energy if energy else None}
        rows.append(cell)
    left=net.remaining
engine.close()
elapsed=time.monotonic()-start
metrics={"valid":True,"phase":cfg["phase"],"rows":rows,"weight_bytes":budget-left,"work_seconds":elapsed,"peak_rss_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
if pilot:
    remaining=datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()
    observed=estimate_disk()
    # 7 additional identical strata. Reserve 512 KiB for decision/ledger and stage records.
    projected=observed+7*sum(max(p.stat().st_blocks*512,p.stat().st_size) for p in Path(".").glob("r*-s0.*"))+(512<<10)
    metrics.update(projected_expansion_s=7*elapsed,wall_remaining=remaining,projected_retained_bytes=projected,
                   expand=7*elapsed+60<remaining and 7*metrics["weight_bytes"]<=left and projected<grant["retained_MiB"]<<20 and metrics["peak_rss_KiB"]*1024<grant["ram_MiB"]<<20)
Path("metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
print(json.dumps({k:v for k,v in metrics.items() if k!="rows"}))
