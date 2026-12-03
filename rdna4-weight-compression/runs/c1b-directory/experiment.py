from pathlib import Path
import sys,time,resource,hashlib,json
from datetime import datetime
sys.path.insert(0,str(Path("../c1b-directory").resolve()))
from remote import read,Ranges
from codec import measure,train
cfg=read("config.json")
artifact=read("../c1b-directory/config.json")
sel=read("../c1b-directory/metrics.json")
frozen=read("../c1b-directory/sample.json")
assert sel["status"]=="PASS"
seed=cfg["seed"]
pilot=cfg["phase"]=="pilot"
remaining=read("../c1b-directory/carry.json")["body_remaining"]["GGUF_samples_and_retry"]
if not pilot:
    initial=read("../c1b-pilot/metrics.json")
    assert initial["expand"] and initial["status"]=="PASS"
    remaining-=initial["bytes_received"]
net=Ranges(artifact,"GGUF_samples_and_retry",remaining)
start=time.monotonic()
results=[]
metrics={"status":"INVALID","phase":cfg["phase"],"tensors":results}
try:
    for i,s in enumerate(frozen):
        name=s["name"]
        native=sel["directory"]["targets"][name]
        assert native["type"]==12 and native["bytes"]==native["blocks"]*144
        windows=s["pilot" if pilot else "score"]
        stock=Path(f"{i}.native")
        for first,count in windows:
            a=native["absolute"]+144*first
            net.fetch(a,a+144*count,stock)
        assert stock.stat().st_size==144*sum(n for _,n in windows)
        widths=train(stock.read_bytes()) if pilot else initial["tensors"][i]["widths"]
        if not pilot: assert name==initial["tensors"][i]["name"]
        coded=Path(f"{i}.hc01")
        row=measure(stock,coded,widths,seed)
        results.append({**row,"name":name,"widths":widths,"baseline_sha256":hashlib.sha256(stock.read_bytes()).hexdigest(),"candidate_sha256":hashlib.sha256(coded.read_bytes()).hexdigest()})
    metrics["seconds"]=time.monotonic()-start
    metrics["peak_rss_KiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if pilot:
        # Scoring has 16x the blocks and 4x the requests. Charge 16x the full pilot time.
        projected=metrics["seconds"]*(sum(n for s in frozen for _,n in s["score"])/sum(n for s in frozen for _,n in s["pilot"]))
        headroom=datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()
        metrics.update(projected_screen_s=projected,remaining_S2_seconds=headroom,expand=projected<=headroom and metrics["peak_rss_KiB"]*1024<(512<<20) and 144*sum(n for s in frozen for _,n in s["score"])<=net.remaining)
    else:
        sums={k:sum(t[k] for t in results) for k in ("blocks","verified","baseline_bytes","coded_bytes","baseline_index_bytes","coded_index_bytes","header_bytes","table_bytes","offset_bytes","metadata_bytes","zero_pad_bits_in_index_bytes")}
        assert sums["blocks"]==sums["verified"]==2048
        sums.update(total_saving=1-sums["coded_bytes"]/sums["baseline_bytes"],index_saving=1-sums["coded_index_bytes"]/sums["baseline_index_bytes"])
        metrics["pooled"]=sums
        metrics["threshold_met"]=sums["total_saving"]>=0.05
    metrics["status"]="PASS"
except Exception as exc:
    metrics["reason"]=str(exc)
    raise
finally:
    metrics["bytes_received"]=remaining-net.remaining
    Path("metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
print(json.dumps({k:v for k,v in metrics.items() if k!="tensors"}))
