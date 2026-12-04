"""Replay the published summary arithmetic from the archived observations."""
from pathlib import Path
from statistics import median
import json
from math import isclose

root = Path(__file__).resolve().parent / "evidence"
def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

def verify():
    for bracket, expected in (("pre",632.04),("post",631.90)):
        scores = [r for r in lines(root/f"B1R/observations/{bracket}.jsonl") if r.get("rep",-1)>=64]
        assert len(scores)==5
        assert round(median(r["read_bytes"]/r["event_ms"]/1e6 for r in scores),2)==expected
    for n,expected in [(5,588.91),(8,581.06)]:
        rows = lines(root/"B1R/observations/stream.jsonl")
        v = [r["compute_sync_us"] for r in rows if r.get("rep",-1)>=64 and r["n"]==n]
        assert len(v)==5 and round(median(715161600/t/1000 for t in v),2)==expected
    for n, reference in [(512,(.864,.564)),(2048,(4.074,1.855)),(4096,(6.210,4.216))]:
        for arm,expected in zip(("hip","vk"),reference):
            times = [r["us"] for p in (root/"B2/observations").glob(f"time-{arm}-{n}-*.jsonl")
                     for r in lines(p) if r.get("iteration",-1)>=64]
            assert len(times)==10 and round(median(times)/1000,3)==expected
    v = {}
    for arm in ("recurrent","chunked"):
        times = [r["us"] for p in (root/"B3/observations").glob(f"time-{arm}-2048-*.jsonl")
                 for r in lines(p) if r.get("iteration",-1)>=64]
        assert len(times)==10
        v[arm]=median(times)
    assert round(100*(1-v["chunked"]/v["recurrent"]),2)==78.65
    b3r=lines(root/"B3R/observations.jsonl")
    assert len(b3r)==276
    for metric,expected in [("wall_us",3.805),("device_us",3.803)]:
        times=[median(r[metric]/16 for r in b3r if r["phase"]=="scored" and r["arm"]==arm)
               for arm in ("recurrent","chunked")]
        assert round(times[0]/times[1],3)==expected
    print("Bandwidth, three GDN lengths, and both B3R timing scopes verified.")
if __name__=="__main__":
    verify()
