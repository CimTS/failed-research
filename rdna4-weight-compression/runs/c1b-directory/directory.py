import json,sys,re
from pathlib import Path
sys.path.insert(0,str(Path(".").resolve()))
from remote import Ranges,read
cfg=read("config.json")
budget=read("carry.json")["body_remaining"]["GGUF_directory"]
remote=Ranges(cfg,"GGUF_directory",budget)
target=read("../s0-inventory-01/config.json")["sample"]["tensor_names"]
# Keep the verified parser's directory interpretation and extent checks. Add a selection callback
# and conservative read-ahead bounds for the unread suffix of metadata arrays of strings.
source=Path("../../scripts/c1a_gguf.py").read_text()
for old,new in [
 ("for _ in range(count): string()", """for left in range(count,0,-1):
                    floor=cursor+8*left+24*tensors+12*(kvs-idx-1)
                    string()"""),
 ("for name in targets:","for name in (targets(entries) if callable(targets) else targets):")]:
    assert source.count(old)==1
    source=source.replace(old,new)
Path("directory_reader.py").write_text(source)
from directory_reader import parse
prefix=bytearray()
cache=Path("directory.bin")
def field(pos,n,safe):
    if pos+n>len(prefix):
        end=max(pos+n,min(max(24,safe),len(prefix)+(1<<20)))
        start=len(prefix)
        remote.fetch(start,end,cache)
        with cache.open("rb") as f:
            f.seek(start)
            prefix.extend(f.read(end-start))
    return prefix[pos:pos+n]
picks=[]
def select(entries):
    for intended in target:
        entry=entries[intended]
        _,layer,role=intended.split(".",2)
        choices=[]
        for name,info in entries.items():
            m=re.fullmatch(r"blk\.(\d+)\."+re.escape(role),name)
            if m and info["shape"]==entry["shape"] and info["type"]==12:
                number=int(m[1]); choices.append((abs(number-int(layer)),number,name))
        if not choices: raise ValueError("no matching role, shape and Q4_K type for "+intended)
        name=min(choices)[2]
        picks.append({"intended":intended,"intended_info":entry,"selected":name,"selected_info":entries[name],"substituted":name!=intended,"eligible_layers":sorted(c[1] for c in choices)})
    return [p["selected"] for p in picks]
try:
    directory=parse(field,cfg["size"],select)
    assert len(prefix)<=directory["data_base"]
    metrics={"status":"PASS","directory":directory,"selections":picks,"weight_bytes_before_freeze":0}
except Exception as exc:
    metrics={"status":"BLOCKED","error":str(exc),"selections":picks}
metrics["directory_bytes_consumed"]=budget-remote.remaining
Path("metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
print(json.dumps({k:v for k,v in metrics.items() if k!="selections"}))
