import hashlib,json,os,struct,time
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def save(p,data):Path(p).write_text(json.dumps(data,indent=2)+"\n")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=read("../c3-sizing/config.json")
state=read("../c3-staging/state.json")
snap=Path(read("../c3-resume/checkpoint.json")["staging_request"]["destination"])
cap=plan["ram_GiB"]<<30
def memory():
    d={k:int(v.split()[0])*1024 for line in Path("/proc/meminfo").read_text().splitlines() for k,v in [line.split(":")] if k in ("MemTotal","MemAvailable","Cached")}
    d["process_RSS"]=int(next(l.split()[1] for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS:")))*1024
    return d
def headers():
    idx=read(snap/"model.safetensors.index.json")["weight_map"]
    result={}
    for name in sorted(set(idx.values())):
        with (snap/name).open("rb") as f:
            n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n))
        for key,v in h.items():
            if key=="__metadata__":continue
            assert idx[key]==name and key not in result
            result[key]={**v,"file":name,"origin":8+n}
    assert set(result)==set(idx)
    return result
def new_files():
    for n,rec in state["verified"].items():
        p=snap/n;st=p.stat()
        assert (st.st_dev,st.st_ino,st.st_mtime_ns,st.st_size)==(rec["device"],rec["inode"],rec["mtime_ns"],rec["bytes"])
    assert state["status"]=="DONE" and len(state["verified"])==23
    assert (os.statvfs(snap).f_flag & os.ST_RDONLY)!=0
