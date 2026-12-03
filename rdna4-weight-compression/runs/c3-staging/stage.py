"""Serial immutable-snapshot acquisition. Account for bounded requests before reading bodies."""
import fcntl, hashlib, http.client, json, os, re, shutil, signal, sys, time
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from datetime import datetime,timezone
def read(p): return json.loads(Path(p).read_text())
def store(path,value):
    path=Path(path); tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    with tmp.open("rb") as f: os.fsync(f.fileno())
    os.replace(tmp,path)
def now():return datetime.now(timezone.utc).isoformat()
grant=read("config.json"); request=read("../c3-resume/checkpoint.json")["staging_request"]; expected=read("../c3-preflight/expected.json")
assert expected["revision"]==request["revision"]==grant["revision"] and expected["repo"]==request["repo"]=="Qwen/Qwen3.8-27B"
dest=Path(request["destination"])
assert os.uname().nodename=="study-host" and dest==Path("/path/to/models/Qwen3.8-27B")/grant["revision"] and dest.resolve()==dest
assert set(expected["assets"])==set(request["fetch_only"])|set(request["local_copy_from"])
lock=Path("lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
dest.mkdir(parents=True,exist_ok=True)
state=read("state.json") if Path("state.json").exists() else {"began_epoch":grant["start_epoch"],"charged_bytes":0,"read_bytes":0,"verified":{},"inflight":None,"peak_disk_bound":0,"status":"ACTIVE"}
deadline=state["began_epoch"]+grant["seconds"]
def stop(*args):raise TimeoutError("staging elapsed limit")
signal.signal(signal.SIGALRM, stop)
signal.setitimer(signal.ITIMER_REAL,max(0.001,deadline-time.time()))
def save():store("state.json",state)
def log(row):
    with open("requests.jsonl","a") as f:f.write(json.dumps(row)+"\n")
def disk_check(extra=0):
    used=sum(max(f.stat().st_blocks*512,f.stat().st_size) for folder in (dest,Path.cwd()) for f in folder.iterdir() if f.is_file())
    bound=used+extra+(1<<20)
    if bound>grant["disk_cap"] or shutil.disk_usage(dest).free<extra+(1<<20):raise RuntimeError("staging disk limit")
    state["peak_disk_bound"]=max(state["peak_disk_bound"],bound)
def verify(p,spec):
    if not p.is_file() or p.stat().st_size!=spec["bytes"]:return False
    h=hashlib.sha256() if spec["kind"]=="LFS SHA256" else hashlib.sha1(b"blob "+str(spec["bytes"]).encode()+b"\0")
    with p.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):h.update(block)
    return h.hexdigest()==spec["publisher_identity"]
def body(r,n,output=None):
    if state["charged_bytes"]+n>grant["transfer_cap"]:raise RuntimeError("staging transfer limit")
    state["charged_bytes"]+=n;state["inflight"]={"reserved":n,"file":state["current"]};save()
    consumed=0
    try:
        while consumed<n:
            data=r.read1(min(1<<20,n-consumed))
            if not data:break
            consumed+=len(data)
            if output is not None:output.write(data)
    finally:
        state["charged_bytes"]-=n-consumed;state["read_bytes"]+=consumed;state["inflight"]=None;save()
    return consumed
def transfer(name,spec,part):
    start=part.stat().st_size if part.exists() else 0; size=spec["bytes"]
    count=min(size-start,128<<20,grant["transfer_cap"]-state["charged_bytes"])
    if count<=0:raise RuntimeError("transfer budget exhausted")
    end=start+count; disk_check(count)
    url=f"https://huggingface.co/{request['repo']}/resolve/{grant['revision']}/{name}?download=true&range_start={start}&range_end={end-1}"
    for _ in range(8):
        u=urlsplit(url);host=u.hostname or ""
        if u.scheme!="https" or not (host=="huggingface.co" or host.endswith((".hf.co",".huggingface.co"))):raise ValueError("unexpected redirect origin")
        conn=http.client.HTTPSConnection(host,timeout=min(60,max(.1,deadline-time.time())))
        row={"name":name,"host":host,"range":[start,end],"utc":now()}
        try:
            conn.request("GET",u.path+("?"+u.query if u.query else ""),headers={"Range":f"bytes={start}-{end-1}","Accept-Encoding":"identity","User-Agent":"C3-staging/1"})
            r=conn.getresponse();row["status"]=r.status
            linked=r.getheader("x-linked-etag");commit=r.getheader("x-repo-commit")
            if (linked and linked.strip('"')!=spec["publisher_identity"]) or (commit and commit!=grant["revision"]):
                raise ValueError("publisher identity header mismatch")
            if r.status in (301,302,303,307,308):
                url=urljoin(url,r.getheader("Location"))
                amount=r.getheader("Content-Length")
                if amount is not None and int(amount)<=65536:row["redirect_body_bytes"]=body(r,int(amount)) if int(amount) else 0
                continue
            if r.status in (408,429,500,502,503,504):raise ConnectionError(f"retryable HTTP {r.status}")
            cr=r.getheader("Content-Range");row["content_range"]=cr
            complete=(start==0 and end==size and r.status==200)
            if not complete and not (r.status==206 and cr==f"bytes {start}-{end-1}/{size}"):raise ValueError(f"unverified range: HTTP {r.status}, Content-Range {cr}")
            if int(r.getheader("Content-Length",count))!=count or r.getheader("Content-Encoding","identity")!="identity":raise ValueError("body length or coding mismatch")
            with part.open("ab",buffering=0) as out:n=body(r,count,out)
            row["body_bytes"]=n
            if n!=count:raise ConnectionError("truncated response")
            return
        finally:
            conn.close();log(row)
    raise ValueError("redirect chain incomplete")
try:
    # Unsettled reservations from a crashed process remain conservatively charged.
    state.update(status="ACTIVE",inflight=None);save()
    for name in [*request["local_copy_from"],*request["fetch_only"]]:
        spec=expected["assets"][name]; final=dest/name; part=dest/(name+".part")
        state["current"]=name
        if final.is_symlink() or part.is_symlink():raise ValueError("unexpected destination symlink")
        if final.exists():
            if not verify(final,spec):raise ValueError("existing final has wrong identity: "+name)
            origin="verified existing"
        else:
            origin="pinned publisher"
            if name in request["local_copy_from"]:
                source=Path(request["local_copy_from"][name]);assert verify(source,spec)
                disk_check(spec["bytes"])
                if not part.exists():shutil.copyfile(source,part)
                origin="verified local copy"
            retries=0
            while True:
                while not part.exists() or part.stat().st_size<spec["bytes"]:
                    try:transfer(name,spec,part)
                    except (OSError,http.client.HTTPException) as exc:
                        if isinstance(exc,TimeoutError) and time.time()>=deadline:raise
                        retries+=1
                        if retries>4:raise
                        time.sleep(min(2**retries,15))
                if verify(part,spec):break
                if retries>=4 or name in request["local_copy_from"] or state["charged_bytes"]+spec["bytes"]>grant["transfer_cap"]:raise ValueError("file checksum mismatch: "+name)
                # Preserve corrupt payload under its own name. Retry only when room remains.
                disk_check(spec["bytes"]);retries+=1
                os.rename(part,part.with_name(part.name+".invalid-"+str(time.time_ns())))
            with part.open("rb") as f:os.fsync(f.fileno())
            os.chmod(part,0o444);os.rename(part,final)
            fd=os.open(dest,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
        info=final.stat();state["verified"][name]={"bytes":info.st_size,"identity_verified":spec["publisher_identity"],"kind":spec["kind"],"source":origin,"inode":info.st_ino,"mtime_ns":info.st_mtime_ns,"device":info.st_dev}
        save();print(f"{len(state['verified'])}/23 verified: {name}",flush=True)
    assert len(state["verified"])==23
    os.chmod(dest,0o555)
    state["status"]="DONE"
except BaseException as exc:
    state["status"]="INCOMPLETE";state["reason"]=f"{type(exc).__name__}: {exc}";raise
finally:
    signal.setitimer(signal.ITIMER_REAL,0);state["last_utc"]=now();state["elapsed_seconds"]=time.time()-state["began_epoch"];save()
