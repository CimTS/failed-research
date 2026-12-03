"""Prepare machine-local admission records for a future reproduction. Offline, no encoder or model calls."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
HIST = BASE/"runs/h1h2"
PREVIOUS = BASE.parent/"rdna4-weight-compression/runs"
def read(p):
    return json.loads(p.read_bytes())
def write(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x") as f:
        json.dump(obj,f,indent=2)
        f.write("\n")
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(workspace,snapshot,lib):
    root=workspace.resolve()
    if root.exists() or root.is_relative_to(BASE.parent):
        raise ValueError("choose a new workspace outside the archive")
    pin=read(PREVIOUS/"c2-provenance/metrics.json")
    if sha(lib)!=pin["binary_sha256"]:
        raise ValueError("ggml library digest mismatch")
    manifest=read(PREVIOUS/"c3-preflight/expected.json")
    verified={}
    for name,spec in manifest["assets"].items():
        p=snapshot/name
        st=p.stat()
        if st.st_size!=spec["bytes"] or st.st_mode & 0o222:
            raise ValueError(f"size or read-only permissions: {name}")
        if spec["kind"]=="LFS SHA256":
            h=hashlib.sha256()
        elif spec["kind"]=="Git blob SHA1":
            h=hashlib.sha1(b"blob "+str(st.st_size).encode()+b"\0")
        else:
            raise ValueError("unknown asset identity type")
        with p.open("rb") as f:
            for chunk in iter(lambda:f.read(4*1024*1024),b""):
                h.update(chunk)
        after=p.stat()
        def identity(s):
            return (s.st_size,s.st_dev,s.st_ino,s.st_mtime_ns,s.st_mode)
        if h.hexdigest()!=spec["publisher_identity"] or identity(after)!=identity(st):
            raise ValueError(f"snapshot identity mismatch: {name}")
        verified[name]=dict(bytes=st.st_size,inode=st.st_ino,device=st.st_dev,mtime_ns=st.st_mtime_ns,identity_verified=h.hexdigest())
    root.mkdir(parents=True)
    old=root/"rdna4_feasibility/runs"
    for rel in ("c2-format/native.py","c2-format/metrics.json","c2-provenance/metrics.json",
                "c2-gates/input-pins.json","w0-wavelet/sizing.json","pair-apparatus/plan.json","c3-preflight/expected.json"):
        copy(PREVIOUS/rel,old/rel)
    instrument=read(PREVIOUS/"c2-sizing/config.json")
    instrument["local_library"]=str(lib.resolve())
    write(old/"c2-sizing/config.json",instrument)
    write(old/"c3-staging/state.json",dict(status="DONE",verified=verified))
    write(old/"c3-resume/checkpoint.json",dict(staging_request=dict(repo=manifest["repo"],revision=manifest["revision"],destination=str(snapshot.resolve()))))
    study=root/"project16"
    for rel in ("H0.md","runs/h0/freeze.py","runs/h0/freeze.json","runs/h0/static-audit.json"):
        copy(BASE/rel,study/rel)
    run=study/"runs/h1h2"
    for name in ("common.py","fixtures.py","launch.sh","runner.py","score.py","summary.py"):
        copy(HIST/name,run/name)
    cfg=read(HIST/"config.json")
    cfg["start_epoch"]=int(time.time())
    cfg["deadline_epoch"]=cfg["start_epoch"]+1200
    write(run/"config.json",cfg)
    print(run)
def lock(run):
    run=run.resolve()
    if run.is_relative_to(BASE.parent) or not (run/"fixtures-usage.json").is_file():
        raise ValueError("lock a separate workspace after the fixture run")
    if read(run/"fixtures-usage.json")["exit"]!=0 or read(run/"h1.json")["status"]!="PASS":
        raise ValueError("apparatus did not pass")
    names=read(HIST/"implementation-lock.json")["sha256"]
    write(run/"implementation-lock.json",dict(epoch=time.time(),sha256={n:sha(run/n) for n in names}))
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    for arg in ("workspace","snapshot","library"):prep.add_argument(arg,type=Path)
    sub.add_parser("lock").add_argument("run",type=Path)
    args=parser.parse_args()
    if args.command=="prepare":prepare(args.workspace,args.snapshot,args.library)
    else:lock(args.run)
