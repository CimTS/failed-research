"""Prepare a fresh A1 reproduction workspace and verify reproduced weight identities.

Standard library only. Run from the project-antiquarian directory of a clean checkout.

  python3 -IB reproduce/workspace.py init <WORK>
      Creates <WORK>/a1 (a copy of code/) and <WORK>/staging/{.partial,payloads,ref-src}.
      code/tools/stage.py needs staging/.partial to exist before it runs, and it appends
      a record to a1/manifests/staged.jsonl for every file it downloads. To avoid
      duplicate acquisition records, init moves the copied, published record file to
      a1/manifests/staged.published.jsonl (the reference) and starts an empty
      a1/manifests/staged.jsonl for the new acquisition. Refuses to reuse an existing
      <WORK>/a1.

  python3 -IB reproduce/workspace.py verify-weights <WORK> [set ...]
      For every published record of the given acquisition sets (default: dev), computes
      the size and SHA-256 of <WORK>/<path> and requires both to equal the published
      values. Every listed file is hashed, including files stage.py skipped because they
      already existed (stage.py does not re-verify those). Also checks that the new
      a1/manifests/staged.jsonl has no duplicate records and that each of its records
      agrees with the published one. Exits non-zero on any mismatch or missing file.
"""
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # project-antiquarian/
CODE = os.path.join(HERE, "code")


def fail(msg):
    raise SystemExit(f"FAIL: {msg}")


def init(work):
    work = os.path.abspath(work)
    a1 = os.path.join(work, "a1")
    if os.path.exists(a1):
        fail(f"{a1} already exists; use a new, empty workspace")
    for d in ("staging/.partial", "staging/payloads", "staging/ref-src"):
        os.makedirs(os.path.join(work, d), exist_ok=True)
    shutil.copytree(CODE, a1)
    man = os.path.join(a1, "manifests")
    os.replace(os.path.join(man, "staged.jsonl"), os.path.join(man, "staged.published.jsonl"))
    open(os.path.join(man, "staged.jsonl"), "w").close()
    print(f"workspace ready: {work}")
    print(f"  reference records: a1/manifests/staged.published.jsonl; new acquisition log: a1/manifests/staged.jsonl (empty)")
    print(f"  next: export A1_ROOT={work}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def records(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def verify(work, sets):
    work = os.path.abspath(work)
    man = os.path.join(work, "a1", "manifests")
    ref_path = os.path.join(man, "staged.published.jsonl")
    if not os.path.exists(ref_path):
        fail("staged.published.jsonl missing: initialize the workspace with 'init'")
    published = [r for r in records(ref_path) if r["set"] in sets]
    if not published:
        fail(f"no published records for sets {sorted(sets)}")
    ok = 0
    for r in published:
        p = os.path.join(work, r["path"])
        if not os.path.isfile(p):
            fail(f"missing {r['path']}")
        size = os.path.getsize(p)
        if size != r["size"]:
            fail(f"size {r['file']}: {size} != published {r['size']}")
        h = sha256(p)
        if h != r["sha256"]:
            fail(f"sha256 {r['file']}: {h} != published {r['sha256']}")
        ok += 1
        print(f"  OK {r['file']}  {size} bytes  {h}")
    new = records(os.path.join(man, "staged.jsonl"))
    keys = [(x["repo"], x["revision"], x["file"]) for x in new]
    if len(keys) != len(set(keys)):
        fail("duplicate acquisition records in a1/manifests/staged.jsonl")
    pub = {(x["repo"], x["revision"], x["file"]): x for x in records(ref_path)}
    for x in new:
        k = (x["repo"], x["revision"], x["file"])
        if k not in pub or (x["size"], x["sha256"]) != (pub[k]["size"], pub[k]["sha256"]):
            fail(f"new acquisition record disagrees with the published record: {x['file']}")
    print(f"OK: {ok} weight file(s) match published size and SHA-256; "
          f"{len(new)} new acquisition record(s), no duplicates, all agree with the published records.")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "init":
        init(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "verify-weights":
        verify(sys.argv[2], set(sys.argv[3:]) or {"dev"})
    else:
        raise SystemExit(__doc__)
