#!/usr/bin/env python3
"""Stage public GGUF files at a pinned revision, with hash and free-space checks.

Usage: stage.py <manifest.json> <set-name> [<set-name> ...]

Manifest entries: {"set", "repo", "revision", "file"}. For each entry the
script reads the expected size and LFS SHA-256 from the Hugging Face API at
that revision. It downloads into staging/.partial (resumable) only if the
filesystem would still keep a 20% free-space reserve with the whole file
counted. It verifies the complete SHA-256 and the size, then moves the file
into staging/payloads/<repo>/<revision>/. A file that fails verification is
kept under .partial with a .bad suffix and the run stops.
Results are appended to manifests/staged.jsonl.
"""
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request

ROOT = os.environ.get("A1_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
PARTIAL = os.path.join(ROOT, "staging", ".partial")
PAYLOADS = os.path.join(ROOT, "staging", "payloads")
LOG = os.path.join(ROOT, "a1", "manifests", "staged.jsonl")
RESERVE = 0.20
UA = "generic-client"


def api(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def expected(repo, rev, fname):
    d = api(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true")
    if d.get("sha") != rev:
        raise SystemExit(f"revision mismatch for {repo}: api says {d.get('sha')}")
    for s in d["siblings"]:
        if s["rfilename"] == fname:
            return s["size"], s["lfs"]["sha256"]
    raise SystemExit(f"{fname} not found in {repo}@{rev}")


def reserve_ok(need_bytes):
    st = os.statvfs(PARTIAL)
    total = st.f_blocks * st.f_frsize
    avail = st.f_bavail * st.f_frsize
    return avail - need_bytes >= RESERVE * total, avail, total


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stage(e):
    repo, rev, fname = e["repo"], e["revision"], e["file"]
    dest_dir = os.path.join(PAYLOADS, repo.replace("/", "__"), rev)
    dest = os.path.join(dest_dir, fname)
    size, digest = expected(repo, rev, fname)
    if os.path.exists(dest):
        print(f"[skip] already staged {fname}")
        return
    part = os.path.join(PARTIAL, f"{repo.replace('/', '__')}__{rev[:12]}__{fname}.partial")
    have = os.path.getsize(part) if os.path.exists(part) else 0
    ok, avail, total = reserve_ok(size - have)
    if not ok:
        raise SystemExit(f"reserve would be breached: need {size-have}, avail {avail}, total {total}")
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"
    t0 = time.time()
    print(f"[get] {repo}@{rev[:12]} {fname} {size/1e9:.2f} GB (resume from {have})", flush=True)
    rc = subprocess.call(["curl", "-sS", "-L", "--fail", "--retry", "5", "--retry-delay", "10",
                          "-A", UA, "-C", "-", "-o", part, url])
    if rc != 0:
        raise SystemExit(f"curl failed rc={rc} for {fname}")
    got = os.path.getsize(part)
    h = sha256(part)
    if got != size or h != digest:
        os.rename(part, part + ".bad")
        raise SystemExit(f"VERIFY FAIL {fname}: size {got}/{size} sha {h}/{digest}")
    os.makedirs(dest_dir, exist_ok=True)
    shutil.move(part, dest)
    os.chmod(dest, 0o444)
    rec = {"set": e["set"], "repo": repo, "revision": rev, "file": fname, "size": size,
           "sha256": h, "path": os.path.relpath(dest, ROOT), "seconds": round(time.time() - t0, 1),
           "staged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    _, avail, total = reserve_ok(0)
    print(f"[ok] {fname} sha256 verified; free {avail/total:.1%}", flush=True)


def main():
    man = json.load(open(sys.argv[1]))
    sets = set(sys.argv[2:])
    for e in man:
        if e["set"] in sets:
            stage(e)


if __name__ == "__main__":
    main()
