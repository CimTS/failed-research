"""A1 orchestrator.

  run.py estimate <gguf>                 time census + schedules on one tensor per type
  run.py census <split> <out.jsonl>      Stage A over every cell of the split's tensors
  run.py sched  <split> <out.jsonl>      Stage B on sampled tile-cells

Splits are defined in SPLITS; held-out splits are refused unless the freeze
file prereg/FROZEN exists (it records the commit that froze the protocol).
Workers run at nice 10; worker count and RSS are logged with each record batch.
"""
from __future__ import annotations

import glob, json, os, resource, sys, time, zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import census as CN
import ggufraw as G
import sched as SC

ROOT = os.environ.get("A1_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
PAY = os.path.join(ROOT, "staging", "payloads")
ROLES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")


def files(repo_glob):
    return sorted(glob.glob(os.path.join(PAY, repo_glob, "*", "*.gguf")))


SPLITS = {
    "pilot": {"files": lambda: files("Qwen__Qwen2.5-1.5B-Instruct-GGUF"), "layers": lambda n: [0, n // 2], "heldout": False},
    "dev": {"files": lambda: files("bartowski__Mistral-7B-Instruct-v0.3-GGUF"),
            "layers": lambda n: [i for i in range(n) if i % 2 == 0], "heldout": False},
    # output.weight belongs to no layer and was analysed in "dev": excluded from held-out A
    # (correction F3, 2026-12-05) so that no development tensor is re-used as held-out data.
    "heldout-A": {"files": lambda: files("bartowski__Mistral-7B-Instruct-v0.3-GGUF"),
                  "layers": lambda n: [i for i in range(n) if i % 2 == 1], "heldout": True, "output": False},
    "heldout-B": {"files": lambda: files("bartowski__OLMo-2-1124-7B-Instruct-GGUF") + files("bartowski__granite-3.1-8b-instruct-GGUF"),
                  "layers": lambda n: list(range(n)), "heldout": True},
    "heldout-C": {"files": lambda: files("Qwen__Qwen2.5-7B-Instruct-GGUF"), "layers": lambda n: list(range(n)), "heldout": True},
}


def stratified_layers(n, parity, per_third=2, seed=20261205):
    """Reproducible stratified choice: per_third layers of the given parity
    (1 -> even-numbered, 0 -> odd-numbered) from each depth third."""
    rng = np.random.default_rng(seed)
    out = []
    for third in ("early", "middle", "late"):
        pool = [i for i in range(n) if depth_third(i, n) == third and (i % 2 == 0) == bool(parity)]
        out += sorted(rng.choice(pool, size=per_third, replace=False).tolist())
    return out


def depth_third(i, n):
    return ("early", "middle", "late")[min(2, 3 * i // n)]


def domains(fmt):
    """Contract A: integer-exact per weight-scale sub-block within an activation
    block (32; Q6_K 16). Contract MMVQ: the backend's integer->float granularity
    (8 for Q4_K/Q5_K/Q6_K/Q8_0, 32 for IQ4_XS)."""
    a = G.SUBBLOCK[fmt]
    v = 32 if fmt == "IQ4_XS" else 8
    return {"A": a, "MMVQ": v}


def tensor_jobs(split, layer_filter=None):
    sp = SPLITS[split]
    if sp["heldout"] and not os.path.exists(os.path.join(ROOT, "a1", "prereg", "FROZEN")):
        raise SystemExit(f"refusing held-out split {split}: protocol not frozen")
    jobs = []
    for path in sp["files"]():
        g = G.GGUF(path)
        n = int(next(v for k, v in g.kv.items() if k.endswith(".block_count")))
        layers = sp["layers"](n)
        if layer_filter:
            layers = [l for l in layers if l in layer_filter(n)]
        for name, t in g.tensors.items():
            if t["type"] not in G.SUPPORTED:
                continue
            parts = name.split(".")
            if name == "output.weight":
                if sp.get("output", True):
                    jobs.append((path, name, "output", -1, "output"))
            elif parts[0] == "blk" and int(parts[1]) in layers and parts[2] in ROLES:
                i = int(parts[1])
                jobs.append((path, name, parts[2], i, depth_third(i, n)))
    return jobs


def load_coef(path, name):
    g = G.GGUF(path)
    t = g.tensors[name]
    f = G.fields(t["type"], g.raw_rows(name, 0, t["M"]))
    return t["type"], G.idx_to_coef(t["type"], f["idx"]).astype(np.int16)


def meta_of(path, name, role, layer, depth, fmt, C):
    return {"file": os.path.basename(path), "tensor": name, "role": role, "layer": layer, "depth": depth,
            "fmt": fmt, "M": int(C.shape[0]), "N": int(C.shape[1])}


def census_job(args):
    path, name, role, layer, depth, cfg = args
    os.nice(10)
    t0, c0 = time.time(), time.process_time()
    fmt, C = load_coef(path, name)
    out = []
    for dom, B in domains(fmt).items():
        kinds = [("real", 0)] + [("C2", s) for s in range(cfg["c2_seeds"])] + [("C1", s) for s in range(cfg["c1_seeds"])]
        # census_chunked + tuple_stats_fast: verified bit-identical to CN.census (2026-12-05)
        res = CN.census_chunked(C, fmt, B, kinds, seed0=zlib.crc32(name.encode()) % 1000)
        eg, eo2 = CN.analytic_c1(fmt, B, 2)
        out.append(dict(meta_of(path, name, role, layer, depth, fmt, C), domain=dom, B=B, census=res,
                        analytic_c1_distinct=eg, analytic_c1_lost_h2=eo2))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for o in out:
        o["seconds"] = round(time.time() - t0, 2)          # elapsed wall time of this job
        o["cpu_seconds"] = round(time.process_time() - c0, 2)  # measured CPU (user+sys) of this job
        o["maxrss_kb"] = rss
    return out


def sched_job(args):
    path, name, role, layer, depth, cfg = args
    os.nice(10)
    t0, c0 = time.time(), time.process_time()
    fmt, C = load_coef(path, name)
    meta = meta_of(path, name, role, layer, depth, fmt, C)
    recs = []
    for dom, B in domains(fmt).items():
        if dom not in cfg["domains"]:
            continue
        controls = [("real", 0)] + [("C2", s) for s in range(cfg["c2_seeds"])] + [("C1", s) for s in range(cfg["c1_seeds"])]
        Mts = cfg["Mts"] if dom == "A" else cfg["Mts_mmvq"]
        recs += SC.run_tensor(C, fmt, dict(meta, domain=dom), B=B, Mts=Mts, n_cells=cfg["n_cells"],
                              n_tiles=cfg["n_tiles"], controls=controls, seed=zlib.crc32(name.encode()) % 100000)
    for r in recs:
        r["job_seconds"] = round(time.time() - t0, 2)
        r["job_cpu_seconds"] = round(time.process_time() - c0, 2)
    return recs


CENSUS_CFG = {"c2_seeds": 8, "c1_seeds": 2}
SCHED_CFG = {"domains": ("A", "MMVQ"), "Mts": (8, 32, 64, 128, 256), "Mts_mmvq": (64,), "n_cells": 8,
             "n_tiles": 8, "c2_seeds": 2, "c1_seeds": 1}


def run(kind, split, out_path, workers, layer_filter=None, cfg=None):
    jobs = tensor_jobs(split, layer_filter)
    cfg = cfg or (CENSUS_CFG if kind == "census" else SCHED_CFG)
    fn = census_job if kind == "census" else sched_job
    # largest tensors first for load balance
    jobs.sort(key=lambda j: -os.path.getsize(j[0]) * (4 if "ffn" in j[1] else 1))
    # resume: skip tensors whose records are already complete in out_path
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            done.add((d["file"], d["tensor"]))
    before = len(jobs)
    jobs = [j for j in jobs if (os.path.basename(j[0]), j[1]) not in done]
    print(f"[{kind}] resume: {before - len(jobs)} tensors already complete, {len(jobs)} to run", flush=True)
    t0 = time.time()
    n = 0
    with Pool(workers, maxtasksperchild=4) as pool, open(out_path, "a") as fo:
        for recs in pool.imap_unordered(fn, [j + (cfg,) for j in jobs]):
            for r in recs:
                fo.write(json.dumps(r, default=int) + "\n")
            fo.flush()
            n += 1
            print(f"[{kind}] {n}/{len(jobs)} tensors  {time.time()-t0:.0f}s", flush=True)
    # campaign accounting: wall time of this invocation; aggregate CPU is the sum of the
    # per-job cpu fields (pool workers are forkserver children, not counted here)
    s = resource.getrusage(resource.RUSAGE_SELF)
    print(f"[{kind}] done: wall {time.time()-t0:.0f}s, parent cpu {s.ru_utime + s.ru_stime:.0f}s, "
          f"{workers} workers, start {time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(t0))}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "estimate":
        path = sys.argv[2]
        g = G.GGUF(path)
        seen = {}
        for name, t in g.tensors.items():
            if t["type"] in G.SUPPORTED and name.startswith("blk.") and t["type"] not in seen:
                seen[t["type"]] = name
        big = next(n for n in g.tensors if "ffn_up" in n)
        for fmt, name in list(seen.items()) + [("big", big)]:
            t0 = time.time()
            r = census_job((path, name, "x", 0, "x", {"c2_seeds": 1, "c1_seeds": 0}))
            tc = time.time() - t0
            t0 = time.time()
            cfg = dict(SCHED_CFG, n_cells=1, n_tiles=1, c2_seeds=1, c1_seeds=0)
            s = sched_job((path, name, "x", 0, "x", cfg))
            ts = time.time() - t0
            ok = all(x.get("proof_ok", True) for x in s)
            print(json.dumps({"tensor": name, "type": g.tensors[name]["type"], "M": g.tensors[name]["M"],
                              "N": g.tensors[name]["N"], "census_s_2controls": round(tc, 1),
                              "sched_s_1cell_1tile_2controls": round(ts, 2), "records": len(s), "proofs_ok": ok,
                              "maxrss_mb": r[0]["maxrss_kb"] // 1024}))
    else:
        workers = int(os.environ.get("A1_WORKERS", "8"))
        cap_file = os.path.join(ROOT, "a1", "work", "MAX_WORKERS")   # shared-host cap, read at start
        if os.path.exists(cap_file):
            workers = min(workers, int(open(cap_file).read().strip()))
        print(f"[run] {cmd} {sys.argv[2]} with {workers} workers", flush=True)
        lf = None
        if cmd == "sched" and sys.argv[2] in ("dev", "heldout-A"):
            lf = lambda n, s=sys.argv[2]: stratified_layers(n, 1 if s == "dev" else 0)
        run(cmd, sys.argv[2], sys.argv[3], workers, layer_filter=lf)
