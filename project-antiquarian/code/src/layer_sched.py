"""Schedules on one layer of a split, frozen configuration (all 7 roles, no output).

Usage: layer_sched.py <split> <layer> <out.jsonl> [workers]

Development use (EXPLORATORY, post hoc): dev layer 0, which the stratified
development schedule layers [2, 8, 14, 16, 22, 24] do not include. The corrected
census check found strong within-cell positional structure in layer-0 attn_q /
attn_k there (correction log F7).
Held-out use (secondary endpoint S-L1, an adjacent-layer transfer test): heldout-A
layer 1. The split guard (prereg/FROZEN) applies as for every held-out run.
"""
import json, os, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as RUN

if __name__ == "__main__":
    split, layer, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    jobs = [j for j in RUN.tensor_jobs(split, lambda n: [layer]) if j[1] != "output.weight"]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]) * (4 if "ffn" in j[1] else 1))
    print(f"[layer{layer}] {split}: {len(jobs)} tensors, {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers, maxtasksperchild=4) as pool, open(out_path, "w") as fo:
        for n, recs in enumerate(pool.imap_unordered(RUN.sched_job, [j + (RUN.SCHED_CFG,) for j in jobs]), 1):
            for r in recs:
                fo.write(json.dumps(r, default=int) + "\n")
            fo.flush()
            print(f"[layer{layer}] {n}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    print(f"[layer{layer}] done: wall {time.time()-t0:.0f}s", flush=True)
