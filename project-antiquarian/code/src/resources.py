"""Resource accounting from record files.

Usage: resources.py <label>=<file.jsonl> [...] > resources.json

Per file, one value per (file, tensor) job (several records share a job):
  measured CPU     sum of per-job process CPU (cpu_seconds / job_cpu_seconds),
                   present only in records produced after correction F4;
  elapsed summed   sum of per-job wall time (seconds / job_seconds): an upper bound
                   on that job's CPU, because each job is a single process;
  peak RSS         max per-job maximum resident set (census records only).
Campaign wall time comes from the run logs (start/end timestamps), not from here.
"""
import json, sys


def scan(path):
    jobs = {}
    for line in open(path):
        d = json.loads(line)
        k = (d["file"], d["tensor"])
        cpu = d.get("cpu_seconds", d.get("job_cpu_seconds"))
        el = d.get("seconds", d.get("job_seconds"))
        rss = d.get("maxrss_kb")
        jobs[k] = (cpu, el, rss)
    cpus = [v[0] for v in jobs.values() if v[0] is not None]
    return {"jobs": len(jobs),
            "cpu_seconds_measured": sum(cpus) if len(cpus) == len(jobs) else None,
            "jobs_with_measured_cpu": len(cpus),
            "elapsed_seconds_summed": sum(v[1] for v in jobs.values() if v[1] is not None),
            "peak_rss_mb": (max(v[2] for v in jobs.values() if v[2]) // 1024) if any(v[2] for v in jobs.values()) else None}


if __name__ == "__main__":
    out = {}
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        out[label] = scan(path)
        o = out[label]
        cpu = f"{o['cpu_seconds_measured']/3600:.2f} h" if o["cpu_seconds_measured"] is not None else "not measured"
        print(f"{label:24s} jobs {o['jobs']:4d}  CPU {cpu:>13s}  elapsed-sum {o['elapsed_seconds_summed']/3600:6.2f} h  "
              f"peak RSS {o['peak_rss_mb']} MB", file=sys.stderr)
    json.dump(out, sys.stdout, indent=1)
