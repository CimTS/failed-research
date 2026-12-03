"""Execute one named tranche command serially under its CPU, time and memory limits."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[2]
run = Path.cwd()
config = json.loads((run / "config.json").read_text())
budget = json.loads((root / "runs/pair-apparatus/plan.json").read_text())
assert os.uname().nodename == budget["host"]
now = lambda: dt.datetime.now(dt.timezone.utc)
deadline = dt.datetime.fromisoformat(config["deadline"])
cap = budget["ram_MiB"] << 20
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
cpu = min(os.sched_getaffinity(0))
os.sched_setaffinity(0, {cpu})
variables = {k:"1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS")}
env = dict(os.environ, **variables)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
inputs = {f:sha(f) for f in config["inputs"]}
began = now()
available = (deadline - began).total_seconds()
if available <= 0:
    sys.exit("stage time exhausted")
with open("stdout.log","xb") as out, open("stderr.log","xb") as err:
    rc = subprocess.run(["timeout","--kill-after=1",str(available),*config["argv"]], stdout=out, stderr=err, env=env).returncode
ended = now()
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
manifest = {"run_id":run.name, "card_id":config["card_id"], "kind":config["kind"], "tier":config["tier"],
            "start":began.isoformat(),"end":ended.isoformat(),"exit":rc,"seconds":(ended-began).total_seconds(),
            "child_cpu_s":usage.ru_utime+usage.ru_stime,"child_peak_rss_KiB":usage.ru_maxrss,
            "runner_peak_rss_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "config":"config.json","config_sha256":sha("config.json"),"inputs_sha256":inputs,
            "command":"python3 -I -B ../pair-apparatus/runner.py","cwd":str(run.relative_to(root)),
            "runner_sha256":sha(__file__), "env":{"cpu":cpu,"python":sys.version,"host":os.uname().nodename,
            "AS_bytes":cap,"thread_vars":variables},"seed":config.get("seed"),"precision":config["precision"],
            "metrics":"metrics.json" if Path("metrics.json").exists() else None,"logs":["stdout.log","stderr.log"]}
Path("manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
sys.exit(rc)
