"""Reconcile the archived phase receipts using decimal arithmetic; no GPU required."""
from decimal import Decimal as D
import json
from pathlib import Path
root = Path(__file__).resolve().parent / "evidence"
def read(path):
    return json.loads((root / path).read_text(), parse_float=D)
a = read("B1/results.json")["resources"]
b = read("B1R/summary.json")["resources"]
c = read("B2/summary.json")["resources"]
d = read("B3/decision.json")["resource_accounting"]
e = read("B3R/decision.json")["resources"]
stages = {
    "B1": (60*a["gpu_occupied_min"], sum(a[k] for k in ("prior_charged_cpu_s","remote_worker_and_guard_s","terminated_child_observed_tick_adjustment_s","local_metered_analysis_and_build_s","target_admission_and_exit_status_script_s"))),
    "B1R": (b["gpu_occupied_s"], b["accounted_CPU_s"]),
    "B2": (c["occupied_GPU_s"], c["accounted_total_CPU_s"]),
    "B3": (d["occupied_gpu_s_charged_from_first_admission"], d["metered_preparation_and_source_verification_CPU_s"] + d["combined_panel_host_CPU_s"]),
    "B3R": (e["occupied_seconds"], e["metered_prep_cpu_seconds"] + e["panel_cpu_seconds"]),
}
if __name__ == "__main__":
    print("Phase    occupied GPU seconds    metered CPU seconds")
    for name,(gpu,cpu) in stages.items():
        print(f"{name:6} {gpu:23.9f} {cpu:21.6f}")
    gpu,cpu = map(sum,zip(*stages.values()))
    print(f"Total  {gpu:.9f} s ({gpu/60:.9f} GPU-min)    {cpu:.6f} s ({cpu/60:.9f} CPU-min)")
