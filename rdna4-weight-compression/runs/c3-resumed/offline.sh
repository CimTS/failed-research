#!/bin/bash
set -eu
py=/path/to/verified-runtime/bin/python
snap=/path/to/models/Qwen3.8-27B/37561816e66b5b9153b1b64c10968c18c1e6f4a0
cores=$(/usr/bin/python3 -IB -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:4])))')
secs=$(/usr/bin/python3 -IB -c 'import json,time; print(int(json.load(open("config.json"))["deadline_epoch"]-time.time()))')
test "$secs" -gt 0
exec bwrap --unshare-net --unshare-pid --ro-bind / / --dev /dev --proc /proc --tmpfs /sys --tmpfs /tmp --ro-bind "$snap" "$snap" --bind "$PWD" "$PWD" \
 --setenv HF_HUB_OFFLINE 1 --setenv TRANSFORMERS_OFFLINE 1 --setenv HF_HUB_DISABLE_TELEMETRY 1 --setenv HF_HOME /tmp/hf --setenv XDG_CACHE_HOME /tmp/cache \
 --setenv OMP_NUM_THREADS 4 --setenv MKL_NUM_THREADS 4 --setenv OPENBLAS_NUM_THREADS 1 --setenv TOKENIZERS_PARALLELISM false \
 --setenv CUDA_VISIBLE_DEVICES '' --setenv ROCR_VISIBLE_DEVICES '' --setenv HIP_VISIBLE_DEVICES '' --setenv ONEDNN_PRIMITIVE_CACHE_CAPACITY 0 \
 -- taskset -c "$cores" timeout --kill-after=4 "$secs" "$py" -IB "$1"
