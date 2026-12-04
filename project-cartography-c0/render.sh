#!/bin/bash
set -eu
cache=$(mktemp -d "$PWD/.c0-plot-cache.XXXXXX")
trap 'rm -rf -- "$cache"' EXIT
export MPLCONFIGDIR="$cache" XDG_CACHE_HOME="$cache" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -t 60
ulimit -v 2097152
bwrap --ro-bind / / --dev /dev --proc /proc --bind "$PWD" "$PWD" python3 -B summarize.py
