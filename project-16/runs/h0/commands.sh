#!/bin/bash
# Run from project16/runs/h0. Only this evidence directory is writable.
set -eu
exec bwrap --unshare-net --ro-bind / / --bind "$PWD" "$PWD" --dev /dev --proc /proc --tmpfs /sys -- python3 -IB freeze.py
