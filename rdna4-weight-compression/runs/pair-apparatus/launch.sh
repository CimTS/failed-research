#!/bin/bash
set -eu
exec bwrap --unshare-net --ro-bind / / --bind "$PWD" "$PWD" --dev /dev --proc /proc --tmpfs /sys -- python3 -IB ../pair-apparatus/runner.py
