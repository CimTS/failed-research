#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec bwrap --unshare-net --ro-bind / / --bind "$PWD" "$PWD" --dev /dev --proc /proc --tmpfs /sys -- python3 -IB runner.py "$1"
