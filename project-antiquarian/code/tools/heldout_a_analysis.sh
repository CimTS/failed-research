#!/usr/bin/env bash
# Held-out A analysis, exactly as frozen in prereg/PROTOCOL.md section 9 (steps 1-5).
# Run from a1/work after the held-out A census, check, schedules and S-L1 runs.
# Uses the frozen candidates (--use-frozen); nothing is re-selected or re-tuned.
set -euo pipefail
S=../src
P="nice -n 10 python3 -I"
$P $S/census_summary.py heldout-A-census.jsonl heldout-A-census-summary.json
$P $S/census_c2_check.py summary heldout-A-census-c2check.jsonl heldout-A-census-c2check-summary.json
$P $S/aggregate.py heldout-A-sched.jsonl heldout-A-agg-A.json --domain A
$P $S/aggregate.py heldout-A-sched.jsonl heldout-A-agg-MMVQ.json --domain MMVQ
$P $S/gates.py heldout-A-agg-A.json --use-frozen ../prereg/frozen-candidates-A.json > heldout-A-gates-A.json
$P $S/gates.py heldout-A-agg-MMVQ.json --use-frozen ../prereg/frozen-candidates-MMVQ.json > heldout-A-gates-MMVQ.json
$P $S/prefill.py heldout-A-agg-A.json heldout-A-prefill.json
$P $S/role_s.py heldout-A-L1-sched.jsonl heldout-A-L1-role-s.json
$P $S/compare.py dev-gates-A.json heldout-A-gates-A.json dev-prefill.json heldout-A-prefill.json \
    dev-census-summary.json heldout-A-census-summary.json > compare-heldout-A-domainA.json
$P $S/compare.py dev-gates-MMVQ.json heldout-A-gates-MMVQ.json dev-prefill.json heldout-A-prefill.json \
    dev-census-summary.json heldout-A-census-summary.json > compare-heldout-A-domainMMVQ.json
$P $S/resources.py heldout-A-census=heldout-A-census.jsonl heldout-A-sched=heldout-A-sched.jsonl \
    heldout-A-L1=heldout-A-L1-sched.jsonl dev-census=dev-census.jsonl dev-sched=dev-sched.jsonl \
    dev-L0=dev-L0-sched.jsonl > resources.json
