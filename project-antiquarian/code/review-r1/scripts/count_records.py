"""POST-HOC (review resolution r1): count schedule records by domain, control, class and
whether they carry the executed-proof flag (proof_ok). Streams the raw record file.
Usage: count_records.py <sched.jsonl> [...] > results/record-counts.json
"""
import collections, json, re, sys

rx = re.compile(r'"domain": "(\w+)".*?"control": "(\w+)".*?"mode": "(\w+)"')
res = {}
for p in sys.argv[1:]:
    c = collections.Counter()
    for line in open(p):
        dom, ctl, mode = rx.search(line).groups()
        cls = "R3k" if mode.startswith("R3") else f"R1+R2h+R4 ({mode})"
        c[f"{dom}|{ctl}|{cls}|proof_ok={'proof_ok' in line}"] += 1
    res[p.rsplit("/", 1)[-1]] = dict(sorted(c.items()))
json.dump(res, sys.stdout, indent=1)
