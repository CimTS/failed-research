"""Check all public files and replay C0's gate from the recorded measurements."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(name):
    return json.loads((root / name).read_bytes())

expected = {}
for line in (root / 'SHA256SUMS').read_text().splitlines():
    checksum, name = line.split('  ', 1)
    assert name not in expected and digest(root / name) == checksum, name
    expected[name] = checksum
inventory = {r['path']: r for r in csv.DictReader((root / 'source-inventory.tsv').open(), delimiter='\t')}
for name, record in inventory.items():
    assert record['public_sha256'] == expected[name]
frozen = load('selection.json')
for name, checksum in frozen['inputs'].items():
    assert inventory[name]['original_sha256'] == checksum
assert digest(root / 'dev.json') == frozen['dev_sha256']
from statistics import median
dev = load('dev.json')['tiles']
ev = load('eval.json')['tiles']
assert len(dev) == len(ev) == 24
assert {t['layer'] for t in dev}.isdisjoint(t['layer'] for t in ev)
dev_scores = {m: median(t['families']['native']['methods'][m]['primary_D'] for t in dev) for m in 'EF'}
assert dev_scores == frozen['median_D'] and min('EF', key=dev_scores.get) == frozen['candidate']
with tempfile.TemporaryDirectory() as tmp:
    replay = Path(tmp)
    for name in ('dev.json', 'eval.json', 'selection.json'):
        (replay / name).symlink_to(root / name)
    subprocess.run([sys.executable, '-B', str(root / 'decision.py')], cwd=replay, check=True)
    for name in ('gate.json', 'per-tile.csv'):
        assert (replay / name).read_bytes() == (root / name).read_bytes(), name
print(f"Verified {len(expected)} checksums, development selection, held-out gate and all 48 per-tile rows.")
