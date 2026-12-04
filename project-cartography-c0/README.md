# Project Cartography C0

**Closed.** On 24 held-out tiles of the original Qwen3.8-27B BF16 checkpoint, a two-dimensional Haar transform reduced median squared reconstruction error by **0.045%** versus the strongest one-dimensional transform. Native ordering gained **0.218%** over independent row and column shuffles and **0.129%** over a full shuffle. Zero of three tensor roles met the 10% advancement criteria.

Even with free coefficient locations, exact values and a per-tile choice of six transforms, retaining 18,432 coefficients gave **33.08–46.28 times the native Q4_K squared error** on the 48 tiles. Channel-scale variation and singular-value structure were visible. They yielded little compression benefit from local two-dimensional ordering on this workload.

[Full report](C0-report.md) · [Prior art](reports/Native%20weight%20geometry.md) · [Frozen protocol](protocol.md) · [Per-tile results](per-tile.csv) · [Reproducibility](REPRODUCE.md) · [Checksums](SHA256SUMS)

![Held-out reconstruction-error curves](curves.png)

Run `python3 -B verify_archive.py` here to verify the published evidence and recompute the gate from the saved tile measurements.
