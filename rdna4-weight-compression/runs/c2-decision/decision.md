# CPU-C2 · E.1 Stage A

| Tensor | Format | Native bytes | D | Reduction in D per added byte¹ |
|---|---|---:|---:|---:|
| FFN gate · L3 | Q4_K | 4,608 | 0.005376622 | — |
| FFN gate · L3 | Q5_K | 5,632 | 0.001365268 | 3.917337e-06 |
| FFN gate · L3 | Q6_K | 6,720 | 0.0003330365 | 9.487425e-07 |
| Linear-attention output · L32 | Q4_K | 4,608 | 0.005131175 | — |
| Linear-attention output · L32 | Q5_K | 5,632 | 0.001343243 | 3.699152e-06 |
| Linear-attention output · L32 | Q6_K | 6,720 | 0.0003353158 | 9.264038e-07 |
| Full-attention output · L63 | Q4_K | 4,608 | 0.005757387 | — |
| Full-attention output · L63 | Q5_K | 5,632 | 0.001449876 | 4.206553e-06 |
| Full-attention output · L63 | Q6_K | 6,720 | 0.0003600233 | 1.001703e-06 |

¹ Q5_K compares with Q4_K. Q6_K compares with Q5_K. D is total squared error divided by total original BF16 weight energy across eight row windows per tensor. All three formats encoded the same 8,192 weights per tensor, in the same order. Native byte counts include block scales, codes and high bits. The sample files contain only native blocks. GGUF container overhead incurred was zero.

## Funding decision

- **Q4_K to Q5_K**. Even-row leader: Full-attention output · L63. Odd-row leader: Full-attention output · L63. Nominate Full-attention output · L63 for a later sensitivity measurement.
- **Q5_K to Q6_K**. Even-row leader: FFN gate · L3. Odd-row leader: Full-attention output · L63. No role qualifies for a later sensitivity measurement on this comparison.

The deterministic sample covers one tensor per role and eight windows per tensor. It measures uncalibrated weight reconstruction. Activation sensitivity, task performance and the value of a mixed-precision allocation remain unmeasured. The funding decision extends only to the listed follow-up hypotheses.

The CPU library was hash-pinned, identified as ggml 0.19.0, checked against its upstream MIT-licensed ABI and qualified with native block fixtures. Each recorded BF16 payload has a verified range and hash. The publisher’s whole-shard digests identify the files; local verification covers the selected slices. The pilot contributed stratum 0 once. No sample or ranking rule was changed.

[Per-row results](per-row.md) · [Exact sums, rates and split rankings](metrics.json) · [Input pins](../c2-gates/input-pins.json) · [Instrument checks](../c2-format/metrics.json) · [Resources](resources.json)
