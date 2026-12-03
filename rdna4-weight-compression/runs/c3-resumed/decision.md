# C3 development decision

DONE / INCONCLUSIVE. Do not advance the layer 63 attention output upgrade on this screen.

End-to-end next-token KL against the original BF16 projection, in nats. Positive gain means lower drift with Q5_K. Prompt order and exact text are frozen in config.

| Development input | Q4_K | Q5_K | Paired gain |
|---|---:|---:|---:|
| Python slice | 0.00041462316 | 0.000375976675 | +3.86464848e-05 |
| Empty input guard | 0.00112617288 | 9.72101226e-07 | +0.00112520078 |
| Binary search | 1.03542847e-05 | 8.14621976e-05 | -7.11079129e-05 |
| Denver JSON | 8.19180527e-06 | 2.35448664e-07 | +7.95635661e-06 |
| List directory | 0.001051477 | 9.80701838e-06 | +0.00104166998 |
| Calendar date | 4.08931519e-06 | 0.00174845345 | -0.00174436413 |

Mean KL fell from 0.000435818074 to 0.000369484482 nats (15.22%). The rule required five strict wins and observed 4. The original-weight suffix reproduced every reference logit exactly.

Full 5120 × 6144 tensor payloads occupied 17,694,720 and 21,626,880 bytes, respectively. The upgrade costs 3,932,160 additional bytes. The separate projected-output relative squared error fell from 0.0038209308 to 0.00095799952.

Scope is the six final development positions and the frozen CPU weight-only comparison. Task accuracy, GPU memory savings and inference acceleration were unmeasured.
