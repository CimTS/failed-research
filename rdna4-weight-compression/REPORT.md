# Technical report

**Decision.** Close the study at the CPU development stage. C2 earned one downstream test. The resulting C3 comparison missed its consistency requirement. Neither lossless layout nor the learned-Haar candidate earned further investment under its frozen rule.

## Can a constrained-link codec save native weight bytes?

The native baseline came from the identified Unsloth publisher GGUF variant. The intended layers had type 23. Before fetching weights, the directory-only substitution rule selected layer 3 FFN gate and layer 26 FFN up with the same respective roles and shapes and native Q4_K type 12. Each contributed 1,024 scored blocks of 144 bytes. Both codecs had to reproduce every original byte in shuffled block order, detect deliberate corruption, count all bytes, and save at least 5% across the two files. [Selection](runs/c1b-directory/metrics.json) · [Window coordinates](runs/c1b-directory/sample.json)

Huffman saved 5,336 bytes on its padded index streams. It added 8,200 bytes of offsets, 32 of codebooks and 16 of framing, leaving a 2,912-byte increase. RC01 predicted nibbles within short groups and chose the shortest of three Rice codes and a raw escape. It saved only 498 bytes over all-raw group payloads. Headers, offsets and tags cost 12,312 bytes. Even waiving those costs would save just 0.169% of the native baseline. Both passed exact-reconstruction controls. These results quantify the price of independent block access for these particular layouts. [Huffman accounting](runs/c1b-s5/addendum.md) · [Rice histogram, selections and accounting](runs/r1-screen/metrics.json)

## Does spending more per weight preserve the model's outputs?

C2 supplied identical original BF16 values and intact native block boundaries to three verified reference encoders. It pooled squared error and original weight energy before division, then ranked marginal error reduction per additional serialized byte. The layer 63 attention output led both even and odd splits for Q4_K → Q5_K. The Q5_K → Q6_K rankings disagreed across splits. Only the former earned a downstream comparison. [Per-row data](runs/c2-decision/per-row.md) · [Split rankings](runs/c2-decision/metrics.json)

C3 changed that entire 5,120 × 6,144 projection. Every branch used the same FP32 projection arithmetic and one cast back to BF16. The original-weight suffix exactly replayed the reference logits. Across six development prompts, projected-output relative squared error fell from 0.00382093 to 0.00095800. The Q5_K projection improved the local error on every prompt. Final-position mean KL against the reference distribution fell from 0.000435818 to 0.000369484 nats, but binary search and calendar date both regressed. The calendar-date KL rose from 0.00000409 to 0.00174845. Four strict wins fell short of five despite clearing the 10% mean-gain requirement. Added cost was 3,932,160 serialized weight bytes. [Paired scores](runs/c3-resumed/decision.md) · [Replay and per-prompt projection diagnostics](runs/c3-resumed/verification.json)

## Can a change of coordinates improve quantization?

W1 tested two distinct mechanisms. Rounded lifting is exactly invertible on its integer grid when the range and rounding rules are respected. BF16-to-grid conversion adds a separate error. Linear orthonormal Haar preserves energy and permits compensated multiplication before coefficient rounding. W2 compared adjacent input-channel pairing with a fixed within-tile shuffle of the same values. Average native low-band shares were 49.78%, 52.84% and 50.76% for FFN gate, linear-attention output and full-attention output respectively. Zero roles cleared the ordering gate. W3 stopped there. [Mathematical definitions and gate](runs/w0-wavelet/card.md) · [W2 decision](runs/w2-screen/decision.md)

LP1 separately tested whether calibration could identify useful *nonadjacent* pairs. It used two 512-channel tiles of the layer 63 attention output, each with 128 calibration and 512 disjoint evaluation rows. Earlier C2/W2 rows were excluded. Within each tile, absolute uncentered calibration dot products fixed a greedy matching and its signs. Calibration alone chose the selective allocation. Every arm used the same evaluation inputs. We decoded the native blocks, inverted the representation, and divided summed original-coordinate squared errors by summed BF16 weight energy. FP32 quantizer-input rounding and the entire standalone serialized layout count. [Frozen design and coordinates](runs/pair-apparatus/plan.json) · [Calibration lock](runs/pair-cal/lock.json)

| Representation | Uniform Q5_K error | Uniform bytes | Selective Q4_K/Q6_K error | Selective bytes |
|---|---:|---:|---:|---:|
| Native order | 0.001585365 | 361,492 | 0.002721964 | 363,542 |
| Learned signed permutation | 0.001428099 | 363,604 | 0.002865768 | 365,654 |
| Adjacent Haar | 0.001451632 | 361,492 | 0.003015353 | 363,542 |
| Learned signed permutation + Haar | 0.001394936 | 363,604 | 0.002734621 | 365,654 |

Adjacent Haar improved on native Q5_K by 8.44% at identical serialized cost. Learned signed permutation alone improved on native Q5_K by 9.92%, including 2,112 additional map bytes. Uniform learned Haar improved on native by 12.01%, but most of that advantage was already present in the permutation control. Its **2.32%** further gain missed the required **10%**. Both learned-Haar arms stayed inside the 1.5% size allowance. The selective candidate also lost to native selective on the second tile. All four selective allocations had higher pooled error than their corresponding uniform encodings. [Per-tile errors, size breakdown and calculated full-tensor costs](runs/pair-eval/decision.md)

Mean sign-aligned column cosine fell from **0.2620 to 0.0247** and **0.2731 to 0.0537** on the two tiles. Only 140 and 155 of 256 signs agreed on evaluation. Shared-band energy fell from 63.08% to 51.57% and from 63.94% to 53.68%. The learned relations transferred weakly. W2 tested native-order energy separation, while LP1 directly measured reconstruction after quantization. Their different endpoints explain how adjacent Haar could miss the earlier gate and still show a measurable development advantage on the later sample. [Calibration statistics](runs/pair-cal/metrics.json) · [Evaluation statistics](runs/pair-eval/metrics.json)

No frozen rule was changed on account of these observations. Broader fixed orthogonal preconditioning remains a deferred hypothesis. The scope of each measurement and the remaining evidence gaps are recorded separately. [Limitations](LIMITATIONS.md)
