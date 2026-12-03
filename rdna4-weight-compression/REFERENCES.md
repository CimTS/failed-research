# Primary sources and prior art

The following sources informed the recorded study. The public archive links upstream documents and implementations. The tests used study-specific layouts, samples, numerical controls and decision rules.

| Source | Use in this study |
|---|---|
| Rice, JPL Publication 79-22 | Adaptive source coding for changing local statistics motivated CPU-R1. [NASA technical record](https://ntrs.nasa.gov/citations/19790014634) |
| CCSDS 121.0-B-3, *Lossless Data Compression* | Split-sample and unary coding in §§3.2–3.3, raw option and selection in §§3.6–3.7, predictor and bounded mapping in §§4.2.5–4.4, option fields in §§5.2.1–5.2.4. RC01 used custom tags, resets and a subset of options. [Standard](https://ccsds.org/Pubs/121x0b3.pdf) · [RC01 specification](runs/r1-fixtures/protocol.md) |
| Kiely and Klimesh, JPL ICER | Integer wavelet decomposition and progressive subband coding of spacecraft images motivated the representation pivot. Static weight channels have no inherent image-neighborhood semantics. [ICER, §§II–III](https://ipnpr.jpl.nasa.gov/progress_report/42-155/155J.pdf) |
| Calderbank, Daubechies, Sweldens and Yeo | Integer-to-integer lifting provides the rounded, reversible construction underlying the W1 integer control. [Authors' paper](https://cm-bell-labs.github.io/who/wim/papers/integer.pdf) |
| HBLLM | Haar-based static weight quantization with grouping, saliency and compensation is prior art. Its binary quantizer and calibration differ from LP1's native K-block comparison. [Primary paper](https://openreview.net/pdf/ad1ca788c7639132b5606dd67c6d3fdd3349d441.pdf) · [Author implementation](https://github.com/Yeyke/HBLLM) |
| STaMP | Transforming token-axis activations can support mixed precision when sequence correlations concentrate information. A static weight tile has a different axis and source distribution. [Primary paper, v1](https://arxiv.org/html/2510.26771v1) |
| QuaRot | Compensated orthogonal transformations are prior art in LLM quantization. No Hadamard arm was executed here. [Primary paper](https://arxiv.org/abs/2404.00456) · [Author implementation](https://github.com/spcl/QuaRot) |
| ggml / llama.cpp | Immutable references for the GGUF reader/writer, Q4_K layout, native type IDs and quantizer instrument. The two revisions served distinct verification purposes. [GGUF layout revision](https://github.com/ggml-org/llama.cpp/tree/ee4671584cbb7da8a281e7ee846c61083fb63f58) · [Instrument revision](https://github.com/ggml-org/llama.cpp/tree/0b1bad14ff204627636aeb1de22ddcd5acb859d4) |

The original W0 note records mechanism-specific constraints and the licensing questions left open for third-party implementations. None of the papers or external codebases is redistributed here. [W0 source assessment](runs/w0-wavelet/card.md) · [Immutable checkpoint references](REPRODUCIBILITY.md)
