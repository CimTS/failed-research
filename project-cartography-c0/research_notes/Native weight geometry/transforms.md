# Post-training cosine and wavelet compression

## What does existing DCT evidence establish?

### Takeaway

Two-dimensional DCT already has precedents for language-model weights and weight changes. Delta-DCT retains the base checkpoint and compresses each finetuning update, a different source distribution from pretrained weights.

### Cited findings

- Delta-DCT divides each update matrix into square patches, allocates precision using patch norms, quantizes the DCT coefficients, and evaluates downstream tasks. Its explicit target is the difference between a finetuned checkpoint and its pretrained base. [Delta-DCT, sections 3.1–3.2](https://arxiv.org/html/2503.06676v1)
- A directly relevant cosine parameterization keeps low 2D frequencies and trains the parameters end-to-end from scratch on character-level Shakespeare. It shows what training under that constraint can achieve. [Bergach, Training Transformers in Cosine Coefficient Space](https://arxiv.org/abs/2604.04440)
- MaCP is research on adaptation using hierarchical cosine projection. [ACL 2025](https://aclanthology.org/2025.acl-long.1006/)

### Inferences

The native base-weight distribution, tile-level squared error and order-destroying controls need their own measurements. The cited DCT results do not determine the C0 gate.

### Gaps

Full paper methods were verified for Delta-DCT. The training-from-scratch result was checked against the author's abstract returned by search.

## What does existing wavelet evidence establish?

### Takeaway

Native two-axis Haar on LLM weights has an explicit public precedent. A separate published post-training quantizer supplies an implementation using row-wise Haar.

### Cited findings

- WFIQ-SignRound v2 section 2.1 describes separable horizontal and vertical Haar on output-by-input weight matrices, following an earlier flattened treatment. Section 2.2 introduces activation-weighted importance. The source is an author-hosted report. Only the indexed original-source excerpt was accessible. [Version-pinned WFIQ report](https://huggingface.co/chriskz/wfiq-signround-benchmark/blame/f9ba3d8b7dad7d3ec4c46096dcaee678f43eab09/V2_RESEARCH_PAPER.md)
- HBLLM combines wavelet subbands, saliency-aware grouping, and post-training quantization. Its repository explicitly identifies a row-wise Haar implementation. [HBLLM implementation](https://github.com/Yeyke/HBLLM)

### Inferences

The WFIQ report establishes precedent for applying the same kind of two-axis basis to the same kind of tensor. Its retrieved excerpt supplies no native-versus-shuffle error measurements at C0's fixed retention or native Q4_K comparison. HBLLM's coding choices and one-axis transform evaluate a different question.

### Gaps

Peer review and WFIQ implementation correctness were not independently established. No conclusion about unexamined sections of its report is warranted.

## Does the retrieved evidence settle C0?

### Takeaway

This bounded search identified no evidence sufficient to settle the specified comparison. This finding makes no claim of novelty.

### Cited findings

The nearest weight-space precedents are the explicit native Haar application in [WFIQ](https://huggingface.co/chriskz/wfiq-signround-benchmark/blame/f9ba3d8b7dad7d3ec4c46096dcaee678f43eab09/V2_RESEARCH_PAPER.md) and the post-training patch treatment of deltas in [Delta-DCT](https://arxiv.org/html/2503.06676v1).

### Inferences

The material difference is the test of the native coordinate order relative to axis permutations, element permutations and competing 1D transforms under a preregistered retention mask, followed by a same-reference Q4_K screen.

### Gaps and retrieval ledger

Seven external operations were issued. Local research notes account for no model reads or numerical workloads.

1. Web search, post-training LLM 2D DCT weight compression and implementations.
2. Web search, 2D Haar or wavelet post-training compression of neural weights and implementations.
3. Web search, LLM pretrained matrix 2D Haar subbands and quantization.
4. Open ACL 2025 MaCP landing page.
5. Open arXiv Delta-DCT HTML.
6. Open pinned WFIQ raw report. The service returned an access error. Used the indexed excerpt from request 3.
7. Open Delta-DCT HTML at methods section.
