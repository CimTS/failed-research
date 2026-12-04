# Transformer weight structure, permutations and low rank

## What does indexed channel structure establish?

### Takeaway

Ding's September 2026 preprint reports magnitude structure over functional channels in four Pythia sizes and controlled training runs. Row and column profiles measure how RMS magnitude varies, whereas C0 tests reconstruction of the signed weights in their native ordering. [A Mesoscopic View of Transformer Weights Through Row and Column Scale Fields](https://arxiv.org/abs/2609.35852)

### Cited findings

- Scale profiles align across projections that share a channel. In an experiment that reassigns RoPE frequencies, query and key profiles track their assigned frequencies. The study describes an exact decomposition that includes a full balanced core. [Ding](https://arxiv.org/abs/2609.35852)

### Inferences

A row of high-variance, independent signed weights can form a visible stripe while its expected adjacent signed covariance remains zero. The separated location and scale diagnostics in C0 answer different questions.

### Gaps

The cited study supplies no matched coefficient-budget evidence for the proposed Qwen tiles.

## What does channel reordering establish?

### Takeaway

Chapter 5 of the Trinity College Dublin DCT thesis explicitly reorders weight vectors along one dimension, then transforms individual rows. The method targets smoother coefficients in a convolutional network. [Thesis, chapter 5](https://www.tara.tcd.ie/tara8/server/api/core/bitstreams/10982612-711e-427b-bca8-3bd9edd8541e/content#page=109)

### Cited findings

- Algorithm 2 constructs a common channel ordering, followed by a row-wise one-dimensional DCT. The authors distinguish channel indices from convolution-kernel spatial coordinates. [Thesis, chapter 5](https://www.tara.tcd.ie/tara8/server/api/core/bitstreams/10982612-711e-427b-bca8-3bd9edd8541e/content#page=109)

### Inferences

An ordering algorithm can create useful adjacency even in matrices with weak native locality. Its rate and distortion cannot establish the outcome for untouched Qwen coordinates.

### Gaps

The reviewed method provides no comparison against C0's pair of shuffle families on held-out Qwen weights.

## What do low-rank representations establish?

### Takeaway

SVD-LLM uses calibration-dependent whitening and a parameter update after truncation. The authors publish an implementation. [SVD-LLM paper](https://arxiv.org/abs/2403.07378) · [Implementation](https://github.com/AIoT-MLSys-Lab/SVD-LLM)

### Cited findings

- The published pseudocode computes an SVD of a weight matrix multiplied by its whitening matrix, then stores factors and updates parameters. The loss target involves the layer's inputs. [ICLR 2025 paper, Appendix A](https://proceedings.iclr.cc/paper_files/paper/2025/file/3104e1ab39875cf54fe1eb4473e7c5a1-Paper-Conference.pdf#page=14)

### Inferences

Independent orthogonal row and column permutations preserve singular values. Truncated SVD energy can therefore reveal matrix structure even if reordering erases any advantage of local coordinate transforms. A dense rank-r factor representation of a 256 by 256 tile uses 512r scalar factor entries when singular values are absorbed into one factor.

### Gaps

None of these reviewed sources answers the specified gate. That finding applies to this bounded review and makes no claim of novelty.

### External retrieval ledger

Seven retrievals were requested, counting each individual query or page open, including those batched together. No model or implementation was downloaded or executed.

1. Search for `transformer weight matrices spatial autocorrelation adjacent weights stripes pretrained model spatial autocorrelation`.
2. Search for `LLM weight matrices channel reordering spatial correlation spectral transform compression permutations weights DCT`.
3. Search for `pretrained LLM weight matrix singular spectrum low rank structure SVD-LLM implementation whitening SVD`.
4. Search for `language model weight matrices adjacent weights neighbouring spatial correlation LLM weight field Fourier spectra visual patterns correlations rows columns pretrained weights weightwatcher Model Atlas`.
5. Open Trinity College Dublin thesis chapter 5 via result URL above.
6. Open SVD-LLM authors' GitHub repository via URL above.
7. Open Ding's arXiv abstract via URL above.
