# Frozen protocol and amendment history

The full prospective H0 protocol is preserved byte-for-byte. Its “awaiting authorization” status dates the document to the design freeze. The owner subsequently authorized H1/H2 exactly as frozen and accepted the results. No threshold, comparator, sample, sign mask or quantizer setting was amended. The single permitted pre-score repair was unused. The implementation lock predates the first evaluation-weight read. [Original H0 specification](H0.md) · [Exact coordinates, signs and sizing](runs/h0/freeze.json) · [Implementation lock](runs/h1h2/implementation-lock.json) · [H1 checks](runs/h1h2/h1.json)

| Item | Prespecified choice |
|---|---|
| Scientific question | Does a fixed signed orthogonal transform improve the native quantizer’s fit enough to justify the cost of transforming activations later? Weight reconstruction is the endpoint. |
| Design | For each of Q4_0, Q4_K, IQ4_NL and primary IQ4_XS, compare native, H32 and H64. Add native Q5_K as the higher-precision reference. Fixed precision, sign mask and butterfly output order. No fitted maps or importance matrix. |
| Inputs | Two 512-channel tiles per role, 256 rows per tile. All arms receive the same original BF16 bytes. Pilot uses row ordinal zero from each tile and counts once. Expansion uses ordinals 1–255. Pilot admission uses correctness, disk and time estimates. |
| Primary statistic | After native decoding and any inverse transform, pool FP64 squared errors in original weight coordinates and divide by pooled original BF16 energy. Report per-tile and per-role outcomes and the role energy shares. |
| Storage | Require identical *native payload* bytes within a format. Independently serialize and charge header, format/transform IDs, descriptors, row indices, signs and payload. Reopen files and verify lengths and digests. |
| Advancement | All controls pass, native payload matches, pooled error reduction ≥25%, strictly lower error on **both** roles, and ≥50% closure of a positive pooled gap to Q5_K. A nonpositive gap is reported as inapplicable. |
| Selection | Nominate at most one qualifier, ordered by complete serialized size, pooled error, lower transform cost, then simpler format in a residual tie. A secondary-format pass would answer a different storage-budget question from IQ4_XS. |
| Resources | Twenty active minutes, one CPU thread, 512 MiB worker address space, 32 MiB peak new disk, 16 MiB retained. Zero network, inference, GPU, installations and builds. |

The signed transform is T = HD with a sign diagonal D and normalized Sylvester H. Activations use HDx; weights stored as row vectors use WTᵀ. The inverse on coefficient columns applies H and then D. Only the weights-only numerical path was measured. The layout and bit-level transform specification are in the original protocol. [Wire layout, numerical controls and diagnostics](H0.md) · [Pilot admission](runs/h1h2/pilot.json)
