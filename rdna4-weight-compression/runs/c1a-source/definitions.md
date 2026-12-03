# Pinned GGUF definitions

The commit and verified response hashes are in [metrics.json](metrics.json). Source paths are relative to ggml-org/llama.cpp.

| Question | Verified rule | Source location |
|---|---|---|
| Header and directory | GGUF v3 starts with four magic bytes and a u32 version, then nonnegative i64 tensor and KV counts. Typed KV entries precede tensor entries. Strings have a u64 length. Array values include element type and u64 count. Each tensor entry contains name, u32 rank, i64 extents, i32 type and u64 relative offset. | ggml/include/gguf.h lines 4–31, 42–67. Reader ggml/src/gguf.cpp lines 472–521, 538–606, 628–764. Writer lines 1539–1551, 1667–1694. |
| Data start and offsets | Round the end of the directory up to the alignment from the beginning of the GGUF. Default is 32 bytes. The u32 general.alignment override must be a nonzero power of two. The first tensor begins at relative zero, later offsets follow the accumulated padded tensor sizes. Add the relative offset to the aligned data start. | ggml/include/gguf.h lines 23–31, 45–47. ggml/src/gguf.cpp lines 216, 608–623, 775–817, 912, 1585, 1643, 1689–1704. |
| Native type | The serialized ggml_type for Q4_K is 12. S1 established the 256-weight, 144-byte block layout at the same pin. | ggml/include/ggml.h line 231. ggml/include/gguf.h line 28. |

The little-endian directory fixture covers default alignment and a 64-byte override with a nonzero second-tensor offset. [Observed addresses](../c1a-directory-check/metrics.json)
