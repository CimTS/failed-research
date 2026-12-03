# CPU-C1B · S5 decision addendum

**Shelve the tested tensor-static Huffman representation.** On 2,048 native Q4_K blocks it occupied 2,912 extra bytes (0.99% growth). The prospective advancement threshold was 5% total savings. S2-C and this addendum are DONE with a NEGATIVE outcome for this configuration.

| Selected tensor | Blocks | Publisher native bytes | Huffman file bytes | Total savings |
|---|---:|---:|---:|---:|
| blk.3.ffn_gate.weight | 1,024 | 147,456 | 149,015 | -1.06% |
| blk.26.ffn_up.weight | 1,024 | 147,456 | 148,809 | -0.92% |
| **Pooled** | **2,048** | **294,912** | **297,824** | **-0.99%** |

The nibble streams shrank from 262,144 to 256,808 bytes (2.04%), including 7,187 end-of-record zero bits. Original scales/minima account for 32,768 bytes in both representations. The candidate added 8,200 bytes of offsets, 32 bytes of codebooks and 16 bytes of framing. All 2,048 scored blocks decoded byte-for-byte in seeded shuffled order. All 4 one-bit corruption controls were rejected. [Measured files and metrics](../c1b-screen/metrics.json) · [Frozen representation](../s2c-gate/representation.json)

**Artifact and scope.** The baseline is the original native payload from the publisher variant `Qwen3.8-27B-UD-Q4_K_M.gguf` at `unsloth/Qwen3.8-27B-GGUF@4af51b3542f775b0a8e4b310bfb3f17e01c306c9`. The publisher reports 16,564,259,744 bytes and SHA-256 `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529`. Local verification covers the individual fetched ranges. Both intended tensors had native type 23. Before any weight access the directory-only rule selected gate layer 3 for layer 0 and up layer 26 for layer 32, matching role and shape [5120, 17408] with native type 12. Each codebook used its tensor’s first 64 blocks. Each score used four separate 256-block windows from the remainder. [Selection evidence](../c1b-directory/metrics.json) · [Frozen windows](../c1b-directory/sample.json)

These byte totals are exact for this deterministic sample and independently addressable layout. Whole-model storage change, GPU resident memory, and inference timing remain unmeasured. No candidate advances, and the earlier allocation, transform and native INT4 decisions remain unranked. [Pilot](../c1b-pilot/metrics.json) · [Cumulative accounting](resources.json)
