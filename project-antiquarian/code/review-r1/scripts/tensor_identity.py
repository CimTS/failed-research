"""POST-HOC (review resolution r1, 2026-12-06). Not part of the frozen A1 experiment.

Tensor identity: SHA-256 of each tensor's raw on-disk bytes (all blocks, all rows)
plus its GGML type and shape, for every block-quantized tensor in the given GGUF files.
Byte-identical tensors in different files are the same observation (Mark's review §3.4).

Usage: tensor_identity.py <out.jsonl> <file.gguf> [...]
Streams through a read-only memmap in 64 MiB slices (bounded memory).
"""
import hashlib, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import ggufraw as G

CH = 64 << 20


def main(out, paths):
    with open(out, "w") as fo:
        for p in paths:
            g = G.GGUF(p)
            for name, t in sorted(g.tensors.items()):
                if "nbytes" not in t:
                    continue
                h = hashlib.sha256()
                a, n = t["offset"], t["nbytes"]
                for o in range(0, n, CH):
                    h.update(memoryview(g.mm[a + o:a + min(n, o + CH)]))
                fo.write(json.dumps({"file": os.path.basename(p), "tensor": name, "type": t["type"],
                                     "M": t["M"], "N": t["N"], "nbytes": n, "sha256": h.hexdigest()}) + "\n")
            print(f"[identity] {os.path.basename(p)} done", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
