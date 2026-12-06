"""Gate 0 parser validation.

Usage: gate0_parser.py <file.gguf> [--rows N] [--all-tensors]

Checks, per supported tensor:
  1. container: my tensor table (name, type, dims, absolute offset) equals the
     upstream gguf-py GGUFReader's table;
  2. raw round trip: repack(fields(raw)) == raw, bitwise;
  3. independent decode: my float32 reconstruction from raw integer fields
     equals gguf-py's dequantize() on the same bytes (bitwise and max|diff|);
  4. corruption control: changing one extracted code makes checks 2 and 3 fail.
Synthetic fixtures (run once): random raw fields with every code value,
including the extreme indices (Q8_0 -128), are packed by my repack(); gguf-py
must decode them to exactly coef * scale computed from the known fields in
float64, which validates code ORDER without trusting my extractor.
"""
import json, sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ggufraw as G
import oracle

QT = None


def gq_dequant(t, raw):
    q, _ = oracle.load()
    qt = getattr(q.GGMLQuantizationType, t)
    return q.dequantize(raw, qt).astype(np.float32)


def expected_f64(t, f):
    """float64 expected weights from known integer fields (order oracle)."""
    idx = f["idx"]
    M, N = idx.shape
    h = lambda u: u.view(np.float16).astype(np.float64)
    c = G.idx_to_coef(t, idx).astype(np.float64)
    if t == "Q8_0":
        return (c.reshape(M, -1, 32) * h(f["sup"]["d"])[..., None]).reshape(M, N)
    if t in ("Q4_K", "Q5_K"):
        d = h(f["sup"]["d"])[..., None] * f["sub"]["sc"]
        m = h(f["sup"]["dmin"])[..., None] * f["sub"]["m"]
        return (d[..., None] * c.reshape(M, -1, 8, 32) - m[..., None]).reshape(M, N)
    if t == "Q6_K":
        d = h(f["sup"]["d"])[..., None] * f["sub"]["sc"].astype(np.float64)
        return (d[..., None] * c.reshape(M, -1, 16, 16)).reshape(M, N)
    if t == "IQ4_XS":
        d = h(f["sup"]["d"])[..., None] * (f["sub"]["ls"].astype(np.float64) - 32)
        return (d[..., None] * c.reshape(M, -1, 8, 32)).reshape(M, N)


def synthetic(t, M=8, nblk=4, seed=0):
    rng = np.random.default_rng(seed)
    wpb, _ = G.BLOCK[t]
    N = nblk * wpb
    A = G.ALPHABET[t]
    idx = rng.integers(0, A, size=(M, N), dtype=np.int64).astype(np.uint8)
    idx[0, :A] = np.arange(A, dtype=np.uint8)[: min(A, N)]  # every code value at known positions
    nb = N // wpb
    # small positive fp16 scales, exactly representable
    half = lambda shape: rng.choice(np.array([0.5, 0.25, 0.125, 1.0, 0.0625], np.float16), size=shape).view(np.uint16)
    f = {"idx": idx, "sup": {}, "sub": {}}
    if t == "Q8_0":
        f["sup"]["d"] = half((M, N // 32))
    elif t in ("Q4_K", "Q5_K"):
        f["sup"]["d"] = half((M, nb)); f["sup"]["dmin"] = half((M, nb))
        f["sub"]["sc"] = rng.integers(0, 64, (M, nb, 8)).astype(np.uint8)
        f["sub"]["m"] = rng.integers(0, 64, (M, nb, 8)).astype(np.uint8)
    elif t == "Q6_K":
        f["sup"]["d"] = half((M, nb))
        f["sub"]["sc"] = rng.integers(-128, 128, (M, nb, 16)).astype(np.int8)
    elif t == "IQ4_XS":
        f["sup"]["d"] = half((M, nb))
        f["sub"]["ls"] = rng.integers(0, 64, (M, nb, 8)).astype(np.uint8)
    return f


def check_synthetic():
    out = {}
    for t in G.SUPPORTED:
        f = synthetic(t)
        raw = G.repack(t, f)
        f2 = G.fields(t, raw)
        same_fields = np.array_equal(f2["idx"], f["idx"]) and all(
            np.array_equal(f2[k][kk], f[k][kk]) for k in ("sup", "sub") for kk in f[k])
        ref = gq_dequant(t, raw).astype(np.float64)
        exp = expected_f64(t, f)
        order_ok = np.allclose(ref, exp, rtol=0, atol=1e-6 * np.abs(exp).max())
        # corruption: swap two different codes in the known fields -> oracle must disagree
        g = {k: (dict(v) if isinstance(v, dict) else v.copy()) for k, v in f.items()}
        g["idx"] = f["idx"].copy()
        j = int(np.argmax(f["idx"][0] != f["idx"][0, 0]))
        g["idx"][0, 0], g["idx"][0, j] = f["idx"][0, j], f["idx"][0, 0]
        detects = not np.allclose(ref, expected_f64(t, g), rtol=0, atol=1e-6 * np.abs(exp).max())
        out[t] = {"fields_roundtrip": bool(same_fields), "oracle_order": bool(order_ok),
                  "corruption_detected": bool(detects),
                  "min_code_seen": int(G.idx_to_coef(t, f["idx"]).min()),
                  "max_code_seen": int(G.idx_to_coef(t, f["idx"]).max())}
    return out


def check_file(path, rows=None, all_tensors=False):
    _, R = oracle.load()
    g = G.GGUF(path)
    rd = R.GGUFReader(path)
    ref = {t.name: t for t in rd.tensors}
    res = {"file": os.path.basename(path), "container_mismatch": [], "tensors": {}}
    for name, t in g.tensors.items():
        r = ref.get(name)
        if r is None or int(r.data_offset) != t["offset"] or [int(x) for x in r.shape] != t["dims"] \
                or r.tensor_type.name != t["type"]:
            res["container_mismatch"].append(name)
    names = [n for n, t in g.tensors.items() if t["type"] in G.SUPPORTED]
    if not all_tensors:
        names = names[:: max(1, len(names) // 12)]
    for name in names:
        t = g.tensors[name]
        M = t["M"] if rows is None else min(rows, t["M"])
        raw = g.raw_rows(name, 0, M)
        f = G.fields(t["type"], raw)
        rt = np.array_equal(G.repack(t["type"], f), raw)
        mine = G.dequant_from_fields(t["type"], f)
        theirs = gq_dequant(t["type"], raw).reshape(M, -1)
        bit = np.array_equal(mine.view(np.uint32), theirs.view(np.uint32))
        diff = float(np.abs(mine - theirs).max())
        # corruption control on the real data
        f["idx"] = f["idx"].copy()
        rr = int(np.argmax((f["idx"] != f["idx"][:, :1]).any(1)))   # first row with two different codes
        k = int(np.argmax(f["idx"][rr] != f["idx"][rr, 0]))
        assert f["idx"][rr, k] != f["idx"][rr, 0], "no two distinct codes in checked rows"
        f["idx"][rr, 0], f["idx"][rr, k] = f["idx"][rr, k], f["idx"][rr, 0]
        rt_bad = np.array_equal(G.repack(t["type"], f), raw)
        c = G.idx_to_coef(t["type"], G.fields(t["type"], raw)["idx"])
        res["tensors"][name] = {"type": t["type"], "rows_checked": M, "N": t["N"], "roundtrip": bool(rt),
                                "oracle_bitwise": bool(bit), "oracle_maxdiff": diff,
                                "corruption_detected": bool(not rt_bad),
                                "coef_min": int(c.min()), "coef_max": int(c.max())}
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    rows = int(args[args.index("--rows") + 1]) if "--rows" in args else None
    out = {"synthetic": check_synthetic()}
    if args and not args[0].startswith("--"):
        out["file"] = check_file(args[0], rows, "--all-tensors" in args)
    print(json.dumps(out, indent=1))
