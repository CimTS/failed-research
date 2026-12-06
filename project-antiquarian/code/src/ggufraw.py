"""Independent GGUF reader and raw-field extractor for A1.

Written from the pinned llama.cpp sources (ggml-common.h block layouts,
ggml-quants.c reference dequantization, revision 7258196b). It does not
import gguf-py; gguf-py is used separately as an oracle.

For each supported format, `fields(type, raw_rows)` returns the raw integer
fields with no floating-point step:
  idx   : uint8 code index per weight, shape (M, N)
  coef  : int16 exact integer coefficient per weight (the value that
          multiplies the int8 activation inside the cell's integer sum)
  sub   : per sub-block integer scale (and min, for affine K formats)
  sup   : per super-block fp16 fields (as uint16 bit patterns)
`repack(type, fields)` rebuilds the exact bytes, so a raw extraction can be
proven correct by a bitwise round trip.
"""
from __future__ import annotations

import struct
import numpy as np

GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
              9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
              15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
              26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
# (weights per block, bytes per block)
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q4_K": (256, 144),
         "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ4_XS": (256, 136)}
SUPPORTED = ("Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS")
# weight-scale sub-block width (the coefficient scale domain)
SUBBLOCK = {"Q8_0": 32, "Q4_K": 32, "Q5_K": 32, "Q6_K": 16, "IQ4_XS": 32}
# representable code alphabet (index values) and the coefficient map
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                         dtype=np.int16)
ALPHABET = {"Q8_0": 256, "Q4_K": 16, "Q5_K": 32, "Q6_K": 64, "IQ4_XS": 16}


def idx_to_coef(t: str, idx: np.ndarray) -> np.ndarray:
    if t == "Q8_0":
        return idx.astype(np.uint8).view(np.int8).astype(np.int16)
    if t in ("Q4_K", "Q5_K"):
        return idx.astype(np.int16)
    if t == "Q6_K":
        return idx.astype(np.int16) - 32
    if t == "IQ4_XS":
        return KVALUES_IQ4NL[idx]
    raise ValueError(t)


# ---------------------------------------------------------------- GGUF container
_VT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class GGUF:
    def __init__(self, path: str):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.off = 0
        magic = bytes(self.mm[:4])
        if magic != b"GGUF":
            raise ValueError("not GGUF")
        self.off = 4
        self.version = self._r("<I")
        n_tensors = self._r("<Q")
        n_kv = self._r("<Q")
        self.kv = {}
        for _ in range(n_kv):
            k = self._str()
            self.kv[k] = self._val(self._r("<I"))
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            nd = self._r("<I")
            dims = [self._r("<Q") for _ in range(nd)]
            ttype = self._r("<I")
            toff = self._r("<Q")
            self.tensors[name] = {"dims": dims, "type": GGML_TYPES.get(ttype, str(ttype)),
                                  "type_id": ttype, "rel_offset": toff}
        align = int(self.kv.get("general.alignment", 32))
        self.data_start = (self.off + align - 1) // align * align
        for t in self.tensors.values():
            t["offset"] = self.data_start + t["rel_offset"]
            ne0 = t["dims"][0]
            rows = int(np.prod(t["dims"][1:])) if len(t["dims"]) > 1 else 1
            t["N"], t["M"] = ne0, rows
            if t["type"] in BLOCK:
                wpb, bpb = BLOCK[t["type"]]
                t["row_bytes"] = ne0 // wpb * bpb
                t["nbytes"] = t["row_bytes"] * rows

    def _r(self, fmt):
        n = struct.calcsize(fmt)
        v = struct.unpack(fmt, bytes(self.mm[self.off:self.off + n]))[0]
        self.off += n
        return v

    def _str(self):
        n = self._r("<Q")
        s = bytes(self.mm[self.off:self.off + n]).decode("utf-8", "replace")
        self.off += n
        return s

    def _val(self, vt):
        if vt == 8:
            return self._str()
        if vt == 9:
            et = self._r("<I")
            n = self._r("<Q")
            if et in _VT and n > 64:  # skip large numeric arrays (vocab scores etc.)
                self.off += n * struct.calcsize(_VT[et])
                return f"<array {n}>"
            return [self._val(et) for _ in range(n)] if n <= 64 else self._skip_arr(et, n)
        return self._r(_VT[vt])

    def _skip_arr(self, et, n):
        for _ in range(n):
            self._val(et)
        return f"<array {n}>"

    def raw_rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        t = self.tensors[name]
        rb = t["row_bytes"]
        a = t["offset"] + r0 * rb
        return np.asarray(self.mm[a:a + (r1 - r0) * rb]).reshape(r1 - r0, rb)


# ---------------------------------------------------------------- per-format raw fields
def _q4k_scale_min(scales: np.ndarray):
    """scales: (..., 12) uint8 -> sc, m each (..., 8) uint8, per get_scale_min_k4."""
    q = scales.astype(np.uint8)
    sc = np.empty(q.shape[:-1] + (8,), np.uint8)
    m = np.empty_like(sc)
    for j in range(4):
        sc[..., j] = q[..., j] & 63
        m[..., j] = q[..., j + 4] & 63
    for j in range(4, 8):
        sc[..., j] = (q[..., j + 4] & 0xF) | ((q[..., j - 4] >> 6) << 4)
        m[..., j] = (q[..., j + 4] >> 4) | ((q[..., j] >> 6) << 4)
    return sc, m


def fields(t: str, raw: np.ndarray) -> dict:
    """raw: (M, row_bytes) uint8. Returns integer fields; no float arithmetic."""
    M = raw.shape[0]
    wpb, bpb = BLOCK[t]
    nb = raw.shape[1] // bpb
    b = raw.reshape(M, nb, bpb)
    if t == "Q8_0":
        d = b[..., 0:2].copy().view(np.uint16)[..., 0]
        idx = b[..., 2:34].reshape(M, nb * 32)
        return {"idx": idx.copy(), "sup": {"d": d}, "sub": {}}
    if t in ("Q4_K", "Q5_K"):
        d = b[..., 0:2].copy().view(np.uint16)[..., 0]
        dmin = b[..., 2:4].copy().view(np.uint16)[..., 0]
        sc, m = _q4k_scale_min(b[..., 4:16])
        if t == "Q4_K":
            qs = b[..., 16:144].reshape(M, nb, 4, 32)  # 4 chunks of 64 weights, 32 bytes each
            lo = qs & 0xF
            hi = qs >> 4
            idx = np.stack([lo, hi], axis=3).reshape(M, nb * 256)  # chunk j: sub 2j (lo), 2j+1 (hi)
        else:
            qh = b[..., 16:48]                                       # (M, nb, 32)
            qs = b[..., 48:176].reshape(M, nb, 4, 32)
            subs = []
            for j in range(4):
                lo = (qs[:, :, j, :] & 0xF) + (((qh >> (2 * j)) & 1) << 4)
                hi = (qs[:, :, j, :] >> 4) + (((qh >> (2 * j + 1)) & 1) << 4)
                subs += [lo, hi]
            idx = np.stack(subs, axis=2).reshape(M, nb * 256)
        return {"idx": idx.astype(np.uint8), "sup": {"d": d, "dmin": dmin}, "sub": {"sc": sc, "m": m}}
    if t == "Q6_K":
        ql = b[..., 0:128]
        qh = b[..., 128:192]
        sc = b[..., 192:208].copy().view(np.int8)
        d = b[..., 208:210].copy().view(np.uint16)[..., 0]
        out = np.empty((M, nb, 256), np.uint8)
        for n in range(2):
            L = ql[..., 64 * n:64 * n + 64]
            H = qh[..., 32 * n:32 * n + 32]
            o = 128 * n
            out[..., o + 0:o + 32] = (L[..., 0:32] & 0xF) | (((H >> 0) & 3) << 4)
            out[..., o + 32:o + 64] = (L[..., 32:64] & 0xF) | (((H >> 2) & 3) << 4)
            out[..., o + 64:o + 96] = (L[..., 0:32] >> 4) | (((H >> 4) & 3) << 4)
            out[..., o + 96:o + 128] = (L[..., 32:64] >> 4) | (((H >> 6) & 3) << 4)
        return {"idx": out.reshape(M, nb * 256), "sup": {"d": d}, "sub": {"sc": sc}}
    if t == "IQ4_XS":
        d = b[..., 0:2].copy().view(np.uint16)[..., 0]
        sh = b[..., 2:4].copy().view(np.uint16)[..., 0].astype(np.uint32)
        sl = b[..., 4:8]
        qs = b[..., 8:136].reshape(M, nb, 8, 16)
        ls = np.empty((M, nb, 8), np.uint8)
        for ib in range(8):
            ls[..., ib] = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4).astype(np.uint8)
        idx = np.concatenate([qs & 0xF, qs >> 4], axis=3).reshape(M, nb * 256)
        return {"idx": idx.astype(np.uint8), "sup": {"d": d}, "sub": {"ls": ls}}
    raise ValueError(t)


def repack(t: str, f: dict) -> np.ndarray:
    """Inverse of fields(): rebuild exact block bytes from raw fields."""
    idx = f["idx"]
    M = idx.shape[0]
    wpb, bpb = BLOCK[t]
    nb = idx.shape[1] // wpb
    b = np.zeros((M, nb, bpb), np.uint8)
    if t == "Q8_0":
        b[..., 0:2] = f["sup"]["d"][..., None].view(np.uint8).reshape(M, nb, 2)
        b[..., 2:34] = idx.reshape(M, nb, 32)
        return b.reshape(M, nb * bpb)
    if t in ("Q4_K", "Q5_K"):
        b[..., 0:2] = f["sup"]["d"][..., None].view(np.uint8).reshape(M, nb, 2)
        b[..., 2:4] = f["sup"]["dmin"][..., None].view(np.uint8).reshape(M, nb, 2)
        sc, m = f["sub"]["sc"], f["sub"]["m"]
        s = np.zeros((M, nb, 12), np.uint8)
        for j in range(4):
            s[..., j] = (sc[..., j] & 63) | ((sc[..., j + 4] >> 4) << 6)
            s[..., j + 4] = (m[..., j] & 63) | ((m[..., j + 4] >> 4) << 6)
            s[..., j + 8] = (sc[..., j + 4] & 0xF) | ((m[..., j + 4] & 0xF) << 4)
        b[..., 4:16] = s
        q = idx.reshape(M, nb, 4, 2, 32)
        if t == "Q4_K":
            b[..., 16:144] = ((q[:, :, :, 0, :] & 0xF) | ((q[:, :, :, 1, :] & 0xF) << 4)).reshape(M, nb, 128)
        else:
            qh = np.zeros((M, nb, 32), np.uint8)
            for j in range(4):
                qh |= ((q[:, :, j, 0, :] >> 4) & 1) << (2 * j)
                qh |= ((q[:, :, j, 1, :] >> 4) & 1) << (2 * j + 1)
            b[..., 16:48] = qh
            b[..., 48:176] = ((q[:, :, :, 0, :] & 0xF) | ((q[:, :, :, 1, :] & 0xF) << 4)).reshape(M, nb, 128)
        return b.reshape(M, nb * bpb)
    if t == "Q6_K":
        q = idx.reshape(M, nb, 256)
        for n in range(2):
            o = 128 * n
            a0, a1, a2, a3 = (q[..., o:o + 32], q[..., o + 32:o + 64], q[..., o + 64:o + 96], q[..., o + 96:o + 128])
            b[..., 64 * n:64 * n + 32] = (a0 & 0xF) | ((a2 & 0xF) << 4)
            b[..., 64 * n + 32:64 * n + 64] = (a1 & 0xF) | ((a3 & 0xF) << 4)
            b[..., 128 + 32 * n:128 + 32 * n + 32] = ((a0 >> 4) & 3) | (((a1 >> 4) & 3) << 2) | \
                (((a2 >> 4) & 3) << 4) | (((a3 >> 4) & 3) << 6)
        b[..., 192:208] = f["sub"]["sc"].view(np.uint8)
        b[..., 208:210] = f["sup"]["d"][..., None].view(np.uint8).reshape(M, nb, 2)
        return b.reshape(M, nb * bpb)
    if t == "IQ4_XS":
        b[..., 0:2] = f["sup"]["d"][..., None].view(np.uint8).reshape(M, nb, 2)
        ls = f["sub"]["ls"].astype(np.uint32)
        sh = np.zeros((M, nb), np.uint32)
        for ib in range(8):
            sh |= ((ls[..., ib] >> 4) & 3) << (2 * ib)
        b[..., 2:4] = sh.astype(np.uint16)[..., None].view(np.uint8).reshape(M, nb, 2)
        for k in range(4):
            b[..., 4 + k] = ((ls[..., 2 * k] & 0xF) | ((ls[..., 2 * k + 1] & 0xF) << 4)).astype(np.uint8)
        q = idx.reshape(M, nb, 8, 2, 16)
        b[..., 8:136] = ((q[:, :, :, 0, :] & 0xF) | ((q[:, :, :, 1, :] & 0xF) << 4)).reshape(M, nb, 128)
        return b.reshape(M, nb * bpb)
    raise ValueError(t)


def dequant_from_fields(t: str, f: dict) -> np.ndarray:
    """float32 reconstruction following the ggml-quants.c expression order."""
    idx = f["idx"]
    M, N = idx.shape
    h = lambda u: u.view(np.float16).astype(np.float32)
    coef = idx_to_coef(t, idx).astype(np.float32)
    if t == "Q8_0":
        d = h(f["sup"]["d"])                                   # (M, nb)
        return (coef.reshape(M, -1, 32) * d[..., None]).reshape(M, N)
    if t in ("Q4_K", "Q5_K"):
        d = h(f["sup"]["d"])[..., None]
        mn = h(f["sup"]["dmin"])[..., None]
        d1 = d * f["sub"]["sc"].astype(np.float32)             # float d * sc
        m1 = mn * f["sub"]["m"].astype(np.float32)
        q = coef.reshape(M, -1, 8, 32)
        return (d1[..., None] * q - m1[..., None]).reshape(M, N)
    if t == "Q6_K":
        d = h(f["sup"]["d"])[..., None]
        sc = f["sub"]["sc"].astype(np.float32)
        q = coef.reshape(M, -1, 16, 16)
        return ((d * sc)[..., None] * q).reshape(M, N)
    if t == "IQ4_XS":
        d = h(f["sup"]["d"])[..., None]
        dl = d * (f["sub"]["ls"].astype(np.float32) - 32)
        q = coef.reshape(M, -1, 8, 32)
        return (dl[..., None] * q).reshape(M, N)
    raise ValueError(t)
