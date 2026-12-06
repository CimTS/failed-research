"""T2 screening model: modelled RDNA4 instruction counts per row-cell (decode, 1 activation vector).

This is an instruction-COUNT model, not a timing model: the RDNA4 ISA guide
(7 Apr 2025) states no per-instruction rates or latencies. It ignores latency,
occupancy, LDS bank conflicts, global-memory traffic, and the float epilogue
(scale application), which are counted separately or excluded for every
candidate alike. Two parameter sets bracket the representation costs.

B1: llama.cpp MMVQ at 7258196b, as compiled for RDNA4 (ggml_cuda_dp4a ->
__builtin_amdgcn_sudot4 -> V_DOT4_I32_IU8). Counts are per 32 weights
(Q6_K: per 32 weights = two 16-weight sub-blocks) from the source expressions:
  Q8_0   8 dot4
  Q4_K   8 dot4 (codes) + 8 dot4 (activation sum vs 0x01010101) + unpack 12
  Q5_K   8 + 8 dot4 + unpack 40 (low nibble 1.5, high bit 2.5, or 1 per 4 codes)
  Q6_K   8 + 8 dot4 (offset vs 0xE0E0E0E0) + unpack 40
  IQ4_XS 8 dot4 + get_int_from_table_16 15 per 8 codes = 60
Source-to-ISA mapping is uncertain (the compiler may fuse shift/and/or into
v_bfe/v_and_or/v_lshl_or): B1 is reported as [0.7x, 1.0x] of these counts.
B1plus: hypothetical baseline that reads an exact shared integer activation sum
T per cell instead of recomputing it in every row (removes the 8 sum dot4s,
adds 8 dot4 per tile-cell amortized over Mt rows). B1plus is NOT an existing
implementation; it is reported so that savings from the trivial whole-cell
shared sum are not credited to structural reuse.
"""

B1_SOURCE = {"Q8_0": {"dot": 8, "sumdot": 0, "unpack": 0},
             "Q4_K": {"dot": 8, "sumdot": 8, "unpack": 12},
             "Q5_K": {"dot": 8, "sumdot": 8, "unpack": 40},
             "Q6_K": {"dot": 8, "sumdot": 8, "unpack": 40},
             "IQ4_XS": {"dot": 8, "sumdot": 0, "unpack": 60}}

PARAMS = {
    # loads: LDS reads of shared values / gathered activations per value
    # unpack: index/coefficient field extraction per field
    # add: plain integer adds (optimistic: v_add3 merges two)
    # store: LDS write of a shared node, per node (amortized over Mt)
    "optimistic": {"load": 0.25, "unpack": 0.25, "add": 0.5, "mad": 1.0, "store": 0.25},
    "realistic": {"load": 1.0, "unpack": 1.0, "add": 1.0, "mad": 1.0, "store": 1.0},
}


def b1(fmt, B=32, scale=1.0):
    s = B1_SOURCE[fmt]
    return (s["dot"] + s["sumdot"] + s["unpack"]) * scale * B / 32


def b1plus(fmt, Mt, B=32):
    s = B1_SOURCE[fmt]
    return (s["dot"] + s["unpack"]) * B / 32 + (s["sumdot"] * B / 32) / Mt + (1 if s["sumdot"] else 0)


def b2_lut(fmt, B=32, p="realistic", g=4):
    """Activation-LUT (T-MAC-style bit planes of the exact decoded integer
    coefficient, group size g): per row-cell b*B/g table reads + as many adds,
    plus one index extraction per read. Table build (per activation group,
    2^g entries) amortized over all rows of the tile is ~0 and ignored (favours B2).
    Planes b: Q4_K 4, Q5_K 5, Q6_K 6 (signed), Q8_0 8, IQ4_XS 8 (decoded int8)."""
    planes = {"Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_0": 8, "IQ4_XS": 8}[fmt]
    q = PARAMS[p]
    reads = planes * B / g
    return reads * (q["load"] + q["unpack"]) + reads * q["add"]


def rep_cost(p, *, shared_adds, shared_nodes, Mt, loads, unpacks, adds, mads, shared_mads=0):
    """All inputs are TILE totals (Mt rows, one cell); returns instructions per row-cell."""
    q = PARAMS[p]
    tile = (shared_adds * q["add"] + shared_mads * q["mad"] + shared_nodes * q["store"]
            + loads * q["load"] + unpacks * q["unpack"] + adds * q["add"] + mads * q["mad"])
    return tile / Mt
