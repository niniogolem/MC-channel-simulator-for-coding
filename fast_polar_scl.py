r"""Self-contained Numba-compiled Fast-SSCL + Adaptive SCL (ASCL) Polar decoder.

Designed for 100% compatibility with NVIDIA Sionna 1.x Polar codes:
- Natural-order polar transform G_N = F^{\otimes n} (no bit-reversal permutation).
- Sionna APP LLR convention ln(P(b=1|y) / P(b=0|y)) negated at the decoder boundary
  to Arikan convention ln(P(b=0|y) / P(b=1|y)) where positive LLR favors bit 0.
- Exact 3GPP TS 38.212 CRC polynomials (CRC24A, CRC24B, CRC24C, CRC16, CRC11, CRC6)
  matching ``sionna.phy.fec.crc.CRCEncoder`` bit order and remainder convention.
- Offline recursive tree pruning into Rate-0, Rate-1, REP, and SPC constituent nodes
  compiled into a flat iterative instruction tape for zero-recursion ``@njit`` execution.
- Thread-safe multi-core batch execution via ``numba.prange`` with strictly per-frame
  stack/scratchpad allocations.
"""

from __future__ import annotations

import numpy as np

try:
    import numba
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - graceful fallback when Numba is absent
    numba = None
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def _decorator(fn):
            return fn
        return _decorator

    def prange(*args):
        return range(*args)


# =====================================================================
# 1. CONSTANTS: 3GPP 5G NR CRC POLYNOMIALS & INSTRUCTION TAPE OPCODES
# =====================================================================

# Mapping: crc_degree -> (crc_length_bits, generator_poly_without_msb)
# Matches sionna.phy.fec.crc.CRCEncoder (3GPP TS 38.212 Section 5.1) bit-for-bit.
CRC_POLYNOMIALS: dict[str, tuple[int, int]] = {
    "CRC24A": (24, 0x864CFB),  # x^24 + x^23 + x^18 + x^17 + x^14 + x^11 + x^10 + x^7 + x^6 + x^5 + x^4 + x^3 + x + 1
    "CRC24B": (24, 0x800063),  # x^24 + x^23 + x^6 + x^5 + x + 1
    "CRC24C": (24, 0xB2B117),  # x^24 + x^23 + x^21 + x^20 + x^17 + x^15 + x^13 + x^12 + x^8 + x^4 + x^2 + x + 1
    "CRC16":  (16, 0x1021),    # x^16 + x^12 + x^5 + 1
    "CRC11":  (11, 0x621),     # x^11 + x^10 + x^9 + x^5 + 1
    "CRC6":   (6,  0x21),      # x^6 + x^5 + 1
}

# Flattened instruction-tape opcodes
OP_F = np.int32(0)
OP_G = np.int32(1)
OP_COMBINE = np.int32(2)
OP_RATE0 = np.int32(3)
OP_RATE1 = np.int32(4)
OP_REP = np.int32(5)
OP_SPC = np.int32(6)

NODE_RATE0 = 0
NODE_RATE1 = 1
NODE_REP = 2
NODE_SPC = 3
NODE_GENERIC = 4


# =====================================================================
# 2. OFFLINE TREE PRUNER (PURE PYTHON, RUNS ONCE PER CODE IN __INIT__)
# =====================================================================

def _classify_node(is_frozen: np.ndarray, offset: int, length: int) -> int:
    """Classify a Polar subtree into Rate-0, Rate-1, REP, SPC (len >= 4), or Generic."""
    sub = is_frozen[offset:offset + length]
    num_frozen = int(np.count_nonzero(sub))
    if num_frozen == length:
        return NODE_RATE0
    if num_frozen == 0:
        return NODE_RATE1
    if length >= 2 and num_frozen == length - 1 and not bool(sub[length - 1]):
        return NODE_REP
    if length >= 4 and num_frozen == 1 and bool(sub[0]):
        return NODE_SPC
    return NODE_GENERIC


def build_polar_instruction_tape(
    n_len: int, frozen_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Prune the polarization tree offline and flatten it into contiguous int32 arrays.

    Returns:
        (op_code, stage, offset, length, side, node_stats)
    """
    n_len = int(n_len)
    if n_len < 2 or (n_len & (n_len - 1)) != 0:
        raise ValueError(f"N ({n_len}) must be a power of 2 >= 2.")

    frozen_arr = np.asarray(frozen_pos, dtype=np.int64).ravel()
    if frozen_arr.size > n_len:
        raise ValueError(f"frozen_pos length ({frozen_arr.size}) exceeds N ({n_len}).")
    if frozen_arr.size > 0 and (np.min(frozen_arr) < 0 or np.max(frozen_arr) >= n_len):
        raise ValueError(f"frozen_pos indices must lie in [0, {n_len - 1}].")

    is_frozen = np.zeros(n_len, dtype=np.bool_)
    is_frozen[frozen_arr] = True

    ops: list[int] = []
    stages: list[int] = []
    offsets: list[int] = []
    lengths: list[int] = []
    sides: list[int] = []
    stats = {"rate0": 0, "rate1": 0, "rep": 0, "spc": 0, "generic": 0}

    n_stages = n_len.bit_length() - 1

    def _emit(op: int, st: int, off: int, ln: int, sd: int) -> None:
        ops.append(int(op))
        stages.append(int(st))
        offsets.append(int(off))
        lengths.append(int(ln))
        sides.append(int(sd))

    def _traverse(st: int, off: int, sd: int) -> None:
        ln = 1 << st
        ntype = _classify_node(is_frozen, off, ln)
        if ntype == NODE_RATE0:
            stats["rate0"] += 1
            _emit(OP_RATE0, st, off, ln, sd)
        elif ntype == NODE_RATE1:
            stats["rate1"] += 1
            _emit(OP_RATE1, st, off, ln, sd)
        elif ntype == NODE_REP:
            stats["rep"] += 1
            _emit(OP_REP, st, off, ln, sd)
        elif ntype == NODE_SPC:
            stats["spc"] += 1
            _emit(OP_SPC, st, off, ln, sd)
        else:
            stats["generic"] += 1
            half = ln >> 1
            _emit(OP_F, st, off, ln, sd)
            _traverse(st - 1, off, 0)
            _emit(OP_G, st, off, ln, sd)
            _traverse(st - 1, off + half, 1)
            _emit(OP_COMBINE, st, off, ln, sd)

    _traverse(n_stages, 0, 0)

    return (
        np.asarray(ops, dtype=np.int32),
        np.asarray(stages, dtype=np.int32),
        np.asarray(offsets, dtype=np.int32),
        np.asarray(lengths, dtype=np.int32),
        np.asarray(sides, dtype=np.int32),
        stats,
    )


# =====================================================================
# 3. NUMBA JIT PRIMITIVES (ZERO RECURSION, ZERO SHARED WRITES)
# =====================================================================

@njit(inline="always", cache=True)
def _check_crc_1d(bits: np.ndarray, total_len: int, crc_len: int, poly_low: np.uint32) -> bool:
    """Bit-exact MSB-first 3GPP CRC verification matching Sionna CRCEncoder.

    Feeds all ``total_len`` bits (payload followed by appended CRC remainder) through a
    ``crc_len``-bit LFSR shift register. Whenever the shifted-out MSB is 1, XORing with
    ``poly_low`` (the generator polynomial P(x) without its leading x^crc_len term) reduces
    modulo P(x). The frame is valid iff the final remainder C(x) mod P(x) equals 0.
    """
    reg = np.uint32(0)
    msb_mask = np.uint32(1) << np.uint32(crc_len - 1)
    rem_mask = (np.uint32(1) << np.uint32(crc_len)) - np.uint32(1)
    for i in range(total_len):
        top = (reg & msb_mask) != np.uint32(0)
        reg = ((reg << np.uint32(1)) | np.uint32(bits[i] & np.uint8(1))) & rem_mask
        if top:
            reg ^= poly_low
    return reg == np.uint32(0)


@njit(cache=True)
def _check_crc_batch_kernel(
    bits_batch: np.ndarray, crc_len: int, poly_low: np.uint32
) -> np.ndarray:
    """Verify a batch of CRC-protected bit sequences [batch, K] -> bool [batch]."""
    batch_size = bits_batch.shape[0]
    total_len = bits_batch.shape[1]
    out = np.empty(batch_size, dtype=np.bool_)
    for i in range(batch_size):
        out[i] = _check_crc_1d(bits_batch[i], total_len, crc_len, poly_low)
    return out


@njit(inline="always", cache=True)
def _inverse_polar_extract_info(
    beta_root: np.ndarray,
    beta_offset: int,
    n_len: int,
    info_pos: np.ndarray,
    u_tmp: np.ndarray,
    out_info: np.ndarray,
) -> None:
    r"""Recover u = x * G_N (mod 2) in-place and gather ``info_pos``.

    Because Arikan's kernel F = [[1, 0], [1, 1]] satisfies F^2 = I over GF(2), the
    transform G_N = F^{\otimes n} is self-inverse (G_N^{-1} = G_N). Therefore we never
    need to track or clone a separate ``u_hat`` array during list splitting: applying one
    final O(N log N) butterfly XOR to the surviving root codeword ``beta[root]`` recovers
    the exact stage-0 vector ``u`` (with 0 at every frozen position).
    """
    for i in range(n_len):
        u_tmp[i] = beta_root[beta_offset + i]

    stride = 1
    while stride < n_len:
        step = stride << 1
        for base in range(0, n_len, step):
            for i in range(stride):
                u_tmp[base + i] ^= u_tmp[base + stride + i]
        stride = step

    k_total = info_pos.shape[0]
    for j in range(k_total):
        out_info[j] = u_tmp[info_pos[j]]


# Precomputed L1-cache lookup table for the Jacobi box-plus correction ln(1 + exp(-x)) on x in [0, 16].
# Linear interpolation over 512 intervals (dx = 1/32) yields max absolute error < 3e-5 (< 1e-4 dB)
# while avoiding transcendental exp/log1p calls in the inner OP_F loop.
_JACOBI_LUT_MAX = np.float32(16.0)
_JACOBI_LUT_SCALE = np.float32(32.0)
_JACOBI_LUT_SIZE = 512
_JACOBI_LUT = np.log1p(
    np.exp(-np.linspace(0.0, 16.0, _JACOBI_LUT_SIZE + 1, dtype=np.float64))
).astype(np.float32)


@njit(inline="always", cache=True)
def _jacobi_corr(x: np.float32) -> np.float32:
    """Fast L1-cache piecewise-linear lookup for ln(1 + exp(-x)) with x >= 0."""
    if x >= _JACOBI_LUT_MAX:
        return np.float32(0.0)
    scaled = x * _JACOBI_LUT_SCALE
    idx = int(scaled)
    if idx >= _JACOBI_LUT_SIZE:
        return np.float32(0.0)
    frac = scaled - np.float32(idx)
    return _JACOBI_LUT[idx] + frac * (_JACOBI_LUT[idx + 1] - _JACOBI_LUT[idx])


@njit(inline="always", cache=True)
def _boxplus_f(a: np.float32, b: np.float32) -> np.float32:
    """Exact log-domain box-plus f(a, b) with Jacobi correction (no min-sum overestimation)."""
    abs_a = -a if a < np.float32(0.0) else a
    abs_b = -b if b < np.float32(0.0) else b
    m = abs_a if abs_a < abs_b else abs_b
    res = -m if ((a < np.float32(0.0)) != (b < np.float32(0.0))) else m
    s = a + b
    abs_s = -s if s < np.float32(0.0) else s
    d = a - b
    abs_d = -d if d < np.float32(0.0) else d
    return res + _jacobi_corr(abs_s) - _jacobi_corr(abs_d)


@njit(inline="always", cache=True)
def _sanitize_arikan_llr(llr_sionna_val: np.float32, max_llr: np.float32) -> np.float32:
    """Negate Sionna LLR to Arikan convention and clamp NaN/±inf/extreme magnitudes."""
    if llr_sionna_val != llr_sionna_val:
        return np.float32(0.0)
    v = -llr_sionna_val
    if v > max_llr:
        return max_llr
    if v < -max_llr:
        return -max_llr
    return v


@njit(inline="always", cache=True)
def _find_least_reliable(
    llr_row: np.ndarray,
    src_offset: int,
    length: int,
    k_pick: int,
    out_idx: np.ndarray,
    out_abs: np.ndarray,
) -> None:
    """Find the k_pick smallest |llr| indices in [src_offset, src_offset + length)."""
    filled = 0
    for pos in range(length):
        v = llr_row[src_offset + pos]
        if v != v:
            av = np.float32(0.0)
        else:
            av = -v if v < np.float32(0.0) else v
        if filled < k_pick:
            ins = filled
            while ins > 0 and av < out_abs[ins - 1]:
                out_abs[ins] = out_abs[ins - 1]
                out_idx[ins] = out_idx[ins - 1]
                ins -= 1
            out_abs[ins] = av
            out_idx[ins] = np.int32(pos)
            filled += 1
        elif av < out_abs[k_pick - 1]:
            ins = k_pick - 1
            while ins > 0 and av < out_abs[ins - 1]:
                out_abs[ins] = out_abs[ins - 1]
                out_idx[ins] = out_idx[ins - 1]
                ins -= 1
            out_abs[ins] = av
            out_idx[ins] = np.int32(pos)


@njit(inline="always", cache=True)
def _select_top_candidates(
    cand_pm: np.ndarray,
    num_cand: int,
    list_size: int,
    order: np.ndarray,
    keep: np.ndarray,
) -> int:
    """Mark the min(list_size, num_cand) lowest-PM candidates in keep[0..num_cand-1]."""
    if num_cand <= list_size:
        for c in range(num_cand):
            keep[c] = np.uint8(1)
        return num_cand

    for c in range(num_cand):
        order[c] = np.int32(c)
        keep[c] = np.uint8(0)

    # Insertion sort over <= 2*L elements (L <= 32 -> <= 64 elements in L1 cache);
    # NaN metrics are explicitly ordered after all finite values so they cannot block sorting.
    for i in range(1, num_cand):
        key_idx = order[i]
        key_pm = cand_pm[key_idx]
        key_is_valid = key_pm == key_pm
        j = i - 1
        while j >= 0:
            cur_pm = cand_pm[order[j]]
            if (cur_pm != cur_pm and key_is_valid) or (cur_pm > key_pm):
                order[j + 1] = order[j]
                j -= 1
            else:
                break
        order[j + 1] = key_idx

    for r in range(list_size):
        keep[order[r]] = np.uint8(1)
    return list_size


@njit(inline="always", cache=True)
def _build_free_slots(
    keep: np.ndarray,
    num_active: int,
    new_active: int,
    free_slots: np.ndarray,
) -> int:
    """Collect exactly n_clones free slots inside [0, new_active) for alias-free in-place cloning.

    Slot-conservation proof: let n_0, n_1, n_2 be the number of old paths in [0, num_active)
    with 0, 1, or 2 surviving children. Then n_0 + n_1 + n_2 = num_active and
    n_1 + 2*n_2 = new_active (with new_active = min(L, 2*num_active) >= num_active).
    Subtracting yields n_2 = n_0 + (new_active - num_active), which equals the exact count
    of dead slots in [0, num_active) plus fresh slots in [num_active, new_active). Thus
    keeping 1 child per surviving parent in-place and cloning the 2nd child into ``free_slots``
    never aliases an unread parent and leaves active paths compacted in [0, new_active).
    """
    n_free = 0
    for p in range(num_active):
        if keep[2 * p] == 0 and keep[2 * p + 1] == 0:
            free_slots[n_free] = np.int32(p)
            n_free += 1
    for s in range(num_active, new_active):
        free_slots[n_free] = np.int32(s)
        n_free += 1
    return n_free


@njit(inline="always", cache=True)
def _copy_path_state(
    llr: np.ndarray,
    beta: np.ndarray,
    src_p: int,
    dst_p: int,
    llr_len: int,
    beta_len: int,
) -> None:
    """Clone full LLR and beta scratchpad from path src_p to dst_p."""
    for i in range(llr_len):
        llr[dst_p, i] = llr[src_p, i]
    for i in range(beta_len):
        beta[dst_p, i] = beta[src_p, i]


# =====================================================================
# 4. PER-FRAME FAST-SSC (L = 1) AND FAST-SSCL (L > 1) KERNELS
# =====================================================================
# Compact flattened tree memory layout (100% L1/L2-cache resident per thread):
# - LLR tree (size 2*N float32 per path): depth-first traversal needs only ONE active
#   LLR vector of length 2^s per stage s in [0, n].
#     offset(s) = 2*N - (2 << s)   -> s=n: [0, N), s=n-1: [N, 3N/2), ..., s=0: [2N-2, 2N-1).
# - Partial-sum beta tree (size 3*N uint8 per path; 3*N - 2 used): each non-root stage s
#   stores TWO disjoint slices (side=0 left child, side=1 right child) so descending into
#   the right subtree never overwrites the left sibling's beta needed by OP_COMBINE.
#     offset(s, side) = 2*((1 << s) - 1) + side * (1 << s)
#     -> s=0: [0,2), s=1: [2,6), ..., s=n-1: [N-2, 2N-2), s=n (root, side=0): [2N-2, 3N-2).

@njit(cache=True)
def _decode_frame_fast_ssc(
    llr_sionna_frame: np.ndarray,
    n_len: int,
    op_code: np.ndarray,
    stage: np.ndarray,
    length: np.ndarray,
    side: np.ndarray,
    info_pos: np.ndarray,
    out_info: np.ndarray,
) -> None:
    """Single-path Fast-SSC (L = 1) decoder for one frame (thread-private scratchpads)."""
    llr_len = 2 * n_len
    beta_len = 3 * n_len
    llr = np.empty(llr_len, dtype=np.float32)
    beta = np.empty(beta_len, dtype=np.uint8)
    u_tmp = np.empty(n_len, dtype=np.uint8)

    # Convert Sionna LLR ln(P(1)/P(0)) -> Arikan LLR ln(P(0)/P(1)) with overflow/NaN guard.
    # Bound keeps N^2 * max_llr <= 1e36 < float32 max (3.4e38) so OP_G and PM cannot overflow.
    n_f32 = np.float32(n_len)
    max_llr = np.float32(1e36) / (n_f32 * n_f32)
    for i in range(n_len):
        llr[i] = _sanitize_arikan_llr(llr_sionna_frame[i], max_llr)

    n_ops = op_code.shape[0]
    for idx in range(n_ops):
        op = op_code[idx]
        st = stage[idx]
        ln = length[idx]
        sd = side[idx]

        if op == OP_F:
            half = ln >> 1
            p_llr = llr_len - (2 << st)
            c_llr = llr_len - (2 << (st - 1))
            for i in range(half):
                llr[c_llr + i] = _boxplus_f(llr[p_llr + i], llr[p_llr + half + i])

        elif op == OP_G:
            half = ln >> 1
            p_llr = llr_len - (2 << st)
            c_llr = llr_len - (2 << (st - 1))
            b_left = 2 * ((1 << (st - 1)) - 1)
            for i in range(half):
                a = llr[p_llr + i]
                b = llr[p_llr + half + i]
                if beta[b_left + i] == 0:
                    llr[c_llr + i] = b + a
                else:
                    llr[c_llr + i] = b - a

        elif op == OP_COMBINE:
            half = ln >> 1
            b_left = 2 * ((1 << (st - 1)) - 1)
            b_right = b_left + half
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            for i in range(half):
                br = beta[b_right + i]
                beta[b_dst + i] = beta[b_left + i] ^ br
                beta[b_dst + half + i] = br

        elif op == OP_RATE0:
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            for i in range(ln):
                beta[b_dst + i] = np.uint8(0)

        elif op == OP_RATE1:
            src = llr_len - (2 << st)
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            for i in range(ln):
                beta[b_dst + i] = np.uint8(1) if llr[src + i] < np.float32(0.0) else np.uint8(0)

        elif op == OP_REP:
            src = llr_len - (2 << st)
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            acc = np.float32(0.0)
            for i in range(ln):
                acc += llr[src + i]
            bit = np.uint8(1) if acc < np.float32(0.0) else np.uint8(0)
            for i in range(ln):
                beta[b_dst + i] = bit

        elif op == OP_SPC:
            src = llr_len - (2 << st)
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            parity = np.uint8(0)
            min_abs = np.float32(0.0)
            min_pos = 0
            for i in range(ln):
                v = llr[src + i]
                hd = np.uint8(1) if v < np.float32(0.0) else np.uint8(0)
                beta[b_dst + i] = hd
                parity ^= hd
                av = -v if v < np.float32(0.0) else v
                if i == 0 or av < min_abs:
                    min_abs = av
                    min_pos = i
            if parity != 0:
                beta[b_dst + min_pos] ^= np.uint8(1)

    _inverse_polar_extract_info(beta, 2 * n_len - 2, n_len, info_pos, u_tmp, out_info)


@njit(cache=True)
def _decode_frame_fast_sscl(
    llr_sionna_frame: np.ndarray,
    n_len: int,
    list_size: int,
    op_code: np.ndarray,
    stage: np.ndarray,
    length: np.ndarray,
    side: np.ndarray,
    info_pos: np.ndarray,
    use_crc: bool,
    crc_len: int,
    crc_poly_low: np.uint32,
    out_info: np.ndarray,
) -> None:
    """Multi-path Fast-SSCL (Hashemi et al., 2017) decoder for one frame."""
    llr_len = 2 * n_len
    beta_len = 3 * n_len
    k_total = info_pos.shape[0]
    max_cand = 2 * list_size
    max_pick = list_size + 1

    # All scratchpads allocated strictly inside per-frame worker (100% thread-safe)
    llr = np.empty((list_size, llr_len), dtype=np.float32)
    beta = np.empty((list_size, beta_len), dtype=np.uint8)
    pm = np.zeros(list_size, dtype=np.float32)

    cand_pm = np.empty(max_cand, dtype=np.float32)
    order = np.empty(max_cand, dtype=np.int32)
    keep = np.empty(max_cand, dtype=np.uint8)
    free_slots = np.empty(list_size, dtype=np.int32)

    node_idx = np.empty((list_size, max_pick), dtype=np.int32)
    node_abs = np.empty((list_size, max_pick), dtype=np.float32)
    flipped_i0 = np.empty(list_size, dtype=np.uint8)

    u_tmp = np.empty(n_len, dtype=np.uint8)
    cand_info = np.empty(k_total, dtype=np.uint8)

    # Load sanitized negated Sionna LLRs into path 0 root (N^2 * max_llr <= 1e36 < float32 max).
    n_f32 = np.float32(n_len)
    max_llr = np.float32(1e36) / (n_f32 * n_f32)
    for i in range(n_len):
        llr[0, i] = _sanitize_arikan_llr(llr_sionna_frame[i], max_llr)
    pm[0] = np.float32(0.0)
    num_active = 1

    n_ops = op_code.shape[0]
    for idx in range(n_ops):
        op = op_code[idx]
        st = stage[idx]
        ln = length[idx]
        sd = side[idx]

        if op == OP_F:
            half = ln >> 1
            p_llr = llr_len - (2 << st)
            c_llr = llr_len - (2 << (st - 1))
            for p in range(num_active):
                for i in range(half):
                    llr[p, c_llr + i] = _boxplus_f(llr[p, p_llr + i], llr[p, p_llr + half + i])

        elif op == OP_G:
            half = ln >> 1
            p_llr = llr_len - (2 << st)
            c_llr = llr_len - (2 << (st - 1))
            b_left = 2 * ((1 << (st - 1)) - 1)
            for p in range(num_active):
                for i in range(half):
                    a = llr[p, p_llr + i]
                    b = llr[p, p_llr + half + i]
                    if beta[p, b_left + i] == 0:
                        llr[p, c_llr + i] = b + a
                    else:
                        llr[p, c_llr + i] = b - a

        elif op == OP_COMBINE:
            half = ln >> 1
            b_left = 2 * ((1 << (st - 1)) - 1)
            b_right = b_left + half
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            for p in range(num_active):
                for i in range(half):
                    br = beta[p, b_right + i]
                    beta[p, b_dst + i] = beta[p, b_left + i] ^ br
                    beta[p, b_dst + half + i] = br

        elif op == OP_RATE0:
            # Exact log-domain PM identity: sum_leaves ln(1 + e^{-(1-2u)a_leaf}) == sum_i ln(1 + e^{-a_i}).
            src = llr_len - (2 << st)
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            for p in range(num_active):
                pen = np.float32(0.0)
                for i in range(ln):
                    beta[p, b_dst + i] = np.uint8(0)
                    v = llr[p, src + i]
                    if v < np.float32(0.0):
                        av = -v
                        pen += av + _jacobi_corr(av)
                    else:
                        pen += _jacobi_corr(v)
                pm[p] += pen

        elif op == OP_REP:
            src = llr_len - (2 << st)
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            for p in range(num_active):
                pen0 = np.float32(0.0)
                pen1 = np.float32(0.0)
                for i in range(ln):
                    v = llr[p, src + i]
                    if v < np.float32(0.0):
                        av = -v
                        base = _jacobi_corr(av)
                        pen0 += av + base
                        pen1 += base
                    else:
                        base = _jacobi_corr(v)
                        pen0 += base
                        pen1 += v + base
                cand_pm[2 * p] = pm[p] + pen0
                cand_pm[2 * p + 1] = pm[p] + pen1

            new_active = _select_top_candidates(cand_pm, 2 * num_active, list_size, order, keep)
            _build_free_slots(keep, num_active, new_active, free_slots)
            free_ptr = 0

            for p in range(num_active):
                k0 = keep[2 * p]
                k1 = keep[2 * p + 1]
                if k0 != 0 and k1 != 0:
                    s = free_slots[free_ptr]
                    free_ptr += 1
                    _copy_path_state(llr, beta, p, s, llr_len, beta_len)
                    for i in range(ln):
                        beta[p, b_dst + i] = np.uint8(0)
                        beta[s, b_dst + i] = np.uint8(1)
                    pm[p] = cand_pm[2 * p]
                    pm[s] = cand_pm[2 * p + 1]
                elif k0 != 0:
                    for i in range(ln):
                        beta[p, b_dst + i] = np.uint8(0)
                    pm[p] = cand_pm[2 * p]
                elif k1 != 0:
                    for i in range(ln):
                        beta[p, b_dst + i] = np.uint8(1)
                    pm[p] = cand_pm[2 * p + 1]

            num_active = new_active

        elif op == OP_RATE1:
            # Hashemi et al. (2017) Theorem 1: sequentially splitting only the min(L - 1, ln)
            # least-reliable bits (pruning to top L at each split) is mathematically identical
            # to bit-by-bit SCL over all 2^ln candidates, since flipping any bit ranked >= L-1
            # yields a PM >= all L surviving candidates.
            src = llr_len - (2 << st)
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            k_flips = (list_size - 1) if (list_size - 1) < ln else ln

            for p in range(num_active):
                base_pen = np.float32(0.0)
                for i in range(ln):
                    v = llr[p, src + i]
                    if v < np.float32(0.0):
                        beta[p, b_dst + i] = np.uint8(1)
                        base_pen += _jacobi_corr(-v)
                    else:
                        beta[p, b_dst + i] = np.uint8(0)
                        base_pen += _jacobi_corr(v)
                pm[p] += base_pen
                if k_flips > 0:
                    _find_least_reliable(llr[p], src, ln, k_flips, node_idx[p], node_abs[p])

            for t in range(k_flips):
                for p in range(num_active):
                    cand_pm[2 * p] = pm[p]
                    cand_pm[2 * p + 1] = pm[p] + node_abs[p, t]

                new_active = _select_top_candidates(cand_pm, 2 * num_active, list_size, order, keep)
                _build_free_slots(keep, num_active, new_active, free_slots)
                free_ptr = 0

                for p in range(num_active):
                    k0 = keep[2 * p]
                    k1 = keep[2 * p + 1]
                    if k0 != 0 and k1 != 0:
                        s = free_slots[free_ptr]
                        free_ptr += 1
                        _copy_path_state(llr, beta, p, s, llr_len, beta_len)
                        for q in range(t + 1, k_flips):
                            node_idx[s, q] = node_idx[p, q]
                            node_abs[s, q] = node_abs[p, q]
                        beta[s, b_dst + node_idx[p, t]] ^= np.uint8(1)
                        pm[p] = cand_pm[2 * p]
                        pm[s] = cand_pm[2 * p + 1]
                    elif k1 != 0:
                        beta[p, b_dst + node_idx[p, t]] ^= np.uint8(1)
                        pm[p] = cand_pm[2 * p + 1]
                    elif k0 != 0:
                        pm[p] = cand_pm[2 * p]

                num_active = new_active

        elif op == OP_SPC:
            # Single Parity Check (u_0 = 0, u_1..u_{ln-1} info): over G_M = F^{\otimes s},
            # row 0 has odd weight (1) while all other rows have even weight (2^popcount >= 2),
            # so u_0 = 0 iff the node codeword beta has even parity (XOR_j beta_j == 0).
            # We first enforce even parity by flipping the least-reliable bit i_0 if needed,
            # then branch over the next min(L, ln - 1) least-reliable bits i_t. Every child
            # flip toggles BOTH i_t and i_0 to preserve even parity: if i_0 was already flipped
            # (flipped_i0 == 1), toggling it back refunds its |llr[i_0]| penalty (delta = |a_t| - |a_0|);
            # otherwise it adds both penalties (delta = |a_t| + |a_0|).
            src = llr_len - (2 << st)
            b_dst = 2 * ((1 << st) - 1) + sd * ln
            k_branch = list_size if list_size < (ln - 1) else (ln - 1)
            k_pick = 1 + k_branch

            for p in range(num_active):
                parity = np.uint8(0)
                base_pen = np.float32(0.0)
                for i in range(ln):
                    v = llr[p, src + i]
                    if v < np.float32(0.0):
                        hd = np.uint8(1)
                        base_pen += _jacobi_corr(-v)
                    else:
                        hd = np.uint8(0)
                        base_pen += _jacobi_corr(v)
                    beta[p, b_dst + i] = hd
                    parity ^= hd
                pm[p] += base_pen
                _find_least_reliable(llr[p], src, ln, k_pick, node_idx[p], node_abs[p])
                if parity != 0:
                    i0 = node_idx[p, 0]
                    beta[p, b_dst + i0] ^= np.uint8(1)
                    pm[p] += node_abs[p, 0]
                    flipped_i0[p] = np.uint8(1)
                else:
                    flipped_i0[p] = np.uint8(0)

            for t in range(1, k_pick):
                for p in range(num_active):
                    cand_pm[2 * p] = pm[p]
                    if flipped_i0[p] == 0:
                        delta = node_abs[p, t] + node_abs[p, 0]
                    else:
                        delta = node_abs[p, t] - node_abs[p, 0]
                    cand_pm[2 * p + 1] = pm[p] + delta

                new_active = _select_top_candidates(cand_pm, 2 * num_active, list_size, order, keep)
                _build_free_slots(keep, num_active, new_active, free_slots)
                free_ptr = 0

                for p in range(num_active):
                    k0 = keep[2 * p]
                    k1 = keep[2 * p + 1]
                    i0 = node_idx[p, 0]
                    it = node_idx[p, t]
                    if k0 != 0 and k1 != 0:
                        s = free_slots[free_ptr]
                        free_ptr += 1
                        _copy_path_state(llr, beta, p, s, llr_len, beta_len)
                        node_idx[s, 0] = i0
                        node_abs[s, 0] = node_abs[p, 0]
                        for q in range(t + 1, k_pick):
                            node_idx[s, q] = node_idx[p, q]
                            node_abs[s, q] = node_abs[p, q]
                        beta[s, b_dst + it] ^= np.uint8(1)
                        beta[s, b_dst + i0] ^= np.uint8(1)
                        flipped_i0[s] = np.uint8(1) - flipped_i0[p]
                        pm[p] = cand_pm[2 * p]
                        pm[s] = cand_pm[2 * p + 1]
                    elif k1 != 0:
                        beta[p, b_dst + it] ^= np.uint8(1)
                        beta[p, b_dst + i0] ^= np.uint8(1)
                        flipped_i0[p] = np.uint8(1) - flipped_i0[p]
                        pm[p] = cand_pm[2 * p + 1]
                    elif k0 != 0:
                        pm[p] = cand_pm[2 * p]

                num_active = new_active

    # Sort surviving paths by ascending PM (smallest PM = most likely codeword; NaN last)
    for p in range(num_active):
        order[p] = np.int32(p)
    for i in range(1, num_active):
        key_idx = order[i]
        key_pm = pm[key_idx]
        key_is_valid = key_pm == key_pm
        j = i - 1
        while j >= 0:
            cur_pm = pm[order[j]]
            if (cur_pm != cur_pm and key_is_valid) or (cur_pm > key_pm):
                order[j + 1] = order[j]
                j -= 1
            else:
                break
        order[j + 1] = key_idx

    root_offset = 2 * n_len - 2
    if use_crc:
        # Pick the lowest-PM path passing CRC; fall back to lowest-PM path if none pass
        best_p = order[0]
        found = False
        for r in range(num_active):
            p = order[r]
            _inverse_polar_extract_info(beta[p], root_offset, n_len, info_pos, u_tmp, cand_info)
            if _check_crc_1d(cand_info, k_total, crc_len, crc_poly_low):
                for j in range(k_total):
                    out_info[j] = cand_info[j]
                found = True
                break
        if not found:
            _inverse_polar_extract_info(beta[best_p], root_offset, n_len, info_pos, u_tmp, out_info)
    else:
        best_p = order[0]
        _inverse_polar_extract_info(beta[best_p], root_offset, n_len, info_pos, u_tmp, out_info)


# =====================================================================
# 5. PARALLEL BATCH KERNEL (PRANGE OVER FRAMES)
# =====================================================================

@njit(parallel=True, cache=True)
def _decode_batch_kernel(
    llr_sionna_batch: np.ndarray,
    n_len: int,
    list_size: int,
    op_code: np.ndarray,
    stage: np.ndarray,
    length: np.ndarray,
    side: np.ndarray,
    info_pos: np.ndarray,
    use_crc: bool,
    crc_len: int,
    crc_poly_low: np.uint32,
    use_ascl: bool,
    out_k: int,
) -> np.ndarray:
    """Decode [batch_size, N] Sionna LLRs in parallel across CPU cores."""
    batch_size = llr_sionna_batch.shape[0]
    k_total = info_pos.shape[0]
    out = np.empty((batch_size, out_k), dtype=np.uint8)

    for frame_idx in prange(batch_size):
        frame_info = np.empty(k_total, dtype=np.uint8)
        if list_size == 1:
            _decode_frame_fast_ssc(
                llr_sionna_batch[frame_idx],
                n_len,
                op_code,
                stage,
                length,
                side,
                info_pos,
                frame_info,
            )
        elif use_crc and use_ascl:
            # Adaptive SCL (ASCL): Fast-SSC first, escalate to Fast-SSCL only on CRC failure
            _decode_frame_fast_ssc(
                llr_sionna_batch[frame_idx],
                n_len,
                op_code,
                stage,
                length,
                side,
                info_pos,
                frame_info,
            )
            if not _check_crc_1d(frame_info, k_total, crc_len, crc_poly_low):
                _decode_frame_fast_sscl(
                    llr_sionna_batch[frame_idx],
                    n_len,
                    list_size,
                    op_code,
                    stage,
                    length,
                    side,
                    info_pos,
                    True,
                    crc_len,
                    crc_poly_low,
                    frame_info,
                )
        else:
            _decode_frame_fast_sscl(
                llr_sionna_batch[frame_idx],
                n_len,
                list_size,
                op_code,
                stage,
                length,
                side,
                info_pos,
                use_crc,
                crc_len,
                crc_poly_low,
                frame_info,
            )

        for j in range(out_k):
            out[frame_idx, j] = frame_info[j]

    return out


# =====================================================================
# 6. PUBLIC PYTHON API
# =====================================================================

def check_crc_batch(bits_batch: np.ndarray, crc_degree: str) -> np.ndarray:
    """Verify a 1D [K] or 2D [batch, K] array of CRC-encoded bits using the 3GPP polynomial."""
    if crc_degree not in CRC_POLYNOMIALS:
        raise ValueError(f"Unsupported crc_degree '{crc_degree}'. Expected one of {tuple(CRC_POLYNOMIALS)}.")
    crc_len, poly_low = CRC_POLYNOMIALS[crc_degree]
    arr = np.asarray(bits_batch, dtype=np.uint8)
    if arr.ndim not in (1, 2):
        raise ValueError(
            f"bits_batch must be 1D [K] or 2D [batch, K], got {arr.ndim}D array with shape {arr.shape}."
        )
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    if arr.shape[1] < crc_len:
        raise ValueError(
            f"bits_batch last dimension ({arr.shape[1]}) must be >= crc_len ({crc_len}) for {crc_degree}."
        )
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    res = _check_crc_batch_kernel(arr, crc_len, np.uint32(poly_low))
    return res[0] if is_1d else res


class FastPolarSCLDecoder:
    """Numba-compiled Fast-SSCL + Adaptive SCL (ASCL) Polar decoder compatible with Sionna.

    Parameters
    ----------
    frozen_pos : array-like of int
        1D indices of frozen bit positions in ``[0, N - 1]``.
    n : int
        Polar codeword length (power of 2, e.g. 32..8192).
    list_size : int, default 8
        SCL list size ``L`` (power of 2 >= 1). When ``L == 1``, invokes Fast-SSC directly.
    crc_degree : str or None, default None
        Optional 3GPP 5G NR CRC degree (``CRC24A``, ``CRC24B``, ``CRC24C``,
        ``CRC16``, ``CRC11``, ``CRC6``). When set, returns the first ``K - crc_len``
        payload bits (unless ``strip_crc=False``).
    use_ascl : bool, default True
        When ``crc_degree`` is provided and ``list_size > 1``, run Fast-SSC (``L=1``)
        first and invoke Fast-SSCL only if the CRC fails.
    strip_crc : bool, default True
        If True and ``crc_degree`` is set, return ``[batch, K - crc_len]`` payload bits;
        otherwise return all ``[batch, K]`` information+CRC bits.
    """

    def __init__(
        self,
        frozen_pos,
        n: int,
        list_size: int = 8,
        crc_degree: str | None = None,
        use_ascl: bool = True,
        strip_crc: bool = True,
    ) -> None:
        if not NUMBA_AVAILABLE:
            raise ImportError(
                "Numba is required for FastPolarSCLDecoder. Install it with `pip install numba` "
                "or switch the decoder backend to 'Sionna SCL (TF)'."
            )

        self.n = int(n)
        if self.n < 2 or (self.n & (self.n - 1)) != 0:
            raise ValueError(f"Codeword length N ({self.n}) must be a power of 2 >= 2.")

        self.list_size = int(list_size)
        if self.list_size < 1 or (self.list_size & (self.list_size - 1)) != 0:
            raise ValueError(f"list_size ({self.list_size}) must be a power of 2 >= 1.")

        self.frozen_pos = np.sort(np.asarray(frozen_pos, dtype=np.int64).ravel())
        if np.unique(self.frozen_pos).size != self.frozen_pos.size:
            raise ValueError("frozen_pos contains duplicate indices.")
        if self.frozen_pos.size > 0 and (self.frozen_pos[0] < 0 or self.frozen_pos[-1] >= self.n):
            raise ValueError(f"frozen_pos indices must lie in [0, {self.n - 1}].")

        is_frozen = np.zeros(self.n, dtype=np.bool_)
        is_frozen[self.frozen_pos] = True
        self.info_pos = np.flatnonzero(~is_frozen).astype(np.int32)
        self.k = int(self.info_pos.size)
        if self.k < 1:
            raise ValueError("At least one non-frozen information bit is required (K >= 1).")

        if crc_degree is not None:
            if crc_degree not in CRC_POLYNOMIALS:
                raise ValueError(
                    f"Unsupported crc_degree '{crc_degree}'. Expected one of {tuple(CRC_POLYNOMIALS)}."
                )
            self.crc_degree: str | None = crc_degree
            self.crc_len, poly_low = CRC_POLYNOMIALS[crc_degree]
            self.crc_poly_low = np.uint32(poly_low)
            self.use_crc = True
            if self.k <= self.crc_len:
                raise ValueError(f"K ({self.k}) must be strictly greater than CRC length ({self.crc_len}).")
            self.out_k = (self.k - self.crc_len) if strip_crc else self.k
        else:
            self.crc_degree = None
            self.crc_len = 0
            self.crc_poly_low = np.uint32(0)
            self.use_crc = False
            self.out_k = self.k

        self.use_ascl = bool(use_ascl and self.use_crc and self.list_size > 1)
        self.strip_crc = bool(strip_crc)

        # Offline tree pruning into flat iterative instruction tape
        (
            self._op_code,
            self._stage,
            self._offset,
            self._length,
            self._side,
            self.node_stats,
        ) = build_polar_instruction_tape(self.n, self.frozen_pos)

    def decode_batch(self, llr_sionna: np.ndarray) -> np.ndarray:
        """Decode a batch of Sionna-convention LLRs ``[batch, N]`` -> ``uint8 [batch, out_k]``."""
        arr = np.ascontiguousarray(llr_sionna, dtype=np.float32)
        squeeze_1d = arr.ndim == 1
        if squeeze_1d:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.n:
            raise ValueError(f"Expected LLR array of shape [batch, {self.n}], got {arr.shape}.")

        decoded = _decode_batch_kernel(
            arr,
            self.n,
            self.list_size,
            self._op_code,
            self._stage,
            self._length,
            self._side,
            self.info_pos,
            self.use_crc,
            self.crc_len,
            self.crc_poly_low,
            self.use_ascl,
            self.out_k,
        )
        return decoded[0] if squeeze_1d else decoded

    def __call__(self, llr_sionna: np.ndarray) -> np.ndarray:
        return self.decode_batch(llr_sionna)
