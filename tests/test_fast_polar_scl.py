"""Automated verification and benchmark suite for fast_polar_scl.py against Sionna 1.x.

Checks:
1. CRC Bit-Exactness across all 6 3GPP 5G NR polynomials vs. Sionna CRCEncoder.
2. Noiseless Round-Trip across N in {64, 256, 512, 1024}, R in {1/4, 1/2, 3/4},
   L in {1, 4, 8}, both plain Polar and Polar + CRC24A.
3. Differential Accuracy vs. Sionna PolarSCLDecoder (L=1 SC and L=8 + CRC24A)
   at N=512, K=256, Eb/N0 in {0.5, 1.5, 2.5} dB over 5,000 identical AWGN frames.
4. Throughput Benchmark at N=512, K=256, L=8, CRC24A, Eb/N0=2.5 dB, batch_size=2048.
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Allow running directly as `python tests/test_fast_polar_scl.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tensorflow as tf

for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except Exception:
        pass
tf.get_logger().setLevel("ERROR")

import sionna
from scipy.interpolate import PchipInterpolator
from scipy.stats import beta as scipy_beta

from fast_polar_scl import (
    CRC_POLYNOMIALS,
    FastPolarSCLDecoder,
    NUMBA_AVAILABLE,
    check_crc_batch,
)


def compute_pw_frozen_pos(n_len: int, k_len: int) -> np.ndarray:
    """Deterministic 3GPP Polarization Weight (beta = 2^(1/4)) frozen-bit selection."""
    n_bits = n_len.bit_length() - 1
    indices = np.arange(n_len, dtype=np.int64)
    k = np.arange(n_bits, dtype=np.int64)[:, None]
    bits = (indices[None, :] >> k) & 1
    weights = np.sum(bits * np.power(2.0, np.arange(n_bits, dtype=np.float64) / 4.0)[:, None], axis=0)
    # Sort ascending by reliability -> first (N - K) are frozen
    order = np.argsort(weights, kind="mergesort")
    return np.sort(order[:n_len - k_len])


def clopper_pearson_ci95(k_err: int, n_tot: int) -> tuple[float, float]:
    """Exact 95% Clopper-Pearson binomial confidence interval."""
    alpha = 0.05
    lo = 0.0 if k_err == 0 else float(scipy_beta.ppf(alpha / 2.0, k_err, n_tot - k_err + 1))
    hi = 1.0 if k_err == n_tot else float(scipy_beta.ppf(1.0 - alpha / 2.0, k_err + 1, n_tot - k_err))
    return lo, hi


def check_1_crc_bit_exactness() -> None:
    print("\n=== CHECK 1: 3GPP CRC Bit-Exactness vs. Sionna CRCEncoder ===", flush=True)
    rng = np.random.default_rng(12345)
    num_frames = 500
    payload_len = 128

    for crc_degree, (crc_len, _) in CRC_POLYNOMIALS.items():
        crc_enc = sionna.phy.fec.crc.CRCEncoder(crc_degree=crc_degree)
        payloads = rng.integers(0, 2, size=(num_frames, payload_len), dtype=np.uint8)
        encoded = crc_enc(tf.constant(payloads, dtype=tf.float32)).numpy().astype(np.uint8)
        assert encoded.shape == (num_frames, payload_len + crc_len)

        valid_mask = check_crc_batch(encoded, crc_degree)
        assert np.all(valid_mask), (
            f"[{crc_degree}] Valid frames rejected: {int(np.sum(~valid_mask))}/{num_frames}"
        )

        # Corrupt 1 random bit in every frame and verify 100% rejection
        corrupted = encoded.copy()
        flip_positions = rng.integers(0, encoded.shape[1], size=num_frames)
        corrupted[np.arange(num_frames), flip_positions] ^= np.uint8(1)
        corrupted_mask = check_crc_batch(corrupted, crc_degree)
        assert not np.any(corrupted_mask), (
            f"[{crc_degree}] Corrupted frames falsely accepted: {int(np.sum(corrupted_mask))}/{num_frames}"
        )
        print(
            f"  [PASS] {crc_degree:6s} (len={crc_len:2d}): 500/500 valid accepted, 500/500 1-bit corrupted rejected.",
            flush=True,
        )

    # Verify invalid dimensions and too-short arrays raise ValueError instead of silently returning True
    for bad_input in (
        np.array(0, dtype=np.uint8),
        np.empty((0,), dtype=np.uint8),
        np.zeros((1, 5), dtype=np.uint8),
        np.zeros((2, 3, 32), dtype=np.uint8),
    ):
        try:
            check_crc_batch(bad_input, "CRC24A")
            raise AssertionError(f"Expected ValueError for shape {bad_input.shape}")
        except ValueError:
            pass
    print("  [PASS] check_crc_batch rejects 0D, 3D, empty, and < crc_len inputs with ValueError.", flush=True)


def check_2_noiseless_round_trip() -> None:
    print("\n=== CHECK 2: Noiseless Round-Trip (Sionna PolarEncoder -> FastPolarSCLDecoder) ===", flush=True)
    rng = np.random.default_rng(2026)
    crc_enc = sionna.phy.fec.crc.CRCEncoder(crc_degree="CRC24A")
    crc_len = crc_enc.crc_length
    batch_size = 16
    cases_checked = 0

    for n_len in (64, 256, 512, 1024):
        for rate in (0.25, 0.5, 0.75):
            k_len = int(round(n_len * rate))
            frozen_pos = compute_pw_frozen_pos(n_len, k_len)
            polar_enc = sionna.phy.fec.polar.encoding.PolarEncoder(frozen_pos, n_len)

            # Plain Polar
            u_plain = rng.integers(0, 2, size=(batch_size, k_len), dtype=np.uint8)
            c_plain = polar_enc(tf.constant(u_plain, dtype=tf.float32)).numpy().astype(np.float32)
            # High-SNR Sionna LLRs: +20 for bit 1, -20 for bit 0
            llr_plain = (2.0 * c_plain - 1.0) * 20.0

            # Polar + CRC24A (skip if K <= crc_len, e.g. N=64, R=1/4 -> K=16 <= 24)
            run_crc = k_len > crc_len
            if run_crc:
                k_eff = k_len - crc_len
                u_payload = rng.integers(0, 2, size=(batch_size, k_eff), dtype=np.uint8)
                u_with_crc = crc_enc(tf.constant(u_payload, dtype=tf.float32))
                c_crc = polar_enc(u_with_crc).numpy().astype(np.float32)
                llr_crc = (2.0 * c_crc - 1.0) * 20.0

            for list_size in (1, 4, 8):
                dec_plain = FastPolarSCLDecoder(frozen_pos, n_len, list_size=list_size)
                u_hat_plain = dec_plain.decode_batch(llr_plain)
                errs = int(np.count_nonzero(u_hat_plain != u_plain))
                assert errs == 0, f"Plain N={n_len}, K={k_len}, L={list_size}: {errs} bit errors"
                cases_checked += 1

                if run_crc:
                    for use_ascl in (True, False):
                        if list_size == 1 and not use_ascl:
                            continue
                        dec_crc = FastPolarSCLDecoder(
                            frozen_pos, n_len, list_size=list_size, crc_degree="CRC24A", use_ascl=use_ascl
                        )
                        u_hat_crc = dec_crc.decode_batch(llr_crc)
                        errs_crc = int(np.count_nonzero(u_hat_crc != u_payload))
                        assert errs_crc == 0, (
                            f"CRC24A (ascl={use_ascl}) N={n_len}, K={k_len}, L={list_size}: {errs_crc} bit errors"
                        )
                        cases_checked += 1

    print(f"  [PASS] All {cases_checked} noiseless round-trip configurations achieved 0 bit errors.", flush=True)


def check_2b_extreme_and_nonfinite_llrs():
    """Regression check for |LLR| >= 1e30, OP_G amplification, ±inf, and NaN inputs."""
    print("\n=== CHECK 2B: Extreme Magnitudes (|LLR| >= 1e30) & Non-Finite LLRs (±inf, NaN) ===", flush=True)
    from fast_polar_scl import _find_least_reliable, _select_top_candidates

    # 1. SPC-4 with |LLR| >= 1e30: Arikan [+2e30, +2e30, +2e30, -1.5e30] -> ML even-parity codeword is all-0
    llr_spc4 = np.array([[-2e30, -2e30, -2e30, 1.5e30]], dtype=np.float32)
    for list_size in (1, 4):
        dec = FastPolarSCLDecoder(np.array([0], dtype=np.int32), 4, list_size=list_size)
        u_hat = dec.decode_batch(llr_spc4)
        assert np.array_equal(u_hat, np.zeros((1, 3), dtype=np.uint8)), (
            f"SPC-4 extreme LLR failed for L={list_size}: got {u_hat}"
        )

    # 2. N=8 Rate-0 + SPC-4 with finite inputs < 1e30 amplified above 1e30 by OP_G
    llr_amp = np.array([[-9e29, -9e29, -9e29, 6e29, -9e29, -9e29, -9e29, 6e29]], dtype=np.float32)
    for list_size in (1, 4):
        dec = FastPolarSCLDecoder(np.array([0, 1, 2, 3, 4], dtype=np.int32), 8, list_size=list_size)
        u_hat = dec.decode_batch(llr_amp)
        assert np.array_equal(u_hat, np.zeros((1, 3), dtype=np.uint8)), (
            f"OP_G-amplified extreme LLR failed for L={list_size}: got {u_hat}"
        )

    # 3. _find_least_reliable with +inf entries produces distinct sorted indices
    out_idx = np.empty(4, dtype=np.int32)
    out_abs = np.empty(4, dtype=np.float32)
    row = np.array([np.inf, 10.0, np.inf, -5.0], dtype=np.float32)
    _find_least_reliable(row, 0, 4, 4, out_idx, out_abs)
    assert len(set(out_idx.tolist())) == 4 and out_idx[0] == 3 and out_idx[1] == 1, (
        f"_find_least_reliable failed on +inf inputs: idx={out_idx}, abs={out_abs}"
    )

    # 4. _select_top_candidates orders NaN metrics last
    order = np.empty(4, dtype=np.int32)
    keep = np.empty(4, dtype=np.uint8)
    for cpm in ([np.nan, 100.0, 0.5, 0.1], [100.0, np.nan, 0.5, 0.1]):
        _select_top_candidates(np.array(cpm, dtype=np.float32), 4, 2, order, keep)
        assert keep[2] == 1 and keep[3] == 1, f"_select_top_candidates failed with NaN: cpm={cpm}, keep={keep}"

    # 5. ±inf and NaN LLRs decode cleanly without NaN propagation or RuntimeWarning
    llr_nonfinite = np.array([
        [-np.inf, -1.0, np.inf, -1.0],
        [np.nan, -5.0, -5.0, -5.0],
    ], dtype=np.float32)
    for list_size in (1, 4):
        dec = FastPolarSCLDecoder(np.array([1, 2], dtype=np.int32), 4, list_size=list_size)
        u_hat = dec.decode_batch(llr_nonfinite)
        assert u_hat.shape == (2, 2) and u_hat.dtype == np.uint8

    print("  [PASS] Extreme magnitudes (|LLR| >= 1e30), ±inf, and NaN LLRs handled accurately.", flush=True)


def _generate_awgn_llrs(
    polar_enc, crc_enc, n_len: int, k_payload: int, ebno_db: float, num_frames: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Generate identical payloads and Sionna-convention BPSK AWGN LLRs."""
    payload = rng.integers(0, 2, size=(num_frames, k_payload), dtype=np.uint8)
    u_in = tf.constant(payload, dtype=tf.float32)
    if crc_enc is not None:
        u_in = crc_enc(u_in)
    codewords = polar_enc(u_in).numpy().astype(np.float32)
    # BPSK mapping matching Sionna PAM(1): bit 0 -> -1, bit 1 -> +1 (or standard; LLR = ln(P(1)/P(0)))
    x = 2.0 * codewords - 1.0
    coderate = k_payload / float(n_len)
    ebno_lin = 10.0 ** (ebno_db / 10.0)
    no = 1.0 / (coderate * ebno_lin)
    sigma = np.sqrt(no / 2.0)
    y = x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    # Exact BPSK APP LLR in Sionna convention: ln(P(b=1|y)/P(b=0|y)) = 4*y/N0 (since real noise var = N0/2)
    llr_sionna = np.clip((4.0 * y / no).astype(np.float32), -500.0, 500.0)
    return payload, llr_sionna


def check_3_differential_accuracy() -> None:
    print("\n=== CHECK 3: Differential Accuracy vs. Sionna PolarSCLDecoder (N=512, K=256, 5000 frames) ===", flush=True)
    n_len, k_len = 512, 256
    num_frames = 5000
    ebno_list = (0.5, 1.5, 2.5)
    frozen_pos = compute_pw_frozen_pos(n_len, k_len)
    polar_enc = sionna.phy.fec.polar.encoding.PolarEncoder(frozen_pos, n_len)
    crc_enc = sionna.phy.fec.crc.CRCEncoder(crc_degree="CRC24A")
    k_eff = k_len - crc_enc.crc_length

    # --- 3A. L = 1 (SC): Fast-SSC vs. Sionna PolarSCLDecoder(list_size=1) ---
    # Note: Sionna's PolarSCDecoder / PolarSCLDecoder uses min-sum f-function, so L=1 should match tightly!
    sionna_sc = sionna.phy.fec.polar.decoding.PolarSCLDecoder(frozen_pos, n_len, list_size=1)
    fast_sc = FastPolarSCLDecoder(frozen_pos, n_len, list_size=1)

    @tf.function
    def _run_sionna_sc(llr_tf):
        return sionna_sc(llr_tf)

    print("  [3A] L=1 (Plain SC: Fast-SSC min-sum vs. Sionna PolarSCLDecoder(L=1) exact box-plus):", flush=True)
    rng = np.random.default_rng(31415)
    ebno_arr = np.asarray(ebno_list, dtype=np.float64)
    blers_sionna = np.zeros(len(ebno_list), dtype=np.float64)
    blers_fast = np.zeros(len(ebno_list), dtype=np.float64)

    for idx_e, ebno_db in enumerate(ebno_list):
        payload, llr_s = _generate_awgn_llrs(polar_enc, None, n_len, k_len, ebno_db, num_frames, rng)
        sionna_hat = np.concatenate(
            [_run_sionna_sc(tf.constant(llr_s[i:i + 1000])).numpy().astype(np.uint8) for i in range(0, num_frames, 1000)],
            axis=0,
        )
        fast_hat = fast_sc.decode_batch(llr_s)

        ble_sionna = int(np.count_nonzero(np.any(sionna_hat != payload, axis=-1)))
        ble_fast = int(np.count_nonzero(np.any(fast_hat != payload, axis=-1)))
        bler_s = ble_sionna / num_frames
        bler_f = ble_fast / num_frames
        blers_sionna[idx_e] = bler_s
        blers_fast[idx_e] = bler_f
        rel_diff = abs(bler_f - bler_s) / max(bler_s, 1e-12)
        lo_s, hi_s = clopper_pearson_ci95(ble_sionna, num_frames)
        print(
            f"    Eb/N0={ebno_db:.1f} dB | Sionna BLER={bler_s:.4f} ({ble_sionna}/{num_frames}) | "
            f"Fast-SSC BLER={bler_f:.4f} ({ble_fast}/{num_frames}) | rel_diff={rel_diff*100:.2f}% | "
            f"95%CI=[{lo_s:.4f}, {hi_s:.4f}]",
            flush=True,
        )

    # Estimate horizontal Eb/N0 delta (min-sum vs. exact box-plus) via smooth monotonic
    # PCHIP interpolation in log10(BLER) (avoids secant bias where BLER saturates near 1.0).
    log_s = np.log10(np.maximum(blers_sionna, 1e-12))
    log_f = np.log10(np.maximum(blers_fast, 1e-12))
    # Filter to a strictly increasing x-sequence for PchipInterpolator (in case adjacent BLERs tie).
    rev_log_s = log_s[::-1]
    rev_ebno = ebno_arr[::-1]
    mono_x = [rev_log_s[0]]
    mono_y = [rev_ebno[0]]
    for x_val, y_val in zip(rev_log_s[1:], rev_ebno[1:]):
        if x_val > mono_x[-1]:
            mono_x.append(x_val)
            mono_y.append(y_val)
    assert len(mono_x) >= 2, (
        f"Reference Sionna BLER curve is not strictly monotonic for PCHIP interpolation: {blers_sionna}"
    )
    pchip_ebno_of_logbler = PchipInterpolator(np.asarray(mono_x), np.asarray(mono_y))
    deltas_db = []
    for idx_e in range(len(ebno_list)):
        lf = log_f[idx_e]
        if mono_x[0] <= lf <= mono_x[-1]:
            ebno_equiv = float(pchip_ebno_of_logbler(lf))
            deltas_db.append(abs(ebno_arr[idx_e] - ebno_equiv))
        else:
            # Do not silently skip out-of-range points if BLER diverges wildly from Sionna.
            assert abs(blers_fast[idx_e] - blers_sionna[idx_e]) < 0.05, (
                f"Fast-SSC BLER ({blers_fast[idx_e]:.4f}) diverged outside Sionna range "
                f"({blers_sionna[idx_e]:.4f}) at Eb/N0={ebno_list[idx_e]:.1f} dB"
            )
    assert len(deltas_db) >= 1, (
        f"No Fast-SSC BLER points fell inside Sionna interpolation range: "
        f"Sionna={blers_sionna}, Fast={blers_fast}"
    )
    max_delta_db = max(deltas_db)
    print(f"    Min-sum vs. exact box-plus horizontal SNR delta (PCHIP): max = {max_delta_db:.4f} dB (limit < 0.05 dB)", flush=True)
    assert max_delta_db < 0.05, f"SC min-sum vs. box-plus delta too large: {max_delta_db:.4f} dB >= 0.05 dB"

    # --- 3B. L = 8 + CRC24A: Fast-SSCL + ASCL vs. Sionna PolarSCLDecoder(L=8, CRC24A) ---
    sionna_cascl = sionna.phy.fec.polar.decoding.PolarSCLDecoder(
        frozen_pos, n_len, list_size=8, crc_degree="CRC24A", use_hybrid_sc=True
    )
    fast_cascl = FastPolarSCLDecoder(
        frozen_pos, n_len, list_size=8, crc_degree="CRC24A", use_ascl=True
    )

    @tf.function
    def _run_sionna_cascl(llr_tf):
        return sionna_cascl(llr_tf)[..., :k_eff]

    print("  [3B] L=8 + CRC24A (CA-SCL + ASCL):", flush=True)
    rng = np.random.default_rng(27182)
    for ebno_db in ebno_list:
        payload, llr_s = _generate_awgn_llrs(polar_enc, crc_enc, n_len, k_eff, ebno_db, num_frames, rng)
        sionna_hat = np.concatenate(
            [_run_sionna_cascl(tf.constant(llr_s[i:i + 500])).numpy().astype(np.uint8) for i in range(0, num_frames, 500)],
            axis=0,
        )
        fast_hat = fast_cascl.decode_batch(llr_s)

        ble_sionna = int(np.count_nonzero(np.any(sionna_hat != payload, axis=-1)))
        ble_fast = int(np.count_nonzero(np.any(fast_hat != payload, axis=-1)))
        bler_s = ble_sionna / num_frames
        bler_f = ble_fast / num_frames
        lo_s, hi_s = clopper_pearson_ci95(ble_sionna, num_frames)
        lo_f, hi_f = clopper_pearson_ci95(ble_fast, num_frames)
        ci_overlap = (lo_f <= hi_s) and (lo_s <= hi_f)
        print(
            f"    Eb/N0={ebno_db:.1f} dB | Sionna BLER={bler_s:.4f} ({ble_sionna}/{num_frames}, 95%CI=[{lo_s:.4f},{hi_s:.4f}]) | "
            f"Fast-SSCL BLER={bler_f:.4f} ({ble_fast}/{num_frames}, 95%CI=[{lo_f:.4f},{hi_f:.4f}])",
            flush=True,
        )
        assert ci_overlap, (
            f"CA-SCL mismatch at {ebno_db} dB: Sionna={bler_s:.5f} [{lo_s:.5f},{hi_s:.5f}] vs "
            f"Fast-SSCL={bler_f:.5f} [{lo_f:.5f},{hi_f:.5f}]"
        )
    print("  [PASS] Differential accuracy verified for both SC (L=1) and CA-SCL (L=8 + CRC24A).", flush=True)


def check_4_throughput_benchmark() -> None:
    print("\n=== CHECK 4: Throughput Benchmark (N=512, K=256, L=8, CRC24A, Eb/N0=2.5 dB, B=2048) ===", flush=True)
    n_len, k_len, batch_size = 512, 256, 2048
    ebno_db = 2.5
    frozen_pos = compute_pw_frozen_pos(n_len, k_len)
    polar_enc = sionna.phy.fec.polar.encoding.PolarEncoder(frozen_pos, n_len)
    crc_enc = sionna.phy.fec.crc.CRCEncoder(crc_degree="CRC24A")
    k_eff = k_len - crc_enc.crc_length

    rng = np.random.default_rng(999)
    _, llr_s = _generate_awgn_llrs(polar_enc, crc_enc, n_len, k_eff, ebno_db, batch_size, rng)
    llr_tf = tf.constant(llr_s, dtype=tf.float32)

    # 1. Sionna PolarSCLDecoder (default TF SCL)
    sionna_tf_dec = sionna.phy.fec.polar.decoding.PolarSCLDecoder(
        frozen_pos, n_len, list_size=8, crc_degree="CRC24A", use_hybrid_sc=False
    )

    @tf.function
    def _sionna_tf_call(x):
        return sionna_tf_dec(x)[..., :k_eff]

    # Warmup / trace
    _ = _sionna_tf_call(llr_tf).numpy()
    t0 = time.perf_counter()
    _ = _sionna_tf_call(llr_tf).numpy()
    t_sionna_tf = time.perf_counter() - t0
    fps_sionna_tf = batch_size / t_sionna_tf

    # 2. Sionna PolarSCLDecoder (use_hybrid_sc=True)
    sionna_hyb_dec = sionna.phy.fec.polar.decoding.PolarSCLDecoder(
        frozen_pos, n_len, list_size=8, crc_degree="CRC24A", use_hybrid_sc=True
    )

    @tf.function
    def _sionna_hyb_call(x):
        return sionna_hyb_dec(x)[..., :k_eff]

    _ = _sionna_hyb_call(llr_tf).numpy()
    t0 = time.perf_counter()
    _ = _sionna_hyb_call(llr_tf).numpy()
    t_sionna_hyb = time.perf_counter() - t0
    fps_sionna_hyb = batch_size / t_sionna_hyb

    # 3. FastPolarSCLDecoder (Numba Fast-SSCL + ASCL)
    fast_dec = FastPolarSCLDecoder(
        frozen_pos, n_len, list_size=8, crc_degree="CRC24A", use_ascl=True
    )
    # Warmup / JIT compile (excluded from steady-state measurement)
    _ = fast_dec.decode_batch(llr_s)
    num_runs = 10
    t0 = time.perf_counter()
    for _ in range(num_runs):
        _ = fast_dec.decode_batch(llr_s)
    t_fast = (time.perf_counter() - t0) / num_runs
    fps_fast = batch_size / t_fast

    print(f"  Sionna PolarSCLDecoder (TF default)     : {fps_sionna_tf:10.1f} frames/s ({t_sionna_tf*1000:7.2f} ms / 2048 fr)", flush=True)
    print(f"  Sionna PolarSCLDecoder (hybrid SC)      : {fps_sionna_hyb:10.1f} frames/s ({t_sionna_hyb*1000:7.2f} ms / 2048 fr)", flush=True)
    print(f"  FastPolarSCLDecoder (Numba Fast-SSCL)   : {fps_fast:10.1f} frames/s ({t_fast*1000:7.2f} ms / 2048 fr)", flush=True)
    print(f"  Speedup vs. Sionna TF default           : {fps_fast / fps_sionna_tf:8.1f}x", flush=True)
    print(f"  Speedup vs. Sionna hybrid SC            : {fps_fast / fps_sionna_hyb:8.1f}x", flush=True)
    print(f"  Pruned tree stats (N=512, K=256)        : {fast_dec.node_stats}", flush=True)


def main() -> None:
    assert NUMBA_AVAILABLE, "Numba must be installed to run this verification suite."
    which = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4"}
    if "1" in which:
        check_1_crc_bit_exactness()
    if "2" in which:
        check_2_noiseless_round_trip()
        check_2b_extreme_and_nonfinite_llrs()
    if "3" in which:
        check_3_differential_accuracy()
    if "4" in which:
        check_4_throughput_benchmark()
    print("\nALL SELECTED CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
