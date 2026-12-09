"""Scientific and mathematical verification suite for wireless channels, equalizers,
demappers, Polar primitives, and statistical utilities in polar_sim_gui.py.

Checks:
1. Unit average channel power E[|h|^2] ~= 1 and noise variance N0 across all 8 models.
2. polar_encode_butterfly bit-exactness vs. Sionna PolarEncoder.
3. Vectorized polar_genie_sc_errors vs. Sionna per-bit-channel SC (exact box-plus).
4. Equalizer physics (MMSE Wiener vs. ZF under perfect & imperfect CSI) and
   Impulsive mixture APP demapper vs. mismatched Gaussian demapper.
5. Statistical & ranking utilities (Wilson / Clopper-Pearson 95% CI, PW tie-breaking).
"""

from __future__ import annotations

import os
import sys
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tensorflow as tf
import sionna
import polar_sim_gui as gui


def _empirical_mi_from_llrs(bits: np.ndarray, llrs_sionna: np.ndarray) -> float:
    """Bit-level mutual information estimate I(B; L) in [0, 1] using Sionna LLR sign."""
    signed = (2.0 * bits.astype(np.float64) - 1.0) * llrs_sionna.astype(np.float64)
    # I = 1 - E[log2(1 + exp(-signed))] using logaddexp for numerical stability
    return float(1.0 - np.mean(np.logaddexp(0.0, -signed) / np.log(2.0)))


def check_1_channel_power_and_noise() -> None:
    print("\n=== CHECK 1: Channel Unit Power E[|h|^2] ~= 1 & Noise Variance N0 ===", flush=True)
    sionna.phy.config.seed = 42
    batch, n_sym = 4096, 64
    x_ones = tf.ones([batch, n_sym], dtype=tf.complex64)
    ebno_db = tf.constant(10.0, dtype=tf.float32)  # N0 = 0.1 for BPSK R=1.0
    expected_no = 0.1

    fading_tests = [
        ("awgn",            lambda: gui.canalAWGN(ebno_db, 1, 1.0, x_ones)),
        ("rayleigh",        lambda: gui.canalRayleigh(1, ebno_db, 1, 1.0, x_ones)),
        ("rice(K=6dB)",     lambda: gui.canalRice(1, 6.0, ebno_db, 1, 1.0, x_ones)),
        ("lognormal(6dB)",  lambda: gui.canalLognormal(1, 6.0, ebno_db, 1, 1.0, x_ones)),
        ("suzuki(4dB)",     lambda: gui.canalRayleighLognormal(1, 4.0, ebno_db, 1, 1.0, x_ones)),
        ("nakagami(m=0.7)", lambda: gui.canalNakagami(1, 0.7, ebno_db, 1, 1.0, x_ones)),
        ("nakagami(m=2.5)", lambda: gui.canalNakagami(1, 2.5, ebno_db, 1, 1.0, x_ones)),
        ("shadowed_rician", lambda: gui.canalShadowedRician(1, 6.0, 1.5, ebno_db, 1, 1.0, x_ones)),
    ]

    for name, fn in fading_tests:
        y, h, no = fn()
        h_np = h.numpy()
        y_np = y.numpy()
        no_val = float(no.numpy())
        power_h = float(np.mean(np.abs(h_np) ** 2))
        noise_var = float(np.mean(np.abs(y_np - h_np * 1.0) ** 2))
        assert abs(no_val - expected_no) < 1e-5, f"{name}: bad N0={no_val}"
        # Lognormal/Suzuki have heavy tails (wider MC variance); 6% tolerance on 262k samples
        tol_h = 0.06 if ("lognormal" in name or "suzuki" in name) else 0.03
        assert abs(power_h - 1.0) < tol_h, f"{name}: E[|h|^2]={power_h:.4f} deviates from 1.0"
        assert abs(noise_var - expected_no) / expected_no < 0.03, f"{name}: noise var={noise_var:.4f}"
        print(f"  [PASS] {name:16s}: E[|h|^2]={power_h:.4f}, E[|n|^2]={noise_var:.4f} (target {expected_no:.4f})", flush=True)

    # Impulsive channel: h = 1 and total noise power normalized to N0
    y_imp, h_imp, no_imp = gui.canalImpulsivo(0.05, 50.0, ebno_db, 1, 1.0, x_ones)
    noise_imp = float(np.mean(np.abs(y_imp.numpy() - 1.0) ** 2))
    assert float(np.abs(h_imp.numpy())) == 1.0
    assert abs(noise_imp - expected_no) / expected_no < 0.08, f"impulsive: noise var={noise_imp:.4f}"
    print(f"  [PASS] {'impulsive':16s}: E[|h|^2]=1.0000, E[|n|^2]={noise_imp:.4f} (target {expected_no:.4f})", flush=True)


def check_2_polar_butterfly_vs_sionna() -> None:
    print("\n=== CHECK 2: polar_encode_butterfly Bit-Exactness vs. Sionna PolarEncoder ===", flush=True)
    rng = np.random.default_rng(101)
    for n_len in (32, 128, 512, 2048):
        k_len = n_len // 2
        frozen_pos = np.arange(0, n_len, 2, dtype=np.int64)
        info_pos = np.arange(1, n_len, 2, dtype=np.int64)
        sionna_enc = sionna.phy.fec.polar.encoding.PolarEncoder(frozen_pos, n_len)
        u_info = rng.integers(0, 2, size=(64, k_len), dtype=np.uint8).astype(np.float32)
        u_full = np.zeros((64, n_len), dtype=np.float32)
        u_full[:, info_pos] = u_info
        c_sionna = sionna_enc(tf.constant(u_info, dtype=tf.float32)).numpy().astype(np.uint8)
        c_ours = gui.polar_encode_butterfly(tf.constant(u_full, dtype=tf.float32)).numpy().astype(np.uint8)
        mismatches = int(np.count_nonzero(c_sionna != c_ours))
        assert mismatches == 0, f"N={n_len}: {mismatches} mismatches vs. Sionna PolarEncoder"
        print(f"  [PASS] N={n_len:4d}: 0/{c_sionna.size} mismatches vs. Sionna PolarEncoder.", flush=True)


def check_3_genie_sc_vs_sionna_sc() -> None:
    print("\n=== CHECK 3: Vectorized polar_genie_sc_errors vs. Sionna Per-Bit-Channel SC ===", flush=True)
    # On the all-zero codeword u=0, freezing all indices j != i to 0 gives Sionna's
    # PolarSCLDecoder(list_size=1) the exact true previous bits (all 0s), matching Genie-Aided SC!
    n_len = 32
    batch = 512
    rng = np.random.default_rng(777)
    u_zero = tf.zeros([batch, n_len], dtype=tf.float32)
    # Moderate-SNR AWGN LLRs in Sionna convention (bit 0 -> negative LLR)
    no = 0.8
    y = -1.0 + rng.normal(0.0, np.sqrt(no / 2.0), size=(batch, n_len)).astype(np.float32)
    llr_sionna = tf.constant(np.clip(4.0 * y / no, -500.0, 500.0), dtype=tf.float32)

    genie_errs = gui.polar_genie_sc_errors(llr_sionna, u_zero).numpy()

    sionna_errs = np.zeros(n_len, dtype=np.int64)
    for bit_idx in range(n_len):
        frozen = np.array([j for j in range(n_len) if j != bit_idx], dtype=np.int64)
        dec = sionna.phy.fec.polar.decoding.PolarSCLDecoder(frozen, n_len, list_size=1)
        u_hat = dec(llr_sionna).numpy().ravel()
        sionna_errs[bit_idx] = int(np.count_nonzero(u_hat != 0.0))

    max_diff = int(np.max(np.abs(genie_errs - sionna_errs)))
    # Sionna clips internal box-plus at _llr_max=30, so allow at most 1 borderline tie across 512 frames
    assert max_diff <= 1, f"Genie SC vs Sionna per-bit-channel SC mismatch: max_diff={max_diff}\n{genie_errs}\n{sionna_errs}"

    # Verify non-zero random u_bits (exercises u_left == 1 / b - a branch and partial-sum butterfly):
    # By exact channel symmetry of G_N over GF(2), flipping LLR signs by (1 - 2*c) where c = u*G_N
    # must yield identical per-bit-channel Genie-SC error counts to the all-zero codeword.
    u_rand = tf.constant(rng.integers(0, 2, size=(batch, n_len)), dtype=tf.float32)
    c_rand = gui.polar_encode_butterfly(u_rand)
    llr_rand = (1.0 - 2.0 * c_rand) * llr_sionna
    genie_errs_rand = gui.polar_genie_sc_errors(llr_rand, u_rand).numpy()
    sym_diff = int(np.max(np.abs(genie_errs_rand - genie_errs)))
    assert sym_diff == 0, (
        f"Genie SC non-zero u symmetry mismatch (u_left==1 / partial sums): max_diff={sym_diff}\n"
        f"{genie_errs_rand}\n{genie_errs}"
    )
    print(
        f"  [PASS] N={n_len}, batch={batch}: vectorized Genie-SC matches per-bit-channel Sionna SC "
        f"(max diff = {max_diff}) and random non-zero u symmetry (exact diff = {sym_diff}).",
        flush=True,
    )


def check_4_equalizers_and_impulsive_demapper() -> None:
    print("\n=== CHECK 4: MMSE Wiener vs. ZF Equalizer & Impulsive Mixture APP Demapper ===", flush=True)
    sionna.phy.config.seed = 2026

    # 4A. Perfect CSI (sigma_e^2 = 0): MMSE == ZF
    p_base = {
        "seed": 0, "N": 256, "K": 128, "bitsxsimb": 4, "crc_degree": "CRC24A",
        "canal": "rayleigh", "bloq_coher": 4, "k_factor_db": 6.0, "sigma_db": 6.0,
        "m_nakagami": 1.5, "imp_prob": 0.05, "imp_gamma": 50.0, "imp_demapper": "mixture",
        "ecualizador": "mmse", "csi_err_var": 0.0, "LLR_clip": 500.0,
    }
    cb = gui.build_common_blocks(p_base)
    b = cb["datos"]([256, 256])
    x = cb["mapeador"](b)
    y, h, no = gui.canalRayleigh(4, tf.constant(10.0, tf.float32), 4, 0.5, x)
    x_zf, no_zf = gui.zf(y, h, no)
    x_mmse, no_mmse = gui.mmse(y, h, no, csi_err_var=0.0)
    llr_zf = cb["demapeador"](x_zf, no_zf).numpy()
    llr_mmse = cb["demapeador"](x_mmse, no_mmse).numpy()
    max_diff = float(np.max(np.abs(llr_zf - llr_mmse)))
    assert max_diff < 1e-4, f"Perfect CSI MMSE vs ZF diff too large: {max_diff}"
    print(f"  [PASS] Perfect CSI (sigma_e^2=0, 16-QAM): MMSE == ZF (max |diff| = {max_diff:.2e}).", flush=True)

    # 4B. Imperfect CSI (sigma_e^2 = 0.08, 16-QAM Rayleigh): Exact CSI APP > LMMSE-const > ZF in MI
    h_obs = gui.aplicar_error_csi(h, 4, tf.constant(0.08, tf.float32))
    x_zf_i, no_zf_i = gui.zf(y, h_obs, no)
    x_mmse_i, no_mmse_i = gui.mmse(y, h_obs, no, csi_err_var=tf.constant(0.08, tf.float32))
    h_lmmse_i, sigma_tilde_i = gui._estimate_lmmse_channel(h_obs, tf.constant(0.08, tf.float32))
    llr_app_csi = gui.demap_imperfect_csi_app(
        y, h_lmmse_i, cb["constellation_points"], cb["bit_masks_1"], cb["bit_masks_0"], no, sigma_tilde_i
    ).numpy()
    b_np = b.numpy()
    mi_zf = _empirical_mi_from_llrs(b_np, np.clip(cb["demapeador"](x_zf_i, no_zf_i).numpy(), -500, 500))
    mi_mmse = _empirical_mi_from_llrs(b_np, np.clip(cb["demapeador"](x_mmse_i, no_mmse_i).numpy(), -500, 500))
    mi_app_csi = _empirical_mi_from_llrs(b_np, np.clip(llr_app_csi, -500, 500))
    assert mi_app_csi > mi_mmse > mi_zf, (
        f"Expected Exact CSI APP MI ({mi_app_csi:.4f}) > LMMSE-const MI ({mi_mmse:.4f}) > ZF MI ({mi_zf:.4f})"
    )
    print(
        f"  [PASS] Imperfect CSI (sigma_e^2=0.08, 16-QAM): Exact APP MI={mi_app_csi:.4f} > "
        f"LMMSE-const MI={mi_mmse:.4f} > ZF MI={mi_zf:.4f}.",
        flush=True,
    )

    # 4C. Lognormal + imperfect CSI (sigma_e^2 = 0.08, QPSK): real affine LMMSE > circular LMMSE
    p_ln = dict(p_base, canal="lognormal", bitsxsimb=2, sigma_db=6.0, csi_err_var=0.08)
    cb_ln = gui.build_common_blocks(p_ln)
    b_ln = cb_ln["datos"]([512, 256])
    x_ln = cb_ln["mapeador"](b_ln)
    y_ln, h_ln, no_ln = gui.canalLognormal(4, 6.0, tf.constant(14.0, tf.float32), 2, 0.5, x_ln)
    h_ln_obs = gui.aplicar_error_csi(h_ln, 4, tf.constant(0.08, tf.float32))
    h_aff, _ = gui._estimate_lmmse_channel(
        h_ln_obs, tf.constant(0.08, tf.float32), is_lognormal=True, sigma_db=tf.constant(6.0, tf.float32)
    )
    h_circ, _ = gui._estimate_lmmse_channel(h_ln_obs, tf.constant(0.08, tf.float32), is_lognormal=False)
    assert float(tf.reduce_max(tf.abs(tf.math.imag(h_aff))).numpy()) == 0.0, "Lognormal affine LMMSE must be purely real"
    mse_aff = float(tf.reduce_mean(tf.math.square(tf.abs(h_aff - h_ln))).numpy())
    mse_circ = float(tf.reduce_mean(tf.math.square(tf.abs(h_circ - h_ln))).numpy())
    x_aff, no_aff = gui.mmse(
        y_ln, h_ln_obs, no_ln, csi_err_var=tf.constant(0.08, tf.float32),
        is_lognormal=True, sigma_db=tf.constant(6.0, tf.float32), is_real_mod=False,
    )
    x_circ, no_circ = gui.mmse(y_ln, h_ln_obs, no_ln, csi_err_var=tf.constant(0.08, tf.float32), is_lognormal=False)
    mi_aff = _empirical_mi_from_llrs(b_ln.numpy(), np.clip(cb_ln["demapeador"](x_aff, no_aff).numpy(), -500, 500))
    mi_circ = _empirical_mi_from_llrs(b_ln.numpy(), np.clip(cb_ln["demapeador"](x_circ, no_circ).numpy(), -500, 500))
    assert mse_aff < 0.55 * mse_circ and mi_aff > mi_circ, (
        f"Lognormal affine LMMSE failed to beat circular LMMSE: mse {mse_aff:.4f} vs {mse_circ:.4f}, "
        f"MI {mi_aff:.4f} vs {mi_circ:.4f}"
    )
    print(
        f"  [PASS] Lognormal CSI (sigma_e^2=0.08, QPSK): affine LMMSE MSE={mse_aff:.4f} (< {mse_circ:.4f}), "
        f"MI={mi_aff:.4f} > circular MI={mi_circ:.4f}.",
        flush=True,
    )

    # 4D. Impulsive channel: Mixture APP demapper > Mismatched Gaussian demapper
    p_imp = dict(p_base, canal="impulsive", ecualizador="no_eq", bitsxsimb=2)
    cb_imp = gui.build_common_blocks(p_imp)
    b_imp = cb_imp["datos"]([512, 256])
    x_imp = cb_imp["mapeador"](b_imp)
    ebno_imp = tf.constant(2.0, tf.float32)
    y_i, _h_i, no_i = gui.canalImpulsivo(0.05, 50.0, ebno_imp, 2, 0.5, x_imp)
    no_bg = no_i / (1.0 + 0.05 * 50.0)
    llr_mix = gui.demap_impulsive_mixture(
        y_i, cb_imp["constellation_points"], cb_imp["bit_masks_1"], cb_imp["bit_masks_0"],
        no_bg, tf.constant(0.05, tf.float32), tf.constant(50.0, tf.float32),
    ).numpy()
    llr_gau = cb_imp["demapeador"](y_i, no_i).numpy()
    mi_mix = _empirical_mi_from_llrs(b_imp.numpy(), np.clip(llr_mix, -500, 500))
    mi_gau = _empirical_mi_from_llrs(b_imp.numpy(), np.clip(llr_gau, -500, 500))
    assert mi_mix > mi_gau, f"Expected mixture APP MI ({mi_mix:.4f}) > Gaussian MI ({mi_gau:.4f})"
    print(f"  [PASS] Impulsive (p=0.05, Gamma=50, QPSK): Mixture APP MI={mi_mix:.4f} > Gaussian MI={mi_gau:.4f}.", flush=True)


def check_5_stats_and_pw_ranking() -> None:
    print("\n=== CHECK 5: Binomial 95% CIs & Polarization Weight Tie-Breaking ===", flush=True)
    k = np.array([0, 10, 50, 100], dtype=np.int64)
    n = np.array([100, 100, 100, 100], dtype=np.int64)
    for method in ("wilson", "clopper_pearson"):
        lo, hi = gui.compute_binomial_ci(k, n, method=method, confidence=0.95)
        p_hat = k / n
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        assert np.all((0.0 <= lo) & (lo <= p_hat + 1e-12) & (p_hat <= hi + 1e-12) & (hi <= 1.0))
        # Upper and lower bounds should be monotonically non-decreasing with k
        assert np.all(np.diff(lo) >= -1e-12) and np.all(np.diff(hi) >= -1e-12)

    # All-zero BER vector -> rank_polar_bit_channels must sort strictly by descending W_PW(i)
    pw = gui.compute_polarization_weights(64)
    order = gui.rank_polar_bit_channels(np.zeros(64))
    assert np.all(np.diff(pw[order]) <= 1e-12), "PW tie-breaking did not order descending by W_PW"
    assert order[0] == 63 and order[-1] == 0, f"Expected index 63 most reliable and 0 least reliable, got {order[0]}, {order[-1]}"
    print("  [PASS] Wilson & Clopper-Pearson 95% CIs valid/monotonic; PW tie-breaking exact.", flush=True)


def main() -> None:
    check_1_channel_power_and_noise()
    check_2_polar_butterfly_vs_sionna()
    check_3_genie_sc_vs_sionna_sc()
    check_4_equalizers_and_impulsive_demapper()
    check_5_stats_and_pw_ranking()
    print("\nALL CHANNEL & POLAR MATH CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
