"""Headless GUI, CSV metadata I/O, NPZ backup, and bit-channel analysis smoke tests.

Runs without a display (`QT_QPA_PLATFORM=offscreen`) and uses temporary directories
so tests are fully isolated from user simulation results.

Checks:
1. CSV v1 `# key: value` metadata write/read round-trip (ber_bits & ber_bler_curves).
2. Atomic `.npz` Monte Carlo backup save/load round-trip (vectorized & legacy).
3. Headless PolarSimGUI: channel/equalizer rules, backend auto-defaults, validation,
   and resource-assessment guards (Numba vs. Sionna TF, GPU vs. CPU).
4. Offline polar_bit_analysis.py + headless PolarBitAnalysisGUI on synthetic CSVs.
"""

from __future__ import annotations

import os
import sys
import tempfile
from types import SimpleNamespace
import numpy as np
import pandas as pd

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["QT_QPA_PLATFORM"] = "offscreen"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import polar_sim_gui as gui
import polar_bit_analysis as pba
import polar_bit_analysis_gui as pbag

from PyQt6.QtWidgets import QApplication, QMessageBox


def _sample_params(**overrides) -> dict:
    p = {
        "seed": 0, "N": 128, "K": 64, "bitsxsimb": 1, "crc_degree": "CRC24A",
        "canal": "awgn", "bloq_coher": 8, "k_factor_db": 6.0, "sigma_db": 6.0,
        "m_nakagami": 1.5, "imp_prob": 0.05, "imp_gamma": 50.0, "imp_demapper": "mixture",
        "ecualizador": "no_eq", "csi_err_var": 0.0, "list_scl": 8,
        "polar_backend": gui.DEFAULT_POLAR_BACKEND, "LLR_clip": 500.0,
        "lote_mc": 500, "num_iter": 20, "snr_simulacion": -1.2,
        "ebno_min": 0.0, "ebno_max": 10.0, "ebno_rango": 11,
        "lote_berplot": 2048, "target_block_errors": 250, "max_iter_ber": 5,
        "sim_uncoded": True, "sim_polar": True, "sim_polar_crc": True, "sim_ldpc": True,
    }
    p.update(overrides)
    return p


def check_1_csv_metadata_roundtrip(tmp_dir: str) -> None:
    print("\n=== CHECK 1: CSV Metadata v1 Round-Trip (ber_bits & ber_bler_curves) ===", flush=True)
    p = _sample_params(canal="shadowed_rician", ecualizador="mmse", csi_err_var=0.02, polar_backend="numba")

    ber_bits_path = os.path.join(tmp_dir, "test_ber_bits.csv")
    df_bits = pd.DataFrame({"BER bits": np.linspace(0.5, 0.0, p["N"])})
    gui.write_csv_with_metadata(ber_bits_path, df_bits, p, export_type="ber_bits", index=True)
    meta = gui.read_csv_metadata(ber_bits_path)
    assert meta["export_type"] == "ber_bits"
    assert int(meta["N"]) == 128 and int(meta["K"]) == 64
    assert meta["canal"] == "shadowed_rician" and meta["ecualizador"] == "mmse"
    assert float(meta["csi_err_var"]) == 0.02 and float(meta["m_nakagami"]) == 1.5
    df_loaded = pd.read_csv(ber_bits_path, comment="#", encoding="utf-8-sig")
    assert len(df_loaded) == 128 and np.allclose(df_loaded["BER bits"].values, df_bits["BER bits"].values)

    curves_path = os.path.join(tmp_dir, "test_ber_curves.csv")
    df_curves = pd.DataFrame({"Eb/N0 [dB]": [0.0, 2.0, 4.0], "Código Polar (BER)": [0.1, 0.01, 0.0]})
    gui.write_csv_with_metadata(
        curves_path, df_curves, p, export_type="ber_bler_curves", index=False,
        extra_meta={"ci_method": "wilson"},
    )
    meta_c = gui.read_csv_metadata(curves_path)
    assert meta_c["export_type"] == "ber_bler_curves"
    assert meta_c["polar_backend"] == "numba" and meta_c["ci_method"] == "wilson"
    print("  [PASS] ber_bits and ber_bler_curves CSV metadata headers & payloads round-trip cleanly.", flush=True)


def check_2_npz_backup_roundtrip(tmp_dir: str) -> None:
    print("\n=== CHECK 2: Atomic .npz Monte Carlo Backup Round-Trip ===", flush=True)
    p = _sample_params()
    ber = np.linspace(0.4, 0.001, p["N"], dtype=np.float64)
    err_counts = np.arange(p["N"], dtype=np.int64) * 3

    # Vectorized backup
    vec_path = os.path.join(tmp_dir, "backup_vec.npz")
    gui.save_mc_backup(vec_path, ber, p["N"], p, error_counts=err_counts, completed_iters=12)
    b_out, idx_out, meta_out, ec_out, it_out = gui.load_mc_backup_state(vec_path)
    assert idx_out == p["N"] and it_out == 12
    assert np.allclose(b_out, ber) and np.array_equal(ec_out, err_counts)
    assert int(meta_out["N"]) == p["N"] and meta_out["canal"] == "awgn"

    # Legacy backup (no error_counts / completed_iters)
    leg_path = os.path.join(tmp_dir, "backup_leg.npz")
    gui.save_mc_backup(leg_path, ber, 42, p)
    b_l, idx_l, meta_l, ec_l, it_l = gui.load_mc_backup_state(leg_path)
    assert idx_l == 42 and ec_l is None and it_l is None and np.allclose(b_l, ber)
    print("  [PASS] Vectorized and legacy .npz Monte Carlo backups save & reload atomically.", flush=True)


def check_3_headless_sim_gui(qapp: QApplication) -> None:
    print("\n=== CHECK 3: Headless PolarSimGUI & Resource Assessment Guards ===", flush=True)
    # Suppress modal QMessageBox dialogs during negative validation tests
    orig_warn = QMessageBox.warning
    QMessageBox.warning = staticmethod(lambda *args, **kwargs: QMessageBox.StandardButton.Ok)
    try:
        w = gui.PolarSimGUI()
        p0 = w.gather_parameters()
        assert w.validate_parameters(p0, mode="mc")
        assert w.validate_parameters(p0, mode="ber")

        # Fading channels must not allow 'no_eq'
        for ch in gui.AVAILABLE_CHANNELS:
            w.combo_canal.setCurrentText(ch)
            pc = w.gather_parameters()
            if ch not in gui.NON_FADING_CHANNELS:
                assert pc["ecualizador"] != "no_eq", f"Fading channel {ch} kept no_eq"
            assert w.validate_parameters(pc, mode="ber"), f"Invalid default state for {ch}"

        # Backend auto-defaults swap & custom value preservation
        if gui.FAST_POLAR_AVAILABLE:
            numba_def = gui.default_ber_batch_and_iters(gui.POLAR_BACKEND_NUMBA, gui.HAS_GPU)
            sionna_def = gui.default_ber_batch_and_iters(gui.POLAR_BACKEND_SIONNA, gui.HAS_GPU)
            assert (w.spin_lote_ber.value(), w.spin_max_iter_ber.value()) == numba_def
            w.combo_polar_backend.setCurrentIndex(w.combo_polar_backend.findData(gui.POLAR_BACKEND_SIONNA))
            assert (w.spin_lote_ber.value(), w.spin_max_iter_ber.value()) == sionna_def
            w.combo_polar_backend.setCurrentIndex(w.combo_polar_backend.findData(gui.POLAR_BACKEND_NUMBA))
            assert (w.spin_lote_ber.value(), w.spin_max_iter_ber.value()) == numba_def
            # Custom batch size must be preserved
            w.spin_lote_ber.setValue(333)
            w.combo_polar_backend.setCurrentIndex(w.combo_polar_backend.findData(gui.POLAR_BACKEND_SIONNA))
            assert w.spin_lote_ber.value() == 333

        # Validation negative cases
        p_none = _sample_params(sim_uncoded=False, sim_polar=False, sim_polar_crc=False, sim_ldpc=False)
        assert not w.validate_parameters(p_none, mode="ber"), "0 selected curves should fail validation"
        p_bad_snr = _sample_params(ebno_min=10.0, ebno_max=5.0)
        assert not w.validate_parameters(p_bad_snr, mode="ber"), "ebno_min >= ebno_max should fail"
        # K not divisible by bitsxsimb: fails when Sin codigo enabled, passes when disabled
        p_k_odd = _sample_params(N=128, K=63, bitsxsimb=2, sim_uncoded=True)
        assert not w.validate_parameters(p_k_odd, mode="ber")
        p_k_odd_ok = _sample_params(N=128, K=63, bitsxsimb=2, sim_uncoded=False)
        assert w.validate_parameters(p_k_odd_ok, mode="ber")
        w.close()
    finally:
        QMessageBox.warning = orig_warn

    # Resource assessment checks
    mem_ok = SimpleNamespace(available=16 * 1024**3, percent=30.0)
    w_s, r_s, _ = gui.assess_system_resources(
        _sample_params(N=1024, lote_berplot=2048, polar_backend="sionna"),
        mode="ber", has_gpu=True, mem_info=mem_ok, cpu_count=8,
    )
    assert w_s and r_s["lote_berplot"] == 256, f"Expected Sionna VRAM guard, got {w_s}, {r_s}"

    if gui.FAST_POLAR_AVAILABLE:
        w_n, r_n, _ = gui.assess_system_resources(
            _sample_params(N=1024, lote_berplot=2048, polar_backend="numba"),
            mode="ber", has_gpu=True, mem_info=mem_ok, cpu_count=8,
        )
        assert not w_n and not r_n, f"Unexpected warning for Numba backend: {w_n}, {r_n}"
    print("  [PASS] PolarSimGUI widgets, validation rules, backend auto-swap, and resource guards verified.", flush=True)


def check_4_bit_analysis_cli_and_gui(tmp_dir: str, qapp: QApplication) -> None:
    print("\n=== CHECK 4: polar_bit_analysis.py & Headless PolarBitAnalysisGUI ===", flush=True)
    n_len, k_len = 64, 32
    pw = gui.compute_polarization_weights(n_len)
    base_ber = 0.5 * np.exp(-0.6 * pw)
    in_dir = os.path.join(tmp_dir, "synthetic_results")
    out_dir = os.path.join(tmp_dir, "synthetic_analysis")
    os.makedirs(in_dir, exist_ok=True)

    for canal, eq, snr, scale in (("awgn", "no_eq", -1.2, 1.0), ("rayleigh", "mmse", 1.0, 1.15)):
        p = _sample_params(N=n_len, K=k_len, canal=canal, ecualizador=eq, snr_simulacion=snr)
        ber = np.clip(base_ber * scale, 0.0, 0.5)
        csv_path = os.path.join(in_dir, f"261128_{canal}_{eq}_{snr}SNR_BER_bits_{n_len}_{k_len}_1000iter.csv")
        df = pd.DataFrame({"Bit": np.arange(n_len), "BER bits": ber})
        gui.write_csv_with_metadata(csv_path, df, p, export_type="ber_bits", index=False)

    # Run CLI main() against synthetic folder
    rc = pba.main(["--folder", in_dir, "-K", str(k_len), "--save-dir", out_dir, "--no-show"])
    assert rc == 0, f"polar_bit_analysis.main returned {rc}"
    exported_csvs = [f for f in os.listdir(out_dir) if f.endswith(".csv")]
    exported_pngs = [f for f in os.listdir(out_dir) if f.endswith(".png")]
    assert len(exported_csvs) == 8, f"Expected 8 analysis CSVs, got {exported_csvs}"
    assert len(exported_pngs) == 4, f"Expected 4 analysis PNGs, got {exported_pngs}"

    # Headless PolarBitAnalysisGUI
    w = pbag.PolarBitAnalysisGUI(initial_folder=in_dir)
    assert w.current_analysis is not None and w.current_n == n_len
    w.close()
    print("  [PASS] polar_bit_analysis CLI (8 CSVs + 4 PNGs) and PolarBitAnalysisGUI verified on synthetic data.", flush=True)


def main() -> None:
    qapp = QApplication([])
    with tempfile.TemporaryDirectory(prefix="polar_gui_io_test_") as tmp_dir:
        check_1_csv_metadata_roundtrip(tmp_dir)
        check_2_npz_backup_roundtrip(tmp_dir)
        check_3_headless_sim_gui(qapp)
        check_4_bit_analysis_cli_and_gui(tmp_dir, qapp)
    print("\nALL GUI & I/O CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
