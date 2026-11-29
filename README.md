# Monte Carlo Channel Simulator for Bit-Channel Selection in Polar Coding

Wireless channel simulation platform and Monte Carlo bit-channel reliability designer for **Polar codes** (where optimal frozen bit-channel selection depends on the underlying channel). Built on **TensorFlow** and **NVIDIA Sionna 1.2.2**, the platform includes:

- **Desktop GUI (`polar_sim_gui.py`):** Full PyQt6 graphical interface (in Spanish) for configuring parameters, running Monte Carlo designs, simulating BER/BLER curves and exporting self-documenting CSV datasets without editing code.
- **Jupyter Lab Notebook (`polar_sim_lab.ipynb`):** Interactive step-by-step research notebook (with Google Colab support) featuring all 8 channels, imperfect CSI, automatic design SNR, and the Numba Fast-SSCL backend.
- **Introductory Legacy Notebook (`polar_sim_legacy.ipynb`):** Simplified, educational Jupyter notebook kept specifically for students new to channel coding—walkthrough of AWGN/Rayleigh/Rice/Lognormal/Suzuki channels, ZF/MMSE equalization, per-bit-channel Monte Carlo Polar construction, and Uncoded vs. Polar vs. Polar+CRC vs. 5G NR LDPC comparisons using pure Sionna blocks.
- **Offline Bit-Channel Analyzer (`polar_bit_analysis.py` / `polar_bit_analysis_gui.py`):** CLI and PyQt6 GUI tools that compare multiple `BER_bits` designs against 3GPP Polarization Weight, render 4 multi-panel polarization/consensus figures, and export per-graphic CSV datasets.

---

## Key Features

### Channel & Receiver Models (XLA-Accelerated)
- **8 wireless channel models:**
  - **AWGN** — Additive white Gaussian noise
  - **Rayleigh** — Multipath fading (NLOS)
  - **Rice** — Multipath fading with LOS component ($K$-factor)
  - **Lognormal** — Slow shadowing ($\sigma$)
  - **Suzuki** — Composite Rayleigh × Lognormal (fast + slow fading)
  - **Nakagami-m** — Generalized fading ($m \ge 0.5$)
  - **Shadowed-Rician** — Satellite LMS / 5G NTN model (Nakagami-m shadowed LOS + Rayleigh NLOS)
  - **Impulsive** — Bernoulli–Gaussian impulsive noise mixture (normalized to total noise power $N_0$)
- **Coherence block control:** Configurable sub-block fading in symbols (default `max(1, (N // bitsxsimb) // 16)`) or one-click **flat fading (`bloq_coher = N // bitsxsimb`)** across the entire codeword.
- **Equalizers & Imperfect CSI:** `MMSE` (Wiener/LMMSE shrinkage removing LS amplitude bias under imperfect CSI $\sigma_e^2 > 0$), `ZF`, and `no_eq`.
- **Impulsive Demapping:** Exact Bernoulli–Gaussian two-component mixture APP demapper (`mixture`) and mismatched Gaussian demapper (`gaussian`) for comparison.
- **Modulation & coding:** BPSK, QPSK, and 16-QAM; codeword lengths $N \in [32, 8192]$; standard predefined code rates (`1/8` to `7/8`); configurable LLR clipping and SCL list size (`1` to `32`).

### Monte Carlo Polar Design & BER/BLER Evaluation
- **Vectorized Genie-Aided SC Engine:** Single-pass $\mathcal{O}(N \log N)$ Monte Carlo construction with deterministic **Polarization Weight** ($\beta = 2^{1/4}$) tie-breaking for zero-error bit-channels (plus legacy per-bit-channel mode in the notebook).
- **Automatic Design SNR (`⚡ Auto` in GUI / Module 4 in Notebook):** Estimates the Monte Carlo design $E_b/N_0$ via Common-Random-Numbers (CRN) bit-level Mutual Information bisection across any channel, fading parameters, modulation, equalizer, and code rate, with cooperative cancellation in the GUI.
- **BER/BLER vs. $E_b/N_0$ comparison:** Simulates and plots **Uncoded**, **Polar (SCL)**, **Polar + CRC** (3GPP 5G NR `CRC24A/B/C`, `CRC16`, `CRC11`, `CRC6`), and **5G NR LDPC** curves (independently selectable in the GUI), with optional **95% Wilson or Clopper–Pearson confidence bands**.
- **Numba Fast-SSCL + ASCL Polar Backend (`fast_polar_scl.py`):** Decouples XLA-compiled GPU/TF physical-layer LLR generation from a multi-core Numba-compiled Fast-SSCL + Adaptive SCL Polar decoder (`Rate-0`, `Rate-1`, `REP`, `SPC` tree pruning), achieving >2,000× speedup over TF SCL while allowing one-click switching back to `Sionna SCL (TF)`.
- **Self-documenting CSV export & import:** Exported `BER_bits` and BER/BLER curve CSVs include `# key: value` simulation metadata headers (and 95% CI bounds when enabled) validated on import.

---

## Screenshots

### Channel Simulator & BER/BLER Designer (`polar_sim_gui.py`)

**AWGN channel comparison (N=512, K=256, BPSK, Fast-SSCL Numba L=8 + CRC24A vs. 5G NR LDPC):**

![Polar Simulator GUI — AWGN BER comparison](resources/assets/Screenshot_20261129_093102.png)

**Nakagami-m fading comparison (N=512, K=256, QPSK, m=1.5, MMSE equalizer, Fast-SSCL Numba L=8 + CRC16 vs. 5G NR LDPC):**

![Polar Simulator GUI — Nakagami-m MMSE BER comparison](resources/assets/Screenshot_20261129_093213.png)

### Polar Bit-Channel & Frozen-Bit Analyzer (`polar_bit_analysis_gui.py`)

**Quantitative summary table across 7 wireless channel profiles ($N=2048, K=1024$):**

![Polar Bit Analysis GUI — Quantitative Summary Table](resources/assets/Screenshot_20261129_093321.png)

**Spearman rank-correlation and frozen-set Jaccard similarity heatmaps vs. 3GPP Polarization Weight ($\beta = 2^{1/4}$):**

![Polar Bit Analysis GUI — Spearman and Jaccard Similarity Matrices](resources/assets/Screenshot_20261129_093338.png)

**Ordered empirical bit-channel reliability profiles (log scale) and reflected KDE polarization spectra ($N=2048$):**

![Polar Bit Analysis GUI — Reliability Profiles and Polarization Spectrum](resources/assets/Screenshot_20261129_093359.png)

**Contested bit-channel freeze frequency vs. 3GPP PW rank and Top-15 most channel-sensitive bit-channels:**

![Polar Bit Analysis GUI — Transition Zone and Contested Bit-Channels](resources/assets/Screenshot_20261129_093411.png)

---

## Repository Structure

- `polar_sim_gui.py` — Standalone PyQt6 desktop simulator & Monte Carlo Polar code designer
- `polar_sim_lab.ipynb` — Full-featured interactive Jupyter Lab notebook version of the simulator
- `polar_sim_legacy.ipynb` — Simplified introductory Jupyter notebook for students learning channel coding and Polar code construction
- `fast_polar_scl.py` — Self-contained Numba-compiled Fast-SSCL + ASCL Polar decoder (Sionna-compatible)
- `polar_bit_analysis.py` — Offline polarization & frozen-bit selection analyzer CLI (multi-panel plots + per-graphic CSV exports)
- `polar_bit_analysis_gui.py` — PyQt6 desktop GUI for interactive bit-channel & frozen-bit analysis (multi-tab plots, sortable table, PNG + CSV export)
- `tests/test_fast_polar_scl.py` — Automated CRC bit-exactness, noiseless round-trip, differential accuracy vs. Sionna, and throughput benchmark suite
- `tests/test_channels_and_polar_math.py` — Channel unit-power/noise validation, Polar butterfly & Genie-Aided SC checks, equalizer/demapper physics, and binomial CI / PW ranking tests
- `tests/test_gui_and_io.py` — CSV metadata v1 & `.npz` backup round-trip, headless PyQt6 GUI smoke tests, and offline bit-analysis verification
- `resources/sionna_env_linux.yml` — Minimal Conda environment for Linux
- `resources/sionna_env_windows.yml` — Minimal Conda environment for Windows 11 (WSL2)
- `resources/assets/` — Application screenshots embedded in this README
- `install_instructions_en.txt` — Step-by-step setup guide (English) for clean Windows + WSL2 machines
- `install_instructions_es.txt` — Step-by-step setup guide (Spanish) for clean Windows + WSL2 machines
- `results_*/` — Saved `BER_bits` and `BER_curves` CSV datasets (with simulation metadata headers) and comparison plots

---

## Installation & Usage

> **Supported Platforms:** **Linux** (native) and **Windows 11 with WSL2 (Ubuntu + WSLg)**. Native Windows without WSL2 is not recommended or officially supported (TensorFlow 2.19 does not provide NVIDIA GPU acceleration on native Windows).

### Linux
```bash
conda env create -f resources/sionna_env_linux.yml
conda activate sionna
python test_env.py
```

### Windows 11 (WSL2)
```bash
conda env create -f resources/sionna_env_windows.yml
conda activate sionna
python test_env.py
```
See [`install_instructions_en.txt`](install_instructions_en.txt) (English) or [`install_instructions_es.txt`](install_instructions_es.txt) (Spanish) for complete step-by-step Windows 11 + WSL2 setup instructions (including Qt6/WSLg dependencies and troubleshooting).

### Running the Software
- **Desktop GUI (GPU if available, otherwise CPU):**
  ```bash
  QT_QPA_PLATFORM=xcb python polar_sim_gui.py
  ```
- **Desktop GUI forcing CPU mode:**
  ```bash
  QT_QPA_PLATFORM=xcb python polar_sim_gui.py --cpu
  ```
- **Jupyter Lab Notebooks (full lab or introductory legacy version for students):**
  ```bash
  jupyter lab polar_sim_lab.ipynb
  jupyter lab polar_sim_legacy.ipynb
  ```
- **Offline Bit-Channel & Frozen-Bit Analysis (CLI or GUI):**
  ```bash
  python polar_bit_analysis.py --folder results_512
  QT_QPA_PLATFORM=xcb python polar_bit_analysis_gui.py --folder results_512
  ```
- **Automated Verification & Benchmarks:**
  ```bash
  python tests/test_channels_and_polar_math.py
  python tests/test_gui_and_io.py
  python tests/test_fast_polar_scl.py
  ```

---

## License & Citation

Copyright (c) 2026 Sergio Huaman Kemper. See [`LICENSE`](LICENSE) for details.

Part of this code uses Python Sionna modules, which are distributed under the Apache-2.0 license:
Hoydis, J., Cammerer, S., Ait Aoudia, F., Nimier-David, M., Maggi, L., Marcus, G., Vem, A., & Keller, A. (2022). *Sionna* (Version 1.2.2) [Software]. https://nvlabs.github.io/sionna/
