"""Análisis comparativo de selección de bits congelados para códigos Polar (v1).

Opera sobre archivos CSV con cabecera de metadatos `# clave: valor` generados por
`polar_sim_gui.py` y `polar_sim_lab.ipynb` (`export_type: ber_bits`). Además de mostrar
las 4 figuras multi-panel, exporta automáticamente los archivos CSV con los datos
subyacentes de cada gráfica (con cabecera de metadatos v1).

Uso básico:
    python polar_bit_analysis.py
    python polar_bit_analysis.py --folder results_512 --K 256
    python polar_bit_analysis.py --folder results_1024 --save-dir figures_1024 --no-show
"""

import argparse
from datetime import datetime
import glob
import os
import sys

# En entornos Conda sobre Linux, fontconfig puede no hallar su configuración por defecto.
# Se prioriza el prefijo del entorno (sys.prefix) para evitar avisos por versión de fontconfig.
if sys.platform.startswith("linux"):
    for _fc_dir in (os.path.join(sys.prefix, "etc", "fonts"), "/etc/fonts"):
        _fc_file = os.path.join(_fc_dir, "fonts.conf")
        if os.path.isfile(_fc_file):
            os.environ.setdefault("FONTCONFIG_FILE", _fc_file)
            os.environ.setdefault("FONTCONFIG_PATH", _fc_dir)
            break

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde as _gaussian_kde
except ImportError:
    _gaussian_kde = None


# =====================================================================
# 1. PRIMITIVAS POLAR Y LECTURA DE METADATOS CSV (FORMATO v1)
# =====================================================================


def compute_polarization_weights(n_len):
    """Calcula el vector de pesos de polarización W_PW(i) con beta = 2^(1/4) (3GPP)."""
    n_val = int(n_len)
    if n_val < 1 or (n_val & (n_val - 1)) != 0:
        raise ValueError(f"N ({n_len}) debe ser una potencia de 2 >= 1.")
    n_bits = n_val.bit_length() - 1
    indices = np.arange(n_val, dtype=np.int64)
    k = np.arange(n_bits, dtype=np.int64)[:, None]
    bits = (indices[None, :] >> k) & 1
    beta_powers = np.power(2.0, np.arange(n_bits, dtype=np.float64) / 4.0)[:, None]
    return np.sum(bits * beta_powers, axis=0)


def rank_polar_bit_channels(ber_bits):
    """Ordena bit-canales por BER ascendente desempatando determinísticamente por mayor W_PW(i)."""
    ber_arr = np.asarray(ber_bits, dtype=np.float64)
    pw_weights = compute_polarization_weights(len(ber_arr))
    return np.lexsort((-pw_weights, ber_arr))


def compute_rank_positions(ber_bits):
    """Devuelve el rango [1..N] de cada bit-canal (1 = más confiable, N = más ruidoso)."""
    order = rank_polar_bit_channels(ber_bits)
    ranks = np.empty(len(order), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int64)
    return ranks


def read_csv_metadata(file_path):
    """Lee las líneas iniciales de metadatos '# clave: valor' de un CSV exportado en v1."""
    meta = {}
    with open(file_path, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line.startswith("#"):
                break
            body = line[1:].strip()
            if ":" in body and not body.startswith("="):
                k, v = body.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta


def write_analysis_csv(file_path, df, export_type, meta_entries, index=False, source="polar_bit_analysis.py"):
    """Guarda un DataFrame de análisis en CSV UTF-8 con cabecera de metadatos '# clave: valor'."""
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    lines = [
        "# =====================================================================",
        "# Analysis Metadata - MC Channel Simulator for Polar/LDPC Coding",
        "# =====================================================================",
        f"# export_type: {export_type}",
        f"# exported_at: {datetime.now().isoformat(timespec='seconds')}",
        f"# source: {source}",
    ]
    for k, v in meta_entries:
        if v is not None:
            lines.append(f"# {k}: {v}")
    lines.append("# =====================================================================")
    with open(file_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("\n".join(lines) + "\n")
        df.to_csv(f, index=index, lineterminator="\n")
    print(f"💾 CSV guardado: {file_path}")


def build_profile_label(meta, file_path):
    """Construye una etiqueta legible y compacta a partir de los metadatos del CSV."""
    canal = meta.get("canal")
    if not canal:
        return os.path.splitext(os.path.basename(file_path))[0]

    canal_disp = {
        "awgn": "AWGN",
        "rayleigh": "Rayleigh",
        "rice": "Rice",
        "lognormal": "Log-Normal",
        "suzuki": "Suzuki",
        "nakagami": "Nakagami-m",
        "shadowed_rician": "Shadowed-Rician",
        "impulsive": "Impulsive",
    }.get(canal.lower(), canal)

    details = []
    eq = meta.get("ecualizador")
    if eq:
        details.append(eq)
    snr = meta.get("snr_simulacion_db")
    if snr is not None:
        details.append(f"{snr} dB")
    bits = meta.get("bitsxsimb")
    if bits and str(bits) != "1":
        mod_map = {"2": "QPSK", "4": "16-QAM"}
        details.append(mod_map.get(str(bits), f"{bits}b"))
    csi_err = meta.get("csi_err_var")
    if csi_err is not None:
        try:
            if float(csi_err) > 0.0:
                details.append(f"σe²={csi_err}")
        except ValueError:
            pass
    if canal.lower() == "impulsive" and meta.get("imp_demapper"):
        details.append(meta["imp_demapper"])

    return f"{canal_disp} ({', '.join(details)})" if details else canal_disp


def deduplicate_labels(profiles):
    """Garantiza etiquetas únicas añadiendo sufijo discriminador si dos perfiles coinciden."""
    counts = {}
    for prof in profiles:
        lbl = prof["label"]
        counts[lbl] = counts.get(lbl, 0) + 1

    seen = {}
    for prof in profiles:
        lbl = prof["label"]
        if counts[lbl] > 1:
            idx = seen.get(lbl, 0) + 1
            seen[lbl] = idx
            prof["label"] = f"{lbl} [{idx}]"


# =====================================================================
# 2. DESCUBRIMIENTO Y CARGA DE PERFILES BER_bits
# =====================================================================

def _dir_has_target_n(file_paths, target_n):
    """Verifica si algún CSV candidato declara longitud N == target_n en su cabecera."""
    target_int = int(target_n)
    for path in file_paths:
        try:
            meta = read_csv_metadata(path)
            if meta.get("export_type") != "ber_bits":
                continue
            if "N" in meta and int(meta["N"]) == target_int:
                return True
        except (OSError, ValueError):
            continue
    return False


def discover_csv_paths(folder, pattern, target_n=None):
    """Localiza archivos CSV de BER_bits en la carpeta indicada o en directorios results_*."""
    if folder:
        search_dirs = [folder]
    else:
        search_dirs = []
        if target_n is not None:
            search_dirs.append(f"results_{target_n}")
        search_dirs.extend(sorted(d for d in glob.glob("results_*") if os.path.isdir(d)))
        search_dirs.append(".")

    seen_dirs = set()
    first_nonempty = None
    for d in search_dirs:
        if d in seen_dirs or not os.path.isdir(d):
            continue
        seen_dirs.add(d)
        matches = sorted(glob.glob(os.path.join(glob.escape(d), pattern)))
        if not matches:
            continue
        if folder or target_n is None or _dir_has_target_n(matches, target_n):
            return d, matches
        if first_nonempty is None:
            first_nonempty = (d, matches)
    if first_nonempty is not None:
        return first_nonempty
    return (folder or "."), []


def load_ber_profiles(file_paths, expected_n=None, warnings_out=None):
    """Carga y valida perfiles BER_bits en formato CSV v1 con cabecera de metadatos."""
    profiles = []
    inferred_n = expected_n

    def _warn(msg):
        if warnings_out is not None:
            warnings_out.append(msg)
        else:
            print(msg)

    for path in file_paths:
        try:
            meta = read_csv_metadata(path)
            if not meta:
                _warn(f"⚠️ Omitiendo {os.path.basename(path)}: falta la cabecera de metadatos '# clave: valor'.")
                continue
            if meta.get("export_type") != "ber_bits":
                _warn(
                    f"ℹ️ Omitiendo {os.path.basename(path)} "
                    f"(export_type='{meta.get('export_type', 'desconocido')}')."
                )
                continue

            df = pd.read_csv(path, comment="#", encoding="utf-8-sig")
            if "BER bits" not in df.columns:
                _warn(f"⚠️ Omitiendo {os.path.basename(path)}: falta la columna 'BER bits'.")
                continue

            ber_series = pd.to_numeric(df["BER bits"], errors="coerce")
            idx_col = df.columns[0] if df.columns[0] != "BER bits" else None
            if idx_col is not None:
                raw_idx = pd.to_numeric(df[idx_col], errors="coerce").to_numpy(dtype=np.float64)
                if np.all(np.isfinite(raw_idx)):
                    if not np.all(raw_idx == np.floor(raw_idx)):
                        _warn(f"⚠️ Omitiendo {os.path.basename(path)}: columna de índice '{idx_col}' contiene valores no enteros.")
                        continue
                    idx_arr = raw_idx.astype(np.int64)
                    if len(np.unique(idx_arr)) != len(idx_arr):
                        _warn(f"⚠️ Omitiendo {os.path.basename(path)}: columna de índice '{idx_col}' contiene índices duplicados.")
                        continue
                else:
                    idx_arr = np.arange(len(df), dtype=np.int64)
            else:
                idx_arr = np.arange(len(df), dtype=np.int64)

            if ber_series.isna().any():
                _warn(f"⚠️ Omitiendo {os.path.basename(path)}: contiene valores NaN o no numéricos.")
                continue

            order_df = pd.DataFrame({
                "index": idx_arr,
                "ber": ber_series.to_numpy(dtype=np.float64),
            }).sort_values("index").reset_index(drop=True)

            n_len = len(order_df)
            if n_len < 2 or (n_len & (n_len - 1)) != 0:
                _warn(f"⚠️ Omitiendo {os.path.basename(path)}: longitud {n_len} no es potencia de 2.")
                continue

            ber_arr = order_df["ber"].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(ber_arr)) or np.any((ber_arr < 0.0) | (ber_arr > 1.0)):
                _warn(f"⚠️ Omitiendo {os.path.basename(path)}: valores BER fuera de [0, 1].")
                continue

            if inferred_n is None:
                inferred_n = n_len
            elif n_len != inferred_n:
                _warn(
                    f"⚠️ Omitiendo {os.path.basename(path)}: N={n_len} difiere del grupo analizado (N={inferred_n})."
                )
                continue

            profiles.append({
                "path": path,
                "filename": os.path.basename(path),
                "label": build_profile_label(meta, path),
                "meta": meta,
                "N": n_len,
                "ber": ber_arr,
                "ranks": compute_rank_positions(ber_arr),
            })
        except Exception as exc:
            _warn(f"⚠️ Error leyendo {os.path.basename(path)}: {exc}")

    deduplicate_labels(profiles)
    return profiles, inferred_n


# =====================================================================
# 3. MÉTRICAS CUANTITATIVAS Y CONSENSO
# =====================================================================

def compute_analysis_tables(profiles, n_len, k_info, include_pw_ref=True):
    """Calcula conjuntos congelados, métricas de polarización, Spearman, Jaccard y consenso."""
    if not profiles:
        raise ValueError("Se requiere al menos un perfil BER_bits para calcular las tablas de análisis.")
    n_len = int(n_len)
    k_info = int(k_info)
    if not (1 <= k_info < n_len):
        raise ValueError(f"K ({k_info}) debe cumplir 1 <= K < N ({n_len}).")
    n_frozen = n_len - k_info
    pw_weights = compute_polarization_weights(n_len)
    pw_order = np.argsort(-pw_weights)
    pw_ranks = np.empty(n_len, dtype=np.int64)
    pw_ranks[pw_order] = np.arange(1, n_len + 1, dtype=np.int64)
    pw_info_set = set(pw_order[:k_info].tolist())
    pw_frozen_set = set(pw_order[-n_frozen:].tolist())

    summary_rows = []
    frozen_matrix_rows = {}
    rank_columns = {}
    frozen_sets = {}

    for prof in profiles:
        ber = prof["ber"]
        order = rank_polar_bit_channels(ber)
        info_idx = order[:k_info]
        frozen_idx = order[-n_frozen:]
        info_set = set(info_idx.tolist())
        frozen_set = set(frozen_idx.tolist())

        is_frozen_vec = np.zeros(n_len, dtype=np.int8)
        is_frozen_vec[frozen_idx] = 1

        overlap_pw = len(info_set & pw_info_set)
        jaccard_pw = len(frozen_set & pw_frozen_set) / max(1, len(frozen_set | pw_frozen_set))
        union_sum = float(np.sum(ber[info_idx]))  # Cota superior de unión de Arıkan: BLER_SC <= Σ_{i∈A} BER_i
        zero_count = int(np.count_nonzero(ber == 0.0))
        pct_good = 100.0 * float(np.mean(ber < 1e-3))
        pct_bad = 100.0 * float(np.mean(ber > 0.4))
        pct_trans = max(0.0, 100.0 - pct_good - pct_bad)

        m = prof["meta"]
        summary_rows.append({
            "Perfil": prof["label"],
            "Canal": m.get("canal", "-"),
            "Eq": m.get("ecualizador", "-"),
            "SNR [dB]": m.get("snr_simulacion_db", "-"),
            "Mod": f"{m['bitsxsimb']}b" if "bitsxsimb" in m else "-",
            "CSI σe²": m.get("csi_err_var", "0.0"),
            "Muestras MC": m.get("total_mc_samples", "-"),
            "BER<1e-3 [%]": round(pct_good, 1),
            "Trans. [%]": round(pct_trans, 1),
            "BER>0.4 [%]": round(pct_bad, 1),
            "Empates 0": zero_count,
            "Cota SC BLER": f"{min(1.0, union_sum):.2e}",
            "Coinc. PW [%]": round(100.0 * overlap_pw / k_info, 1),
            "Bits ≠ PW": k_info - overlap_pw,
            "Jaccard(F) PW": round(jaccard_pw, 4),
        })

        lbl = prof["label"]
        frozen_matrix_rows[lbl] = is_frozen_vec
        rank_columns[lbl] = prof["ranks"]
        frozen_sets[lbl] = frozen_set

    pw_label = "3GPP PW (β=2^1/4)"
    if include_pw_ref:
        pw_frozen_vec = np.zeros(n_len, dtype=np.int8)
        pw_frozen_vec[pw_order[-n_frozen:]] = 1
        frozen_matrix_rows[pw_label] = pw_frozen_vec
        rank_columns[pw_label] = pw_ranks
        frozen_sets[pw_label] = pw_frozen_set

    mc_labels = [p["label"] for p in profiles]
    mc_frozen_arr = np.vstack([frozen_matrix_rows[lbl] for lbl in mc_labels])
    mc_ranks_arr = np.vstack([rank_columns[lbl] for lbl in mc_labels])

    freeze_freq = np.mean(mc_frozen_arr, axis=0)  # [0.0, 1.0] sobre los perfiles MC
    if len(mc_labels) > 1:
        rank_std = np.std(mc_ranks_arr, axis=0)
        rank_std_metric = "std_across_mc_profiles"
    elif include_pw_ref:
        rank_std = np.abs(mc_ranks_arr[0] - pw_ranks).astype(float)
        rank_std_metric = "abs_rank_diff_vs_pw"
    else:
        rank_std = np.zeros(n_len, dtype=float)
        rank_std_metric = "single_profile_zero"
    rank_min = np.min(mc_ranks_arr, axis=0)
    rank_max = np.max(mc_ranks_arr, axis=0)

    # Correlación de Spearman sobre rangos exactos (con desempate PW)
    rank_df = pd.DataFrame(rank_columns)
    spearman_df = rank_df.corr(method="spearman")

    # Similitud de Jaccard y cantidad de bits congelados intercambiados (diferencia simétrica / 2)
    all_labels = list(frozen_sets.keys())
    n_all = len(all_labels)
    jaccard_mat = np.ones((n_all, n_all), dtype=np.float64)
    swap_mat = np.zeros((n_all, n_all), dtype=np.int64)
    for i, la in enumerate(all_labels):
        for j, lb in enumerate(all_labels):
            fa, fb = frozen_sets[la], frozen_sets[lb]
            inter = len(fa & fb)
            union = len(fa | fb)
            jaccard_mat[i, j] = inter / union if union > 0 else 1.0
            swap_mat[i, j] = len(fa - fb)

    jaccard_df = pd.DataFrame(jaccard_mat, index=all_labels, columns=all_labels)
    swap_df = pd.DataFrame(swap_mat, index=all_labels, columns=all_labels)

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "frozen_matrix_rows": frozen_matrix_rows,
        "mc_labels": mc_labels,
        "include_pw_ref": bool(include_pw_ref),
        "rank_std_metric": rank_std_metric,
        "pw_label": pw_label,
        "pw_weights": pw_weights,
        "pw_ranks": pw_ranks,
        "pw_order": pw_order,
        "freeze_freq": freeze_freq,
        "rank_std": rank_std,
        "rank_min": rank_min,
        "rank_max": rank_max,
        "spearman_df": spearman_df,
        "jaccard_df": jaccard_df,
        "swap_df": swap_df,
    }


def compute_spectrum_curve(ber, kde_grid):
    """Calcula la densidad espectral reflejada en [0, 0.5] (KDE o histograma) para un perfil BER.

    Como los valores BER están acotados al soporte duro [0, 0.5], un KDE estándar fugaría masa
    probabilística fuera de los bordes (subestimando los picos de polarización en 0 y 0.5).
    Reflejar los datos en ambos extremos `[-ber, ber, 1.0 - ber]` y escalar la densidad por 3.0
    conserva la integral unitaria sobre [0, 0.5] sin sesgo de frontera.
    """
    ber_arr = np.asarray(ber, dtype=np.float64)
    if ber_arr.size == 0:
        return np.zeros_like(kde_grid, dtype=np.float64), "hist"
    if _gaussian_kde is not None and float(np.std(ber_arr)) > 1e-9:
        reflected = np.concatenate([-ber_arr, ber_arr, 1.0 - ber_arr])
        kde = _gaussian_kde(reflected, bw_method=lambda obj: max(0.05, 0.35 * obj.scotts_factor()))
        return 3.0 * kde(kde_grid), "kde"
    # Acota BER ligeramente > 0.5 (ruido binomial MC) a [0, 0.5] para no descartar canales ni producir NaN.
    ber_clipped = np.clip(ber_arr, 0.0, 0.5)
    counts, edges = np.histogram(ber_clipped, bins=40, range=(0.0, 0.5), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return np.interp(kde_grid, centers, counts), "hist"


def export_graphic_csvs(
    profiles, analysis, n_len, k_info, csv_dir, used_dir, top_n=15, source="polar_bit_analysis.py"
):
    """Exporta los CSVs con la información cuantitativa subyacente a cada una de las 4 gráficas."""
    os.makedirs(csv_dir, exist_ok=True)
    written_paths = []
    common_meta = [
        ("N", n_len),
        ("K", k_info),
        ("coderate", f"{k_info / n_len:.6f}"),
        ("n_frozen", n_len - k_info),
        ("num_profiles", len(profiles)),
        ("source_folder", used_dir),
        ("profiles", " | ".join(p["label"] for p in profiles)),
    ]

    def _write(fname, df, export_type, extra_meta=None, index=False):
        path = os.path.join(csv_dir, fname)
        write_analysis_csv(
            path, df, export_type=export_type,
            meta_entries=common_meta + (extra_meta or []),
            index=index, source=source,
        )
        written_paths.append(path)

    # 0. Resumen cuantitativo general por perfil
    _write(f"00_summary_N{n_len}_K{k_info}.csv", analysis["summary_df"], "frozen_bit_summary")

    # 1. Datos de Figura 1: mapa binario de bits congelados y consenso por índice
    freeze_freq = analysis["freeze_freq"]
    is_contested = ((freeze_freq > 0.0) & (freeze_freq < 1.0)).astype(np.int8)
    fig1_dict = {
        "bit_index": np.arange(n_len, dtype=np.int64),
        "pw_weight": analysis["pw_weights"],
        "pw_rank": analysis["pw_ranks"],
    }
    for lbl, vec in analysis["frozen_matrix_rows"].items():
        fig1_dict[f"{lbl} (is_frozen)"] = vec.astype(np.int8)
    fig1_dict["freeze_freq_mc"] = freeze_freq
    fig1_dict["consensus_mc_frozen"] = (freeze_freq == 1.0).astype(np.int8)
    fig1_dict["is_contested"] = is_contested
    _write(
        f"01_frozen_heatmap_N{n_len}_K{k_info}.csv",
        pd.DataFrame(fig1_dict), "frozen_bit_heatmap",
        extra_meta=[("graphic", "01_frozen_heatmap")],
    )

    # 2. Datos de Figura 2: matrices de Spearman, Jaccard y bits congelados intercambiados
    _write(
        f"02a_spearman_correlation_N{n_len}_K{k_info}.csv",
        analysis["spearman_df"], "frozen_bit_spearman_matrix",
        extra_meta=[("graphic", "02_similarity_matrices")], index=True,
    )
    _write(
        f"02b_jaccard_similarity_N{n_len}_K{k_info}.csv",
        analysis["jaccard_df"], "frozen_bit_jaccard_matrix",
        extra_meta=[("graphic", "02_similarity_matrices")], index=True,
    )
    _write(
        f"02c_frozen_bits_swapped_N{n_len}_K{k_info}.csv",
        analysis["swap_df"], "frozen_bit_swapped_matrix",
        extra_meta=[("graphic", "02_similarity_matrices")], index=True,
    )

    # 3. Datos de Figura 3: curvas ordenadas de confiabilidad y espectro de polarización (KDE)
    fig3_ord = {"rank": np.arange(1, n_len + 1, dtype=np.int64)}
    kde_grid = np.linspace(0.0, 0.5, 400)
    fig3_kde = {"ber_grid": kde_grid}
    spectrum_method = "kde"
    for prof in profiles:
        lbl = prof["label"]
        ber = prof["ber"]
        order = rank_polar_bit_channels(ber)
        fig3_ord[f"{lbl} (bit_index)"] = order.astype(np.int64)
        fig3_ord[f"{lbl} (BER)"] = ber[order]
        density, spectrum_method = compute_spectrum_curve(ber, kde_grid)
        fig3_kde[f"{lbl} (density)"] = density

    _write(
        f"03a_ordered_reliability_N{n_len}_K{k_info}.csv",
        pd.DataFrame(fig3_ord), "frozen_bit_ordered_reliability",
        extra_meta=[("graphic", "03_polarization_profiles")],
    )
    _write(
        f"03b_polarization_spectrum_N{n_len}_K{k_info}.csv",
        pd.DataFrame(fig3_kde), "frozen_bit_polarization_spectrum",
        extra_meta=[("graphic", "03_polarization_profiles"), ("spectrum_method", spectrum_method)],
    )

    # 4. Datos de Figura 4: desacuerdo en zona de transición y sensibilidad de rango por bit-canal
    rank_std = analysis["rank_std"]
    rank_min = analysis["rank_min"]
    rank_max = analysis["rank_max"]
    score = (is_contested.astype(np.float64) * 1e6) + rank_std
    sorted_bits = np.argsort(-score)
    n_show = max(1, min(int(top_n), n_len))
    top_set = set(sorted_bits[:n_show].tolist())

    fig4_dict = {
        "bit_index": sorted_bits.astype(np.int64),
        "pw_rank": analysis["pw_ranks"][sorted_bits],
        "pw_weight": analysis["pw_weights"][sorted_bits],
        "freeze_freq_mc": freeze_freq[sorted_bits],
        "is_contested": is_contested[sorted_bits],
        "rank_min_mc": rank_min[sorted_bits],
        "rank_max_mc": rank_max[sorted_bits],
        "rank_span_mc": (rank_max - rank_min)[sorted_bits],
        "rank_std_mc": rank_std[sorted_bits],
        "in_top_contested": np.array([1 if int(b) in top_set else 0 for b in sorted_bits], dtype=np.int8),
    }
    for prof in profiles:
        lbl = prof["label"]
        fig4_dict[f"{lbl} (rank)"] = prof["ranks"][sorted_bits]
        fig4_dict[f"{lbl} (BER)"] = prof["ber"][sorted_bits]

    _write(
        f"04_transition_contested_N{n_len}_K{k_info}.csv",
        pd.DataFrame(fig4_dict), "frozen_bit_transition_contested",
        extra_meta=[
            ("graphic", "04_transition_contested"),
            ("top_contested", n_show),
            ("rank_std_metric", analysis.get("rank_std_metric", "std_across_mc_profiles")),
        ],
    )
    return written_paths


# =====================================================================
# 4. VISUALIZACIONES ENRIQUECIDAS (4 FIGURAS MULTI-PANEL)
# =====================================================================

def _finalize_figure(fig, save_dir, filename, dpi, show, use_tight_layout=True, defer_show=False):
    saved_ok = False
    try:
        if use_tight_layout:
            fig.tight_layout()
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, filename)
            fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
            print(f"💾 Figura guardada: {out_path}")
        saved_ok = True
        if show and not defer_show:
            plt.show()
    finally:
        if (not saved_ok) or (not show) or (show and not defer_show):
            plt.close(fig)


def draw_frozen_heatmap_and_consensus(fig, analysis, n_len, k_info):
    """Dibuja la Figura 1 sobre `fig`: mapa binario de congelados + strip de consenso."""
    rows = dict(analysis["frozen_matrix_rows"])
    freeze_freq = analysis["freeze_freq"]
    consensus_row = (freeze_freq == 1.0).astype(np.int8)
    rows["CONSENSO MC (100%)"] = consensus_row

    row_labels = list(rows.keys())
    matrix = np.vstack([rows[lbl] for lbl in row_labels])
    n_rows = len(row_labels)

    fig.clear()
    fig.set_layout_engine("constrained")
    ax_top, ax_bot = fig.subplots(
        2, 1, sharex=True,
        gridspec_kw={"height_ratios": [max(2.2, 0.42 * n_rows), 1.4]},
    )

    cmap = ListedColormap(["#eef4fb", "#1b3a6b"])
    ax_top.imshow(matrix, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1)
    ax_top.set_yticks(np.arange(n_rows))
    ax_top.set_yticklabels(row_labels, fontsize=9.5)
    ax_top.set_title(
        f"Selección de Bits Congelados (azul = congelado F, claro = información A) — N={n_len}, K={k_info} (R={k_info/n_len:.3f})",
        fontsize=12.5, fontweight="bold",
    )
    ax_top.axhline(n_rows - 1.5, color="#c53030", lw=1.4, ls="--")
    ax_top.grid(False)

    idx = np.arange(n_len)
    is_contested = (freeze_freq > 0.0) & (freeze_freq < 1.0)
    bar_colors = np.where(
        freeze_freq == 1.0, "#1b3a6b",
        np.where(is_contested, "#dd6b20", "#cbd5e0"),
    )
    ax_bot.bar(idx, 100.0 * freeze_freq, width=1.0, color=bar_colors, edgecolor="none")
    ax_bot.set_ylim(0, 108)
    ax_bot.set_xlim(-0.5, n_len - 0.5)
    ax_bot.set_ylabel("Congelado [%]", fontsize=10)
    ax_bot.set_xlabel("Índice natural del bit-canal i", fontsize=11)
    ax_bot.grid(True, axis="y", linestyle="--", alpha=0.5)

    n_always_frozen = int(np.sum(freeze_freq == 1.0))
    n_always_info = int(np.sum(freeze_freq == 0.0))
    n_contested = int(np.sum(is_contested))
    ax_bot.set_title(
        f"Consenso entre perfiles MC: {n_always_frozen} siempre congelados (azul) | "
        f"{n_contested} disputados entre canales (naranja) | {n_always_info} siempre información",
        fontsize=10.5,
    )


def plot_frozen_heatmap_and_consensus(analysis, n_len, k_info, save_dir, dpi, show, defer_show=False):
    """Figura 1 (CLI): Mapa binario de bits congelados + strip de frecuencia/consenso."""
    n_rows = len(analysis["frozen_matrix_rows"]) + 1
    fig_h = max(5.5, 2.8 + 0.45 * n_rows)
    fig = plt.figure(figsize=(15, fig_h))
    draw_frozen_heatmap_and_consensus(fig, analysis, n_len, k_info)
    _finalize_figure(
        fig, save_dir, f"01_frozen_heatmap_N{n_len}_K{k_info}.png", dpi, show,
        use_tight_layout=False, defer_show=defer_show,
    )


def _draw_annotated_heatmap(ax, df, vmin, vmax, cmap_name, annot_matrix, title):
    """Dibuja un mapa de calor cuadrado con anotaciones de alto contraste en Matplotlib puro."""
    vals = df.to_numpy(dtype=np.float64)
    n_rows, n_cols = vals.shape
    cmap = plt.get_cmap(cmap_name)
    im = ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.figure.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(df.columns, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticklabels(df.index, fontsize=8.5)
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    span = max(vmax - vmin, 1e-12)
    for i in range(n_rows):
        for j in range(n_cols):
            val = vals[i, j]
            norm_v = float(np.clip((val - vmin) / span, 0.0, 1.0)) if np.isfinite(val) else 0.5
            r, g, b, _ = cmap(norm_v)
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            txt_color = "#111111" if luminance > 0.52 else "#ffffff"
            ax.text(
                j, i, annot_matrix[i, j], ha="center", va="center",
                color=txt_color, fontsize=8.2,
            )
    ax.set_title(title, fontsize=11.5, fontweight="bold")


def draw_similarity_matrices(fig, analysis, n_len, k_info):
    """Dibuja la Figura 2 sobre `fig`: matrices de Spearman y Jaccard (+ bits intercambiados)."""
    spearman_df = analysis["spearman_df"]
    jaccard_df = analysis["jaccard_df"]
    swap_df = analysis["swap_df"]
    n_items = len(spearman_df)

    fig.clear()
    fig.set_layout_engine("constrained")
    ax1, ax2 = fig.subplots(1, 2)

    sp_vals = spearman_df.to_numpy()
    sp_vmin = max(0.0, min(0.9, float(np.nanmin(sp_vals)) - 0.02))
    sp_annot = np.array([[f"{sp_vals[i, j]:.4f}" for j in range(n_items)] for i in range(n_items)], dtype=object)
    _draw_annotated_heatmap(
        ax1, spearman_df, sp_vmin, 1.0, "coolwarm", sp_annot,
        "Correlación de Rango de Spearman\n(Orden completo de confiabilidad)",
    )

    j_vals = jaccard_df.to_numpy()
    s_vals = swap_df.to_numpy()
    j_vmin = max(0.0, min(0.8, float(np.nanmin(j_vals)) - 0.03))
    j_annot = np.array(
        [[f"{j_vals[i, j]:.3f}\n({s_vals[i, j]} b)" for j in range(n_items)] for i in range(n_items)],
        dtype=object,
    )
    _draw_annotated_heatmap(
        ax2, jaccard_df, j_vmin, 1.0, "YlGnBu", j_annot,
        f"Similitud de Jaccard del Conjunto Congelado F\n(N={n_len}, K={k_info}; paréntesis = bits intercambiados)",
    )


def plot_similarity_matrices(analysis, n_len, k_info, save_dir, dpi, show, defer_show=False):
    """Figura 2 (CLI): Correlación de rango de Spearman y Similitud de Jaccard."""
    n_items = len(analysis["spearman_df"])
    side = max(5.5, 1.05 * n_items + 2.5)
    fig = plt.figure(figsize=(min(18, 2 * side + 1.5), min(9, side)))
    draw_similarity_matrices(fig, analysis, n_len, k_info)
    _finalize_figure(
        fig, save_dir, f"02_similarity_matrices_N{n_len}_K{k_info}.png", dpi, show,
        use_tight_layout=False, defer_show=defer_show,
    )


def draw_polarization_profiles_and_spectrum(fig, profiles, n_len, k_info):
    """Dibuja la Figura 3 sobre `fig`: curvas ordenadas de confiabilidad (log) y espectro KDE."""
    fig.clear()
    fig.set_layout_engine("constrained")
    ax_ord, ax_kde = fig.subplots(1, 2)
    cmap_tab = plt.get_cmap("tab10")

    pos_bers = [float(np.min(p["ber"][p["ber"] > 0.0])) for p in profiles if np.any(p["ber"] > 0.0)]
    ber_floor = min(1e-7, 0.5 * min(pos_bers)) if pos_bers else 1e-7

    ranks_x = np.arange(1, n_len + 1)
    kde_grid = np.linspace(0.0, 0.5, 400)
    for idx, prof in enumerate(profiles):
        color = cmap_tab(idx % 10)
        ber = prof["ber"]
        order = rank_polar_bit_channels(ber)
        ber_sorted = np.maximum(ber[order], ber_floor)
        pct_trans = 100.0 * float(np.mean((ber >= 1e-3) & (ber <= 0.4)))

        ax_ord.semilogy(ranks_x, ber_sorted, lw=1.9, color=color, label=prof["label"])

        kde_label = f"{prof['label']} (trans. {pct_trans:.1f}%)"
        density, method = compute_spectrum_curve(ber, kde_grid)
        if method == "kde":
            ax_kde.plot(kde_grid, density, color=color, lw=1.9, label=kde_label)
            ax_kde.fill_between(kde_grid, 0.0, density, color=color, alpha=0.10)
        else:
            ber_clipped = np.clip(np.asarray(ber, dtype=np.float64), 0.0, 0.5)
            ax_kde.hist(
                ber_clipped, bins=40, range=(0.0, 0.5), density=True,
                histtype="step", lw=1.8, color=color, label=kde_label,
            )

    ax_ord.axvline(k_info, color="#2f855a", ls="--", lw=1.8, label=f"Corte K = {k_info} (R={k_info/n_len:.3f})")
    ax_ord.axhline(ber_floor, color="#718096", ls=":", lw=1.1, label=f"Piso BER=0 ({ber_floor:.1e})")
    ax_ord.set_title(f"Perfil Ordenado de Confiabilidad — N={n_len}", fontsize=12, fontweight="bold")
    ax_ord.set_xlabel("Rango de bit-canal (1 = más confiable, N = más ruidoso)", fontsize=10.5)
    ax_ord.set_ylabel("BER empírico de bit-canal [escala log]", fontsize=10.5)
    ax_ord.set_xlim(1, n_len)
    ax_ord.set_ylim(ber_floor * 0.6, 0.7)
    ax_ord.grid(True, which="both", linestyle="--", alpha=0.5)
    ax_ord.legend(fontsize=8.5, loc="lower right")

    ax_kde.set_title(f"Espectro de Polarización (Densidad BER) — N={n_len}", fontsize=12, fontweight="bold")
    ax_kde.set_xlabel("Tasa de Error de Bit (BER)", fontsize=10.5)
    ax_kde.set_ylabel("Densidad", fontsize=10.5)
    ax_kde.set_xlim(0.0, 0.5)
    ax_kde.grid(True, linestyle="--", alpha=0.5)
    ax_kde.legend(fontsize=8.5, loc="upper center")


def plot_polarization_profiles_and_spectrum(profiles, n_len, k_info, save_dir, dpi, show, defer_show=False):
    """Figura 3 (CLI): Curvas ordenadas de confiabilidad (log) y espectro de polarización."""
    fig = plt.figure(figsize=(15, 5.5))
    draw_polarization_profiles_and_spectrum(fig, profiles, n_len, k_info)
    _finalize_figure(
        fig, save_dir, f"03_polarization_profiles_N{n_len}_K{k_info}.png", dpi, show,
        use_tight_layout=False, defer_show=defer_show,
    )


def draw_transition_and_contested_bits(fig, analysis, n_len, k_info, top_n=15):
    """Dibuja la Figura 4 sobre `fig`: disputa frente a 3GPP PW y top bit-canales sensibles."""
    pw_ranks = analysis["pw_ranks"]
    freeze_freq = analysis["freeze_freq"]
    rank_std = analysis["rank_std"]
    rank_min = analysis["rank_min"]
    rank_max = analysis["rank_max"]

    fig.clear()
    fig.set_layout_engine("constrained")
    ax_pw, ax_top = fig.subplots(1, 2)

    is_contested = (freeze_freq > 0.0) & (freeze_freq < 1.0)
    ax_pw.scatter(
        pw_ranks[~is_contested], 100.0 * freeze_freq[~is_contested],
        s=14, alpha=0.55, color="#4a5568", label="Consenso unánime (0% o 100%)",
    )
    if np.any(is_contested):
        ax_pw.scatter(
            pw_ranks[is_contested], 100.0 * freeze_freq[is_contested],
            s=30, alpha=0.9, color="#dd6b20", edgecolor="#7b341e", lw=0.5,
            label=f"Bit-canales disputados ({int(np.sum(is_contested))})",
        )
    ax_pw.axvline(k_info, color="#2f855a", ls="--", lw=1.8, label=f"Corte PW K = {k_info}")
    ax_pw.set_title("Disputa de Selección vs. Orden 3GPP PW (β=2^1/4)", fontsize=12, fontweight="bold")
    ax_pw.set_xlabel("Rango en orden universal 3GPP PW (1 = mejor, N = peor)", fontsize=10.5)
    ax_pw.set_ylabel("Frecuencia de congelamiento en perfiles MC [%]", fontsize=10.5)
    ax_pw.set_xlim(1, n_len)
    ax_pw.set_ylim(-5, 108)
    ax_pw.grid(True, linestyle="--", alpha=0.5)
    ax_pw.legend(fontsize=9, loc="upper left")

    n_show = max(1, min(int(top_n), n_len))
    score = (is_contested.astype(np.float64) * 1e6) + rank_std
    top_indices = np.argsort(-score)[:n_show][::-1]

    y_pos = np.arange(n_show)
    if len(analysis["mc_labels"]) > 1:
        for yi, bit_i in enumerate(top_indices):
            c = "#dd6b20" if is_contested[bit_i] else "#2b6cb0"
            ax_top.plot([rank_min[bit_i], rank_max[bit_i]], [yi, yi], color=c, lw=2.6, alpha=0.85)
            ax_top.scatter([rank_min[bit_i], rank_max[bit_i]], [yi, yi], color=c, s=28, zorder=3)
            ax_top.scatter([pw_ranks[bit_i]], [yi], color="#1a202c", marker="x", s=40, zorder=4)
        subtitle = "Barras: rango [mín, máx] entre perfiles MC | × = rango 3GPP PW"
    elif analysis.get("include_pw_ref", True):
        for yi, bit_i in enumerate(top_indices):
            ax_top.plot([rank_min[bit_i], pw_ranks[bit_i]], [yi, yi], color="#dd6b20", lw=2.4, alpha=0.85)
            ax_top.scatter([rank_min[bit_i]], [yi], color="#2b6cb0", s=34, zorder=3, label="MC" if yi == 0 else None)
            ax_top.scatter([pw_ranks[bit_i]], [yi], color="#1a202c", marker="x", s=42, zorder=4, label="3GPP PW" if yi == 0 else None)
        subtitle = "Desplazamiento de rango: MC (●) vs. 3GPP PW (×)"
    else:
        for yi, bit_i in enumerate(top_indices):
            ax_top.scatter([rank_min[bit_i]], [yi], color="#2b6cb0", s=34, zorder=3, label="MC" if yi == 0 else None)
        subtitle = "Perfil único MC (sin referencia 3GPP PW)"

    ax_top.axvline(k_info, color="#2f855a", ls="--", lw=1.8, label=f"Corte K = {k_info}")
    ax_top.set_yticks(y_pos)
    ax_top.set_yticklabels(
        [f"i={bit_i:4d} ({100.0 * freeze_freq[bit_i]:4.0f}% F)" for bit_i in top_indices],
        fontsize=8.5,
    )
    ax_top.set_title(f"Top {n_show} Bit-Canales Más Sensibles al Canal\n{subtitle}", fontsize=11, fontweight="bold")
    ax_top.set_xlabel("Posición de rango (1 = más confiable, N = más ruidoso)", fontsize=10.5)
    ax_top.grid(True, axis="x", linestyle="--", alpha=0.5)
    ax_top.legend(fontsize=8.5, loc="best")


def plot_transition_and_contested_bits(analysis, n_len, k_info, save_dir, dpi, show, top_n=15, defer_show=False):
    """Figura 4 (CLI): Concentración del desacuerdo en torno al corte K y top bit-canales."""
    fig = plt.figure(figsize=(15, 5.5))
    draw_transition_and_contested_bits(fig, analysis, n_len, k_info, top_n=top_n)
    _finalize_figure(
        fig, save_dir, f"04_transition_contested_N{n_len}_K{k_info}.png", dpi, show,
        use_tight_layout=False, defer_show=defer_show,
    )


# =====================================================================
# 5. INTERFAZ CLI PRINCIPAL
# =====================================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Analiza y compara la selección de bits congelados Polar desde CSVs BER_bits (v1)."
    )
    parser.add_argument(
        "-f", "--folder", default=None,
        help="Carpeta con archivos *_BER_bits_*.csv (por defecto busca results_<N>, results_* o '.').",
    )
    parser.add_argument(
        "--pattern", default="*_BER_bits_*.csv",
        help="Patrón glob de archivos CSV (por defecto: '*_BER_bits_*.csv').",
    )
    parser.add_argument(
        "-N", "--block-length", type=int, default=None,
        help="Longitud del código Polar N (si se omite, se infiere del primer CSV válido).",
    )
    parser.add_argument(
        "-K", "--info-bits", type=int, default=None,
        help="Bits de información K (si se omite, usa --rate o K de metadatos / N//2).",
    )
    parser.add_argument(
        "-R", "--rate", type=float, default=None,
        help="Tasa nominal R = K/N en (0, 1) (se ignora si se pasa --K).",
    )
    parser.add_argument(
        "--no-pw-ref", action="store_true",
        help="Omitir la fila/columna de referencia analítica 3GPP Polarization Weight (β=2^(1/4)).",
    )
    parser.add_argument(
        "--top-contested", type=int, default=15,
        help="Cantidad de bit-canales más sensibles mostrados en la Figura 4 (por defecto: 15).",
    )
    parser.add_argument(
        "--save-dir", default=None,
        help="Carpeta donde guardar las figuras PNG y los archivos CSV de cada gráfica (opcional).",
    )
    parser.add_argument(
        "--csv-dir", default=None,
        help="Carpeta destino solo para los CSVs de cada gráfica (por defecto: --save-dir o <folder>/analysis_N<N>_K<K>).",
    )
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Desactiva la exportación automática de archivos CSV con los datos de cada gráfica.",
    )
    parser.add_argument(
        "--dpi", type=int, default=180,
        help="Resolución DPI al guardar figuras con --save-dir (por defecto: 180).",
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="No abrir ventanas interactivas de Matplotlib (útil con --save-dir en modo headless).",
    )
    return parser.parse_args(argv)


def resolve_k_info(args, n_len, profiles):
    """Determina K a partir de --K, --rate, metadatos consistentes o R=0.5 por defecto."""
    if args.info_bits is not None:
        k_val = int(args.info_bits)
    elif args.rate is not None:
        k_val = int(round(n_len * float(args.rate)))
    else:
        meta_ks = set()
        for prof in profiles:
            k_str = prof["meta"].get("K")
            if k_str is not None:
                try:
                    meta_ks.add(int(k_str))
                except ValueError:
                    pass
        k_val = next(iter(meta_ks)) if len(meta_ks) == 1 else (n_len // 2)

    if not (1 <= k_val < n_len):
        raise ValueError(f"K ({k_val}) debe cumplir 1 <= K < N ({n_len}).")
    return k_val


def main(argv=None):
    args = parse_args(argv)
    if args.block_length is not None and (args.block_length < 2 or (args.block_length & (args.block_length - 1)) != 0):
        print(f"❌ Error: N ({args.block_length}) debe ser una potencia de 2 >= 2.")
        return 1
    if args.top_contested < 1:
        print(f"❌ Error: --top-contested ({args.top_contested}) debe ser >= 1.")
        return 1
    if args.dpi < 1:
        print(f"❌ Error: --dpi ({args.dpi}) debe ser >= 1.")
        return 1

    used_dir, file_paths = discover_csv_paths(args.folder, args.pattern, target_n=args.block_length)
    if not file_paths:
        print(
            f"❌ No se encontraron archivos que coincidan con '{args.pattern}' "
            f"en '{used_dir}' (ni en carpetas results_*)."
        )
        print("   Genere perfiles BER_bits en polar_sim_gui.py o polar_sim_lab.ipynb, o especifique --folder <ruta>.")
        return 1

    profiles, n_len = load_ber_profiles(file_paths, expected_n=args.block_length)
    if not profiles or n_len is None:
        print("❌ No se pudo cargar ningún perfil BER_bits válido.")
        return 1

    try:
        k_info = resolve_k_info(args, n_len, profiles)
    except ValueError as exc:
        print(f"❌ Error: {exc}")
        return 1
    n_frozen = n_len - k_info

    print("=" * 72)
    print(f"Análisis de Bits Congelados Polar | Carpeta: {used_dir}")
    print(f"N = {n_len} | K = {k_info} (R = {k_info / n_len:.3f}) | Congelados (N - K) = {n_frozen} | Perfiles = {len(profiles)}")
    print("=" * 72)

    analysis = compute_analysis_tables(
        profiles, n_len=n_len, k_info=k_info, include_pw_ref=not args.no_pw_ref
    )

    summary_df = analysis["summary_df"]
    print("\n--- Resumen Cuantitativo por Perfil ---")
    print(summary_df.to_string(index=False))

    freeze_freq = analysis["freeze_freq"]
    n_common_frozen = int(np.sum(freeze_freq == 1.0))
    n_contested = int(np.sum((freeze_freq > 0.0) & (freeze_freq < 1.0)))
    print(
        f"\n--- Consenso entre Perfiles MC ({len(profiles)}) ---\n"
        f"• Congelados comunes (100%): {n_common_frozen}/{n_frozen} ({100.0 * n_common_frozen / n_frozen:.1f}%)\n"
        f"• Bit-canales disputados (0% < freq < 100%): {n_contested}/{n_len}"
    )

    if not args.no_csv:
        csv_dir = args.csv_dir or args.save_dir or os.path.join(used_dir, f"analysis_N{n_len}_K{k_info}")
        export_graphic_csvs(
            profiles, analysis, n_len=n_len, k_info=k_info,
            csv_dir=csv_dir, used_dir=used_dir, top_n=args.top_contested,
        )

    show_figs = not args.no_show
    try:
        plot_frozen_heatmap_and_consensus(
            analysis, n_len, k_info, args.save_dir, args.dpi, show_figs, defer_show=show_figs
        )
        plot_similarity_matrices(
            analysis, n_len, k_info, args.save_dir, args.dpi, show_figs, defer_show=show_figs
        )
        plot_polarization_profiles_and_spectrum(
            profiles, n_len, k_info, args.save_dir, args.dpi, show_figs, defer_show=show_figs
        )
        plot_transition_and_contested_bits(
            analysis, n_len, k_info, args.save_dir, args.dpi, show_figs,
            top_n=args.top_contested, defer_show=show_figs,
        )
        if show_figs:
            plt.show()
    finally:
        if show_figs:
            plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
