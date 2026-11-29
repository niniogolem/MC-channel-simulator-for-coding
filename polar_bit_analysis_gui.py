"""Interfaz gráfica PyQt6 para el análisis comparativo de bits congelados Polar (v1).

Reutiliza los motores de carga, métricas, visualización y exportación CSV de
`polar_bit_analysis.py` para ofrecer selección interactiva de perfiles `BER_bits`,
exploración en pestañas de las 4 figuras multi-panel, tabla resumen ordenable y
exportación en un clic a PNG y CSV (con cabecera de metadatos v1).

Uso:
    python polar_bit_analysis_gui.py
    python polar_bit_analysis_gui.py --folder results_512
"""

import argparse
from datetime import datetime
import os
import sys

# En entornos Conda sobre Linux, fontconfig y libxkbcommon pueden no hallar su configuración.
# Se prioriza el prefijo del entorno (sys.prefix) para evitar avisos por versión de fontconfig.
if sys.platform.startswith("linux"):
    for _fc_dir in (os.path.join(sys.prefix, "etc", "fonts"), "/etc/fonts"):
        _fc_file = os.path.join(_fc_dir, "fonts.conf")
        if os.path.isfile(_fc_file):
            os.environ.setdefault("FONTCONFIG_FILE", _fc_file)
            os.environ.setdefault("FONTCONFIG_PATH", _fc_dir)
            break
    for _x11_loc in (os.path.join(sys.prefix, "share", "X11", "locale"), "/usr/share/X11/locale"):
        if os.path.isfile(os.path.join(_x11_loc, "compose.dir")):
            os.environ.setdefault("XLOCALEDIR", _x11_loc)
            break

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

import polar_bit_analysis as pba


PREDEFINED_RATES = [
    ("1/8 (0.125)", 1 / 8),
    ("1/4 (0.250)", 1 / 4),
    ("1/3 (0.333)", 1 / 3),
    ("3/8 (0.375)", 3 / 8),
    ("1/2 (0.500)", 1 / 2),
    ("5/8 (0.625)", 5 / 8),
    ("2/3 (0.667)", 2 / 3),
    ("3/4 (0.750)", 3 / 4),
    ("5/6 (0.833)", 5 / 6),
    ("7/8 (0.875)", 7 / 8),
]


class NumericTableWidgetItem(QTableWidgetItem):
    """QTableWidgetItem con ordenamiento numérico correcto para columnas cuantitativas."""

    def __init__(self, text):
        super().__init__(text)
        try:
            self._num_val = float(text)
            self._is_num = np.isfinite(self._num_val)
        except (TypeError, ValueError):
            self._num_val = 0.0
            self._is_num = False

    def __lt__(self, other):
        if isinstance(other, NumericTableWidgetItem):
            if self._is_num and other._is_num:
                return self._num_val < other._num_val
            # Orden débil estricto: los valores numéricos preceden siempre a los no numéricos.
            if self._is_num != other._is_num:
                return self._is_num
        return super().__lt__(other)


class PlotTabWidget(QWidget):
    """Pestaña reutilizable con FigureCanvas, barra de navegación Matplotlib y exportación."""

    def __init__(self, fig_key, png_stem, parent=None):
        super().__init__(parent)
        self.fig_key = fig_key
        self.png_stem = png_stem

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.fig = Figure(figsize=(11, 6), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

    def clear_with_placeholder(self, message):
        """Muestra un mensaje centrado cuando no hay perfiles activos."""
        self.fig.clear()
        self.fig.set_layout_engine(None)
        ax = self.fig.add_subplot(111)
        ax.axis("off")
        ax.text(
            0.5, 0.5, message,
            ha="center", va="center", fontsize=12, color="#6c757d",
            transform=ax.transAxes,
        )
        self.canvas.draw()


class PolarBitAnalysisGUI(QMainWindow):
    """Ventana principal PyQt6 para analizar perfiles BER_bits y exportar gráficas/CSVs."""

    def __init__(self, initial_folder=None):
        super().__init__()
        self.setWindowTitle("Analizador de Polarización y Bits Congelados Polar (v1)")
        self.resize(1440, 900)

        self.current_folder = ""
        self.all_profiles = []
        self.current_n = None
        self.current_analysis = None
        self._syncing_controls = False

        self.init_ui()
        self.init_status_bar()
        self.auto_load_initial_folder(initial_folder)

    # -----------------------------------------------------------------
    # CONSTRUCCIÓN DE LA INTERFAZ
    # -----------------------------------------------------------------

    @staticmethod
    def _styled_button(text, bg_color, callback):
        btn = QPushButton(text)
        btn.setStyleSheet(
            f"QPushButton {{ background-color: {bg_color}; color: white; font-weight: bold; padding: 7px; }}"
            "QPushButton:disabled { background-color: #9aa5b1; color: #eceff1; }"
        )
        btn.clicked.connect(callback)
        return btn

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        left_layout.addWidget(self._build_files_group())
        left_layout.addWidget(self._build_params_group())
        left_layout.addWidget(self._build_export_group())
        left_layout.addWidget(self._build_log_group(), stretch=1)

        scroll_area.setWidget(left_widget)
        splitter.addWidget(scroll_area)
        splitter.addWidget(self._build_right_tabs())
        splitter.setSizes([400, 1040])

    def _build_files_group(self):
        grp = QGroupBox("1. Perfiles BER_bits (Formato CSV v1)")
        layout = QVBoxLayout(grp)

        folder_row = QHBoxLayout()
        self.edit_folder = QLineEdit()
        self.edit_folder.setReadOnly(True)
        self.edit_folder.setPlaceholderText("Seleccione una carpeta con *_BER_bits_*.csv...")
        self.btn_open_folder = QPushButton("📂 Carpeta...")
        self.btn_open_folder.setToolTip("Abrir una carpeta y cargar todos los archivos *_BER_bits_*.csv válidos.")
        self.btn_open_folder.clicked.connect(self.open_folder_dialog)
        folder_row.addWidget(self.edit_folder, stretch=1)
        folder_row.addWidget(self.btn_open_folder)
        layout.addLayout(folder_row)

        add_row = QHBoxLayout()
        self.btn_add_files = QPushButton("➕ Agregar CSVs...")
        self.btn_add_files.setToolTip("Añadir archivos BER_bits específicos a la comparación actual.")
        self.btn_add_files.clicked.connect(self.add_files_dialog)
        self.btn_reload = QPushButton("🔄 Recargar")
        self.btn_reload.setToolTip("Recargar la carpeta activa desde disco.")
        self.btn_reload.clicked.connect(self.reload_current_folder)
        add_row.addWidget(self.btn_add_files)
        add_row.addWidget(self.btn_reload)
        layout.addLayout(add_row)

        self.list_profiles = QListWidget()
        self.list_profiles.setMinimumHeight(175)
        self.list_profiles.itemChanged.connect(self.on_profile_selection_changed)
        layout.addWidget(self.list_profiles)

        sel_row = QHBoxLayout()
        btn_all = QPushButton("Todos")
        btn_all.clicked.connect(lambda: self.set_all_profiles_checked(True))
        btn_none = QPushButton("Ninguno")
        btn_none.clicked.connect(lambda: self.set_all_profiles_checked(False))
        btn_clear = QPushButton("Limpiar lista")
        btn_clear.clicked.connect(self.clear_profiles)
        sel_row.addWidget(btn_all)
        sel_row.addWidget(btn_none)
        sel_row.addWidget(btn_clear)
        layout.addLayout(sel_row)

        self.lbl_dataset_info = QLabel("Sin perfiles cargados")
        self.lbl_dataset_info.setStyleSheet("color: #495057; font-size: 11px;")
        layout.addWidget(self.lbl_dataset_info)
        return grp

    def _build_params_group(self):
        grp = QGroupBox("2. Parámetros de Análisis")
        form = QFormLayout(grp)

        self.combo_rate = QComboBox()
        for lbl, val in PREDEFINED_RATES:
            self.combo_rate.addItem(lbl, val)
        self.combo_rate.addItem("Personalizada", None)
        self.combo_rate.setCurrentText("1/2 (0.500)")
        self.combo_rate.currentIndexChanged.connect(self.on_rate_changed)

        self.spin_K = QSpinBox()
        self.spin_K.setRange(1, 8191)
        self.spin_K.setValue(256)
        self.spin_K.valueChanged.connect(self.on_K_changed)

        self.lbl_rate_summary = QLabel("N = — | K = — | Congelados = —")
        self.lbl_rate_summary.setStyleSheet("color: #495057; font-size: 11px;")

        self.chk_pw_ref = QCheckBox("Incluir referencia 3GPP PW (β = 2^(1/4))")
        self.chk_pw_ref.setChecked(True)
        self.chk_pw_ref.toggled.connect(self.refresh_analysis)

        self.spin_top_contested = QSpinBox()
        self.spin_top_contested.setRange(5, 64)
        self.spin_top_contested.setValue(15)
        self.spin_top_contested.valueChanged.connect(self.refresh_analysis)

        form.addRow("Tasa nominal (R = K/N):", self.combo_rate)
        form.addRow("Bits de información (K):", self.spin_K)
        form.addRow("Distribución:", self.lbl_rate_summary)
        form.addRow("", self.chk_pw_ref)
        form.addRow("Top sensibles (Fig. 4):", self.spin_top_contested)
        return grp

    def _build_export_group(self):
        grp = QGroupBox("3. Exportación de Gráficas y CSVs")
        layout = QVBoxLayout(grp)

        dpi_row = QHBoxLayout()
        dpi_row.addWidget(QLabel("Resolución PNG [DPI]:"))
        self.spin_dpi = QSpinBox()
        self.spin_dpi.setRange(100, 600)
        self.spin_dpi.setSingleStep(20)
        self.spin_dpi.setValue(180)
        dpi_row.addWidget(self.spin_dpi)
        layout.addLayout(dpi_row)

        self.btn_export_csvs = self._styled_button(
            "💾 Exportar CSVs de las 4 Gráficas (8 CSVs)...", "#0275d8", self.export_csvs_dialog
        )
        self.btn_export_all = self._styled_button(
            "🖼️ Exportar Todo (4 PNGs + 8 CSVs)...", "#5cb85c", self.export_all_dialog
        )
        self.btn_export_current_png = QPushButton("📷 Guardar Gráfica Actual (PNG)...")
        self.btn_export_current_png.clicked.connect(self.export_current_png_dialog)

        layout.addWidget(self.btn_export_csvs)
        layout.addWidget(self.btn_export_all)
        layout.addWidget(self.btn_export_current_png)
        return grp

    def _build_log_group(self):
        grp = QGroupBox("Registro de Actividad")
        layout = QVBoxLayout(grp)
        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(1000)
        self.log_console.setMinimumHeight(110)
        self.log_console.setStyleSheet(
            'background-color: #1e1e1e; color: #d4d4d4; font-family: Consolas, "Courier New", monospace; font-size: 11px;'
        )
        layout.addWidget(self.log_console)
        return grp

    def _build_right_tabs(self):
        self.tabs = QTabWidget()

        # Tab 0: Resumen Cuantitativo + Consenso
        summary_tab = QWidget()
        sum_layout = QVBoxLayout(summary_tab)

        self.lbl_consensus_banner = QLabel("Cargue perfiles BER_bits para iniciar el análisis.")
        self.lbl_consensus_banner.setStyleSheet(
            "background-color: #eef4fb; color: #1b3a6b; padding: 8px 12px; "
            "border-radius: 4px; font-weight: bold; font-size: 12px;"
        )
        sum_layout.addWidget(self.lbl_consensus_banner)

        self.table_summary = QTableWidget()
        self.table_summary.setAlternatingRowColors(True)
        self.table_summary.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_summary.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_summary.setSortingEnabled(True)
        sum_layout.addWidget(self.table_summary, stretch=1)

        self.tabs.addTab(summary_tab, "📋 Resumen Cuantitativo")

        # Tabs 1..4: Las 4 gráficas interactivas
        self.tab_fig1 = PlotTabWidget("fig1", "01_frozen_heatmap")
        self.tab_fig2 = PlotTabWidget("fig2", "02_similarity_matrices")
        self.tab_fig3 = PlotTabWidget("fig3", "03_polarization_profiles")
        self.tab_fig4 = PlotTabWidget("fig4", "04_transition_contested")
        self.plot_tabs = [self.tab_fig1, self.tab_fig2, self.tab_fig3, self.tab_fig4]

        self.tabs.addTab(self.tab_fig1, "1. Mapa de Congelados")
        self.tabs.addTab(self.tab_fig2, "2. Similitud (Spearman / Jaccard)")
        self.tabs.addTab(self.tab_fig3, "3. Polarización y Espectro")
        self.tabs.addTab(self.tab_fig4, "4. Transición y Controvertidos")
        self.tabs.currentChanged.connect(self.update_export_buttons)
        return self.tabs

    def init_status_bar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.lbl_status = QLabel("Listo")
        sb.addWidget(self.lbl_status, stretch=1)

    # -----------------------------------------------------------------
    # REGISTRO Y CARGA DE PERFILES
    # -----------------------------------------------------------------

    def log(self, message):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_console.appendPlainText(f"[{ts}] {message}")

    def auto_load_initial_folder(self, initial_folder):
        used_dir, paths = pba.discover_csv_paths(initial_folder, "*_BER_bits_*.csv")
        if paths:
            self.load_files(paths, folder=used_dir, replace=True, silent_empty=True)
        else:
            self.clear_views("Seleccione una carpeta o agregue archivos *_BER_bits_*.csv (formato v1).")
            self.update_export_buttons()

    def open_folder_dialog(self):
        start_dir = self.current_folder if os.path.isdir(self.current_folder) else os.getcwd()
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar carpeta con CSVs BER_bits", start_dir)
        if not folder:
            return
        _, paths = pba.discover_csv_paths(folder, "*_BER_bits_*.csv")
        if not paths:
            QMessageBox.information(
                self, "Sin Archivos BER_bits",
                f"No se encontraron archivos '*_BER_bits_*.csv' en:\n{folder}",
            )
            return
        self.load_files(paths, folder=folder, replace=True)

    def reload_current_folder(self):
        if not self.current_folder or not os.path.isdir(self.current_folder):
            self.open_folder_dialog()
            return
        _, paths = pba.discover_csv_paths(self.current_folder, "*_BER_bits_*.csv")
        if paths:
            self.load_files(paths, folder=self.current_folder, replace=True)
        else:
            self.clear_profiles()
            self.log(f"⚠️ No se encontraron archivos '*_BER_bits_*.csv' en: {self.current_folder}")

    def add_files_dialog(self):
        start_dir = self.current_folder if os.path.isdir(self.current_folder) else os.getcwd()
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Agregar archivos CSV de BER_bits (v1)", start_dir,
            "Archivos CSV (*.csv);;Todos los archivos (*)",
        )
        if not paths:
            return
        folder = self.current_folder or os.path.dirname(paths[0])
        self.load_files(paths, folder=folder, replace=(len(self.all_profiles) == 0))

    def load_files(self, file_paths, folder="", replace=True, silent_empty=False):
        expected_n = None if replace else self.current_n
        load_warnings = []
        loaded, inferred_n = pba.load_ber_profiles(
            file_paths, expected_n=expected_n, warnings_out=load_warnings
        )
        for w_msg in load_warnings:
            self.log(w_msg)
        skipped = len(file_paths) - len(loaded)

        if not loaded:
            msg = (
                "Ninguno de los archivos seleccionados es un CSV BER_bits válido en formato v1 "
                "(requiere cabecera de metadatos '# clave: valor' con 'export_type: ber_bits'"
                + (f" y longitud N={expected_n}" if expected_n else "") + ")."
            )
            if not self.all_profiles:
                self.clear_views("Seleccione una carpeta o agregue archivos *_BER_bits_*.csv válidos (formato v1).")
                self.update_export_buttons()
            if silent_empty:
                self.log(f"⚠️ {msg}")
            else:
                QMessageBox.warning(self, "Sin Perfiles Válidos", msg)
            return

        preserved_checks = None
        if replace:
            self.all_profiles = loaded
            self.current_n = inferred_n
            self.current_folder = folder or os.path.dirname(loaded[0]["path"])
            self.edit_folder.setText(self.current_folder)
            self._sync_controls_for_loaded_n()
            self._populate_profile_list()
            self.log(
                f"📂 Cargados {len(loaded)} perfil(es) (N={self.current_n})"
                + (f"; {skipped} archivo(s) omitido(s)." if skipped > 0 else ".")
            )
        else:
            preserved_checks = {}
            for row in range(self.list_profiles.count()):
                item = self.list_profiles.item(row)
                if item is not None:
                    idx = item.data(Qt.ItemDataRole.UserRole)
                    if idx is not None and 0 <= idx < len(self.all_profiles):
                        preserved_checks[os.path.realpath(self.all_profiles[idx]["path"])] = item.checkState()

            n_changed = self.current_n is None or self.current_n != inferred_n
            if self.current_n is None:
                self.current_n = inferred_n
            existing_paths = {os.path.realpath(p["path"]) for p in self.all_profiles}
            added = [p for p in loaded if os.path.realpath(p["path"]) not in existing_paths]
            duplicates = len(loaded) - len(added)
            self.all_profiles.extend(added)
            for p in self.all_profiles:
                p["label"] = pba.build_profile_label(p["meta"], p["path"])
            pba.deduplicate_labels(self.all_profiles)
            if not self.current_folder and folder:
                self.current_folder = folder
                self.edit_folder.setText(self.current_folder)
            if n_changed:
                self._sync_controls_for_loaded_n()
            self._populate_profile_list(preserved_checks=preserved_checks)
            extras = []
            if duplicates > 0:
                extras.append(f"{duplicates} ya cargado(s)")
            if skipped > 0:
                extras.append(f"{skipped} archivo(s) omitido(s)")
            suffix = ("; " + ", ".join(extras) + ".") if extras else "."
            self.log(f"➕ Agregados {len(added)} perfil(es) nuevo(s) (N={self.current_n}){suffix}")

        self.refresh_analysis()

    def _sync_controls_for_loaded_n(self):
        n_len = self.current_n
        if n_len is None:
            return
        self._syncing_controls = True
        try:
            self.spin_K.setRange(1, n_len - 1)
            meta_ks = set()
            for prof in self.all_profiles:
                k_str = prof["meta"].get("K")
                if k_str is not None:
                    try:
                        meta_ks.add(int(k_str))
                    except ValueError:
                        pass
            target_k = next(iter(meta_ks)) if len(meta_ks) == 1 else (n_len // 2)
            target_k = max(1, min(n_len - 1, target_k))
            self.spin_K.setValue(target_k)
            self._match_rate_combo_to_K(n_len, target_k)
        finally:
            self._syncing_controls = False

    def _match_rate_combo_to_K(self, n_len, k_val):
        for idx in range(self.combo_rate.count()):
            r_val = self.combo_rate.itemData(idx)
            if r_val is not None and int(round(n_len * r_val)) == k_val:
                self.combo_rate.setCurrentIndex(idx)
                return
        custom_idx = self.combo_rate.findData(None)
        if custom_idx >= 0:
            self.combo_rate.setCurrentIndex(custom_idx)

    def _populate_profile_list(self, preserved_checks=None):
        self._syncing_controls = True
        try:
            self.list_profiles.clear()
            for idx, prof in enumerate(self.all_profiles):
                item = QListWidgetItem(prof["label"])
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                abs_path = os.path.realpath(prof["path"])
                state = (
                    preserved_checks.get(abs_path, Qt.CheckState.Checked)
                    if preserved_checks is not None else Qt.CheckState.Checked
                )
                item.setCheckState(state)
                item.setData(Qt.ItemDataRole.UserRole, idx)
                item.setToolTip(prof["path"])
                self.list_profiles.addItem(item)
        finally:
            self._syncing_controls = False

    def get_active_profiles(self):
        active = []
        for row in range(self.list_profiles.count()):
            item = self.list_profiles.item(row)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                idx = item.data(Qt.ItemDataRole.UserRole)
                if idx is not None and 0 <= idx < len(self.all_profiles):
                    active.append(self.all_profiles[idx])
        return active

    def set_all_profiles_checked(self, checked):
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self._syncing_controls = True
        try:
            for row in range(self.list_profiles.count()):
                item = self.list_profiles.item(row)
                if item is not None:
                    item.setCheckState(state)
        finally:
            self._syncing_controls = False
        self.refresh_analysis()

    def clear_profiles(self):
        self.all_profiles = []
        self.current_n = None
        self.current_analysis = None
        self.list_profiles.clear()
        self.lbl_dataset_info.setText("Sin perfiles cargados")
        self.clear_views("Lista vacía. Seleccione una carpeta o agregue archivos *_BER_bits_*.csv.")
        self.update_export_buttons()

    # -----------------------------------------------------------------
    # EVENTOS DE CONTROLES Y ACTUALIZACIÓN DE GRÁFICAS
    # -----------------------------------------------------------------

    def on_profile_selection_changed(self, _item):
        if not self._syncing_controls:
            self.refresh_analysis()

    def on_rate_changed(self):
        if self._syncing_controls or self.current_n is None:
            return
        rate_val = self.combo_rate.currentData()
        if rate_val is None:
            return
        self._syncing_controls = True
        try:
            k_val = max(1, min(self.current_n - 1, int(round(self.current_n * rate_val))))
            self.spin_K.setValue(k_val)
        finally:
            self._syncing_controls = False
        self.refresh_analysis()

    def on_K_changed(self):
        if self._syncing_controls or self.current_n is None:
            return
        self._syncing_controls = True
        try:
            self._match_rate_combo_to_K(self.current_n, self.spin_K.value())
        finally:
            self._syncing_controls = False
        self.refresh_analysis()

    def clear_views(self, message):
        self.lbl_consensus_banner.setText(message)
        self.table_summary.setRowCount(0)
        self.table_summary.setColumnCount(0)
        self.lbl_rate_summary.setText("N = — | K = — | Congelados = —")
        for tab in self.plot_tabs:
            tab.clear_with_placeholder(message)
        self.lbl_status.setText(message)

    def update_export_buttons(self):
        has_data = self.current_analysis is not None
        self.btn_export_csvs.setEnabled(has_data)
        self.btn_export_all.setEnabled(has_data)
        is_plot_tab = self.tabs.currentIndex() >= 1
        self.btn_export_current_png.setEnabled(has_data and is_plot_tab)

    def refresh_analysis(self):
        if self._syncing_controls:
            return
        active = self.get_active_profiles()
        if not active or self.current_n is None:
            self.current_analysis = None
            self.lbl_dataset_info.setText(
                f"N = {self.current_n or '—'} | 0 / {len(self.all_profiles)} perfiles activos"
            )
            self.clear_views("Marque al menos un perfil BER_bits en la lista izquierda.")
            self.update_export_buttons()
            return

        n_len = self.current_n
        k_info = max(1, min(n_len - 1, self.spin_K.value()))
        n_frozen = n_len - k_info
        include_pw = self.chk_pw_ref.isChecked()
        top_n = self.spin_top_contested.value()

        self.lbl_dataset_info.setText(
            f"N = {n_len} | {len(active)} / {len(self.all_profiles)} perfiles activos"
        )
        self.lbl_rate_summary.setText(
            f"N = {n_len} | K = {k_info} (R = {k_info / n_len:.3f}) | Congelados = {n_frozen}"
        )

        analysis = pba.compute_analysis_tables(
            active, n_len=n_len, k_info=k_info, include_pw_ref=include_pw
        )
        self.current_analysis = analysis

        self._populate_summary_table(analysis["summary_df"])

        freeze_freq = analysis["freeze_freq"]
        n_common = int(np.sum(freeze_freq == 1.0))
        n_contested = int(np.sum((freeze_freq > 0.0) & (freeze_freq < 1.0)))
        self.lbl_consensus_banner.setText(
            f"N={n_len}, K={k_info} (R={k_info/n_len:.3f}) | Perfiles MC activos: {len(active)} | "
            f"Congelados comunes (100%): {n_common}/{n_frozen} ({100.0 * n_common / n_frozen:.1f}%) | "
            f"Bit-canales disputados: {n_contested}/{n_len}"
        )

        # Redibuja las 4 figuras interactivas usando los mismos motores que el CLI
        pba.draw_frozen_heatmap_and_consensus(self.tab_fig1.fig, analysis, n_len, k_info)
        self.tab_fig1.canvas.draw()

        pba.draw_similarity_matrices(self.tab_fig2.fig, analysis, n_len, k_info)
        self.tab_fig2.canvas.draw()

        pba.draw_polarization_profiles_and_spectrum(self.tab_fig3.fig, active, n_len, k_info)
        self.tab_fig3.canvas.draw()

        pba.draw_transition_and_contested_bits(self.tab_fig4.fig, analysis, n_len, k_info, top_n=top_n)
        self.tab_fig4.canvas.draw()

        self.lbl_status.setText(
            f"Análisis actualizado: {len(active)} perfil(es), N={n_len}, K={k_info}, {n_contested} bit-canales disputados."
        )
        self.update_export_buttons()

    def _populate_summary_table(self, df):
        self.table_summary.setSortingEnabled(False)
        self.table_summary.clear()
        self.table_summary.setRowCount(len(df))
        self.table_summary.setColumnCount(len(df.columns))
        self.table_summary.setHorizontalHeaderLabels([str(c) for c in df.columns])

        for r in range(len(df)):
            for c, col_name in enumerate(df.columns):
                val = str(df.iloc[r, c])
                item = NumericTableWidgetItem(val)
                if c >= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table_summary.setItem(r, c, item)

        header = self.table_summary.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            header.setStretchLastSection(True)
        self.table_summary.setSortingEnabled(True)

    # -----------------------------------------------------------------
    # EXPORTACIÓN (CSVs DE LAS 4 GRÁFICAS + PNGs)
    # -----------------------------------------------------------------

    def _default_export_dir(self):
        base = self.current_folder if os.path.isdir(self.current_folder) else os.getcwd()
        return os.path.join(base, f"analysis_N{self.current_n}_K{self.spin_K.value()}")

    def _prompt_export_dir(self, title):
        default_dir = self._default_export_dir()
        parent = os.path.dirname(default_dir) if not os.path.isdir(default_dir) else default_dir
        chosen = QFileDialog.getExistingDirectory(self, title, parent)
        return chosen or None

    def export_csvs_dialog(self):
        active = self.get_active_profiles()
        if not active or self.current_analysis is None:
            return
        out_dir = self._prompt_export_dir("Seleccionar carpeta para exportar los 8 CSVs")
        if not out_dir:
            return
        try:
            paths = pba.export_graphic_csvs(
                active,
                self.current_analysis,
                n_len=self.current_n,
                k_info=self.spin_K.value(),
                csv_dir=out_dir,
                used_dir=self.current_folder,
                top_n=self.spin_top_contested.value(),
                source="polar_bit_analysis_gui.py",
            )
            self.log(f"💾 Exportados {len(paths)} archivos CSV en: {out_dir}")
            self.lbl_status.setText(f"{len(paths)} CSVs exportados en {out_dir}")
            QMessageBox.information(
                self, "CSVs Exportados",
                f"Se guardaron {len(paths)} archivos CSV (con metadatos v1) en:\n{out_dir}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error al Exportar CSVs", str(exc))

    def export_all_dialog(self):
        active = self.get_active_profiles()
        if not active or self.current_analysis is None:
            return
        out_dir = self._prompt_export_dir("Seleccionar carpeta para exportar 4 PNGs + 8 CSVs")
        if not out_dir:
            return
        try:
            n_len = self.current_n
            k_info = self.spin_K.value()
            dpi = self.spin_dpi.value()
            csv_paths = pba.export_graphic_csvs(
                active,
                self.current_analysis,
                n_len=n_len,
                k_info=k_info,
                csv_dir=out_dir,
                used_dir=self.current_folder,
                top_n=self.spin_top_contested.value(),
                source="polar_bit_analysis_gui.py",
            )
            png_paths = []
            for tab in self.plot_tabs:
                png_path = os.path.join(out_dir, f"{tab.png_stem}_N{n_len}_K{k_info}.png")
                tab.fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
                png_paths.append(png_path)
            self.log(f"🖼️ Exportados {len(png_paths)} PNGs ({dpi} DPI) y {len(csv_paths)} CSVs en: {out_dir}")
            self.lbl_status.setText(f"Exportación completa: {len(png_paths)} PNGs + {len(csv_paths)} CSVs")
            QMessageBox.information(
                self, "Exportación Completa",
                f"Se guardaron {len(png_paths)} figuras PNG ({dpi} DPI) y {len(csv_paths)} CSVs en:\n{out_dir}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error en Exportación", str(exc))

    def export_current_png_dialog(self):
        idx = self.tabs.currentIndex() - 1
        if idx < 0 or idx >= len(self.plot_tabs) or self.current_analysis is None:
            return
        tab = self.plot_tabs[idx]
        default_name = f"{tab.png_stem}_N{self.current_n}_K{self.spin_K.value()}.png"
        base = self.current_folder if os.path.isdir(self.current_folder) else os.getcwd()
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Guardar gráfica actual como PNG",
            os.path.join(base, default_name),
            "Imágenes PNG (*.png);;Todos los archivos (*)",
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".png"):
            file_path += ".png"
        try:
            dpi = self.spin_dpi.value()
            tab.fig.savefig(file_path, dpi=dpi, bbox_inches="tight")
            self.log(f"📷 Gráfica guardada ({dpi} DPI): {file_path}")
            self.lbl_status.setText(f"Gráfica guardada en {file_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Error al Guardar PNG", str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Interfaz gráfica PyQt6 para analizar perfiles BER_bits Polar (v1)."
    )
    parser.add_argument(
        "-f", "--folder", default=None,
        help="Carpeta inicial con archivos *_BER_bits_*.csv a cargar al abrir la ventana.",
    )
    args, qt_args = parser.parse_known_args(argv)

    app = QApplication([sys.argv[0]] + qt_args)
    window = PolarBitAnalysisGUI(initial_folder=args.folder)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
