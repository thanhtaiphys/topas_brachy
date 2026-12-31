"""topas_brachy v2.0 — PySide6 Qt6 + VTK/PyVistaQt 3D Brachytherapy Research Workstation.

Radiotherapy-workstation / 3D Slicer-inspired dockable layout:
  - Top Command Bar: Import, Demo Selector, MPR/3D Tools, Run/Stop MC, Export, Theme, Reset Layout.
  - Left Dock: Study Summary, ROI Layer Manager (Visibility/Origin/Coverage/Materials), Dwell/Seed Browser.
  - Center 2x2 Viewport: Axial | Coronal | Sagittal (LPS mm MPR) + Interactive VTK/PyVistaQt 3D Viewport
    with single-pane maximize/restore, 2-way MPR<->3D crosshair sync, W/L, ruler, and raw-array dose probe.
  - Right Dock: 5 Contextual Workspaces (CT & MAR, Plan & Source + 4D Playback, MC Engine, Radiobiology,
    Compare & 3D) separating everyday actions from collapsible Advanced Settings.
  - Bottom Dock: Interactive DVH + Truncation-Aware Metrics, 1D Dose Profile, Live MC Telemetry, PCF & Logs.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only. Strict Zero-PHI governance.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from pypdf import PdfReader, PdfWriter
from scipy.ndimage import map_coordinates
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..ct_materials import apply_brachy_mar, build_structure_aware_hu_table, write_material_tag_dicom
from ..dicom_io import (
    create_synthetic_gyn_phantom_case,
    create_synthetic_prostate_ldr_phantom_case,
    load_ct_series,
    load_rtdose,
    load_rtplan_brachy,
    load_rtstruct,
    write_rtdose,
)
from ..dosimetry import (
    build_seed_core_exclusion_mask,
    compute_dvh_curve,
    compute_dvh_metrics,
    compute_gamma_3d,
    compute_tg43_dose_grid,
    extract_dose_profile_line,
    normalize_summed_rtdose_by_sk,
    sample_dose_at_lps_mm,
    validate_frame_of_reference_match,
)
from ..geometry_transform import topas_local_to_parent_matrix
from ..models import BrachyPlan, CTVolume, DVHMetrics, DoseGrid, SimulationConfig, StructureMask
from ..pcf_generator import (
    build_4d_delivery_timeline,
    compute_min_interseed_clearance_mm,
    compute_safe_entry_offset_mm,
    generate_plan_mbdca_pcf_with_metadata,
)
from ..radiobiology import (
    LDR_HALF_LIVES_DAYS,
    enrich_dvh_with_gec_estro_eqd2,
    enrich_dvh_with_ldr_dale_eqd2,
)
from ..runner import WSLOpenTOPASRunner, parse_topas_log_forensics
from ..source_library import SourceApplicatorLibrary
from .icons import make_vector_icon
from .mpr_viewport import SingleMPRPane, WINDOW_LEVEL_PRESETS
from .theme import DARK_PALETTE, LIGHT_PALETTE, ROI_COLORS, build_stylesheet
from .viewport_3d import Brachy3DViewport, HAS_VTK_3D, VTK_VERSION_STR


def _make_swatch_icon(hex_color: str, size: int = 12) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(QColor(hex_color))
    return QIcon(pix)


def _compute_checkpoint_fingerprint(
    pcf_text: str,
    ct_mat_ids: Optional[np.ndarray] = None,
    ct: Optional[CTVolume] = None,
    hu_bins: Optional[List[object]] = None,
) -> str:
    """Compute a deterministic SHA-256 checkpoint fingerprint independent of random DICOM UIDs."""
    h = hashlib.sha256()
    h.update(pcf_text.encode("utf-8"))
    if ct_mat_ids is not None and ct is not None:
        h.update(b"CT_TAGS_V2")
        h.update(str(ct.shape_zyx).encode("utf-8"))
        h.update(repr(tuple(round(float(v), 6) for v in ct.origin_mm)).encode("utf-8"))
        h.update(repr(tuple(round(float(v), 6) for v in ct.spacing_mm)).encode("utf-8"))
        if hu_bins is not None:
            h.update(repr([getattr(tb, "topas_material", str(tb)) for tb in hu_bins]).encode("utf-8"))
        h.update(np.ascontiguousarray(ct_mat_ids, dtype=np.int16).tobytes())
    return h.hexdigest()


def _host_ram_used_gb() -> str:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return f"{vm.used / (1024 ** 3):.1f} / {vm.total / (1024 ** 3):.1f} GB"
    except Exception:
        return "Unavailable"


class OpenTOPASWorker(QThread):
    """Background QThread running self-consistent S_K + MBDCA OpenTOPAS via WSL with checkpoint/resume & telemetry."""

    status_update = Signal(str)
    telemetry_update = Signal(dict)
    log_append = Signal(str)
    finished_ok = Signal(object, object, str)
    failed = Signal(str)

    def __init__(
        self,
        plan: BrachyPlan,
        config: SimulationConfig,
        lib: SourceApplicatorLibrary,
        ct: Optional[CTVolume],
        structures: Dict[str, StructureMask],
        phantom_mode: str,
        applicator_rot_deg: Tuple[float, float, float],
        grid_center_mm: Tuple[float, float, float],
        checkpoint_dir: Optional[Path] = None,
        resume_checkpoint: bool = False,
        study_generation: int = 0,
    ) -> None:
        super().__init__()
        self.plan = plan
        self.config = config
        self.lib = lib
        self.ct = ct
        self.structures = structures
        self.phantom_mode = phantom_mode
        self.applicator_rot_deg = applicator_rot_deg
        self.grid_center_mm = grid_center_mm
        self.checkpoint_dir = checkpoint_dir
        self.resume_checkpoint = resume_checkpoint
        self.study_generation = int(study_generation)
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True
        self.requestInterruption()

    def _is_cancelled(self) -> bool:
        return bool(self._cancel_requested or self.isInterruptionRequested())

    def _emit_telemetry(
        self,
        stage: str,
        progress_pct: int,
        histories_done: str,
        elapsed_s: float,
        eta_s: Optional[float],
        uncertainty_str: str = "Unavailable",
    ) -> None:
        self.telemetry_update.emit({
            "stage": stage,
            "progress_pct": progress_pct,
            "histories": histories_done,
            "elapsed_s": f"{elapsed_s:.1f} s",
            "eta": f"{eta_s:.1f} s" if eta_s is not None else "Unavailable",
            "threads": str(self.config.threads),
            "ram": _host_ram_used_gb(),
            "uncertainty": uncertainty_str,
        })

    def run(self) -> None:
        t0 = time.perf_counter()
        ephemeral = self.checkpoint_dir is None
        work_dir = Path(self.checkpoint_dir) if self.checkpoint_dir is not None else Path(tempfile.mkdtemp(prefix="topas_brachy_gui_"))
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            runner = WSLOpenTOPASRunner(lib=self.lib)
            extra_dirs = None
            dicom_rel = None
            hu_bins = None
            ct_mat_ids = None
            if self.phantom_mode == "dicom_ct" and self.ct is not None:
                from ..ct_materials import map_hu_to_tg186_material_ids
                tag_dir = work_dir / "patient_ct_tags"
                app_rep = "WaterTG43" if self.config.applicator_id else None
                ct_mat_ids, _ = map_hu_to_tg186_material_ids(
                    self.ct.hu_zyx, structures=self.structures, applicator_replace_material=app_rep
                )
                _, hu_bins = write_material_tag_dicom(
                    self.ct, tag_dir, structures=self.structures, applicator_replace_material=app_rep
                )
                extra_dirs = {"patient_ct_tags": tag_dir}
                dicom_rel = "patient_ct_tags"

            meta = generate_plan_mbdca_pcf_with_metadata(
                plan=self.plan,
                config=self.config,
                lib=self.lib,
                phantom_mode=self.phantom_mode,
                dicom_ct_dir_rel=dicom_rel,
                ct_volume=self.ct,
                hu_bins=hu_bins,
                applicator_rot_deg=self.applicator_rot_deg,
                grid_center_mm=self.grid_center_mm,
            )
            for warn_msg in meta.safeguard_warnings:
                self.log_append.emit(f"[WARNING] {warn_msg}")

            self.status_update.emit("Step 1/2: Resolving self-consistent in-vacuum S_K calibration (SHA-256 cached)...")
            self._emit_telemetry("S_K Calibration", 15, f"0 / {meta.total_scheduled_histories:,}", time.perf_counter() - t0, None)
            sk_hist = max(500_000, min(2_000_000, self.config.histories_total))
            sk_mc, sk_rel, sk_cached, sk_elapsed = runner.get_or_run_sk_calibration(
                self.config.source_model_id,
                work_dir / "sk",
                histories=sk_hist,
                threads=self.config.threads,
                seed=self.config.seed,
                physics_list=meta.effective_physics_list,
                use_cache=True,
                cancel_callback=self._is_cancelled,
            )
            sk_unc_str = f"S_K SEM = {sk_rel * 100.0:.3f}% (3D voxel unc: Unavailable)"
            self.log_append.emit(f"[Step 1] S_K_MC = {sk_mc:.5e} Gy*cm^2/hist (rel_SEM={sk_rel*100:.3f}%, cached={sk_cached}, {sk_elapsed:.2f}s)")
            if self._is_cancelled():
                self.failed.emit("OpenTOPAS run cancelled by user after Step 1 (S_K calibration).")
                return

            retrieve = ["Dose_Dmm.dcm"] if self.config.scoring_mode == "tle_dmm" else ["Dose_Dmm.dcm", "Dose_Dwm.dcm"]
            mbdca_dir = work_dir / "mbdca"
            mbdca_dir.mkdir(parents=True, exist_ok=True)
            ckpt_pcf = mbdca_dir / "gui_mbdca_run.txt"
            ckpt_sha = mbdca_dir / "gui_mbdca_run.sha256"
            ckpt_log = mbdca_dir / "gui_mbdca_run.log"
            expected_fp = _compute_checkpoint_fingerprint(
                meta.pcf_text, ct_mat_ids=ct_mat_ids, ct=self.ct, hu_bins=hu_bins
            )
            resumed = False
            mc_elapsed = 0.0
            omitted_hits = 0

            fp_ok = (
                (ckpt_sha.exists() and ckpt_sha.read_text(encoding="utf-8", errors="replace").strip() == expected_fp)
                if extra_dirs is not None
                else (not ckpt_sha.exists() or ckpt_sha.read_text(encoding="utf-8", errors="replace").strip() == expected_fp)
            )
            log_ok = True
            if ckpt_log.exists():
                forensics_cached = parse_topas_log_forensics(ckpt_log.read_text(encoding="utf-8", errors="replace"))
                log_ok = (len(forensics_cached["g4_exceptions"]) == 0 and len(forensics_cached["abort_lines"]) == 0)
                omitted_hits = int(forensics_cached["omitted_hits_count"])

            if (
                self.resume_checkpoint
                and ckpt_pcf.exists()
                and ckpt_pcf.read_text(encoding="utf-8", errors="replace") == meta.pcf_text
                and fp_ok
                and log_ok
                and all((mbdca_dir / fn).exists() and (mbdca_dir / fn).stat().st_size > 0 for fn in retrieve)
            ):
                resumed = True
                output_files = {fn: mbdca_dir / fn for fn in retrieve}
                self.log_append.emit(f"[Step 2] Resumed SHA-256 & L1-verified checkpoint from {mbdca_dir}")
                self._emit_telemetry("Resumed Checkpoint", 85, f"{meta.total_scheduled_histories:,} / {meta.total_scheduled_histories:,}", time.perf_counter() - t0, 0.0, sk_unc_str)
            else:
                self.status_update.emit("Step 2/2: Executing OpenTOPAS MBDCA transport...")
                self._emit_telemetry("Running OpenTOPAS", 40, f"Running {meta.total_scheduled_histories:,}", time.perf_counter() - t0, None, sk_unc_str)
                mc_res = runner.run_pcf(
                    "gui_mbdca_run",
                    meta.pcf_text,
                    mbdca_dir,
                    retrieve,
                    extra_dirs=extra_dirs,
                    cancel_callback=self._is_cancelled,
                )
                self.log_append.emit(mc_res.stdout[-2500:] if mc_res.stdout else "(no stdout)")
                if mc_res.stderr:
                    self.log_append.emit("[STDERR] " + mc_res.stderr[-1000:])
                if self._is_cancelled():
                    self.failed.emit("OpenTOPAS run cancelled by user during MBDCA transport.")
                    return
                if not mc_res.passed_l1 or "Dose_Dmm.dcm" not in mc_res.output_files:
                    raise RuntimeError(
                        f"OpenTOPAS MBDCA run failed (exit={mc_res.exit_code}, "
                        f"G4Exc={len(mc_res.g4_exceptions)}, Aborts={len(mc_res.abort_lines)})"
                    )
                ckpt_sha.write_text(expected_fp + "\n", encoding="utf-8")
                output_files = mc_res.output_files
                mc_elapsed = mc_res.elapsed_seconds
                omitted_hits = mc_res.omitted_hits_count

            if self._is_cancelled():
                self.failed.emit("OpenTOPAS run cancelled by user before dose loading.")
                return

            raw_dmm = load_rtdose(
                output_files["Dose_Dmm.dcm"],
                label="MBDCA_Dmm",
                dose_quantity="Dm,m",
                expected_grid_center_mm=meta.grid_center_mm,
            )
            norm_dmm = normalize_summed_rtdose_by_sk(
                raw_dmm.dose_gy_zyx,
                total_scheduled_histories=meta.total_scheduled_histories,
                sk_mc_gy_cm2_per_history=sk_mc,
                air_kerma_strength_u=self.plan.air_kerma_strength_u,
                total_time_s=meta.total_time_s,
            )
            f_uid = self.ct.frame_of_reference_uid if self.ct is not None else raw_dmm.frame_of_reference_uid
            dose_dmm = DoseGrid(norm_dmm.astype(np.float32), raw_dmm.origin_mm, raw_dmm.spacing_mm, "MBDCA_Dmm", "Dm,m", frame_of_reference_uid=f_uid)

            dose_dwm = None
            if "Dose_Dwm.dcm" in output_files:
                raw_dwm = load_rtdose(
                    output_files["Dose_Dwm.dcm"],
                    label="MBDCA_Dwm",
                    dose_quantity="Dw,m",
                    expected_grid_center_mm=meta.grid_center_mm,
                )
                norm_dwm = normalize_summed_rtdose_by_sk(
                    raw_dwm.dose_gy_zyx,
                    total_scheduled_histories=meta.total_scheduled_histories,
                    sk_mc_gy_cm2_per_history=sk_mc,
                    air_kerma_strength_u=self.plan.air_kerma_strength_u,
                    total_time_s=meta.total_time_s,
                )
                dose_dwm = DoseGrid(norm_dwm.astype(np.float32), raw_dwm.origin_mm, raw_dwm.spacing_mm, "MBDCA_Dwm", "Dw,m", frame_of_reference_uid=f_uid)

            self._emit_telemetry("Completed", 100, f"{meta.total_scheduled_histories:,} / {meta.total_scheduled_histories:,}", time.perf_counter() - t0, 0.0, sk_unc_str)
            cache_tag = "cached" if sk_cached else f"{sk_elapsed:.1f}s"
            res_tag = "resumed" if resumed else f"{mc_elapsed:.1f}s"
            summary = (
                f"WSL OpenTOPAS PASS: S_K_MC={sk_mc:.4e} Gy*cm^2/hist ({cache_tag}, SEM={sk_rel*100:.3f}%) | "
                f"MBDCA={meta.total_scheduled_histories:,} hist ({res_tag}, omitted_hits={omitted_hits})"
            )
            self.finished_ok.emit(dose_dmm, dose_dwm, summary)
        except Exception as exc:
            self._emit_telemetry("Failed", 0, "Unavailable", time.perf_counter() - t0, None)
            self.failed.emit(str(exc))
        finally:
            if ephemeral:
                shutil.rmtree(work_dir, ignore_errors=True)


class TopasBrachyMainWindow(QMainWindow):
    """Redesigned v2.0 PySide6 Qt6 + VTK/PyVistaQt 3D Brachytherapy Research Workstation."""

    def __init__(self) -> None:
        super().__init__()
        from .. import __version__
        self.setWindowTitle(f"topas_brachy v{__version__} — DICOM-Integrated Graphical Monte Carlo Workstation (HDR & LDR)")
        self.resize(1540, 940)
        self.setDockOptions(
            QMainWindow.DockOption.AnimatedDocks
            | QMainWindow.DockOption.AllowNestedDocks
            | QMainWindow.DockOption.AllowTabbedDocks
        )

        self.lib = SourceApplicatorLibrary()
        self.dark_mode = True  # Section 3: Default Dark Navy/Charcoal + Cyan!
        self._ct_raw: Optional[CTVolume] = None
        self.ct: Optional[CTVolume] = None
        self.structures: Dict[str, StructureMask] = {}
        self._roi_visible: Dict[str, bool] = {}
        self._roi_opacity: Dict[str, float] = {}
        self.plan: Optional[BrachyPlan] = None
        self.dose_tg43: Optional[DoseGrid] = None
        self.dose_mbdca_dmm: Optional[DoseGrid] = None
        self.dose_mbdca_dwm: Optional[DoseGrid] = None
        self.gamma_map_last: Optional[np.ndarray] = None
        self._gamma_meta_str: str = "Pending comparison"
        self.dvh_rows: List[DVHMetrics] = []
        self._mc_worker: Optional[OpenTOPASWorker] = None
        self._study_generation: int = 0
        self._data_origin_tag: str = "NO DATA"
        self._results_stale: bool = False
        self._crosshair_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._maximized_pane: Optional[str] = None
        self._checkpoint_dir: Optional[Path] = None

        # 4D HDR playback state
        self._timeline_4d_segments: List[dict] = []
        self._timeline_4d_total_s: float = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(80)
        self._anim_timer.timeout.connect(self._advance_4d_animation)
        self._anim_t_s: float = 0.0

        self._build_top_toolbar()
        self._build_central_2x2_viewport()
        self._build_left_study_dock()
        self._build_right_inspector_dock()
        self._build_bottom_analysis_dock()

        self.statusBar().showMessage(
            f"Ready | 3D Backend: {'VTK ' + VTK_VERSION_STR if HAS_VTK_3D else '2D Fallback'} | "
            "Non-clinical research & educational software only (Zero-PHI)"
        )
        self._default_layout_state = self.saveState()
        self.apply_theme()

    # ------------------------------------------------------------------
    # Top Command Toolbar
    # ------------------------------------------------------------------
    def _build_top_toolbar(self) -> None:
        self.toolbar = QToolBar("Primary Commands", self)
        self.toolbar.setObjectName("MainCommandToolbar")
        self.toolbar.setMovable(False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)

        self.act_import_ct = QAction("CT", self)
        self.act_import_ct.setToolTip("Load de-identified DICOM CT folder")
        self.act_import_ct.triggered.connect(self._browse_dicom_ct)
        self.toolbar.addAction(self.act_import_ct)

        self.act_import_rs = QAction("RTSTRUCT", self)
        self.act_import_rs.setToolTip("Load DICOM RTSTRUCT contours")
        self.act_import_rs.triggered.connect(self._browse_rtstruct)
        self.toolbar.addAction(self.act_import_rs)

        self.act_import_rp = QAction("RTPLAN", self)
        self.act_import_rp.setToolTip("Load DICOM Brachytherapy RTPLAN (HDR or LDR)")
        self.act_import_rp.triggered.connect(self._browse_rtplan)
        self.toolbar.addAction(self.act_import_rp)

        self.toolbar.addSeparator()

        _tb_btn_css = "padding: 3px 8px; font-size: 8.6pt;"
        self.btn_load_synth = QPushButton("Demo: HDR")
        self.btn_load_synth.setStyleSheet(_tb_btn_css)
        self.btn_load_synth.setToolTip("Load built-in synthetic shielded HDR gynecologic phantom (Zero-PHI)")
        self.btn_load_synth.clicked.connect(lambda _c=False: self.load_synthetic_demo())
        self.toolbar.addWidget(self.btn_load_synth)

        self.btn_load_synth_ldr = QPushButton("Demo: LDR")
        self.btn_load_synth_ldr.setProperty("secondary", "true")
        self.btn_load_synth_ldr.setStyleSheet(_tb_btn_css)
        self.btn_load_synth_ldr.setToolTip("Load built-in 27-seed synthetic prostate LDR phantom with calcifications")
        self.btn_load_synth_ldr.clicked.connect(lambda _c=False: self.load_synthetic_ldr_demo())
        self.toolbar.addWidget(self.btn_load_synth_ldr)

        self.toolbar.addSeparator()

        # Interactive MPR Tool Group
        self._tool_group = QActionGroup(self)
        self._tool_group.setExclusive(True)
        self.act_tool_crosshair = QAction("Crosshair", self)
        self.act_tool_crosshair.setCheckable(True)
        self.act_tool_crosshair.setChecked(True)
        self.act_tool_crosshair.setToolTip("Synchronized 2-way MPR <-> 3D crosshair")
        self.act_tool_crosshair.triggered.connect(lambda: self._set_mpr_tool("crosshair"))

        self.act_tool_probe = QAction("Probe", self)
        self.act_tool_probe.setCheckable(True)
        self.act_tool_probe.setToolTip("Inspect exact LPS mm coordinates, HU, and raw dose values")
        self.act_tool_probe.triggered.connect(lambda: self._set_mpr_tool("probe"))

        self.act_tool_ruler = QAction("Measure", self)
        self.act_tool_ruler.setCheckable(True)
        self.act_tool_ruler.setToolTip("2-point millimeter distance measurement on any MPR plane")
        self.act_tool_ruler.triggered.connect(lambda: self._set_mpr_tool("measure"))

        self.act_tool_zoom = QAction("Zoom", self)
        self.act_tool_zoom.setCheckable(True)
        self.act_tool_zoom.setToolTip("Wheel to zoom, drag to pan MPR slices")
        self.act_tool_zoom.triggered.connect(lambda: self._set_mpr_tool("zoom"))

        for act in (self.act_tool_crosshair, self.act_tool_probe, self.act_tool_ruler, self.act_tool_zoom):
            self._tool_group.addAction(act)
            self.toolbar.addAction(act)

        self.toolbar.addSeparator()

        self.act_run_mc = QAction("Run MC", self)
        self.act_run_mc.setToolTip("Execute OpenTOPAS MBDCA simulation in background WSL thread")
        self.act_run_mc.triggered.connect(self.run_opentopas_wsl)
        self.toolbar.addAction(self.act_run_mc)

        self.act_stop_mc = QAction("Stop", self)
        self.act_stop_mc.setEnabled(False)
        self.act_stop_mc.setToolTip("Cancel active OpenTOPAS background run")
        self.act_stop_mc.triggered.connect(self.cancel_opentopas_wsl)
        self.toolbar.addAction(self.act_stop_mc)

        self.act_export = QAction("Export", self)
        self.act_export.setToolTip("Export DICOM RTDOSE, CSV DVH, and clean PDF dossier")
        self.act_export.triggered.connect(self._browse_and_export_dossier)
        self.toolbar.addAction(self.act_export)

        self.toolbar.addSeparator()

        self.btn_theme = QPushButton("Light")
        self.btn_theme.setProperty("secondary", "true")
        self.btn_theme.setStyleSheet(_tb_btn_css)
        self.btn_theme.setToolTip("Toggle between Dark Navy/Cyan and Light theme")
        self.btn_theme.clicked.connect(self.toggle_theme)
        self.toolbar.addWidget(self.btn_theme)

        self.btn_reset_layout = QPushButton("Reset")
        self.btn_reset_layout.setProperty("secondary", "true")
        self.btn_reset_layout.setStyleSheet(_tb_btn_css)
        self.btn_reset_layout.setToolTip("Restore default dock panels, 2x2 viewports, and zoom")
        self.btn_reset_layout.clicked.connect(self.reset_layout)
        self.toolbar.addWidget(self.btn_reset_layout)

    # ------------------------------------------------------------------
    # Central 2x2 Viewport (Axial, Coronal, Sagittal, Interactive 3D)
    # ------------------------------------------------------------------
    def _build_central_2x2_viewport(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        vlay = QVBoxLayout(central)
        vlay.setContentsMargins(4, 4, 4, 4)
        vlay.setSpacing(4)

        # Status & Governance Strip (Non-clinical + Data Origin + Stale Guard)
        strip = QHBoxLayout()
        strip.setSpacing(6)
        self.lbl_banner = QLabel("NON-CLINICAL RESEARCH & EDUCATION ONLY · ZERO-PHI")
        self.lbl_banner.setProperty("role", "disclaimer")
        self.lbl_data_badge = QLabel("STATE: NO STUDY LOADED")
        self.lbl_data_badge.setProperty("role", "status_demo")
        self.lbl_result_badge = QLabel("RESULTS: NONE")
        self.lbl_result_badge.setProperty("role", "status_ok")
        strip.addWidget(self.lbl_banner)
        strip.addWidget(self.lbl_data_badge)
        strip.addWidget(self.lbl_result_badge)
        strip.addStretch(1)
        vlay.addLayout(strip)

        # Active Comparison Metadata & Live Dose Probe Bar
        meta_bar = QHBoxLayout()
        meta_bar.setSpacing(10)
        self.lbl_overlay_meta = QLabel("Overlay: None | Ref: — | Grid: — | Excl: —")
        self.lbl_overlay_meta.setStyleSheet("font-size: 8.6pt; font-weight: 600;")
        self.lbl_probe_readout = QLabel("Probe: Move cursor over MPR or right-click 3D")
        self.lbl_probe_readout.setStyleSheet("font-size: 8.6pt;")
        meta_bar.addWidget(self.lbl_overlay_meta, stretch=1)
        meta_bar.addWidget(self.lbl_probe_readout)
        vlay.addLayout(meta_bar)

        # 2x2 Splitter Grid
        self.pane_axial = SingleMPRPane("axial")
        self.pane_coronal = SingleMPRPane("coronal")
        self.pane_sagittal = SingleMPRPane("sagittal")
        self.viewport_3d = Brachy3DViewport()

        self._mpr_panes = (self.pane_axial, self.pane_coronal, self.pane_sagittal)
        for p in self._mpr_panes:
            p.crosshair_clicked_mm.connect(self._on_crosshair_moved)
            p.probe_hovered_mm.connect(self._on_mpr_probe_hover)
            p.measurement_updated.connect(lambda txt: self.statusBar().showMessage(txt))
            p.maximize_requested.connect(self._toggle_maximize_pane)

        self.viewport_3d.maximize_requested.connect(self._toggle_maximize_pane)
        self.viewport_3d.crosshair_picked_mm.connect(self._on_crosshair_moved)
        self.viewport_3d.object_picked_info.connect(lambda txt: self.lbl_probe_readout.setText(txt))

        self.split_top = QSplitter(Qt.Orientation.Horizontal)
        self.split_top.addWidget(self.pane_axial)
        self.split_top.addWidget(self.pane_coronal)
        self.split_top.setSizes([500, 500])

        self.split_bot = QSplitter(Qt.Orientation.Horizontal)
        self.split_bot.addWidget(self.pane_sagittal)
        self.split_bot.addWidget(self.viewport_3d)
        self.split_bot.setSizes([500, 500])

        self.split_2x2 = QSplitter(Qt.Orientation.Vertical)
        self.split_2x2.addWidget(self.split_top)
        self.split_2x2.addWidget(self.split_bot)
        self.split_2x2.setSizes([450, 450])

        vlay.addWidget(self.split_2x2, stretch=1)

    # ------------------------------------------------------------------
    # Left Dock: Study, ROIs, Materials & Dwell/Seed Browser
    # ------------------------------------------------------------------
    def _build_left_study_dock(self) -> None:
        self.dock_left = QDockWidget("Study · ROIs · Sources", self)
        self.dock_left.setObjectName("DockLeftStudy")
        self.dock_left.setMinimumWidth(285)
        self.dock_left.setMaximumWidth(450)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        gb_sum = QGroupBox("Active Case && Validation Summary")
        v_sum = QVBoxLayout(gb_sum)
        v_sum.setContentsMargins(6, 10, 6, 6)
        self.lbl_ct_info = QLabel("No CT volume loaded.")
        self.lbl_ct_info.setWordWrap(True)
        self.lbl_ct_info.setStyleSheet("font-size: 8.6pt;")
        self.lbl_plan_summary = QLabel("No treatment plan loaded.")
        self.lbl_plan_summary.setWordWrap(True)
        self.lbl_plan_summary.setStyleSheet("font-size: 8.6pt;")
        self.lbl_validation_warn = QLabel("Validation: Ready")
        self.lbl_validation_warn.setWordWrap(True)
        self.lbl_validation_warn.setStyleSheet("font-size: 8.4pt; font-weight: 600;")
        v_sum.addWidget(self.lbl_ct_info)
        v_sum.addWidget(self.lbl_plan_summary)
        v_sum.addWidget(self.lbl_validation_warn)
        lay.addWidget(gb_sum)

        gb_roi = QGroupBox("ROIs && TG-186 Materials (Check to Show)")
        v_roi = QVBoxLayout(gb_roi)
        v_roi.setContentsMargins(4, 10, 4, 4)
        self.tbl_rois = QTableWidget(0, 6)
        self.tbl_rois.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_rois.setHorizontalHeaderLabels(["ROI", "Origin", "Type", "Voxels", "Vol (cc)", "TG-186 Material"])
        self.tbl_rois.horizontalHeader().setStretchLastSection(True)
        self.tbl_rois.itemChanged.connect(self._on_roi_table_changed)
        v_roi.addWidget(self.tbl_rois)
        lay.addWidget(gb_roi, stretch=1)

        gb_dw = QGroupBox("Dwells / Seeds (Click Row to Focus)")
        v_dw = QVBoxLayout(gb_dw)
        v_dw.setContentsMargins(4, 10, 4, 4)
        self.tbl_dwells = QTableWidget(0, 6)
        self.tbl_dwells.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_dwells.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_dwells.setHorizontalHeaderLabels(["Ch", "#", "X", "Y", "Z (mm)", "Time (s)"])
        self.tbl_dwells.horizontalHeader().setStretchLastSection(True)
        self.tbl_dwells.cellClicked.connect(self._on_dwell_row_clicked)
        v_dw.addWidget(self.tbl_dwells)
        lay.addWidget(gb_dw, stretch=1)

        self.dock_left.setWidget(w)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_left)

    # ------------------------------------------------------------------
    # Right Dock: 5 Contextual Workspaces (Compact, Zero Long Forms)
    # ------------------------------------------------------------------
    def _build_right_inspector_dock(self) -> None:
        self.dock_right = QDockWidget("Contextual Inspector", self)
        self.dock_right.setObjectName("DockRightInspector")
        self.dock_right.setMinimumWidth(315)
        self.dock_right.setMaximumWidth(470)

        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.TabPosition.North)
        self._build_tab1_ct_mar()
        self._build_tab2_plan_source()
        self._build_tab3_mc_engine()
        self._build_tab4_radiobiology()
        self._build_tab5_compare_3d()

        self.dock_right.setWidget(self.tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_right)

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.Shape.NoFrame)
        sa.setWidget(inner)
        return sa

    def _build_tab1_ct_mar(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        gb_wl = QGroupBox("CT Window / Level")
        f_wl = QFormLayout(gb_wl)
        self.cmb_wl_preset = QComboBox()
        self.cmb_wl_preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_wl_preset.setMinimumContentsLength(18)
        for k in WINDOW_LEVEL_PRESETS:
            self.cmb_wl_preset.addItem(k)
        self.cmb_wl_preset.setCurrentIndex(1)
        self.cmb_wl_preset.currentTextChanged.connect(self._on_wl_preset_changed)
        self.spn_win = QDoubleSpinBox()
        self.spn_win.setRange(20.0, 4000.0)
        self.spn_win.setValue(900.0)
        self.spn_win.setSuffix(" HU")
        self.spn_win.valueChanged.connect(self._apply_wl)
        self.spn_lvl = QDoubleSpinBox()
        self.spn_lvl.setRange(-1000.0, 2000.0)
        self.spn_lvl.setValue(150.0)
        self.spn_lvl.setSuffix(" HU")
        self.spn_lvl.valueChanged.connect(self._apply_wl)
        f_wl.addRow("Preset:", self.cmb_wl_preset)
        f_wl.addRow("Window:", self.spn_win)
        f_wl.addRow("Level:", self.spn_lvl)
        lay.addWidget(gb_wl)

        gb_mar = QGroupBox("Applicator && Adaptive 3D MAR")
        f_mar = QFormLayout(gb_mar)
        self.cmb_applicator = QComboBox()
        self.cmb_applicator.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_applicator.setMinimumContentsLength(18)
        self.cmb_applicator.addItem("None (Bare Source)", None)
        for aid in self.lib.list_applicator_ids():
            self.cmb_applicator.addItem(f"{aid} — {self.lib.get_applicator_info(aid)['display_name']}", aid)
        self.cmb_applicator.setCurrentIndex(1)
        self.cmb_applicator.currentIndexChanged.connect(self._on_inputs_mutated)

        self.chk_mar_3d = QCheckBox("Adaptive 3D Proximity MAR (preserves bone && air)")
        self.chk_mar_3d.setChecked(True)
        self.btn_apply_mar = QPushButton("Apply Brachy MAR")
        self.btn_apply_mar.clicked.connect(self.run_mar)
        self.lbl_mar_status = QLabel("MAR: Not applied")
        self.lbl_mar_status.setWordWrap(True)

        f_mar.addRow("Applicator:", self.cmb_applicator)
        f_mar.addRow(self.chk_mar_3d)
        f_mar.addRow(self.btn_apply_mar)
        f_mar.addRow("Status:", self.lbl_mar_status)
        lay.addWidget(gb_mar)

        row_imp = QHBoxLayout()
        self.btn_load_dicom_ct = QPushButton("Import CT...")
        self.btn_load_dicom_ct.setProperty("secondary", "true")
        self.btn_load_dicom_ct.clicked.connect(self._browse_dicom_ct)
        self.btn_load_rtstruct = QPushButton("Import RTSTRUCT...")
        self.btn_load_rtstruct.setProperty("secondary", "true")
        self.btn_load_rtstruct.clicked.connect(self._browse_rtstruct)
        row_imp.addWidget(self.btn_load_dicom_ct)
        row_imp.addWidget(self.btn_load_rtstruct)
        lay.addLayout(row_imp)
        lay.addStretch(1)
        self.tabs.addTab(self._wrap_scroll(w), "1. CT/MAR")

    def _build_tab2_plan_source(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        gb_src = QGroupBox("Source Library && Air-Kerma Strength")
        f_src = QFormLayout(gb_src)
        self.cmb_source = QComboBox()
        self.cmb_source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_source.setMinimumContentsLength(18)
        for sid in self.lib.list_source_ids():
            self.cmb_source.addItem(f"{sid} ({self.lib.get_source_info(sid)['isotope']})", sid)
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)

        self.spn_sk = QDoubleSpinBox()
        self.spn_sk.setDecimals(2)
        self.spn_sk.setRange(0.01, 200000.0)
        self.spn_sk.setValue(40700.0)
        self.spn_sk.setSuffix(" U")
        self.spn_sk.valueChanged.connect(self._on_inputs_mutated)

        self.btn_load_rtplan = QPushButton("Import DICOM RTPLAN...")
        self.btn_load_rtplan.setProperty("secondary", "true")
        self.btn_load_rtplan.clicked.connect(self._browse_rtplan)

        self.lbl_cpe_advice = QLabel("")
        self.lbl_cpe_advice.setWordWrap(True)
        self.lbl_cpe_advice.setStyleSheet("font-size: 8.4pt;")

        f_src.addRow("Source:", self.cmb_source)
        f_src.addRow("S_K:", self.spn_sk)
        f_src.addRow(self.btn_load_rtplan)
        f_src.addRow("CPE Advisor:", self.lbl_cpe_advice)
        lay.addWidget(gb_src)

        gb_4d = QGroupBox("4D HDR Transit && Source Position Animation")
        f_4d = QFormLayout(gb_4d)
        self.chk_transit_4d = QCheckBox("Include 4D TimeFeature Inter-Dwell Transit")
        self.chk_transit_4d.setChecked(True)
        self.chk_transit_4d.toggled.connect(self._update_timeline_summary)
        self.chk_transit_4d.toggled.connect(self._on_inputs_mutated)

        self.spn_v_transit = QDoubleSpinBox()
        self.spn_v_transit.setRange(5.0, 120.0)
        self.spn_v_transit.setValue(40.0)
        self.spn_v_transit.setSuffix(" cm/s")
        self.spn_v_transit.valueChanged.connect(self._update_timeline_summary)
        self.spn_v_transit.valueChanged.connect(self._on_inputs_mutated)

        self.lbl_timeline = QLabel("No plan loaded.")
        self.lbl_timeline.setWordWrap(True)
        self.lbl_timeline.setStyleSheet("font-size: 8.4pt;")

        anim_row = QHBoxLayout()
        self.btn_4d_play = QPushButton("Play 4D")
        self.btn_4d_play.setProperty("secondary", "true")
        self.btn_4d_play.clicked.connect(self.toggle_4d_animation)
        self.btn_4d_reset = QPushButton("Reset")
        self.btn_4d_reset.setProperty("secondary", "true")
        self.btn_4d_reset.clicked.connect(self.reset_4d_animation)
        anim_row.addWidget(self.btn_4d_play)
        anim_row.addWidget(self.btn_4d_reset)

        self.sl_4d = QSlider(Qt.Orientation.Horizontal)
        self.sl_4d.setRange(0, 1000)
        self.sl_4d.valueChanged.connect(self._on_4d_scrub)
        self.lbl_4d_phase = QLabel("4D Animation: Idle (position-only; static dose shown)")
        self.lbl_4d_phase.setWordWrap(True)
        self.lbl_4d_phase.setStyleSheet("font-size: 8.2pt;")

        f_4d.addRow(self.chk_transit_4d)
        f_4d.addRow("Transit Speed:", self.spn_v_transit)
        f_4d.addRow("Summary:", self.lbl_timeline)
        f_4d.addRow(anim_row)
        f_4d.addRow("Timeline:", self.sl_4d)
        f_4d.addRow(self.lbl_4d_phase)
        lay.addWidget(gb_4d)
        lay.addStretch(1)

        self._update_cpe_advice()
        self.tabs.addTab(self._wrap_scroll(w), "2. Plan")

    def _build_tab3_mc_engine(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        gb_main = QGroupBox("OpenTOPAS Monte Carlo Transport")
        f_m = QFormLayout(gb_main)

        self.cmb_mode = QComboBox()
        self.cmb_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_mode.setMinimumContentsLength(18)
        self.cmb_mode.addItem("Dual-TLE (Dm,m + Dw,m, Large-Cavity)", "dual_tle")
        self.cmb_mode.addItem("Single-TLE (Dm,m Only)", "tle_dmm")
        self.cmb_mode.addItem("Coupled Analog e- (DoseToMedium + DoseToWater)", "analog")
        self.cmb_mode.currentIndexChanged.connect(self._on_inputs_mutated)

        self.cmb_phantom = QComboBox()
        self.cmb_phantom.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_phantom.setMinimumContentsLength(18)
        self.cmb_phantom.addItem("Voxelized CT (TsDicomPatient + LayeredMass)", "dicom_ct")
        self.cmb_phantom.addItem("Homogeneous Water Cube (TG-43)", "water_cube")
        self.cmb_phantom.currentIndexChanged.connect(self._on_inputs_mutated)

        self.spn_hist = QSpinBox()
        self.spn_hist.setRange(10_000, 100_000_000)
        self.spn_hist.setSingleStep(100_000)
        self.spn_hist.setValue(1_000_000)
        self.spn_hist.valueChanged.connect(self._on_inputs_mutated)

        self.chk_ldr_isa = QCheckBox("Simultaneous Multi-Seed LDR ISA-ON")
        self.chk_ldr_isa.setChecked(False)
        self.chk_ldr_isa.setEnabled(False)
        self.chk_ldr_isa.toggled.connect(self._on_ldr_isa_toggled)
        self.chk_ldr_isa.toggled.connect(self._on_inputs_mutated)

        f_m.addRow("Scoring:", self.cmb_mode)
        f_m.addRow("Phantom:", self.cmb_phantom)
        f_m.addRow("Histories:", self.spn_hist)
        f_m.addRow(self.chk_ldr_isa)
        lay.addWidget(gb_main)

        # Action buttons
        self.btn_run_wsl = QPushButton("Run OpenTOPAS MBDCA (WSL)")
        self.btn_run_wsl.clicked.connect(self.run_opentopas_wsl)
        self.btn_cancel_wsl = QPushButton("Cancel Active Run")
        self.btn_cancel_wsl.setProperty("danger", "true")
        self.btn_cancel_wsl.setEnabled(False)
        self.btn_cancel_wsl.clicked.connect(self.cancel_opentopas_wsl)
        self.btn_calc_tg43 = QPushButton("Compute TG-43 2D Baseline")
        self.btn_calc_tg43.setProperty("secondary", "true")
        self.btn_calc_tg43.clicked.connect(self._on_calc_tg43_clicked)
        self.btn_load_mbdca = QPushButton("Import MBDCA RTDOSE...")
        self.btn_load_mbdca.setProperty("secondary", "true")
        self.btn_load_mbdca.clicked.connect(self._browse_mbdca_rtdose)

        lay.addWidget(self.btn_run_wsl)
        lay.addWidget(self.btn_cancel_wsl)
        row_sub = QHBoxLayout()
        row_sub.addWidget(self.btn_calc_tg43)
        row_sub.addWidget(self.btn_load_mbdca)
        lay.addLayout(row_sub)

        # Collapsible Advanced Settings (keeps routine tasks clean!)
        self.chk_adv_toggle = QCheckBox("Show Advanced Engine && Checkpoint Settings")
        self.chk_adv_toggle.setChecked(False)
        lay.addWidget(self.chk_adv_toggle)

        self.gb_adv = QGroupBox("Advanced Transport && Checkpoint Settings")
        f_a = QFormLayout(self.gb_adv)
        self.cmb_phys = QComboBox()
        self.cmb_phys.addItems(["g4em-penelope", "g4em-livermore", "g4em-standard_opt4"])
        self.cmb_phys.currentIndexChanged.connect(self._on_inputs_mutated)
        self.spn_threads = QSpinBox()
        self.spn_threads.setRange(1, 64)
        self.spn_threads.setValue(8)
        self.chk_resume_ckpt = QCheckBox("Enable Disk Checkpoint / Resume")
        self.chk_resume_ckpt.setChecked(True)
        self.chk_oblique_rtdose = QCheckBox("Allow Oblique RTDOSE Resampling on Import")
        self.chk_oblique_rtdose.setChecked(False)
        self.btn_gen_pcf = QPushButton("Refresh PCF Preview")
        self.btn_gen_pcf.setProperty("secondary", "true")
        self.btn_gen_pcf.clicked.connect(self._on_gen_pcf_clicked)
        self.btn_save_pcf = QPushButton("Export PCF (.txt)...")
        self.btn_save_pcf.setProperty("secondary", "true")
        self.btn_save_pcf.clicked.connect(self._browse_save_pcf)

        f_a.addRow("EM Physics:", self.cmb_phys)
        f_a.addRow("Threads:", self.spn_threads)
        f_a.addRow(self.chk_resume_ckpt)
        f_a.addRow(self.chk_oblique_rtdose)
        row_pcf = QHBoxLayout()
        row_pcf.addWidget(self.btn_gen_pcf)
        row_pcf.addWidget(self.btn_save_pcf)
        f_a.addRow(row_pcf)
        self.gb_adv.setVisible(False)
        self.chk_adv_toggle.toggled.connect(self.gb_adv.setVisible)
        lay.addWidget(self.gb_adv)

        self.lbl_mc_status = QLabel("Engine Status: Idle")
        self.lbl_mc_status.setWordWrap(True)
        self.lbl_mc_status.setStyleSheet("font-size: 8.5pt;")
        lay.addWidget(self.lbl_mc_status)
        lay.addStretch(1)
        self.tabs.addTab(self._wrap_scroll(w), "3. Engine")

    def _build_tab4_radiobiology(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        gb_rb = QGroupBox("Radiobiology (GEC-ESTRO HDR && Dale 1985 LDR)")
        f_rb = QFormLayout(gb_rb)

        self.lbl_rb_model = QLabel("Active Radiobiology Model: GEC-ESTRO / ICRU-89 (EBRT + HDR)")
        self.lbl_rb_model.setWordWrap(True)
        self.lbl_rb_model.setStyleSheet("font-size: 8.5pt; font-weight: 600;")

        self.spn_ebrt_d = QDoubleSpinBox()
        self.spn_ebrt_d.setRange(0.0, 10.0)
        self.spn_ebrt_d.setValue(1.8)
        self.spn_ebrt_d.setSuffix(" Gy/fx")
        self.spn_ebrt_d.valueChanged.connect(self.recalculate_radiobiology)

        self.spn_ebrt_n = QSpinBox()
        self.spn_ebrt_n.setRange(0, 50)
        self.spn_ebrt_n.setValue(25)
        self.spn_ebrt_n.valueChanged.connect(self.recalculate_radiobiology)

        self.spn_brachy_n = QSpinBox()
        self.spn_brachy_n.setRange(1, 20)
        self.spn_brachy_n.setValue(4)
        self.spn_brachy_n.valueChanged.connect(self._sync_brachy_fractions)
        self.spn_brachy_n.valueChanged.connect(self.recalculate_radiobiology)

        self.spn_ldr_trep = QDoubleSpinBox()
        self.spn_ldr_trep.setDecimals(2)
        self.spn_ldr_trep.setRange(0.10, 10.00)
        self.spn_ldr_trep.setValue(1.50)
        self.spn_ldr_trep.setSuffix(" h")
        self.spn_ldr_trep.setEnabled(False)
        self.spn_ldr_trep.valueChanged.connect(self.recalculate_radiobiology)

        self.chk_exclude_seed_cores = QCheckBox("Exclude LDR Seed Cores (~seed_core) in Tissue DVH")
        self.chk_exclude_seed_cores.setChecked(True)
        self.chk_exclude_seed_cores.setEnabled(False)
        self.chk_exclude_seed_cores.toggled.connect(self.recalculate_radiobiology)

        self.btn_recalc_eqd2 = QPushButton("Recalculate EQD2 && BED")
        self.btn_recalc_eqd2.clicked.connect(self.recalculate_radiobiology)

        f_rb.addRow(self.lbl_rb_model)
        f_rb.addRow("EBRT Dose/fx:", self.spn_ebrt_d)
        f_rb.addRow("EBRT Fx:", self.spn_ebrt_n)
        f_rb.addRow("HDR Fx:", self.spn_brachy_n)
        f_rb.addRow("LDR T_rep:", self.spn_ldr_trep)
        f_rb.addRow(self.chk_exclude_seed_cores)
        f_rb.addRow(self.btn_recalc_eqd2)
        lay.addWidget(gb_rb)
        lay.addStretch(1)
        self.tabs.addTab(self._wrap_scroll(w), "4. Bio")

    def _build_tab5_compare_3d(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(5)

        gb_cmp = QGroupBox("Dose Layer && Comparison Controls")
        f_c = QFormLayout(gb_cmp)
        f_c.setVerticalSpacing(4)
        f_c.setContentsMargins(8, 6, 8, 6)

        self.cmb_overlay = QComboBox()
        self.cmb_overlay.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_overlay.setMinimumContentsLength(18)
        self.cmb_overlay.addItem("TG-43 2D Baseline (Gy)", "tg43")
        self.cmb_overlay.addItem("MBDCA Dm,m (Gy)", "mbdca_dmm")
        self.cmb_overlay.addItem("MBDCA Dw,m (Gy)", "mbdca_dwm")
        self.cmb_overlay.addItem("Dose Diff % (Dm,m - TG-43) / Rx", "diff_dmm_tg43")
        self.cmb_overlay.addItem("Dose Diff % (Dm,m - Dw,m) / Rx", "diff_dmm_dwm")
        self.cmb_overlay.addItem("3D Gamma Map", "gamma_3d")
        self.cmb_overlay.currentIndexChanged.connect(self._update_compare_overlay)

        self.chk_colorwash = QCheckBox("Show Dose Colorwash")
        self.chk_colorwash.setChecked(True)
        self.chk_colorwash.toggled.connect(self._apply_display_options)

        self.sl_opacity = QSlider(Qt.Orientation.Horizontal)
        self.sl_opacity.setRange(0, 100)
        self.sl_opacity.setValue(50)
        self.sl_opacity.valueChanged.connect(self._apply_display_options)

        self.chk_isodose = QCheckBox("Show Isodose Lines / 3D Surfaces")
        self.chk_isodose.setChecked(True)
        self.chk_isodose.toggled.connect(self._apply_display_options)

        iso_row = QHBoxLayout()
        self._iso_checks: Dict[int, QCheckBox] = {}
        for pct in (50, 80, 100, 150, 200):
            cb = QCheckBox(f"{pct}%")
            cb.setChecked(True)
            cb.toggled.connect(self._apply_display_options)
            self._iso_checks[pct] = cb
            iso_row.addWidget(cb)

        self.edt_custom_gy = QLineEdit()
        self.edt_custom_gy.setPlaceholderText("Optional custom Gy (e.g. 5, 7, 10)")
        self.edt_custom_gy.editingFinished.connect(self._apply_display_options)

        self.lbl_gamma = QLabel("3D Gamma: Pending dose grids")
        self.lbl_gamma.setWordWrap(True)
        self.lbl_gamma.setStyleSheet("font-size: 8.5pt; font-weight: 600;")

        f_c.addRow("Active Layer:", self.cmb_overlay)
        f_c.addRow(self.chk_colorwash)
        f_c.addRow("Wash Opacity:", self.sl_opacity)
        f_c.addRow(self.chk_isodose)
        f_c.addRow("Rx Levels:", iso_row)
        f_c.addRow("Custom Gy:", self.edt_custom_gy)
        f_c.addRow("Gamma:", self.lbl_gamma)
        lay.addWidget(gb_cmp)

        gb_3d = QGroupBox("3D Layers && Clipping Planes")
        f_3 = QFormLayout(gb_3d)
        f_3.setVerticalSpacing(4)
        f_3.setContentsMargins(8, 6, 8, 6)
        self.chk_3d_anatomy = QCheckBox("Anatomy Surfaces (RTSTRUCT/Masks)")
        self.chk_3d_anatomy.setChecked(True)
        self.chk_3d_applicator = QCheckBox("Applicator && High-Z Shielding")
        self.chk_3d_applicator.setChecked(True)
        self.chk_3d_sources = QCheckBox("HDR Dwells / LDR Seeds")
        self.chk_3d_sources.setChecked(True)
        self.chk_3d_crosshair = QCheckBox("3D Crosshair Synced with MPR")
        self.chk_3d_crosshair.setChecked(True)
        for cb in (self.chk_3d_anatomy, self.chk_3d_applicator, self.chk_3d_sources, self.chk_3d_crosshair):
            cb.toggled.connect(self._apply_display_options)

        self.cmb_clip_axis = QComboBox()
        self.cmb_clip_axis.addItem("None", "none")
        self.cmb_clip_axis.addItem("Clip X (Sagittal)", "x")
        self.cmb_clip_axis.addItem("Clip Y (Coronal)", "y")
        self.cmb_clip_axis.addItem("Clip Z (Axial)", "z")
        self.cmb_clip_axis.currentIndexChanged.connect(self._apply_display_options)

        self.sl_clip_mm = QSlider(Qt.Orientation.Horizontal)
        self.sl_clip_mm.setRange(-100, 100)
        self.sl_clip_mm.setValue(0)
        self.sl_clip_mm.valueChanged.connect(self._apply_display_options)

        f_3.addRow(self.chk_3d_anatomy)
        f_3.addRow(self.chk_3d_applicator)
        f_3.addRow(self.chk_3d_sources)
        f_3.addRow(self.chk_3d_crosshair)
        f_3.addRow("Clip Plane:", self.cmb_clip_axis)
        f_3.addRow("Clip Pos (mm):", self.sl_clip_mm)
        lay.addWidget(gb_3d)

        self.btn_export_dossier = QPushButton("Export DICOM RTDOSE + CSV + PDF...")
        self.btn_export_dossier.clicked.connect(self._browse_and_export_dossier)
        self.btn_export_3d_png = QPushButton("Export High-Res 3D PNG...")
        self.btn_export_3d_png.setProperty("secondary", "true")
        self.btn_export_3d_png.clicked.connect(self._browse_export_3d_png)
        if not self.viewport_3d.is_3d_available:
            for w3 in (
                self.chk_3d_anatomy, self.chk_3d_applicator, self.chk_3d_sources,
                self.chk_3d_crosshair, self.cmb_clip_axis, self.sl_clip_mm, self.btn_export_3d_png,
            ):
                w3.setEnabled(False)
        lay.addWidget(self.btn_export_dossier)
        lay.addWidget(self.btn_export_3d_png)
        lay.addStretch(1)
        self.tabs.addTab(self._wrap_scroll(w), "5. Compare/3D")

    # ------------------------------------------------------------------
    # Bottom Dock: DVH + Dose Profile + MC Progress + PCF/Log Console
    # ------------------------------------------------------------------
    def _build_bottom_analysis_dock(self) -> None:
        self.dock_bottom = QDockWidget("Quantitative Analysis · DVH · Profiles · MC Telemetry", self)
        self.dock_bottom.setObjectName("DockBottomAnalysis")
        self.dock_bottom.setMinimumHeight(210)

        self.bottom_tabs = QTabWidget()

        # Tab A: DVH Plot + ROI Metrics Table
        tab_dvh = QWidget()
        h_dvh = QSplitter(Qt.Orientation.Horizontal)
        self.fig_dvh = Figure(figsize=(5.6, 2.5), dpi=100)
        self.canvas_dvh = FigureCanvasQTAgg(self.fig_dvh)
        self.ax_dvh = self.fig_dvh.add_subplot(1, 1, 1)
        h_dvh.addWidget(self.canvas_dvh)

        self.tbl_eqd2 = QTableWidget(0, 12)
        self.tbl_eqd2.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_eqd2.setHorizontalHeaderLabels([
            "ROI", "a/b", "Vol(cc)", "Cov%", "D98", "D90", "D2cc",
            "D0.1cc", "V100%", "EBRT", "EQD2 D90", "EQD2 D2cc",
        ])
        self.tbl_eqd2.horizontalHeader().setStretchLastSection(True)
        h_dvh.addWidget(self.tbl_eqd2)
        h_dvh.setSizes([540, 760])
        lv_dvh = QVBoxLayout(tab_dvh)
        lv_dvh.setContentsMargins(2, 2, 2, 2)
        lv_dvh.addWidget(h_dvh)
        self.bottom_tabs.addTab(tab_dvh, "DVH && Radiobiology")

        # Tab B: 1D Dose Profile through Crosshair
        tab_prof = QWidget()
        lv_prof = QVBoxLayout(tab_prof)
        lv_prof.setContentsMargins(4, 4, 4, 4)
        bar_p = QHBoxLayout()
        bar_p.addWidget(QLabel("Profile Axis through Crosshair:"))
        self.cmb_prof_axis = QComboBox()
        self.cmb_prof_axis.addItems(["X (Left–Right)", "Y (Ant–Post)", "Z (Inf–Sup)"])
        self.cmb_prof_axis.currentIndexChanged.connect(self._redraw_profile_plot)
        bar_p.addWidget(self.cmb_prof_axis)
        bar_p.addStretch(1)
        lv_prof.addLayout(bar_p)
        self.fig_prof = Figure(figsize=(8.0, 2.2), dpi=100)
        self.canvas_prof = FigureCanvasQTAgg(self.fig_prof)
        self.ax_prof = self.fig_prof.add_subplot(1, 1, 1)
        lv_prof.addWidget(self.canvas_prof, stretch=1)
        self.bottom_tabs.addTab(tab_prof, "Dose Profile (1D)")

        # Tab C: Live MC Telemetry & Progress
        tab_prog = QWidget()
        f_prog = QFormLayout(tab_prog)
        self.prg_mc = QProgressBar()
        self.prg_mc.setRange(0, 100)
        self.prg_mc.setValue(0)
        self.lbl_tel_stage = QLabel("Idle")
        self.lbl_tel_hist = QLabel("Unavailable")
        self.lbl_tel_elapsed = QLabel("Unavailable")
        self.lbl_tel_eta = QLabel("Unavailable")
        self.lbl_tel_threads_ram = QLabel(f"Threads: 8 | Host RAM: {_host_ram_used_gb()}")
        self.lbl_tel_unc = QLabel("Unavailable")
        f_prog.addRow("Progress:", self.prg_mc)
        f_prog.addRow("Stage:", self.lbl_tel_stage)
        f_prog.addRow("Histories:", self.lbl_tel_hist)
        row_t = QHBoxLayout()
        row_t.addWidget(self.lbl_tel_elapsed)
        row_t.addWidget(QLabel("  |  ETA:"))
        row_t.addWidget(self.lbl_tel_eta)
        row_t.addStretch(1)
        f_prog.addRow("Elapsed / ETA:", row_t)
        f_prog.addRow("Compute:", self.lbl_tel_threads_ram)
        f_prog.addRow("Uncertainty:", self.lbl_tel_unc)
        self.bottom_tabs.addTab(tab_prog, "MC Progress && Telemetry")

        # Tab D: PCF Preview & Execution Log
        tab_log = QWidget()
        sp_log = QSplitter(Qt.Orientation.Horizontal)
        self.txt_pcf = QPlainTextEdit()
        self.txt_pcf.setReadOnly(True)
        self.txt_pcf.setPlaceholderText("Generated OpenTOPAS Parameter Control File (.txt)...")
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText("Live OpenTOPAS stdout/stderr & workstation events...")
        sp_log.addWidget(self.txt_pcf)
        sp_log.addWidget(self.txt_log)
        sp_log.setSizes([650, 550])
        lv_log = QVBoxLayout(tab_log)
        lv_log.setContentsMargins(2, 2, 2, 2)
        lv_log.addWidget(sp_log)
        self.bottom_tabs.addTab(tab_log, "PCF && Log Console")

        self.dock_bottom.setWidget(self.bottom_tabs)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_bottom)

    # ------------------------------------------------------------------
    # Theme, Layout & Interactive Viewport Sync
    # ------------------------------------------------------------------
    def toggle_theme(self) -> None:
        self.dark_mode = not self.dark_mode
        self.apply_theme()

    def apply_theme(self) -> None:
        self.setStyleSheet(build_stylesheet(dark=self.dark_mode))
        pal = DARK_PALETTE if self.dark_mode else LIGHT_PALETTE
        ic_col = pal["accent"]
        self.btn_theme.setText("Light" if self.dark_mode else "Dark")
        self.act_import_ct.setIcon(make_vector_icon("import", ic_col))
        self.act_import_rs.setIcon(make_vector_icon("import", ic_col))
        self.act_import_rp.setIcon(make_vector_icon("import", ic_col))
        self.act_tool_crosshair.setIcon(make_vector_icon("crosshair", ic_col))
        self.act_tool_probe.setIcon(make_vector_icon("probe", ic_col))
        self.act_tool_ruler.setIcon(make_vector_icon("ruler", ic_col))
        self.act_tool_zoom.setIcon(make_vector_icon("cube3d", ic_col))
        self.act_run_mc.setIcon(make_vector_icon("run", pal["success"]))
        self.act_stop_mc.setIcon(make_vector_icon("stop", pal["danger"]))
        self.act_export.setIcon(make_vector_icon("export", ic_col))
        txt_qc = QColor(pal["text"])
        warn_qc = QColor(pal["warning"])
        self.tbl_rois.blockSignals(True)
        for r in range(self.tbl_rois.rowCount()):
            it0 = self.tbl_rois.item(r, 0)
            if it0 is not None:
                it0.setForeground(txt_qc)
        self.tbl_rois.blockSignals(False)
        for r in range(self.tbl_eqd2.rowCount()):
            it3 = self.tbl_eqd2.item(r, 3)
            if it3 is not None and "[TRUNC]" in it3.text():
                it3.setForeground(warn_qc)
        for p in self._mpr_panes:
            p.set_theme(self.dark_mode)
        self.viewport_3d.set_theme(self.dark_mode)
        self._redraw_dvh_plot()
        self._redraw_profile_plot()

    def reset_layout(self) -> None:
        self._maximized_pane = None
        for p in self._mpr_panes:
            p.setVisible(True)
            p.set_maximized_state(False)
            p.reset_view()
        self.viewport_3d.setVisible(True)
        self.viewport_3d.set_maximized_state(False)
        self.viewport_3d.set_camera_preset("iso")
        self.split_top.setVisible(True)
        self.split_bot.setVisible(True)
        self.split_top.setSizes([500, 500])
        self.split_bot.setSizes([500, 500])
        self.split_2x2.setSizes([450, 450])
        for d in (self.dock_left, self.dock_right, self.dock_bottom):
            d.setFloating(False)
            d.setVisible(True)
        self.restoreState(self._default_layout_state)

    def _toggle_maximize_pane(self, pane_key: str) -> None:
        if self._maximized_pane == pane_key:
            self._maximized_pane = None
            for p in self._mpr_panes:
                p.setVisible(True)
                p.set_maximized_state(False)
            self.viewport_3d.setVisible(True)
            self.viewport_3d.set_maximized_state(False)
            self.split_top.setVisible(True)
            self.split_bot.setVisible(True)
            self.split_top.setSizes([500, 500])
            self.split_bot.setSizes([500, 500])
            self.split_2x2.setSizes([450, 450])
            return
        self._maximized_pane = pane_key
        panes = {"axial": self.pane_axial, "coronal": self.pane_coronal, "sagittal": self.pane_sagittal, "3d": self.viewport_3d}
        for k, w in panes.items():
            vis = (k == pane_key)
            w.setVisible(vis)
            w.set_maximized_state(vis)
        self.split_top.setVisible(pane_key in ("axial", "coronal"))
        self.split_bot.setVisible(pane_key in ("sagittal", "3d"))

    def _set_mpr_tool(self, mode: str) -> None:
        for p in self._mpr_panes:
            p.set_tool_mode(mode)

    def _on_wl_preset_changed(self, text: str) -> None:
        if text in WINDOW_LEVEL_PRESETS:
            w, lv = WINDOW_LEVEL_PRESETS[text]
            self.spn_win.blockSignals(True)
            self.spn_lvl.blockSignals(True)
            self.spn_win.setValue(w)
            self.spn_lvl.setValue(lv)
            self.spn_win.blockSignals(False)
            self.spn_lvl.blockSignals(False)
            self._apply_wl()

    def _apply_wl(self) -> None:
        for p in self._mpr_panes:
            p.set_window_level(self.spn_win.value(), self.spn_lvl.value())

    def _on_crosshair_moved(self, x_mm: float, y_mm: float, z_mm: float) -> None:
        self._crosshair_mm = (float(x_mm), float(y_mm), float(z_mm))
        for p in self._mpr_panes:
            p.set_crosshair_mm(x_mm, y_mm, z_mm, sync_slice=True)
        self.viewport_3d.set_crosshair_mm(x_mm, y_mm, z_mm)
        self._redraw_profile_plot()
        self._update_probe_text(x_mm, y_mm, z_mm, None)

    def _on_mpr_probe_hover(self, x_mm: float, y_mm: float, z_mm: float, hu: float) -> None:
        self._update_probe_text(x_mm, y_mm, z_mm, hu)

    def _update_probe_text(self, x_mm: float, y_mm: float, z_mm: float, hu: Optional[float]) -> None:
        parts = [f"LPS=({x_mm:+.1f}, {y_mm:+.1f}, {z_mm:+.1f}) mm"]
        if hu is not None and math.isfinite(hu):
            parts.append(f"HU={hu:.0f}")
        if self.dose_tg43 is not None and self.dose_tg43 is not self.dose_mbdca_dwm:
            v = sample_dose_at_lps_mm(self.dose_tg43, x_mm, y_mm, z_mm)
            if math.isfinite(v):
                lbl_tg = "TG43" if "TG-43" in self.dose_tg43.dose_quantity else self.dose_tg43.dose_quantity
                parts.append(f"{lbl_tg}={v:.2f} Gy")
        if self.dose_mbdca_dmm is not None:
            vm = sample_dose_at_lps_mm(self.dose_mbdca_dmm, x_mm, y_mm, z_mm)
            if math.isfinite(vm):
                parts.append(f"Dm,m={vm:.2f} Gy")
        if self.dose_mbdca_dwm is not None:
            vw = sample_dose_at_lps_mm(self.dose_mbdca_dwm, x_mm, y_mm, z_mm)
            if math.isfinite(vw):
                parts.append(f"Dw,m={vw:.2f} Gy")
        self.lbl_probe_readout.setText(" | ".join(parts))

    def _set_result_stale(self, stale: bool, reason: str = "") -> None:
        self._results_stale = stale
        if stale:
            self.lbl_result_badge.setText(f"RESULTS: STALE ({reason or 'INPUT CHANGED'})")
            self.lbl_result_badge.setProperty("role", "status_stale")
        elif self.dose_mbdca_dmm is not None:
            self.lbl_result_badge.setText("RESULTS: MBDCA CURRENT")
            self.lbl_result_badge.setProperty("role", "status_ok")
        elif self.dose_tg43 is not None:
            self.lbl_result_badge.setText("RESULTS: TG-43 BASELINE")
            self.lbl_result_badge.setProperty("role", "status_ok")
        else:
            self.lbl_result_badge.setText("RESULTS: NONE")
            self.lbl_result_badge.setProperty("role", "status_ok")
        self.lbl_result_badge.style().unpolish(self.lbl_result_badge)
        self.lbl_result_badge.style().polish(self.lbl_result_badge)

    def _on_inputs_mutated(self) -> None:
        if self.dose_tg43 is not None or self.dose_mbdca_dmm is not None:
            self._set_result_stale(True, "PARAMETERS MODIFIED")

    def _set_data_origin(self, label: str) -> None:
        self._data_origin_tag = label
        self.lbl_data_badge.setText(f"DATA: {label}")

    def _parse_custom_gy(self) -> Optional[List[float]]:
        txt = self.edt_custom_gy.text().strip()
        if not txt:
            return None
        vals: List[float] = []
        for tok in re.split(r"[,;\s]+", txt):
            if not tok:
                continue
            try:
                v = float(tok)
                if math.isfinite(v) and v > 0.0:
                    vals.append(v)
            except ValueError:
                pass
        return vals or None

    def _apply_display_options(self) -> None:
        pcts = [p for p, cb in self._iso_checks.items() if cb.isChecked()]
        custom_gy = self._parse_custom_gy()
        op = self.sl_opacity.value() / 100.0
        for p in self._mpr_panes:
            p.set_display_options(
                show_colorwash=self.chk_colorwash.isChecked(),
                colorwash_opacity=op,
                show_isodose=self.chk_isodose.isChecked(),
                isodose_pcts=pcts,
                custom_isodose_gy=custom_gy,
                roi_visible=self._roi_visible,
            )
        self.viewport_3d.set_layer_options(
            show_anatomy=self.chk_3d_anatomy.isChecked(),
            show_applicator=self.chk_3d_applicator.isChecked(),
            show_sources=self.chk_3d_sources.isChecked(),
            show_isodose=self.chk_isodose.isChecked(),
            show_crosshair_3d=self.chk_3d_crosshair.isChecked(),
            isodose_pcts=pcts,
            custom_isodose_gy=custom_gy,
            isodose_opacity=max(0.12, op * 0.65),
            clip_axis=str(self.cmb_clip_axis.currentData() or "none"),
            clip_coord_mm=float(self.sl_clip_mm.value()),
            roi_visible=self._roi_visible,
            roi_opacity=self._roi_opacity,
        )

    # ------------------------------------------------------------------
    # Demo Loaders & DICOM I/O
    # ------------------------------------------------------------------
    def load_synthetic_demo(self) -> None:
        self._study_generation += 1
        self._roi_opacity = {}
        src_id = str(self.cmb_source.currentData() or "Ir192_TG186")
        info = self.lib.get_source_info(src_id)
        if str(info.get("modality", "HDR")).upper() == "LDR":
            idx_hdr = self.cmb_source.findData("Ir192_TG186")
            if idx_hdr >= 0:
                self.cmb_source.blockSignals(True)
                self.cmb_source.setCurrentIndex(idx_hdr)
                self.cmb_source.blockSignals(False)
                src_id = "Ir192_TG186"
                info = self.lib.get_source_info(src_id)
        if self.spn_sk.value() < 100.0:
            self.spn_sk.blockSignals(True)
            self.spn_sk.setValue(40700.0)
            self.spn_sk.blockSignals(False)
        self.ct, self.structures, self.plan = create_synthetic_gyn_phantom_case(
            shape_zyx=(41, 41, 41),
            spacing_mm=(4.0, 4.0, 4.0),
            source_model_id=src_id,
            isotope=str(info["isotope"]),
            air_kerma_strength_u=float(self.spn_sk.value()),
            inject_metal_streaks=True,
        )
        self._ct_raw = self.ct
        self._roi_visible = {k: True for k in self.structures}
        self.dose_mbdca_dmm = None
        self.dose_mbdca_dwm = None
        self.gamma_map_last = None
        self._gamma_meta_str = "Pending comparison"
        self.lbl_gamma.setText("3D Gamma: Pending dose grids")
        self._set_data_origin("DEMO PHANTOM (HDR GYN)")
        if self.cmb_applicator.currentData() is None and self.cmb_applicator.count() > 1:
            self.cmb_applicator.setCurrentIndex(1)
        self.spn_ebrt_d.setValue(1.8)
        self.spn_ebrt_n.setValue(25)
        self.spn_brachy_n.blockSignals(True)
        self.spn_brachy_n.setValue(self.plan.number_of_fractions)
        self.spn_brachy_n.blockSignals(False)
        self._sync_modality_controls("HDR")
        self._update_cpe_advice()
        self.lbl_mar_status.setText("MAR: Not applied")
        self._center_crosshair_on_ct()
        self._refresh_patient_ui()
        self._refresh_plan_ui()
        self.refresh_pcf_preview()
        self.compute_tg43_and_analysis()
        self._update_probe_text(*self._crosshair_mm, None)

    def load_synthetic_ldr_demo(self, source_model_id: str = "I125_OncoSeed6711") -> None:
        self._study_generation += 1
        self._roi_opacity = {}
        if not isinstance(source_model_id, str) or not source_model_id:
            source_model_id = "I125_OncoSeed6711"
        info = self.lib.get_source_info(source_model_id)
        idx = self.cmb_source.findData(source_model_id)
        if idx >= 0:
            self.cmb_source.blockSignals(True)
            self.cmb_source.setCurrentIndex(idx)
            self.cmb_source.blockSignals(False)
        sk_u = 1.90 if str(info["isotope"]) == "Pd-103" else 0.58
        self.spn_sk.blockSignals(True)
        self.spn_sk.setValue(sk_u)
        self.spn_sk.blockSignals(False)
        self.ct, self.structures, self.plan = create_synthetic_prostate_ldr_phantom_case(
            shape_zyx=(35, 51, 51),
            spacing_mm=(2.0, 2.0, 2.0),
            source_model_id=source_model_id,
            isotope=str(info["isotope"]),
            air_kerma_strength_u=sk_u,
            include_calcification=True,
        )
        self._ct_raw = self.ct
        self._roi_visible = {k: True for k in self.structures}
        self.dose_mbdca_dmm = None
        self.dose_mbdca_dwm = None
        self.gamma_map_last = None
        self._gamma_meta_str = "Pending comparison"
        self.lbl_gamma.setText("3D Gamma: Pending dose grids")
        self._set_data_origin("DEMO PHANTOM (LDR PROSTATE 27-SEED)")
        self.cmb_applicator.setCurrentIndex(0)
        self.spn_ebrt_d.setValue(0.0)
        self.spn_ebrt_n.setValue(0)
        self.spn_brachy_n.blockSignals(True)
        self.spn_brachy_n.setValue(1)
        self.spn_brachy_n.blockSignals(False)
        self._sync_modality_controls("LDR", enable_isa=True)
        self._update_cpe_advice()
        self.lbl_mar_status.setText("MAR: Not applicable (permanent LDR seeds)")
        self._center_crosshair_on_ct()
        self._refresh_patient_ui()
        self._refresh_plan_ui()
        self.refresh_pcf_preview()
        self.compute_tg43_and_analysis()
        self._update_probe_text(*self._crosshair_mm, None)

    def _center_crosshair_on_ct(self) -> None:
        if self.ct is None:
            return
        nz, ny, nx = self.ct.shape_zyx
        dx, dy, dz = self.ct.spacing_mm
        x0, y0, z0 = self.ct.origin_mm
        self._crosshair_mm = (x0 + 0.5 * (nx - 1) * dx, y0 + 0.5 * (ny - 1) * dy, z0 + 0.5 * (nz - 1) * dz)

    def _clear_derived_dose_state(self) -> None:
        self.dose_tg43 = None
        self.dose_mbdca_dmm = None
        self.dose_mbdca_dwm = None
        self.gamma_map_last = None
        self.dvh_rows = []
        self.tbl_eqd2.setRowCount(0)
        self.lbl_gamma.setText("3D Gamma: Pending dose grids")
        self.lbl_probe_readout.setText("Probe: Move cursor over MPR or right-click 3D")
        self._set_result_stale(False)
        self._update_compare_overlay()
        self._redraw_dvh_plot()
        self._redraw_profile_plot()

    def _validate_source_modality_compatibility(self, src_id: str) -> Dict[str, object]:
        info = self.lib.get_source_info(src_id)
        if self.plan is not None:
            src_mod = str(info.get("modality", "HDR")).upper()
            plan_mod = self.plan.modality.upper()
            if src_mod != plan_mod:
                raise ValueError(
                    f"Selected source '{src_id}' ({src_mod}) is incompatible with loaded {plan_mod} plan "
                    f"'{self.plan.plan_label}'. Select a {plan_mod} source or load a {src_mod} RTPLAN."
                )
        return info

    def _browse_dicom_ct(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select De-Identified DICOM CT Folder")
        if not folder:
            return
        try:
            self._study_generation += 1
            self.ct = load_ct_series(Path(folder))
            self._ct_raw = self.ct
            self.structures = {}
            self._roi_visible = {}
            self._roi_opacity = {}
            self._set_data_origin(f"DICOM STUDY ({self.ct.patient_id})")
            self._clear_derived_dose_state()
            self.lbl_mar_status.setText("MAR: Not applied")
            self._center_crosshair_on_ct()
            self._refresh_patient_ui()
        except Exception as exc:
            QMessageBox.warning(self, "DICOM CT Import Error", str(exc))

    def _browse_rtstruct(self) -> None:
        if self.ct is None:
            QMessageBox.warning(self, "RTSTRUCT Import", "Load a DICOM CT volume first.")
            return
        fname, _ = QFileDialog.getOpenFileName(self, "Select De-Identified DICOM RTSTRUCT", "", "DICOM (*.dcm);;All (*)")
        if not fname:
            return
        try:
            self.structures = load_rtstruct(Path(fname), self.ct)
            self._roi_visible = {k: True for k in self.structures}
            self._refresh_patient_ui()
            if self.dose_mbdca_dmm is not None:
                self._after_mbdca_updated()
            elif self.dose_tg43 is not None:
                self.recalculate_radiobiology()
                self._update_compare_overlay()
        except Exception as exc:
            QMessageBox.warning(self, "DICOM RTSTRUCT Import Error", str(exc))

    def _browse_rtplan(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(self, "Select De-Identified DICOM RTPLAN", "", "DICOM (*.dcm);;All (*)")
        if not fname:
            return
        try:
            new_plan = load_rtplan_brachy(Path(fname))
            if self.ct is not None:
                validate_frame_of_reference_match(
                    self.ct.frame_of_reference_uid, new_plan.frame_of_reference_uid, has_valid_registration=False
                )
        except Exception as exc:
            QMessageBox.warning(self, "DICOM RTPLAN Import Error", str(exc))
            return

        self._study_generation += 1
        is_ldr = new_plan.modality.upper() == "LDR"
        self.plan = new_plan
        self._clear_derived_dose_state()
        self.spn_sk.blockSignals(True)
        self.spn_sk.setValue(new_plan.air_kerma_strength_u)
        self.spn_sk.blockSignals(False)
        self.spn_brachy_n.blockSignals(True)
        self.spn_brachy_n.setValue(new_plan.number_of_fractions)
        self.spn_brachy_n.blockSignals(False)
        if is_ldr:
            self.spn_ebrt_d.setValue(0.0)
            self.spn_ebrt_n.setValue(0)
        idx = self.cmb_source.findData(new_plan.source_model_id)
        if idx >= 0:
            self.cmb_source.blockSignals(True)
            self.cmb_source.setCurrentIndex(idx)
            self.cmb_source.blockSignals(False)
        self._sync_modality_controls(new_plan.modality, enable_isa=is_ldr)
        self._update_cpe_advice()
        self._refresh_plan_ui()
        try:
            self.refresh_pcf_preview()
        except Exception as exc:
            self.txt_pcf.setPlainText(f"# PCF Preview Warning: {exc}")
            QMessageBox.warning(self, "PCF Preview Warning", str(exc))

    def _browse_mbdca_rtdose(self) -> None:
        fname, _ = QFileDialog.getOpenFileName(self, "Load OpenTOPAS MBDCA RTDOSE (Dm,m)", "", "DICOM (*.dcm);;All (*)")
        if not fname:
            return
        try:
            exp_center = None
            if self.ct is not None:
                nz, ny, nx = self.ct.shape_zyx
                dx, dy, dz = self.ct.spacing_mm
                x0, y0, z0 = self.ct.origin_mm
                exp_center = (x0 + 0.5 * (nx - 1) * dx, y0 + 0.5 * (ny - 1) * dy, z0 + 0.5 * (nz - 1) * dz)
            loaded = load_rtdose(
                Path(fname),
                label="MBDCA_Dmm",
                dose_quantity="Dm,m",
                expected_grid_center_mm=exp_center,
                allow_oblique_resample=self.chk_oblique_rtdose.isChecked(),
            )
            if self.ct is not None:
                validate_frame_of_reference_match(self.ct.frame_of_reference_uid, loaded.frame_of_reference_uid, has_valid_registration=False)
                if loaded.shape_zyx == self.ct.shape_zyx:
                    if not np.allclose(loaded.origin_mm, self.ct.origin_mm, atol=1e-2):
                        raise ValueError(f"RTDOSE origin {loaded.origin_mm} != CT origin {self.ct.origin_mm}.")
                    if not np.allclose(loaded.spacing_mm, self.ct.spacing_mm, atol=1e-2):
                        raise ValueError(f"RTDOSE spacing {loaded.spacing_mm} != CT spacing {self.ct.spacing_mm}.")
                else:
                    ct_nz, ct_ny, ct_nx = self.ct.shape_zyx
                    ld_nz, ld_ny, ld_nx = loaded.shape_zyx
                    for ax_i, (n_c, o_c, s_c, n_d, o_d, s_d) in enumerate((
                        (ct_nx, self.ct.origin_mm[0], self.ct.spacing_mm[0], ld_nx, loaded.origin_mm[0], loaded.spacing_mm[0]),
                        (ct_ny, self.ct.origin_mm[1], self.ct.spacing_mm[1], ld_ny, loaded.origin_mm[1], loaded.spacing_mm[1]),
                        (ct_nz, self.ct.origin_mm[2], self.ct.spacing_mm[2], ld_nz, loaded.origin_mm[2], loaded.spacing_mm[2]),
                    )):
                        c_lo, c_hi = o_c - 0.5 * s_c, o_c + (n_c - 0.5) * s_c
                        d_lo, d_hi = o_d - 0.5 * s_d, o_d + (n_d - 0.5) * s_d
                        if d_hi < c_lo or d_lo > c_hi:
                            raise ValueError(f"Sub-box RTDOSE axis {ax_i} [{d_lo:.1f}, {d_hi:.1f}] mm does not overlap CT [{c_lo:.1f}, {c_hi:.1f}] mm.")
            self.dose_mbdca_dmm = loaded
            self.dose_mbdca_dwm = None
            self.lbl_mc_status.setText(f"Loaded MBDCA Dm,m RTDOSE: {Path(fname).name}")
            self._after_mbdca_updated()
        except Exception as exc:
            QMessageBox.warning(self, "RTDOSE Import Error", str(exc))

    def set_mbdca_doses(self, dose_dmm: DoseGrid, dose_dwm: Optional[DoseGrid] = None) -> None:
        if self.ct is not None:
            validate_frame_of_reference_match(self.ct.frame_of_reference_uid, dose_dmm.frame_of_reference_uid, has_valid_registration=False)
        self.dose_mbdca_dmm = dose_dmm
        self.dose_mbdca_dwm = dose_dwm
        self._after_mbdca_updated()

    def _after_mbdca_updated(self) -> None:
        self._set_result_stale(False)
        self.recalculate_radiobiology()
        if self.dose_tg43 is not None and self.dose_mbdca_dmm is not None and self.plan is not None:
            ref_al = self._align_dose_to_ct_nearest(self.dose_tg43)
            evl_al = self._align_dose_to_ct_nearest(self.dose_mbdca_dmm)
            app_mask = self.structures["Applicator"].mask_zyx if "Applicator" in self.structures else None
            eval_m = (~app_mask) if app_mask is not None else None
            excl_lbl = "Applicator excluded" if app_mask is not None else "Full grid"
            self.gamma_map_last, pass_rate = compute_gamma_3d(
                ref_al,
                evl_al,
                dd_percent=2.0,
                dta_mm=2.0,
                reference_dose_gy=self.plan.prescription_dose_gy,
                eval_mask=eval_m,
            )
            self._gamma_meta_str = (
                f"3D Global Gamma (2%/2mm, Ref={ref_al.dose_quantity}, Eval={evl_al.dose_quantity}, "
                f"Rx={self.plan.prescription_dose_gy:.1f} Gy, thr=10% Rx, {excl_lbl}): {pass_rate:.2f}%"
            )
            self.lbl_gamma.setText(self._gamma_meta_str)
        self._update_compare_overlay()
        self._redraw_dvh_plot()
        self._redraw_profile_plot()

    # ------------------------------------------------------------------
    # MAR, UI Table Refresh, 4D Playback & Controls
    # ------------------------------------------------------------------
    def run_mar(self) -> None:
        base_ct = self._ct_raw if self._ct_raw is not None else self.ct
        if base_ct is None:
            return
        bone_mask = self.structures["PelvicBone"].mask_zyx if "PelvicBone" in self.structures else None
        use_3d = self.chk_mar_3d.isChecked()
        self.ct, _ = apply_brachy_mar(base_ct, preserve_bone_mask=bone_mask, use_3d_proximity=use_3d)
        mode_lbl = "Adaptive 3D" if use_3d else "Legacy 2D"
        self.lbl_mar_status.setText(
            f"MAR Applied ({mode_lbl}): {self.ct.mar_affected_voxels} streak voxels repaired (bone & air preserved)"
        )
        # TG-43 2D is CT-independent pure water; MAR only invalidates CT-based MBDCA doses.
        if self.dose_mbdca_dmm is not None:
            self._on_inputs_mutated()
        self._refresh_patient_ui()

    def _sync_brachy_fractions(self, val: int) -> None:
        if self.plan is not None:
            self.plan.number_of_fractions = int(val)

    def _refresh_patient_ui(self) -> None:
        if self.ct is None:
            return
        self.lbl_ct_info.setText(
            f"Study: {self.ct.patient_id} | Grid: {self.ct.shape_zyx} @ "
            f"({self.ct.spacing_mm[0]:.2f}, {self.ct.spacing_mm[1]:.2f}, {self.ct.spacing_mm[2]:.2f}) mm | "
            f"MAR: {'ON' if self.ct.mar_applied else 'OFF'}"
        )
        pal = DARK_PALETTE if self.dark_mode else LIGHT_PALETTE
        txt_qc = QColor(pal["text"])
        self.tbl_rois.blockSignals(True)
        self.tbl_rois.setRowCount(len(self.structures))
        for r, (name, st) in enumerate(self.structures.items()):
            vol_cc = st.volume_voxels * self.ct.voxel_volume_cc
            it_name = QTableWidgetItem(name)
            it_name.setFlags(it_name.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it_name.setCheckState(Qt.CheckState.Checked if self._roi_visible.get(name, True) else Qt.CheckState.Unchecked)
            it_name.setIcon(_make_swatch_icon(ROI_COLORS.get(name, "#22D3EE")))
            it_name.setForeground(txt_qc)
            self.tbl_rois.setItem(r, 0, it_name)
            origin_lbl = "RTSTRUCT" if st.source_origin == "rtstruct" else "Segmented"
            for c, txt in enumerate([origin_lbl, st.roi_type, str(st.volume_voxels), f"{vol_cc:.2f}", st.material_override or "HU-Mapped"], start=1):
                self.tbl_rois.setItem(r, c, QTableWidgetItem(txt))
        self.tbl_rois.resizeColumnsToContents()
        self.tbl_rois.setColumnWidth(0, max(self.tbl_rois.columnWidth(0) + 12, 118))
        self.tbl_rois.blockSignals(False)
        self._update_compare_overlay(reset_3d_cam=True)

    def _on_roi_table_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        self._roi_visible[item.text()] = (item.checkState() == Qt.CheckState.Checked)
        self._apply_display_options()

    def _refresh_plan_ui(self) -> None:
        if self.plan is None:
            return
        dwells = self.plan.all_dwells
        self.tbl_dwells.setRowCount(len(dwells))
        unknown_orient = sum(1 for d in dwells if not d.is_orientation_known)
        is_ldr_plan = self.plan.modality.upper() == "LDR"
        for r, d in enumerate(dwells):
            vals = [
                str(d.channel_number),
                str(r + 1 if is_ldr_plan else (d.index + 1)),
                f"{d.position_mm[0]:.1f}",
                f"{d.position_mm[1]:.1f}",
                f"{d.position_mm[2]:.1f}",
                f"{d.dwell_time_s:.1f}",
            ]
            for c, txt in enumerate(vals):
                self.tbl_dwells.setItem(r, c, QTableWidgetItem(txt))
        self.tbl_dwells.resizeColumnsToContents()
        isa_str = "ISA-ON" if (self.chk_ldr_isa.isEnabled() and self.chk_ldr_isa.isChecked()) else "ISA-OFF"
        self.lbl_plan_summary.setText(
            f"Plan: {self.plan.plan_label} ({self.plan.modality}) | {self.plan.source_model_id} ({self.plan.isotope}) | "
            f"S_K={self.plan.air_kerma_strength_u:.2f} U | Rx={self.plan.prescription_dose_gy:.1f} Gy | "
            f"N={len(dwells)} ({isa_str if self.plan.modality.upper() == 'LDR' else f'{self.plan.total_dwell_time_s:.1f} s'})"
        )
        warns: List[str] = []
        if unknown_orient > 0:
            warns.append(f"{unknown_orient} seeds missing explicit RTPLAN orientation (assumed +Z)")
        if not HAS_VTK_3D:
            warns.append("3D VTK/PyVista unavailable (2D MPR fallback active)")
        self.lbl_validation_warn.setText("Warnings: " + "; ".join(warns) if warns else "Input Validation: PASS (0 warnings)")
        self._update_timeline_summary()

    def _on_dwell_row_clicked(self, row: int, _col: int) -> None:
        if self.plan is None:
            return
        dwells = self.plan.all_dwells
        if 0 <= row < len(dwells):
            d = dwells[row]
            for p in self._mpr_panes:
                p.set_highlighted_dwell(row)
            self.viewport_3d.set_highlighted_dwell(row)
            self._on_crosshair_moved(*d.position_mm)
            o_note = "" if d.is_orientation_known else " [Orientation Assumed +Z]"
            self.statusBar().showMessage(
                f"Focused {'Seed' if self.plan.modality.upper() == 'LDR' else 'Dwell'} #{row+1} "
                f"(Ch {d.channel_number}) @ ({d.position_mm[0]:.2f}, {d.position_mm[1]:.2f}, {d.position_mm[2]:.2f}) mm, "
                f"t={d.dwell_time_s:.2f} s{o_note}"
            )

    def _on_source_changed(self) -> None:
        src_id = str(self.cmb_source.currentData() or "Ir192_TG186")
        info = self.lib.get_source_info(src_id)
        mod = str(info.get("modality", "HDR")).upper()
        if self.plan is None or mod == self.plan.modality.upper():
            self._sync_modality_controls(mod, enable_isa=(mod == "LDR"))
            self._update_cpe_advice()
            self._update_timeline_summary()
            self._on_inputs_mutated()
        else:
            self._sync_modality_controls(self.plan.modality, enable_isa=(self.plan.modality.upper() == "LDR"))
            self.lbl_cpe_advice.setText(
                f"[MODALITY MISMATCH] Source '{src_id}' ({mod}) does not match loaded {self.plan.modality} plan."
            )

    def _on_ldr_isa_toggled(self, checked: bool) -> None:
        if checked:
            self.cmb_applicator.setCurrentIndex(0)
            self.cmb_applicator.setEnabled(False)
            self.chk_transit_4d.setChecked(False)
        else:
            self.cmb_applicator.setEnabled(True)

    def _sync_modality_controls(self, modality: str, enable_isa: bool = False) -> None:
        is_ldr = modality.upper() == "LDR"
        self.chk_ldr_isa.setEnabled(is_ldr)
        self.chk_ldr_isa.setChecked(is_ldr and enable_isa)
        if is_ldr and enable_isa:
            self.cmb_applicator.setCurrentIndex(0)
            self.cmb_applicator.setEnabled(False)
        else:
            self.cmb_applicator.setEnabled(True)
        self.chk_transit_4d.setEnabled(not is_ldr)
        if is_ldr:
            self.chk_transit_4d.setChecked(False)
            self.reset_4d_animation()
        self.spn_v_transit.setEnabled(not is_ldr)
        self.btn_4d_play.setEnabled(not is_ldr)
        self.sl_4d.setEnabled(not is_ldr)
        self.spn_ldr_trep.setEnabled(is_ldr)
        self.chk_exclude_seed_cores.setEnabled(is_ldr)
        self.lbl_rb_model.setText(
            "Active Radiobiology Model: Dale (1985) / AAPM TG-137 Permanent LDR"
            if is_ldr
            else "Active Radiobiology Model: GEC-ESTRO / ICRU-89 (EBRT + HDR)"
        )

    def _update_cpe_advice(self) -> None:
        src_id = str(self.cmb_source.currentData() or "Ir192_TG186")
        adv = self.lib.advise_physics_regime(src_id, min_clinical_distance_mm=5.0, has_high_z_shield=True)
        self.lbl_cpe_advice.setText(f"[{adv.recommended_engine_mode.upper()}] {adv.warning_message}")

    def _update_timeline_summary(self) -> None:
        if self.plan is None:
            return
        if self.plan.modality.upper() == "LDR":
            src_id = str(self.cmb_source.currentData() or self.plan.source_model_id)
            info = (
                self.lib.get_source_info(src_id)
                if (src_id in self.lib.list_source_ids() and str(self.lib.get_source_info(src_id).get("modality", "HDR")).upper() == "LDR")
                else (self.lib.get_source_info(self.plan.source_model_id) if self.plan.source_model_id in self.lib.list_source_ids() else {})
            )
            clr = compute_min_interseed_clearance_mm(
                self.plan,
                outer_diameter_mm=float(info.get("outer_diameter_mm", 0.80)),
                capsule_half_length_mm=abs(float(info.get("proximal_cable_end_mm", -2.275))),
                endcap_shape=str(info.get("endcap_shape", "hemispherical")),
            )
            ctr_str = f"{clr['min_center_dist_mm']:.2f} mm" if clr["min_center_dist_mm"] is not None else "N/A"
            gap_str = f"{clr['min_surface_gap_mm']:.2f} mm" if clr["min_surface_gap_mm"] is not None else "N/A"
            self.lbl_timeline.setText(
                f"Permanent LDR ({info.get('isotope', self.plan.isotope)}): {clr['n_seeds']} seeds | "
                f"Min Center={ctr_str} | Min Surface Gap={gap_str} | Collision={clr['has_collision']}"
            )
            self._timeline_4d_segments = []
            self._timeline_4d_total_s = 0.0
            return

        for ch in self.plan.channels:
            ch.transit_speed_cm_s = float(self.spn_v_transit.value())
        entry_off = compute_safe_entry_offset_mm(
            plan=self.plan,
            lib=self.lib,
            applicator_id=self.plan.applicator_id,
            source_model_id=self.plan.source_model_id,
        )
        segs, summary = build_4d_delivery_timeline(self.plan, entry_offset_mm=entry_off)
        self._timeline_4d_segments = segs
        self._timeline_4d_total_s = float(summary["total_time_s"])
        self.lbl_timeline.setText(
            f"Dwell={summary['total_dwell_time_s']:.2f} s | Transit={summary['total_transit_time_s']:.2f} s "
            f"({summary['transit_time_fraction_pct']:.2f}%) | Total={summary['total_time_s']:.2f} s "
            f"({summary['n_segments']} segments)"
        )

    def toggle_4d_animation(self) -> None:
        if not self._timeline_4d_segments or self._timeline_4d_total_s <= 0.0:
            return
        if self._anim_timer.isActive():
            self._anim_timer.stop()
            self.btn_4d_play.setText("Play 4D")
        else:
            self._anim_timer.start()
            self.btn_4d_play.setText("Pause 4D")

    def reset_4d_animation(self) -> None:
        self._anim_timer.stop()
        self.btn_4d_play.setText("Play 4D")
        self._anim_t_s = 0.0
        self.sl_4d.blockSignals(True)
        self.sl_4d.setValue(0)
        self.sl_4d.blockSignals(False)
        self.lbl_4d_phase.setText("4D Animation: Idle (position-only; static dose shown)")
        self.viewport_3d.set_4d_source_pose(None)

    def _advance_4d_animation(self) -> None:
        if self._timeline_4d_total_s <= 0.0:
            self.reset_4d_animation()
            return
        step = max(self._timeline_4d_total_s / 120.0, 0.25)
        self._anim_t_s = (self._anim_t_s + step) % self._timeline_4d_total_s
        self.sl_4d.blockSignals(True)
        self.sl_4d.setValue(int(round(self._anim_t_s / self._timeline_4d_total_s * 1000)))
        self.sl_4d.blockSignals(False)
        self._apply_4d_pose_at_time(self._anim_t_s)

    def _on_4d_scrub(self, val: int) -> None:
        if self._timeline_4d_total_s <= 0.0:
            return
        self._anim_t_s = (val / 1000.0) * self._timeline_4d_total_s
        self._apply_4d_pose_at_time(self._anim_t_s)

    def _apply_4d_pose_at_time(self, t_s: float) -> None:
        for seg in self._timeline_4d_segments:
            t0 = float(seg.t_start_s)
            t1 = float(seg.t_end_s)
            if t0 <= t_s <= t1 or seg is self._timeline_4d_segments[-1]:
                frac = (t_s - t0) / max(t1 - t0, 1e-9)
                frac = float(np.clip(frac, 0.0, 1.0))
                p0 = np.asarray(seg.pos_start_mm, dtype=np.float64)
                p1 = np.asarray(seg.pos_end_mm, dtype=np.float64)
                pos = tuple(float(v) for v in (p0 + frac * (p1 - p0)))
                rot_m = topas_local_to_parent_matrix(*seg.euler_deg)
                v_arr = rot_m @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                vec = (float(v_arr[0]), float(v_arr[1]), float(v_arr[2]))
                kind = str(seg.kind)
                ch = seg.channel_number
                phase_txt = f"t={t_s:.1f}/{self._timeline_4d_total_s:.1f}s | {kind} (Ch {ch})"
                self.lbl_4d_phase.setText(f"{phase_txt} — Position animation only (no time-resolved dose)")
                self.viewport_3d.set_4d_source_pose(pos, vec, phase_txt)
                break

    # ------------------------------------------------------------------
    # Simulation Config, PCF, Background WSL Execution
    # ------------------------------------------------------------------
    def _build_current_sim_config(self) -> Tuple[SimulationConfig, Tuple[float, float, float], Tuple[float, float, float]]:
        if self.ct is not None:
            nz, ny, nx = self.ct.shape_zyx
            dx, dy, dz = self.ct.spacing_mm
            x0, y0, z0 = self.ct.origin_mm
            grid_hl = (0.5 * nx * dx, 0.5 * ny * dy, 0.5 * nz * dz)
            grid_bins = (nx, ny, nz)
            grid_center = (x0 + 0.5 * (nx - 1) * dx, y0 + 0.5 * (ny - 1) * dy, z0 + 0.5 * (nz - 1) * dz)
        else:
            grid_hl = (100.0, 100.0, 100.0)
            grid_bins = (51, 51, 51)
            grid_center = (0.0, 0.0, 0.0)

        isa_on = bool(self.chk_ldr_isa.isEnabled() and self.chk_ldr_isa.isChecked())
        app_id = None if isa_on else self.cmb_applicator.currentData()
        app_rot = (0.0, 0.0, -90.0) if app_id == "TG186_ShieldedCylinder" else (0.0, 0.0, 0.0)

        cfg = SimulationConfig(
            source_model_id=str(self.cmb_source.currentData() or "Ir192_TG186"),
            applicator_id=app_id,
            scoring_mode=str(self.cmb_mode.currentData() or "dual_tle"),
            physics_list=self.cmb_phys.currentText(),
            histories_total=int(self.spn_hist.value()),
            threads=int(self.spn_threads.value()),
            enable_4d_transit=(self.chk_transit_4d.isChecked() and not isa_on),
            transit_speed_cm_s=float(self.spn_v_transit.value()),
            grid_hl_mm=grid_hl,
            grid_bins=grid_bins,
            interseed_attenuation=isa_on,
        )
        return cfg, grid_center, app_rot

    def export_pcf(self, out_path: Path) -> Path:
        if self.plan is None:
            raise RuntimeError("No treatment plan loaded to export PCF.")
        self.refresh_pcf_preview()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.txt_pcf.toPlainText(), encoding="utf-8")
        return out_path

    def _browse_save_pcf(self) -> None:
        if self.plan is None:
            QMessageBox.warning(self, "Export PCF", "Load a plan or synthetic phantom first.")
            return
        fname, _ = QFileDialog.getSaveFileName(self, "Save OpenTOPAS PCF", "topas_brachy_plan.txt", "TOPAS PCF (*.txt);;All (*)")
        if fname:
            try:
                saved = self.export_pcf(Path(fname))
                self.lbl_mc_status.setText(f"Exported PCF: {saved.name}")
            except Exception as exc:
                QMessageBox.warning(self, "Export PCF Error", str(exc))

    def _on_gen_pcf_clicked(self) -> None:
        try:
            self.refresh_pcf_preview()
            self.bottom_tabs.setCurrentIndex(3)
        except Exception as exc:
            QMessageBox.warning(self, "PCF Generation Error", str(exc))

    def _on_calc_tg43_clicked(self) -> None:
        try:
            self.compute_tg43_and_analysis()
        except Exception as exc:
            QMessageBox.warning(self, "TG-43 Calculation Error", str(exc))

    def refresh_pcf_preview(self) -> None:
        if self.plan is None:
            return
        src_id = str(self.cmb_source.currentData() or self.plan.source_model_id)
        self._validate_source_modality_compatibility(src_id)
        cfg, grid_center, app_rot = self._build_current_sim_config()
        phantom_mode = str(self.cmb_phantom.currentData() or "water_cube")
        hu_bins = build_structure_aware_hu_table(self.structures) if phantom_mode == "dicom_ct" else None
        meta = generate_plan_mbdca_pcf_with_metadata(
            plan=self.plan,
            config=cfg,
            lib=self.lib,
            phantom_mode=phantom_mode,
            dicom_ct_dir_rel="patient_ct_tags" if phantom_mode == "dicom_ct" else None,
            ct_volume=self.ct,
            hu_bins=hu_bins,
            applicator_rot_deg=app_rot,
            grid_center_mm=grid_center,
        )
        self.txt_pcf.setPlainText(meta.pcf_text)

    def run_opentopas_wsl(self) -> None:
        if self.plan is None:
            QMessageBox.warning(self, "Run OpenTOPAS", "Load a plan or synthetic phantom first.")
            return
        if self._mc_worker is not None and self._mc_worker.isRunning():
            return
        src_id = str(self.cmb_source.currentData() or self.plan.source_model_id)
        try:
            info = self._validate_source_modality_compatibility(src_id)
        except ValueError as exc:
            QMessageBox.warning(self, "Modality Mismatch", str(exc))
            return
        self.plan.source_model_id = src_id
        self.plan.isotope = str(info["isotope"])
        self.plan.air_kerma_strength_u = float(self.spn_sk.value())

        cfg, grid_center, app_rot = self._build_current_sim_config()
        phantom_mode = str(self.cmb_phantom.currentData() or "water_cube")
        if phantom_mode == "dicom_ct" and self.ct is None:
            phantom_mode = "water_cube"

        self.btn_run_wsl.setEnabled(False)
        self.act_run_mc.setEnabled(False)
        self.btn_cancel_wsl.setEnabled(True)
        self.act_stop_mc.setEnabled(True)
        self.prg_mc.setValue(5)
        self.lbl_mc_status.setText("Launching OpenTOPAS background worker...")
        self.lbl_result_badge.setText("RESULTS: RUNNING MC")
        self.bottom_tabs.setCurrentIndex(2)

        ckpt = None
        if self.chk_resume_ckpt.isChecked():
            safe_lbl = re.sub(r"[^A-Za-z0-9._-]+", "_", self.plan.plan_label or "plan").strip("_") or "plan"
            ckpt = Path(tempfile.gettempdir()) / "topas_brachy_gui_checkpoints" / f"{safe_lbl}_{self.plan.modality.lower()}"
            self._checkpoint_dir = ckpt

        run_gen = self._study_generation
        self._mc_worker = OpenTOPASWorker(
            plan=copy.deepcopy(self.plan),
            config=copy.deepcopy(cfg),
            lib=self.lib,
            ct=copy.deepcopy(self.ct),
            structures=copy.deepcopy(self.structures),
            phantom_mode=phantom_mode,
            applicator_rot_deg=app_rot,
            grid_center_mm=grid_center,
            checkpoint_dir=ckpt,
            resume_checkpoint=self.chk_resume_ckpt.isChecked(),
            study_generation=run_gen,
        )
        self._mc_worker.status_update.connect(self.lbl_mc_status.setText)
        self._mc_worker.telemetry_update.connect(self._on_mc_telemetry)
        self._mc_worker.log_append.connect(self.txt_log.appendPlainText)
        self._mc_worker.finished_ok.connect(lambda dmm, dwm, s, g=run_gen: self._on_mc_finished(dmm, dwm, s, expected_gen=g))
        self._mc_worker.failed.connect(lambda err, g=run_gen: self._on_mc_failed(err, expected_gen=g))
        self._mc_worker.start()

    def cancel_opentopas_wsl(self) -> None:
        if self._mc_worker is not None and self._mc_worker.isRunning():
            self._mc_worker.cancel()
            self.lbl_mc_status.setText("Cancellation requested; waiting for clean worker exit...")
            self.txt_log.appendPlainText("[USER] Cancellation requested.")

    def _on_mc_telemetry(self, tel: dict) -> None:
        self.prg_mc.setValue(int(tel.get("progress_pct", 0)))
        self.lbl_tel_stage.setText(str(tel.get("stage", "Unavailable")))
        self.lbl_tel_hist.setText(str(tel.get("histories", "Unavailable")))
        self.lbl_tel_elapsed.setText(str(tel.get("elapsed_s", "Unavailable")))
        self.lbl_tel_eta.setText(str(tel.get("eta", "Unavailable")))
        self.lbl_tel_threads_ram.setText(f"Threads: {tel.get('threads', '?')} | Host RAM: {tel.get('ram', 'Unavailable')}")
        self.lbl_tel_unc.setText(str(tel.get("uncertainty", "Unavailable")))

    def _on_mc_finished(
        self,
        dose_dmm: DoseGrid,
        dose_dwm: Optional[DoseGrid],
        summary: str,
        expected_gen: Optional[int] = None,
    ) -> None:
        self.btn_run_wsl.setEnabled(True)
        self.act_run_mc.setEnabled(True)
        self.btn_cancel_wsl.setEnabled(False)
        self.act_stop_mc.setEnabled(False)
        if expected_gen is not None and expected_gen != self._study_generation:
            self.txt_log.appendPlainText("[IGNORED] Discarded completed MC result from superseded study.")
            return
        self.lbl_mc_status.setText(summary)
        self.txt_log.appendPlainText(f"[DONE] {summary}")
        self.set_mbdca_doses(dose_dmm, dose_dwm)

    def _on_mc_failed(self, err_msg: str, expected_gen: Optional[int] = None) -> None:
        self.btn_run_wsl.setEnabled(True)
        self.act_run_mc.setEnabled(True)
        self.btn_cancel_wsl.setEnabled(False)
        self.act_stop_mc.setEnabled(False)
        if expected_gen is not None and expected_gen != self._study_generation:
            return
        self.lbl_mc_status.setText(f"Engine Error: {err_msg}")
        self.txt_log.appendPlainText(f"[ERROR] {err_msg}")
        self._set_result_stale(self._results_stale)
        QMessageBox.warning(self, "OpenTOPAS Execution Notice", err_msg)

    def closeEvent(self, event) -> None:
        self._anim_timer.stop()
        if self._mc_worker is not None and self._mc_worker.isRunning():
            self._mc_worker.cancel()
            self._mc_worker.quit()
            if not self._mc_worker.wait(5000):
                self._mc_worker.terminate()
                self._mc_worker.wait(1000)
        if self.viewport_3d.plotter is not None:
            try:
                self.viewport_3d.plotter.close()
            except Exception:
                pass
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Dosimetry, Overlays, DVH, 1D Profiles & Exports
    # ------------------------------------------------------------------
    def compute_tg43_and_analysis(self) -> None:
        if self.ct is None or self.plan is None:
            return
        src_id = str(self.cmb_source.currentData() or self.plan.source_model_id)
        info = self._validate_source_modality_compatibility(src_id)
        self.plan.source_model_id = src_id
        self.plan.isotope = str(info["isotope"])
        self.plan.air_kerma_strength_u = float(self.spn_sk.value())

        self.dose_tg43 = compute_tg43_dose_grid(
            self.plan,
            self.ct.shape_zyx,
            self.ct.origin_mm,
            self.ct.spacing_mm,
            dose_rate_constant_cgy_h_u=float(info["ref_drc_consensus_cGy_h_U"]),
            active_length_mm=float(info["active_length_mm"]),
            anisotropy_mode="2d",
        )
        self.dose_tg43.frame_of_reference_uid = self.ct.frame_of_reference_uid
        self._set_result_stale(False)
        self.recalculate_radiobiology()
        if self.dose_mbdca_dmm is not None:
            self._after_mbdca_updated()
        else:
            self.lbl_gamma.setText("TG-43 2D Baseline Ready (Run OpenTOPAS or load MBDCA RTDOSE for Gamma)")
            self._update_compare_overlay(reset_3d_cam=True)
            self._redraw_dvh_plot()
            self._redraw_profile_plot()

    def _sync_overlay_combo_availability(self) -> None:
        avail = {
            "tg43": self.dose_tg43 is not None,
            "mbdca_dmm": self.dose_mbdca_dmm is not None,
            "mbdca_dwm": self.dose_mbdca_dwm is not None,
            "diff_dmm_tg43": (self.dose_mbdca_dmm is not None and self.dose_tg43 is not None),
            "diff_dmm_dwm": (self.dose_mbdca_dmm is not None and self.dose_mbdca_dwm is not None),
            "gamma_3d": self.gamma_map_last is not None,
        }
        mdl = self.cmb_overlay.model()
        for i in range(self.cmb_overlay.count()):
            key = str(self.cmb_overlay.itemData(i) or "")
            item = mdl.item(i) if hasattr(mdl, "item") else None
            if item is not None:
                item.setEnabled(avail.get(key, True))

    def _update_compare_overlay(self, reset_3d_cam: bool = False) -> None:
        if self.ct is None:
            return
        self._sync_overlay_combo_availability()
        mode = str(self.cmb_overlay.currentData() or "tg43")
        rx = float(self.plan.prescription_dose_gy) if (self.plan and self.plan.prescription_dose_gy > 0) else 7.0
        sp_s = f"{self.ct.spacing_mm[0]:.2f}×{self.ct.spacing_mm[1]:.2f}×{self.ct.spacing_mm[2]:.2f} mm"
        excl_s = "~seed_core" if (self.plan and self.plan.modality.upper() == "LDR" and self.chk_exclude_seed_cores.isChecked()) else ("Applicator" if "Applicator" in self.structures else "None")

        dose_for_mpr: Optional[DoseGrid] = self.dose_tg43
        dose_for_3d: Optional[DoseGrid] = self.dose_mbdca_dmm or self.dose_tg43
        diff_map: Optional[np.ndarray] = None
        ov_kind = "dose"
        ov_label = "TG-43 2D (Gy)"
        meta_desc = f"Layer: TG-43 2D (Gy) | Rx={rx:.1f} Gy | Grid: {sp_s} | Excl: {excl_s}"

        if mode == "mbdca_dmm" and self.dose_mbdca_dmm is not None:
            dose_for_mpr = self.dose_mbdca_dmm
            dose_for_3d = self.dose_mbdca_dmm
            ov_label = "MBDCA Dm,m (Gy)"
            meta_desc = f"Layer: MBDCA Dm,m (Gy) | Rx={rx:.1f} Gy | Grid: {sp_s} | Excl: {excl_s}"
        elif mode == "mbdca_dwm" and self.dose_mbdca_dwm is not None:
            dose_for_mpr = self.dose_mbdca_dwm
            dose_for_3d = self.dose_mbdca_dwm
            ov_label = "MBDCA Dw,m (Gy)"
            meta_desc = f"Layer: MBDCA Dw,m (Gy) | Rx={rx:.1f} Gy | Grid: {sp_s} | Excl: {excl_s}"
        elif mode == "diff_dmm_tg43" and self.dose_mbdca_dmm is not None and self.dose_tg43 is not None:
            dose_for_mpr = None
            dmm_al = self._align_dose_to_ct_nearest(self.dose_mbdca_dmm)
            tg_al = self._align_dose_to_ct_nearest(self.dose_tg43)
            diff_map = (dmm_al.dose_gy_zyx - tg_al.dose_gy_zyx) / rx * 100.0
            ov_kind = "diff_pct"
            ov_label = "(Dm,m - TG43)/Rx (%)"
            meta_desc = f"Layer: Diff % (Eval=Dm,m, Ref={tg_al.dose_quantity}, Denom=Rx {rx:.1f} Gy) | Grid: {sp_s} | Excl: {excl_s}"
        elif mode == "diff_dmm_dwm" and self.dose_mbdca_dmm is not None and self.dose_mbdca_dwm is not None:
            dose_for_mpr = None
            dmm_al = self._align_dose_to_ct_nearest(self.dose_mbdca_dmm)
            dwm_al = self._align_dose_to_ct_nearest(self.dose_mbdca_dwm)
            diff_map = (dmm_al.dose_gy_zyx - dwm_al.dose_gy_zyx) / rx * 100.0
            ov_kind = "diff_pct"
            ov_label = "(Dm,m - Dw,m)/Rx (%)"
            meta_desc = f"Layer: Diff % (Eval=Dm,m, Ref=Dw,m, Denom=Rx {rx:.1f} Gy) | Grid: {sp_s} | Excl: {excl_s}"
        elif mode == "gamma_3d" and self.gamma_map_last is not None:
            dose_for_mpr = None
            diff_map = self.gamma_map_last
            ov_kind = "gamma"
            ov_label = "3D Gamma (2%/2mm)"
            meta_desc = f"{self._gamma_meta_str} | Grid: {sp_s}"

        self.lbl_overlay_meta.setText(meta_desc)
        for p in self._mpr_panes:
            p.set_data(
                ct=self.ct,
                structures=self.structures,
                plan=self.plan,
                dose=dose_for_mpr,
                diff_map=diff_map,
                overlay_kind=ov_kind,
                overlay_label=ov_label,
                rx_gy=rx,
                roi_visible=self._roi_visible,
            )
            p.set_crosshair_mm(*self._crosshair_mm, sync_slice=False)

        isa_on = bool(self.chk_ldr_isa.isEnabled() and self.chk_ldr_isa.isChecked())
        app_id = None if isa_on else self.cmb_applicator.currentData()
        app_rot = (0.0, 0.0, -90.0) if app_id == "TG186_ShieldedCylinder" else (0.0, 0.0, 0.0)
        self.viewport_3d.set_data(
            ct=self.ct,
            structures=self.structures,
            plan=self.plan,
            dose=dose_for_3d,
            applicator_id=app_id,
            applicator_rot_deg=app_rot,
            rx_gy=rx,
            roi_visible=self._roi_visible,
            roi_opacity=self._roi_opacity,
            reset_cam=reset_3d_cam,
        )
        self.viewport_3d.set_crosshair_mm(*self._crosshair_mm)
        self._update_probe_text(*self._crosshair_mm, None)

    def _align_dose_to_ct_nearest(self, dose: DoseGrid) -> DoseGrid:
        """Align a sub-box RTDOSE onto self.ct grid via exact order=0 nearest-neighbor (NaN outside physical box)."""
        if self.ct is None or (
            dose.shape_zyx == self.ct.shape_zyx
            and all(abs(a - b) < 1e-3 for a, b in zip(dose.origin_mm, self.ct.origin_mm))
            and all(abs(a - b) < 1e-4 for a, b in zip(dose.spacing_mm, self.ct.spacing_mm))
        ):
            return dose
        nzt, nyt, nxt = self.ct.shape_zyx
        nzs, nys, nxs = dose.shape_zyx
        x0t, y0t, z0t = self.ct.origin_mm
        dxt, dyt, dzt = self.ct.spacing_mm
        x0s, y0s, z0s = dose.origin_mm
        dxs, dys, dzs = dose.spacing_mm
        zs = (z0t + np.arange(nzt, dtype=np.float64) * dzt - z0s) / dzs
        ys = (y0t + np.arange(nyt, dtype=np.float64) * dyt - y0s) / dys
        xs = (x0t + np.arange(nxt, dtype=np.float64) * dxt - x0s) / dxs
        ZZ, YY, XX = np.meshgrid(zs, ys, xs, indexing="ij")
        in_box = (
            (ZZ >= -0.5) & (ZZ <= nzs - 0.5)
            & (YY >= -0.5) & (YY <= nys - 0.5)
            & (XX >= -0.5) & (XX <= nxs - 0.5)
        )
        arr = map_coordinates(
            dose.dose_gy_zyx.astype(np.float64),
            [np.clip(ZZ, 0.0, nzs - 1.0), np.clip(YY, 0.0, nys - 1.0), np.clip(XX, 0.0, nxs - 1.0)],
            order=0,
            mode="nearest",
        )
        arr = np.where(in_box, arr, np.nan)
        return DoseGrid(
            arr.astype(np.float32),
            self.ct.origin_mm,
            self.ct.spacing_mm,
            dose.label,
            dose.dose_quantity,
            frame_of_reference_uid=dose.frame_of_reference_uid,
        )

    def _effective_eval_structures(self, ref_dose: DoseGrid) -> List[Tuple[str, StructureMask]]:
        is_ldr = bool(self.plan and self.plan.modality.upper() == "LDR")
        grid_shape = self.ct.shape_zyx if self.ct is not None else ref_dose.shape_zyx
        grid_orig = self.ct.origin_mm if self.ct is not None else ref_dose.origin_mm
        grid_sp = self.ct.spacing_mm if self.ct is not None else ref_dose.spacing_mm
        seed_core = (
            build_seed_core_exclusion_mask(grid_shape, grid_orig, grid_sp, self.plan)
            if (is_ldr and self.plan is not None and self.chk_exclude_seed_cores.isChecked())
            else None
        )
        out: List[Tuple[str, StructureMask]] = []
        for name, st in self.structures.items():
            if st.roi_type.upper() in ("APPLICATOR", "BRACHY_SRC_APP") or st.volume_voxels == 0:
                continue
            eval_st = (
                StructureMask(st.name, st.roi_type, st.mask_zyx & (~seed_core), st.material_override, st.alpha_beta_gy, st.source_origin)
                if (seed_core is not None and st.mask_zyx.shape == seed_core.shape and name.lower() != "calcification")
                else st
            )
            out.append((name, eval_st))
        return out

    def recalculate_radiobiology(self) -> None:
        raw_dose = self.dose_mbdca_dmm or self.dose_tg43
        if raw_dose is None or self.plan is None:
            return
        active_dose = self._align_dose_to_ct_nearest(raw_dose)
        is_ldr = self.plan.modality.upper() == "LDR"
        src_info = (
            self.lib.get_source_info(self.plan.source_model_id)
            if self.plan.source_model_id in self.lib.list_source_ids()
            else {}
        )
        hl_days = float(src_info.get("half_life_days", LDR_HALF_LIVES_DAYS.get(self.plan.isotope, 59.40)))

        self.dvh_rows = []
        for _name, eval_st in self._effective_eval_structures(active_dose):
            m = compute_dvh_metrics(active_dose, eval_st, prescription_gy=self.plan.prescription_dose_gy)
            if is_ldr:
                m = enrich_dvh_with_ldr_dale_eqd2(
                    m,
                    half_life_days=hl_days,
                    repair_half_time_h=float(self.spn_ldr_trep.value()),
                    ebrt_dose_per_fx_gy=float(self.spn_ebrt_d.value()),
                    ebrt_fractions=int(self.spn_ebrt_n.value()),
                )
            else:
                m = enrich_dvh_with_gec_estro_eqd2(
                    m,
                    brachy_fractions=int(self.spn_brachy_n.value()),
                    ebrt_dose_per_fx_gy=float(self.spn_ebrt_d.value()),
                    ebrt_fractions=int(self.spn_ebrt_n.value()),
                )
            self.dvh_rows.append(m)

        self.tbl_eqd2.setRowCount(len(self.dvh_rows))
        for r, m in enumerate(self.dvh_rows):
            cov_txt = f"{m.coverage_pct:.0f}% [TRUNC]" if m.is_truncated else f"{m.coverage_pct:.0f}%"
            cells = [
                m.roi_name, f"{m.alpha_beta_gy:.1f}", f"{m.volume_cc:.2f}", cov_txt,
                f"{m.d98_gy:.2f}", f"{m.d90_gy:.2f}", f"{m.d2cc_gy:.2f}",
                f"{m.d0_1cc_gy:.2f}", f"{m.v100_pct:.1f}", f"{m.ebrt_eqd2_gy:.2f}",
                f"{m.total_eqd2_d90_gy:.2f}", f"{m.total_eqd2_d2cc_gy:.2f}",
            ]
            for c, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                if c == 3 and m.is_truncated:
                    it.setForeground(QColor(DARK_PALETTE["warning"] if self.dark_mode else LIGHT_PALETTE["warning"]))
                    it.setToolTip("ROI touches dose-grid boundary: interpret as partial/cropped organ only.")
                self.tbl_eqd2.setItem(r, c, it)
        self.tbl_eqd2.resizeColumnsToContents()
        self.tbl_eqd2.setColumnWidth(0, max(self.tbl_eqd2.columnWidth(0) + 10, 108))
        self._redraw_dvh_plot()

    def _redraw_dvh_plot(self) -> None:
        pal = DARK_PALETTE if self.dark_mode else LIGHT_PALETTE
        self.fig_dvh.patch.set_facecolor(pal["mpl_bg"])
        self.ax_dvh.clear()
        self.ax_dvh.set_facecolor(pal["mpl_bg"])
        self.ax_dvh.tick_params(colors=pal["mpl_fg"], labelsize=8)
        for sp in self.ax_dvh.spines.values():
            sp.set_color(pal["border"])

        tg_al = self._align_dose_to_ct_nearest(self.dose_tg43) if self.dose_tg43 is not None else None
        mc_al = self._align_dose_to_ct_nearest(self.dose_mbdca_dmm) if self.dose_mbdca_dmm is not None else None
        ref_dose = tg_al or mc_al
        if ref_dose is not None:
            is_ldr = bool(self.plan and self.plan.modality.upper() == "LDR")
            rx = float(self.plan.prescription_dose_gy) if self.plan else 7.0
            d_cap = rx * 2.4
            self.ax_dvh.axvline(rx, color=pal["accent"], lw=1.0, ls=":", alpha=0.8)
            for name, eval_st in self._effective_eval_structures(ref_dose):
                if not self._roi_visible.get(name, True):
                    continue
                col = ROI_COLORS.get(name, "#22D3EE")
                if tg_al is not None:
                    xg, yv = compute_dvh_curve(tg_al, eval_st, max_dose_gy=d_cap)
                    lbl_ref = "Dw,m" if (tg_al.dose_quantity == "Dw,m") else "TG-43"
                    self.ax_dvh.plot(xg, yv, color=col, lw=1.6, ls="-" if mc_al is None else ":", alpha=0.85, label=f"{name} ({lbl_ref})")
                if mc_al is not None:
                    xm, ym = compute_dvh_curve(mc_al, eval_st, max_dose_gy=d_cap)
                    self.ax_dvh.plot(xm, ym, color=col, lw=1.9, ls="-", label=f"{name} (Dm,m)")
            self.ax_dvh.set_xlabel("Total Permanent Implant Dose (Gy)" if is_ldr else "Fraction Dose (Gy)", color=pal["mpl_fg"], fontsize=8.5)
            self.ax_dvh.set_ylabel("Volume (%)", color=pal["mpl_fg"], fontsize=8.5)
            self.ax_dvh.set_ylim(-2, 104)
            self.ax_dvh.grid(True, alpha=0.2, color=pal["border"])
            handles, _ = self.ax_dvh.get_legend_handles_labels()
            if handles:
                n_h = len(handles)
                ncol = 5 if n_h > 6 else min(3, n_h)
                self.ax_dvh.legend(
                    fontsize=5.8 if n_h > 6 else 6.6,
                    ncol=ncol,
                    frameon=False,
                    labelcolor=pal["mpl_fg"],
                    loc="lower left",
                    bbox_to_anchor=(0.0, 1.02, 1.0, 0.24),
                    mode="expand",
                    borderaxespad=0.0,
                    handlelength=1.2 if n_h > 6 else 1.4,
                    handletextpad=0.35,
                    columnspacing=0.45 if n_h > 6 else 0.8,
                    labelspacing=0.28,
                )
        self.fig_dvh.subplots_adjust(left=0.11, right=0.98, bottom=0.22, top=0.73)
        self.canvas_dvh.draw_idle()

    def _redraw_profile_plot(self) -> None:
        pal = DARK_PALETTE if self.dark_mode else LIGHT_PALETTE
        self.fig_prof.patch.set_facecolor(pal["mpl_bg"])
        self.ax_prof.clear()
        self.ax_prof.set_facecolor(pal["mpl_bg"])
        self.ax_prof.tick_params(colors=pal["mpl_fg"], labelsize=8)
        for sp in self.ax_prof.spines.values():
            sp.set_color(pal["border"])

        if self.ct is not None and (self.dose_tg43 is not None or self.dose_mbdca_dmm is not None):
            nz, ny, nx = self.ct.shape_zyx
            dx, dy, dz = self.ct.spacing_mm
            x0, y0, z0 = self.ct.origin_mm
            cx, cy, cz = self._crosshair_mm
            ax_i = self.cmb_prof_axis.currentIndex()
            if ax_i == 0:
                p0, p1 = (x0, cy, cz), (x0 + (nx - 1) * dx, cy, cz)
                coords = np.linspace(p0[0], p1[0], 200)
                xlbl = f"LPS X (mm) at Y={cy:+.1f}, Z={cz:+.1f} mm"
            elif ax_i == 1:
                p0, p1 = (cx, y0, cz), (cx, y0 + (ny - 1) * dy, cz)
                coords = np.linspace(p0[1], p1[1], 200)
                xlbl = f"LPS Y (mm) at X={cx:+.1f}, Z={cz:+.1f} mm"
            else:
                p0, p1 = (cx, cy, z0), (cx, cy, z0 + (nz - 1) * dz)
                coords = np.linspace(p0[2], p1[2], 200)
                xlbl = f"LPS Z (mm) at X={cx:+.1f}, Y={cy:+.1f} mm"

            if self.dose_tg43 is not None:
                _, v_tg = extract_dose_profile_line(self.dose_tg43, p0, p1, n_samples=200)
                self.ax_prof.plot(coords, v_tg, color="#94A3B8", lw=1.6, ls="--", label="TG-43 2D")
            if self.dose_mbdca_dmm is not None:
                _, v_m = extract_dose_profile_line(self.dose_mbdca_dmm, p0, p1, n_samples=200)
                self.ax_prof.plot(coords, v_m, color="#22D3EE", lw=2.0, label="MBDCA Dm,m")
            if self.dose_mbdca_dwm is not None:
                _, v_w = extract_dose_profile_line(self.dose_mbdca_dwm, p0, p1, n_samples=200)
                self.ax_prof.plot(coords, v_w, color="#F59E0B", lw=1.6, ls=":", label="MBDCA Dw,m")
            self.ax_prof.set_xlabel(xlbl, color=pal["mpl_fg"], fontsize=8.5)
            self.ax_prof.set_ylabel("Dose (Gy)", color=pal["mpl_fg"], fontsize=8.5)
            self.ax_prof.grid(True, alpha=0.2, color=pal["border"])
            if self.ax_prof.get_legend_handles_labels()[0]:
                self.ax_prof.legend(fontsize=7.8, frameon=False, labelcolor=pal["mpl_fg"])
        self.fig_prof.tight_layout(pad=0.6)
        self.canvas_prof.draw_idle()

    def _browse_export_3d_png(self) -> None:
        fname, _ = QFileDialog.getSaveFileName(self, "Export High-Res 3D Snapshot", "topas_brachy_3d_view.png", "PNG Image (*.png)")
        if fname:
            try:
                saved = self.viewport_3d.export_snapshot(Path(fname), dpi=300, white_background=not self.dark_mode)
                self.statusBar().showMessage(f"Saved clean 3D snapshot: {saved.name}")
            except Exception as exc:
                QMessageBox.warning(self, "3D Export Error", str(exc))

    def _browse_and_export_dossier(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory for Dossier Export")
        if folder:
            try:
                self.export_dossier(Path(folder))
            except Exception as exc:
                QMessageBox.warning(self, "Export Error", str(exc))

    def export_dossier(self, out_dir: Path) -> Dict[str, Path]:
        """Export DICOM RTDOSE, CSV DVH (with coverage/truncation flags), and metadata-scrubbed PDF dossier."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        exported: Dict[str, Path] = {}
        active_dose = self.dose_mbdca_dmm or self.dose_tg43
        if active_dose is None:
            raise RuntimeError("No dose grid available to export")

        rd_path = write_rtdose(active_dose, out_dir / "topas_brachy_rtdose.dcm", ct=self.ct)
        exported["rtdose"] = rd_path

        csv_path = out_dir / "topas_brachy_gec_estro_dvh.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            fh.write("# NON-CLINICAL RESEARCH & EDUCATIONAL REPORT ONLY (ZERO-PHI) - topas_brachy\n")
            w = csv.writer(fh)
            w.writerow([
                "ROI", "Type", "AlphaBeta_Gy", "Vol_cc", "Coverage_pct", "Truncated",
                "Mean_Gy", "D98_Gy", "D90_Gy", "D2cc_Gy", "D1cc_Gy", "D0.1cc_Gy",
                "V100_pct", "EBRT_EQD2_Gy", "Total_EQD2_D90_Gy", "Total_EQD2_D2cc_Gy",
            ])
            for m in self.dvh_rows:
                w.writerow([
                    m.roi_name, m.roi_type, m.alpha_beta_gy, round(m.volume_cc, 3),
                    m.coverage_pct, m.is_truncated,
                    round(m.mean_gy, 3), round(m.d98_gy, 3), round(m.d90_gy, 3), round(m.d2cc_gy, 3),
                    round(m.d1cc_gy, 3), round(m.d0_1cc_gy, 3), round(m.v100_pct, 2),
                    round(m.ebrt_eqd2_gy, 2), round(m.total_eqd2_d90_gy, 2), round(m.total_eqd2_d2cc_gy, 2),
                ])
        exported["csv"] = csv_path

        pdf_raw = out_dir / "_tmp_dossier_raw.pdf"
        pdf_path = out_dir / "topas_brachy_dossier_report.pdf"
        sk_str = f"{self.plan.air_kerma_strength_u:.2f} U" if self.plan else "N/A"
        is_ldr = bool(self.plan and self.plan.modality.upper() == "LDR")
        rb_str = (
            f"Dale (1985) Permanent LDR (T_rep={self.spn_ldr_trep.value():.2f} h, SeedCoresExcluded={self.chk_exclude_seed_cores.isChecked()})"
            if is_ldr
            else f"GEC-ESTRO HDR ({self.spn_brachy_n.value()} fx + EBRT {self.spn_ebrt_n.value()}x{self.spn_ebrt_d.value():.1f} Gy)"
        )
        with PdfPages(str(pdf_raw)) as pdf:
            fig = Figure(figsize=(8.5, 11.0), dpi=150)
            ax = fig.add_subplot(2, 1, 1)
            ax.axis("off")
            lines = [
                "topas_brachy v2.0.1 — Brachytherapy Dosimetry & Radiobiology Dossier",
                "NON-CLINICAL RESEARCH & EDUCATIONAL REPORT ONLY (ZERO-PHI)",
                f"Data State: {self._data_origin_tag} | Results Stale: {self._results_stale}",
                f"Plan: {self.plan.plan_label if self.plan else 'N/A'} ({self.plan.modality if self.plan else 'N/A'}) | Source: {self.plan.source_model_id if self.plan else 'N/A'}",
                f"Air-Kerma Strength S_K: {sk_str} | Dose Quantity: {active_dose.dose_quantity}",
                f"Radiobiology: {rb_str}",
                "",
                "ROI                 Vol(cc)  Cov%   D90(Gy)  D2cc(Gy)  TotEQD2_D90  TotEQD2_D2cc",
                "-" * 80,
            ]
            for m in self.dvh_rows:
                tr = "*" if m.is_truncated else " "
                lines.append(
                    f"{m.roi_name:18s}  {m.volume_cc:7.2f}  {m.coverage_pct:4.0f}{tr}  {m.d90_gy:7.2f}   {m.d2cc_gy:7.2f}     "
                    f"{m.total_eqd2_d90_gy:8.2f}      {m.total_eqd2_d2cc_gy:8.2f}"
                )
            lines.append("\n* ROI touches dose-grid boundary (cropped/partial organ coverage).")
            ax.text(0.03, 0.96, "\n".join(lines), family="monospace", fontsize=8.8, va="top")

            ax2 = fig.add_subplot(2, 1, 2)
            d_cap = float(self.plan.prescription_dose_gy * 2.4) if self.plan else 20.0
            for name, eval_st in self._effective_eval_structures(active_dose):
                xg, yv = compute_dvh_curve(active_dose, eval_st, max_dose_gy=d_cap)
                ax2.plot(xg, yv, color=ROI_COLORS.get(name, "#0E7490"), lw=1.8, label=name)
            ax2.set_xlabel("Total Permanent Implant Dose (Gy)" if is_ldr else "Fraction Dose (Gy)")
            ax2.set_ylabel("Volume (%)")
            ax2.set_title("Cumulative DVH")
            ax2.grid(True, alpha=0.3)
            if ax2.get_legend_handles_labels()[0]:
                ax2.legend()
            fig.tight_layout()
            pdf.savefig(fig)

        reader = PdfReader(str(pdf_raw))
        writer = PdfWriter()
        for page in reader.pages:
            writer.add_page(page)
        pdf_title = (
            "topas_brachy Dosimetry & Dale (1985) Permanent LDR Radiobiology Dossier"
            if is_ldr
            else "topas_brachy Dosimetry & GEC-ESTRO HDR Radiobiology Dossier"
        )
        writer.add_metadata({
            "/Title": pdf_title,
            "/Author": "Thanh Tai Duong",
            "/Creator": "Thanh Tai Duong",
            "/Producer": "Thanh Tai Duong",
            "/Subject": "Non-clinical research & educational brachytherapy MBDCA report",
        })
        with pdf_path.open("wb") as fh:
            writer.write(fh)
        pdf_raw.unlink(missing_ok=True)
        exported["pdf"] = pdf_path
        return exported
