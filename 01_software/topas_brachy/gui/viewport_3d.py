"""Interactive VTK / PyVistaQt 3D Brachytherapy Viewport for topas_brachy v2.0.

Implements Section 4 mandatory 3D capabilities in exact DICOM LPS millimeter coordinates:
  1. Anatomy surfaces (Target, OARs, Bone, Calcifications) distinguishing RTSTRUCT vs segmented masks.
  2. Applicator & HDR geometry (shielded cylinders, multichannel cylinder, tandem & ovoids, lumen,
     dwell markers, clickable dwell picking, source capsule, and true 4D delivery position animation).
  3. Permanent LDR seeds (I-125 hemispherical & Pd-103 flat capsules with exact orientations,
     clickable seed picking, clearance readout, overlap/collision highlights, and unknown-orientation flags).
  4. Dose isosurfaces (50%, 80%, 100%, 150%, 200% Rx or custom Gy), clipping planes, colorbar,
     comparing TG-43, Dm,m, and Dw,m on identical LPS coordinates (display meshes decoupled from raw DVH arrays).
  5. Interactive rotate/zoom/pan, anatomical presets, 2-way MPR-3D crosshair sync, and clean Hi-Res export.
  6. Graceful automatic 2D-only fallback banner when VTK/PyVistaQt or OpenGL is unavailable.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, PngImagePlugin
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..dosimetry import sample_dose_at_lps_mm
from ..geometry_transform import topas_local_to_parent_matrix
from ..models import BrachyPlan, CTVolume, DoseGrid, DwellPosition, StructureMask
from ..pcf_generator import _capsule_surface_gap_mm, compute_min_interseed_clearance_mm
from .theme import DARK_PALETTE, ISODOSE_COLORS, LIGHT_PALETTE, ROI_COLORS

os.environ.setdefault("QT_API", "pyside6")

try:
    import vtk
    import pyvista as pv
    from pyvistaqt import QtInteractor

    HAS_VTK_3D = True
    VTK_VERSION_STR = vtk.vtkVersion.GetVTKVersion()
    PYVISTA_VERSION_STR = pv.__version__
except Exception as _exc:  # pragma: no cover - fallback when 3D stack absent
    HAS_VTK_3D = False
    VTK_VERSION_STR = f"Unavailable ({_exc})"
    PYVISTA_VERSION_STR = "Unavailable"
    pv = None
    QtInteractor = None


def _rotation_matrix_z_to_vec(vec: Tuple[float, float, float]) -> np.ndarray:
    """Return a 4x4 homogeneous rotation matrix rotating +Z onto unit vector `vec`."""
    u = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(u))
    if n < 1e-12:
        return np.eye(4, dtype=np.float64)
    u = u / n
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(z, u), -1.0, 1.0))
    M = np.eye(4, dtype=np.float64)
    if dot > 1.0 - 1e-10:
        return M
    if dot < -1.0 + 1e-10:
        M[1, 1] = -1.0
        M[2, 2] = -1.0
        return M
    axis = np.cross(z, u)
    axis /= float(np.linalg.norm(axis))
    angle = math.acos(dot)
    c, s = math.cos(angle), math.sin(angle)
    kx, ky, kz = axis
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    R = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    M[:3, :3] = R
    return M


def _make_pv_image_data_from_zyx(
    arr_zyx: np.ndarray,
    origin_mm: Tuple[float, float, float],
    spacing_mm: Tuple[float, float, float],
    scalar_name: str = "values",
):
    """Build exact DICOM LPS `pyvista.ImageData` from a `(Z, Y, X)` numpy array.

    Point `(i, j, k)` in VTK sits at exact world coordinate:
      `(origin_mm[0] + i*dx, origin_mm[1] + j*dy, origin_mm[2] + k*dz)` mm,
    matching voxel centers of `CTVolume` and `DoseGrid` with ZERO half-voxel shift or axis flip!
    """
    nz, ny, nx = arr_zyx.shape
    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=(float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])),
        origin=(float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2])),
    )
    # Transpose (Z, Y, X) -> (X, Y, Z) and flatten Fortran-order so X varies fastest (VTK convention!)
    grid.point_data[scalar_name] = np.ascontiguousarray(arr_zyx, dtype=np.float32).transpose(2, 1, 0).ravel(order="F")
    return grid


def extract_surface_mesh_lps(
    mask_zyx: np.ndarray,
    origin_mm: Tuple[float, float, float],
    spacing_mm: Tuple[float, float, float],
    smooth_display: bool = True,
):
    """Extract an isosurface mesh in exact DICOM LPS mm from a binary `(Z, Y, X)` mask.

    Note: `smooth_display=True` applies mild Taubin smoothing for display ONLY; raw unsmoothed
    masks and arrays remain strictly authoritative for DVH, volume, and dose probe calculations.
    """
    if not HAS_VTK_3D or not np.any(mask_zyx):
        return None
    # Pad by 1 voxel on all 6 sides so ROIs touching grid borders remain watertight closed surfaces!
    padded = np.pad(mask_zyx.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
    dx, dy, dz = spacing_mm
    pad_origin = (origin_mm[0] - dx, origin_mm[1] - dy, origin_mm[2] - dz)
    grid = _make_pv_image_data_from_zyx(padded, pad_origin, spacing_mm, scalar_name="mask")
    surf = grid.contour(isosurfaces=[0.5], scalars="mask")
    if surf.n_points == 0:
        return None
    if smooth_display and surf.n_points > 20:
        try:
            surf = surf.smooth_taubin(n_iter=15, pass_band=0.12)
        except Exception:
            pass
    return surf


def extract_isodose_mesh_lps(
    dose_grid: DoseGrid,
    level_gy: float,
):
    """Extract a true 3D marching-cubes isodose surface at `level_gy` in exact DICOM LPS mm."""
    if not HAS_VTK_3D:
        return None
    d = dose_grid.dose_gy_zyx
    if not (float(np.nanmin(d)) < float(level_gy) < float(np.nanmax(d))):
        return None
    grid = _make_pv_image_data_from_zyx(d, dose_grid.origin_mm, dose_grid.spacing_mm, scalar_name="dose_gy")
    surf = grid.contour(isosurfaces=[float(level_gy)], scalars="dose_gy")
    return surf if surf.n_points > 0 else None


def _make_sector_prism(
    r_min: float,
    r_max: float,
    z_min: float,
    z_max: float,
    sphi_deg: float,
    dphi_deg: float,
    center_xy: Tuple[float, float] = (0.0, 0.0),
    n_arc: int = 36,
):
    """Build a closed extruded cylindrical-sector prism in local applicator coordinates (mm)."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    theta = np.linspace(math.radians(sphi_deg), math.radians(sphi_deg + dphi_deg), n_arc)
    pts_outer = np.column_stack([cx + r_max * np.cos(theta), cy + r_max * np.sin(theta), np.full_like(theta, z_min)])
    pts_inner = np.column_stack([cx + r_min * np.cos(theta[::-1]), cy + r_min * np.sin(theta[::-1]), np.full_like(theta, z_min)])
    poly_pts = np.vstack([pts_outer, pts_inner])
    faces = np.hstack([[len(poly_pts)], np.arange(len(poly_pts))])
    return pv.PolyData(poly_pts, faces).extrude((0.0, 0.0, float(z_max - z_min)), capping=True)


def _make_hemisphere_dome(radius: float, z_base: float):
    """Build a distal (+Z) hemispherical dome matching OpenTOPAS TsSphere STheta=0, DTheta=90 deg."""
    return pv.Sphere(
        radius=float(radius),
        center=(0.0, 0.0, float(z_base)),
        start_phi=0.0,
        end_phi=90.0,
        theta_resolution=36,
        phi_resolution=18,
    )


def build_applicator_meshes_lps(
    applicator_id: Optional[str],
    applicator_rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> List[Tuple[object, str, float, str]]:
    """Build exact OpenTOPAS-matched 3D applicator & shielding meshes in DICOM LPS mm.

    Applies the exact OpenTOPAS passive-to-active rotation `topas_local_to_parent_matrix(RotX, RotY, RotZ)`
    so e.g. `TG186_ShieldedCylinder` with `RotZ = -90 deg` places the local +X Densimet shield strictly
    on `+Y` (Posterior/Rectum), matching Monte Carlo transport with zero 180-deg inversion.
    """
    if not applicator_id or not HAS_VTK_3D:
        return []
    raw_meshes: List[Tuple[object, str, float, str]] = []

    if applicator_id == "TG186_ShieldedCylinder":
        # Exact match to 02_source_applicator_lib/applicators/TG186_ShieldedCylinder.txt
        body = pv.Cylinder(center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0), radius=18.0, height=122.0, resolution=48)
        dome = _make_hemisphere_dome(18.0, 61.0)
        probe = pv.Cylinder(center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0), radius=1.6, height=122.0, resolution=24)
        lumen = pv.Cylinder(center=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0), radius=0.505, height=122.5, resolution=20)
        shield = _make_sector_prism(1.6, 12.0, -61.0, 61.0, sphi_deg=270.0, dphi_deg=180.0, n_arc=40)
        raw_meshes.append((body, "#94A3B8", 0.20, "Applicator PMMA Body"))
        raw_meshes.append((dome, "#94A3B8", 0.20, "Applicator PMMA Dome"))
        raw_meshes.append((probe, "#CBD5E1", 0.55, "SS316L Central Probe"))
        raw_meshes.append((lumen, "#38BDF8", 0.70, "Central Air Lumen"))
        raw_meshes.append((shield, "#475569", 0.85, "Densimet 180° Shield"))
    elif applicator_id == "GYN_Multichannel_VaginalCylinder":
        # Exact match to 02_source_applicator_lib/applicators/GYN_Multichannel_VaginalCylinder.txt
        body = pv.Cylinder(center=(0.0, 0.0, -5.0), direction=(0.0, 0.0, 1.0), radius=15.0, height=100.0, resolution=48)
        dome = _make_hemisphere_dome(15.0, 45.0)
        shield = _make_sector_prism(2.5, 7.5, -51.0, 41.0, sphi_deg=30.0, dphi_deg=120.0, n_arc=32)
        ch0 = pv.Cylinder(center=(0.0, 0.0, -5.0), direction=(0.0, 0.0, 1.0), radius=0.75, height=96.0, resolution=16)
        raw_meshes.append((body, "#CBD5E1", 0.20, "PEEK 7-Ch Cylinder"))
        raw_meshes.append((dome, "#CBD5E1", 0.20, "PEEK Distal Dome"))
        raw_meshes.append((shield, "#475569", 0.85, "Posterior 120° Shield"))
        raw_meshes.append((ch0, "#22D3EE", 0.65, "Channel 1 (Central)"))
        for k in range(6):
            ang = math.radians(k * 60.0)
            ch = pv.Cylinder(
                center=(10.5 * math.cos(ang), 10.5 * math.sin(ang), -5.0),
                direction=(0.0, 0.0, 1.0),
                radius=0.75,
                height=96.0,
                resolution=16,
            )
            raw_meshes.append((ch, "#22D3EE", 0.65, f"Channel {k+2}"))
    elif applicator_id == "GYN_TandemAndOvoids_Parametric":
        # Exact match to 02_source_applicator_lib/applicators/GYN_TandemAndOvoids_Parametric.txt
        tandem = pv.Cylinder(center=(0.0, 0.0, 25.0), direction=(0.0, 0.0, 1.0), radius=1.6, height=70.0, resolution=24)
        ov_l = pv.Cylinder(center=(15.0, 0.0, -7.0), direction=(0.0, 0.0, 1.0), radius=10.0, height=26.0, resolution=32)
        ov_r = pv.Cylinder(center=(-15.0, 0.0, -7.0), direction=(0.0, 0.0, 1.0), radius=10.0, height=26.0, resolution=32)
        sh_lb = _make_sector_prism(5.5, 8.0, -17.0, 3.0, sphi_deg=225.0, dphi_deg=90.0, center_xy=(15.0, 0.0), n_arc=24)
        sh_lr = _make_sector_prism(5.5, 8.0, -17.0, 3.0, sphi_deg=45.0, dphi_deg=90.0, center_xy=(15.0, 0.0), n_arc=24)
        sh_rb = _make_sector_prism(5.5, 8.0, -17.0, 3.0, sphi_deg=225.0, dphi_deg=90.0, center_xy=(-15.0, 0.0), n_arc=24)
        sh_rr = _make_sector_prism(5.5, 8.0, -17.0, 3.0, sphi_deg=45.0, dphi_deg=90.0, center_xy=(-15.0, 0.0), n_arc=24)
        raw_meshes.append((tandem, "#94A3B8", 0.85, "Titanium Tandem"))
        raw_meshes.append((ov_l, "#CBD5E1", 0.25, "Left PMMA Ovoid"))
        raw_meshes.append((ov_r, "#CBD5E1", 0.25, "Right PMMA Ovoid"))
        raw_meshes.append((sh_lb, "#475569", 0.85, "Left Bladder Shield"))
        raw_meshes.append((sh_lr, "#475569", 0.85, "Left Rectal Shield"))
        raw_meshes.append((sh_rb, "#475569", 0.85, "Right Bladder Shield"))
        raw_meshes.append((sh_rr, "#475569", 0.85, "Right Rectal Shield"))

    rx, ry, rz = (float(applicator_rot_deg[0]), float(applicator_rot_deg[1]), float(applicator_rot_deg[2]))
    if abs(rx) <= 1e-6 and abs(ry) <= 1e-6 and abs(rz) <= 1e-6:
        return raw_meshes
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = topas_local_to_parent_matrix(rx, ry, rz)
    return [(m.transform(M, inplace=False), col, op, lbl) for m, col, op, lbl in raw_meshes]


class Brachy3DViewport(QWidget):
    """Interactive VTK / PyVistaQt 3D Brachytherapy Scene integrated directly into PySide6."""

    maximize_requested = Signal(str)
    crosshair_picked_mm = Signal(float, float, float)
    object_picked_info = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None, force_2d_fallback: bool = False) -> None:
        super().__init__(parent)
        self._dark = True
        self._available = False
        self._fallback_reason = ""
        self._is_maximized = False

        self._ct: Optional[CTVolume] = None
        self._structures: Dict[str, StructureMask] = {}
        self._roi_visible: Dict[str, bool] = {}
        self._roi_opacity: Dict[str, float] = {}
        self._plan: Optional[BrachyPlan] = None
        self._applicator_id: Optional[str] = None
        self._applicator_rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._dose: Optional[DoseGrid] = None
        self._rx_gy: float = 7.0
        self._isodose_pcts: List[int] = [50, 80, 100, 150, 200]
        self._custom_isodose_gy: Optional[List[float]] = None
        self._isodose_opacity: float = 0.28
        self._show_anatomy: bool = True
        self._show_applicator: bool = True
        self._show_sources: bool = True
        self._show_isodose: bool = True
        self._show_crosshair_3d: bool = True
        self._clip_axis: str = "none"  # "none", "x", "y", "z"
        self._clip_coord_mm: float = 0.0
        self._crosshair_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._animated_source_pos: Optional[Tuple[float, float, float]] = None
        self._animated_source_vec: Tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._animated_phase_label: str = ""
        self._highlighted_dwell_idx: Optional[int] = None

        # Cached display meshes & actors for crisp interactive speed
        self._roi_mesh_cache: Dict[str, object] = {}
        self._crosshair_actors: List[object] = []
        self._anim_capsule_actor: Optional[object] = None
        self._seed_gap_warnings: Dict[int, float] = {}

        # Header toolbar inside 3D pane
        hdr = QHBoxLayout()
        hdr.setContentsMargins(4, 2, 4, 2)
        hdr.setSpacing(4)
        self.lbl_title = QLabel("3D WORKSPACE (DICOM LPS)")
        self.lbl_title.setProperty("role", "pane_header")
        hdr.addWidget(self.lbl_title)

        self.lbl_anim_badge = QLabel("")
        self.lbl_anim_badge.setStyleSheet("font-size: 8.2pt; font-weight: 600;")
        hdr.addWidget(self.lbl_anim_badge, stretch=1)

        for lbl, preset in [("Iso", "iso"), ("Ax", "axial"), ("Cor", "coronal"), ("Sag", "sagittal"), ("Reset", "reset")]:
            b = QPushButton(lbl)
            b.setProperty("secondary", "true")
            b.setFixedHeight(25)
            b.setStyleSheet("padding: 2px 7px; font-size: 8.2pt;")
            b.setToolTip(f"3D camera preset: {lbl}")
            b.clicked.connect(lambda _c=False, p=preset: self.set_camera_preset(p))
            hdr.addWidget(b)

        self.btn_max = QPushButton("[+]")
        self.btn_max.setProperty("secondary", "true")
        self.btn_max.setFixedSize(30, 25)
        self.btn_max.setStyleSheet("padding: 1px 3px; font-size: 8pt; font-weight: 700;")
        self.btn_max.setToolTip("Maximize / restore 3D viewport")
        self.btn_max.clicked.connect(lambda: self.maximize_requested.emit("3d"))
        hdr.addWidget(self.btn_max)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addLayout(hdr)

        self.plotter = None
        if HAS_VTK_3D and not force_2d_fallback:
            try:
                self.plotter = QtInteractor(self)
                self.plotter.enable_anti_aliasing("msaa")
                self.plotter.add_axes(xlabel="L (+X)", ylabel="P (+Y)", zlabel="S (+Z)", color="#CBD5E1")
                try:
                    self.plotter.enable_point_picking(
                        callback=self._on_3d_point_picked,
                        show_message=False,
                        show_point=False,
                        use_picker=True,
                        left_clicking=False,  # Right-click / Shift+click picks cleanly without blocking rotate!
                    )
                except Exception:
                    pass
                lay.addWidget(self.plotter.interactor, stretch=1)
                self._available = True
            except Exception as exc:  # pragma: no cover - runtime OpenGL fallback
                self._available = False
                self._fallback_reason = str(exc)
        else:
            self._fallback_reason = (
                "2D fallback mode explicitly requested"
                if force_2d_fallback
                else f"VTK/PyVistaQt not installed ({VTK_VERSION_STR})"
            )

        if not self._available:
            self.lbl_fallback = QLabel(
                "3D Visualization Unavailable on This Environment — 2D MPR Mode Active\n"
                f"Reason: {self._fallback_reason}\n"
                "Install optional 3D stack with: pip install 'topas-brachy[viz3d]'"
            )
            self.lbl_fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.lbl_fallback.setWordWrap(True)
            self.lbl_fallback.setProperty("role", "disclaimer")
            lay.addWidget(self.lbl_fallback, stretch=1)

        self._apply_bg()

    @property
    def is_3d_available(self) -> bool:
        return self._available

    def set_maximized_state(self, is_max: bool) -> None:
        self._is_maximized = is_max
        self.btn_max.setText("[-]" if is_max else "[+]")

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self._apply_bg()
        if self._available:
            self.rebuild_scene(reset_cam=False)

    def _apply_bg(self) -> None:
        if not self._available or self.plotter is None:
            return
        pal = DARK_PALETTE if self._dark else LIGHT_PALETTE
        self.plotter.set_background(pal["vtk_bg"], top=pal["vtk_bg_top"])

    def set_data(
        self,
        ct: Optional[CTVolume] = None,
        structures: Optional[Dict[str, StructureMask]] = None,
        plan: Optional[BrachyPlan] = None,
        dose: Optional[DoseGrid] = None,
        applicator_id: Optional[str] = None,
        applicator_rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rx_gy: float = 7.0,
        roi_visible: Optional[Dict[str, bool]] = None,
        roi_opacity: Optional[Dict[str, float]] = None,
        reset_cam: bool = True,
    ) -> None:
        if ct is not None:
            self._ct = ct
        if structures is not None:
            self._structures = structures
            self._roi_mesh_cache.clear()
        if roi_visible is not None:
            self._roi_visible = dict(roi_visible)
        if roi_opacity is not None:
            self._roi_opacity = dict(roi_opacity)
        if plan is not None:
            self._plan = plan
        self._dose = dose
        self._applicator_id = applicator_id
        self._applicator_rot_deg = applicator_rot_deg
        self._rx_gy = max(float(rx_gy), 0.1)
        self._animated_source_pos = None
        self._animated_phase_label = ""
        self.lbl_anim_badge.setText("")
        self.rebuild_scene(reset_cam=reset_cam)

    def set_layer_options(
        self,
        *,
        show_anatomy: Optional[bool] = None,
        show_applicator: Optional[bool] = None,
        show_sources: Optional[bool] = None,
        show_isodose: Optional[bool] = None,
        show_crosshair_3d: Optional[bool] = None,
        isodose_pcts: Optional[List[int]] = None,
        custom_isodose_gy: Optional[List[float]] = None,
        isodose_opacity: Optional[float] = None,
        clip_axis: Optional[str] = None,
        clip_coord_mm: Optional[float] = None,
        roi_visible: Optional[Dict[str, bool]] = None,
        roi_opacity: Optional[Dict[str, float]] = None,
    ) -> None:
        if show_anatomy is not None:
            self._show_anatomy = show_anatomy
        if show_applicator is not None:
            self._show_applicator = show_applicator
        if show_sources is not None:
            self._show_sources = show_sources
        if show_isodose is not None:
            self._show_isodose = show_isodose
        if show_crosshair_3d is not None:
            self._show_crosshair_3d = show_crosshair_3d
        if isodose_pcts is not None:
            self._isodose_pcts = list(isodose_pcts)
        if custom_isodose_gy is not None:
            self._custom_isodose_gy = list(custom_isodose_gy) if custom_isodose_gy else None
        if isodose_opacity is not None:
            self._isodose_opacity = float(np.clip(isodose_opacity, 0.05, 0.95))
        if clip_axis is not None:
            self._clip_axis = clip_axis
        if clip_coord_mm is not None:
            self._clip_coord_mm = float(clip_coord_mm)
        if roi_visible is not None:
            self._roi_visible = dict(roi_visible)
        if roi_opacity is not None:
            self._roi_opacity = dict(roi_opacity)
        self.rebuild_scene(reset_cam=False)

    def set_highlighted_dwell(self, flat_idx: Optional[int]) -> None:
        self._highlighted_dwell_idx = flat_idx
        self.rebuild_scene(reset_cam=False)

    def set_crosshair_mm(self, x_mm: float, y_mm: float, z_mm: float) -> None:
        self._crosshair_mm = (float(x_mm), float(y_mm), float(z_mm))
        if self._available and self.plotter is not None:
            self._update_crosshair_actors()

    def set_4d_source_pose(
        self,
        pos_mm: Optional[Tuple[float, float, float]],
        orientation_vec: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        phase_label: str = "",
    ) -> None:
        """Update the live 4D HDR source capsule position (explicitly position-only animation)."""
        self._animated_source_pos = pos_mm
        self._animated_source_vec = orientation_vec
        self._animated_phase_label = phase_label
        if pos_mm is not None:
            self.lbl_anim_badge.setText(f"4D Position Only: {phase_label} (Static Dose)")
        else:
            self.lbl_anim_badge.setText("")
        if self._available and self.plotter is not None:
            self._update_animated_capsule_actor()

    def _clip_mesh_if_enabled(self, mesh):
        if self._clip_axis == "none" or mesh is None:
            return mesh
        normals = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        origins = {
            "x": (self._clip_coord_mm, 0.0, 0.0),
            "y": (0.0, self._clip_coord_mm, 0.0),
            "z": (0.0, 0.0, self._clip_coord_mm),
        }
        try:
            clipped = mesh.clip(normal=normals[self._clip_axis], origin=origins[self._clip_axis], invert=False)
            return clipped if clipped.n_points > 0 else None
        except Exception:
            return mesh

    def _build_applicator_meshes(self) -> List[Tuple[object, str, float, str]]:
        """Build 3D applicator & shielding meshes matching OpenTOPAS geometry parameters (LPS mm)."""
        return build_applicator_meshes_lps(self._applicator_id, self._applicator_rot_deg)

    def _build_capsule_mesh(
        self,
        pos_mm: Tuple[float, float, float],
        vec: Tuple[float, float, float],
        radius_mm: float = 0.45,
        length_mm: float = 4.5,
        hemispherical: bool = True,
    ):
        if hemispherical:
            cyl_h = max(length_mm - 2.0 * radius_mm, 0.2)
            body = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=radius_mm, height=cyl_h, resolution=14)
            cap1 = pv.Sphere(radius=radius_mm, center=(0, 0, 0.5 * cyl_h), theta_resolution=10, phi_resolution=10)
            cap2 = pv.Sphere(radius=radius_mm, center=(0, 0, -0.5 * cyl_h), theta_resolution=10, phi_resolution=10)
            mesh = body.merge(cap1).merge(cap2)
        else:
            mesh = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=radius_mm, height=length_mm, resolution=14)
        M = _rotation_matrix_z_to_vec(vec)
        M[:3, 3] = np.asarray(pos_mm, dtype=np.float64)
        return mesh.transform(M, inplace=False)

    def rebuild_scene(self, reset_cam: bool = False) -> None:
        if not self._available or self.plotter is None:
            return
        self.plotter.clear()
        self._crosshair_actors = []
        self._anim_capsule_actor = None
        self._apply_bg()
        self.plotter.add_axes(xlabel="L (+X)", ylabel="P (+Y)", zlabel="S (+Z)", color="#CBD5E1" if self._dark else "#0F172A")

        # 1. Anatomy surfaces (exact DICOM LPS mm)
        if self._show_anatomy and self._ct is not None:
            for name, st in self._structures.items():
                if not self._roi_visible.get(name, True):
                    continue
                if name.lower() == "applicator" and self._applicator_id and self._show_applicator:
                    continue  # Render exact parametric CAD applicator instead of coarse voxel mask
                if name not in self._roi_mesh_cache:
                    self._roi_mesh_cache[name] = extract_surface_mesh_lps(
                        st.mask_zyx, self._ct.origin_mm, self._ct.spacing_mm, smooth_display=True
                    )
                mesh = self._clip_mesh_if_enabled(self._roi_mesh_cache.get(name))
                if mesh is None:
                    continue
                col = ROI_COLORS.get(name, "#22D3EE")
                default_op = 0.85 if name.lower() == "calcification" else (0.42 if st.roi_type.upper() in ("CTV", "PTV", "GTV") else 0.28)
                op = self._roi_opacity.get(name, default_op)
                self.plotter.add_mesh(
                    mesh, color=col, opacity=op, smooth_shading=True,
                    name=f"roi_{name}", specular=0.25,
                )

        # 2. Applicator meshes (HDR)
        if self._show_applicator and self._applicator_id:
            for idx_m, (m_app, col, op, m_lbl) in enumerate(self._build_applicator_meshes()):
                mc = self._clip_mesh_if_enabled(m_app)
                if mc is not None:
                    self.plotter.add_mesh(mc, color=col, opacity=op, smooth_shading=True, name=f"app_{idx_m}_{m_lbl}", specular=0.4)

        # 3. HDR Dwell Positions / Catheters OR Permanent LDR Seeds
        self._seed_gap_warnings = {}
        if self._show_sources and self._plan is not None:
            is_ldr = self._plan.modality.upper() == "LDR"
            if is_ldr:
                is_pd = self._plan.isotope == "Pd-103"
                rad = 0.413 if is_pd else 0.400
                length = 4.50 if is_pd else 4.55
                hemi = not is_pd
                dwells = self._plan.all_dwells
                # Compute exact 3D capsule surface-to-surface clearance (matching pcf_generator!)
                endcap_s = "hemispherical" if hemi else "flat"
                hl_cap = 0.5 * length
                od_cap = 2.0 * rad
                unit_vecs = []
                for d in dwells:
                    u = np.asarray(d.orientation_vec, dtype=np.float64)
                    nu = float(np.linalg.norm(u))
                    unit_vecs.append(tuple((u / nu).tolist()) if nu > 1e-12 else (0.0, 0.0, 1.0))
                min_gaps = [float("inf")] * len(dwells)
                for i in range(len(dwells)):
                    ci, ui = dwells[i].position_mm, unit_vecs[i]
                    for j in range(i + 1, len(dwells)):
                        cj, uj = dwells[j].position_mm, unit_vecs[j]
                        # Fast bounding-sphere reject before exact convex distance
                        if math.dist(ci, cj) > (length + 2.0 * rad + 1.0):
                            continue
                        gap_ij, _ = _capsule_surface_gap_mm(ci, ui, cj, uj, od_cap, hl_cap, endcap_shape=endcap_s)
                        if gap_ij < min_gaps[i]:
                            min_gaps[i] = gap_ij
                        if gap_ij < min_gaps[j]:
                            min_gaps[j] = gap_ij
                for i, d in enumerate(dwells):
                    min_gap = min_gaps[i]
                    if min_gap < 0.5:
                        self._seed_gap_warnings[i] = min_gap
                    cap = self._build_capsule_mesh(d.position_mm, d.orientation_vec, radius_mm=rad, length_mm=length, hemispherical=hemi)
                    if i == self._highlighted_dwell_idx:
                        col = "#22D3EE"
                    elif min_gap < 0.02:
                        col = "#EF4444"  # True 3D capsule overlap / collision alert!
                    elif min_gap < 0.5:
                        col = "#F59E0B"  # Tight surface clearance caution
                    elif not d.is_orientation_known:
                        col = "#C084FC"  # Unknown/assumed orientation indicator
                    else:
                        col = "#E2E8F0" if not is_pd else "#FDE047"
                    self.plotter.add_mesh(cap, color=col, opacity=0.95, smooth_shading=True, specular=0.6, name=f"seed_{i}")
            else:
                # HDR catheter centerlines + dwell spheres + source axis arrows
                flat_i = 0
                for ch in self._plan.channels:
                    if len(ch.dwells) >= 2:
                        pts = np.array([d.position_mm for d in ch.dwells], dtype=np.float64)
                        line = pv.lines_from_points(pts)
                        self.plotter.add_mesh(line, color="#38BDF8", line_width=3.0, name=f"cath_{ch.channel_number}")
                    for d in ch.dwells:
                        is_hl = (flat_i == self._highlighted_dwell_idx)
                        sph = pv.Sphere(radius=1.6 if is_hl else 1.1, center=d.position_mm, theta_resolution=14, phi_resolution=14)
                        self.plotter.add_mesh(sph, color="#22D3EE" if is_hl else "#F43F5E", opacity=0.95, name=f"dwell_{flat_i}")
                        flat_i += 1
                # Default static source capsule at middle dwell if not animating
                if self._animated_source_pos is None and self._plan.all_dwells:
                    mid_d = self._plan.all_dwells[len(self._plan.all_dwells) // 2]
                    cap = self._build_capsule_mesh(mid_d.position_mm, mid_d.orientation_vec, radius_mm=0.55, length_mm=4.8, hemispherical=True)
                    self.plotter.add_mesh(cap, color="#FACC15", opacity=0.98, specular=0.7, name="hdr_capsule_static")

        # 4. Dose Isosurfaces (50/80/100/150/200% Rx or custom Gy)
        if self._show_isodose and self._dose is not None:
            if self._custom_isodose_gy:
                lvl_specs = [(float(g), "#22D3EE", f"{g:.1f} Gy") for g in sorted(self._custom_isodose_gy)]
            else:
                lvl_specs = [
                    (self._rx_gy * (p / 100.0), ISODOSE_COLORS.get(p, "#22D3EE"), f"{p}% ({self._rx_gy * p / 100.0:.1f} Gy)")
                    for p in sorted(self._isodose_pcts)
                ]
            legend_entries = []
            for idx_l, (gy, col, lbl) in enumerate(lvl_specs):
                iso = extract_isodose_mesh_lps(self._dose, gy)
                iso = self._clip_mesh_if_enabled(iso)
                if iso is not None:
                    # Higher isodose levels slightly more opaque for crisp nested readability
                    op_l = float(np.clip(self._isodose_opacity * (0.75 + 0.14 * idx_l), 0.10, 0.75))
                    self.plotter.add_mesh(iso, color=col, opacity=op_l, smooth_shading=True, name=f"iso_{idx_l}")
                    legend_entries.append([lbl, col])
            if legend_entries:
                try:
                    # Use dark navy legend backdrop in both themes so all bright isodose swatches & labels pass WCAG >= 4.5:1
                    self.plotter.add_legend(
                        legend_entries,
                        bcolor="#111A2E",
                        border=True,
                        size=(0.24, 0.045 * len(legend_entries) + 0.04),
                        loc="upper right",
                    )
                except Exception:
                    pass

        self._update_crosshair_actors()
        if self._animated_source_pos is not None:
            self._update_animated_capsule_actor()

        if reset_cam:
            self.set_camera_preset("iso")
        self.plotter.render()

    def _update_crosshair_actors(self) -> None:
        if not self._available or self.plotter is None or self._ct is None:
            return
        for act in self._crosshair_actors:
            try:
                self.plotter.remove_actor(act)
            except Exception:
                pass
        self._crosshair_actors = []
        if not self._show_crosshair_3d:
            self.plotter.render()
            return
        nz, ny, nx = self._ct.shape_zyx
        dx, dy, dz = self._ct.spacing_mm
        x0, y0, z0 = self._ct.origin_mm
        cx, cy, cz = self._crosshair_mm
        lx = pv.Line((x0, cy, cz), (x0 + (nx - 1) * dx, cy, cz))
        ly = pv.Line((cx, y0, cz), (cx, y0 + (ny - 1) * dy, cz))
        lz = pv.Line((cx, cy, z0), (cx, cy, z0 + (nz - 1) * dz))
        for m, nm in [(lx, "ch_x"), (ly, "ch_y"), (lz, "ch_z")]:
            self._crosshair_actors.append(self.plotter.add_mesh(m, color="#22D3EE", line_width=1.4, opacity=0.75, name=nm))
        self.plotter.render()

    def _update_animated_capsule_actor(self) -> None:
        if not self._available or self.plotter is None:
            return
        if self._anim_capsule_actor is not None:
            try:
                self.plotter.remove_actor(self._anim_capsule_actor)
            except Exception:
                pass
            self._anim_capsule_actor = None
        if self._animated_source_pos is not None:
            # Remove static HDR capsule during 4D playback so two source capsules never appear simultaneously
            try:
                self.plotter.remove_actor("hdr_capsule_static")
            except Exception:
                pass
            cap = self._build_capsule_mesh(
                self._animated_source_pos, self._animated_source_vec,
                radius_mm=0.95, length_mm=5.2, hemispherical=True,
            )
            self._anim_capsule_actor = self.plotter.add_mesh(
                cap, color="#FACC15", opacity=1.0, specular=0.8, name="hdr_anim_capsule"
            )
            self.plotter.render()
        elif self._show_sources and self._plan is not None and self._plan.modality.upper() != "LDR" and self._plan.all_dwells:
            mid_d = self._plan.all_dwells[len(self._plan.all_dwells) // 2]
            cap = self._build_capsule_mesh(mid_d.position_mm, mid_d.orientation_vec, radius_mm=0.55, length_mm=4.8, hemispherical=True)
            self.plotter.add_mesh(cap, color="#FACC15", opacity=0.98, specular=0.7, name="hdr_capsule_static")
            self.plotter.render()

    def set_camera_preset(self, preset: str) -> None:
        if not self._available or self.plotter is None:
            return
        if preset == "axial":
            self.plotter.view_xy()
        elif preset == "coronal":
            self.plotter.view_xz()
        elif preset == "sagittal":
            self.plotter.view_yz()
        else:
            self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()

    def get_camera_state(self) -> dict:
        if not self._available or self.plotter is None:
            return {"available": False}
        cam = self.plotter.camera
        return {
            "available": True,
            "position": [round(float(v), 3) for v in cam.position],
            "focal_point": [round(float(v), 3) for v in cam.focal_point],
            "view_up": [round(float(v), 3) for v in cam.up],
        }

    def _on_3d_point_picked(self, pt) -> None:
        if pt is None:
            return
        px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
        self.crosshair_picked_mm.emit(px, py, pz)
        parts = [f"3D Pick LPS=({px:.2f}, {py:.2f}, {pz:.2f}) mm"]
        if self._dose is not None:
            val = sample_dose_at_lps_mm(self._dose, px, py, pz, order=1)
            if math.isfinite(val):
                parts.append(f"{self._dose.dose_quantity}={val:.3f} Gy")
        if self._plan is not None and self._plan.all_dwells:
            dwells = self._plan.all_dwells
            dists = [math.dist((px, py, pz), d.position_mm) for d in dwells]
            best_i = int(np.argmin(dists))
            if dists[best_i] <= 6.0:
                d = dwells[best_i]
                ux, uy, uz = d.orientation_vec
                theta_deg = math.degrees(math.acos(float(np.clip(uz, -1.0, 1.0))))
                phi_deg = math.degrees(math.atan2(uy, ux))
                if self._plan.modality.upper() == "LDR":
                    o_tag = "Known" if d.is_orientation_known else "Assumed (+Z; missing in RTPLAN)"
                    gap = self._seed_gap_warnings.get(best_i)
                    gap_s = f" | CLEARANCE ALERT: {gap:.2f} mm" if gap is not None else ""
                    parts.append(f"Seed #{best_i+1} Ch{d.channel_number} | θ={theta_deg:.1f}°, φ={phi_deg:.1f}° ({o_tag}){gap_s}")
                else:
                    parts.append(f"Dwell Ch{d.channel_number}#{d.index+1} | t={d.dwell_time_s:.2f} s")
        self.object_picked_info.emit("  |  ".join(parts))

    def export_snapshot(self, out_path: Path, dpi: int = 300, white_background: bool = False) -> Path:
        """Export a high-resolution, Zero-PHI, metadata-scrubbed PNG snapshot of the 3D scene."""
        if not self._available or self.plotter is None:
            raise RuntimeError("3D viewport unavailable; cannot export 3D snapshot.")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        orig_dark = self._dark
        if white_background:
            self.plotter.set_background("#FFFFFF")
            self.plotter.render()
        img_arr = self.plotter.screenshot(return_img=True, scale=2)
        if white_background:
            self._dark = orig_dark
            self._apply_bg()
            self.plotter.render()
        im = Image.fromarray(img_arr)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Author", "Thanh Tai Duong")
        meta.add_text("Creator", "Thanh Tai Duong")
        meta.add_text("Producer", "Thanh Tai Duong")
        meta.add_text("Title", "topas_brachy v2.0 3D Brachytherapy Visualization (Non-Clinical Research)")
        im.save(out_path, format="PNG", pnginfo=meta, dpi=(dpi, dpi))
        return out_path
