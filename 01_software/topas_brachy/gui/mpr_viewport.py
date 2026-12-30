"""Interactive DICOM LPS millimeter Multi-Planar Reconstruction (MPR) panes for topas_brachy v2.0.

Supports synchronized 2-way crosshair (MPR <-> 3D), interactive Window/Level, Zoom/Pan,
2-point distance measurement (mm), live raw-array Dose Probe, ROI contour visibility,
dose colorwash opacity, isodose contour lines, dwell/seed markers, and pane maximize/restore.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..dosimetry import sample_dose_at_lps_mm
from ..models import BrachyPlan, CTVolume, DoseGrid, StructureMask
from .theme import DARK_PALETTE, ISODOSE_COLORS, LIGHT_PALETTE, ROI_COLORS


WINDOW_LEVEL_PRESETS: Dict[str, Tuple[float, float]] = {
    "Pelvis / Soft Tissue (W400/L40)": (400.0, 40.0),
    "Wide Brachy + Shield (W900/L150)": (900.0, 150.0),
    "Bone / Calcification (W1500/L350)": (1500.0, 350.0),
    "Air / Rectum (W1200/L-400)": (1200.0, -400.0),
}


class SingleMPRPane(QWidget):
    """One interactive orthogonal MPR plane ('axial', 'coronal', or 'sagittal') in DICOM LPS mm."""

    crosshair_clicked_mm = Signal(float, float, float)
    probe_hovered_mm = Signal(float, float, float, float)  # x, y, z, hu
    measurement_updated = Signal(str)
    maximize_requested = Signal(str)

    def __init__(self, orientation: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        assert orientation in ("axial", "coronal", "sagittal")
        self.orientation = orientation
        self._dark = True
        self._ct: Optional[CTVolume] = None
        self._structures: Dict[str, StructureMask] = {}
        self._roi_visible: Dict[str, bool] = {}
        self._plan: Optional[BrachyPlan] = None
        self._dose: Optional[DoseGrid] = None
        self._diff_map: Optional[np.ndarray] = None
        self._overlay_kind: str = "dose"
        self._overlay_label: str = "Dose (Gy)"
        self._rx_gy: float = 7.0
        self._colorwash_opacity: float = 0.50
        self._show_colorwash: bool = True
        self._show_isodose: bool = True
        self._isodose_pcts: List[int] = [50, 80, 100, 150, 200]
        self._custom_isodose_gy: Optional[List[float]] = None
        self._show_crosshair: bool = True
        self._window: float = 900.0
        self._level: float = 150.0
        self._tool_mode: str = "crosshair"  # "crosshair", "probe", "measure", "zoom"
        self._crosshair_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._zoom_factor: float = 1.0
        self._pan_offset: Tuple[float, float] = (0.0, 0.0)
        self._measure_pts: List[Tuple[float, float]] = []
        self._dragging_pan: bool = False
        self._pan_start_px: Optional[Tuple[float, float]] = None
        self._pan_origin_offset: Tuple[float, float] = (0.0, 0.0)
        self._is_maximized: bool = False
        self._highlighted_dwell_idx: Optional[int] = None

        # Header strip
        hdr = QHBoxLayout()
        hdr.setContentsMargins(4, 2, 4, 2)
        hdr.setSpacing(6)
        title_map = {"axial": "AXIAL (XY)", "coronal": "CORONAL (XZ)", "sagittal": "SAGITTAL (YZ)"}
        self.lbl_title = QLabel(title_map[orientation])
        self.lbl_title.setProperty("role", "pane_header")
        self.lbl_slice_mm = QLabel("0.0 mm")
        self.lbl_slice_mm.setStyleSheet("font-size: 8.5pt;")
        self.btn_max = QPushButton("[+]")
        self.btn_max.setProperty("secondary", "true")
        self.btn_max.setFixedSize(30, 24)
        self.btn_max.setStyleSheet("padding: 1px 3px; font-size: 8pt; font-weight: 700;")
        self.btn_max.setToolTip("Maximize / restore this viewport")
        self.btn_max.clicked.connect(lambda: self.maximize_requested.emit(self.orientation))
        hdr.addWidget(self.lbl_title)
        hdr.addWidget(self.lbl_slice_mm, stretch=1)
        hdr.addWidget(self.btn_max)

        self.fig = Figure(figsize=(4.4, 3.8), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(1, 1, 1)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.valueChanged.connect(self._on_slider_changed)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        lay.addLayout(hdr)
        lay.addWidget(self.canvas, stretch=1)
        lay.addWidget(self.slider)

        self.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self.redraw()

    def set_maximized_state(self, is_max: bool) -> None:
        self._is_maximized = is_max
        self.btn_max.setText("[-]" if is_max else "[+]")

    def set_tool_mode(self, mode: str) -> None:
        self._tool_mode = mode
        if mode != "measure":
            self._measure_pts = []
            self.redraw()

    def set_window_level(self, window: float, level: float) -> None:
        self._window = max(float(window), 10.0)
        self._level = float(level)
        self.redraw()

    def set_display_options(
        self,
        *,
        show_colorwash: Optional[bool] = None,
        colorwash_opacity: Optional[float] = None,
        show_isodose: Optional[bool] = None,
        isodose_pcts: Optional[List[int]] = None,
        custom_isodose_gy: Optional[List[float]] = None,
        show_crosshair: Optional[bool] = None,
        roi_visible: Optional[Dict[str, bool]] = None,
    ) -> None:
        if show_colorwash is not None:
            self._show_colorwash = show_colorwash
        if colorwash_opacity is not None:
            self._colorwash_opacity = float(np.clip(colorwash_opacity, 0.0, 1.0))
        if show_isodose is not None:
            self._show_isodose = show_isodose
        if isodose_pcts is not None:
            self._isodose_pcts = list(isodose_pcts)
        self._custom_isodose_gy = list(custom_isodose_gy) if custom_isodose_gy else None
        if show_crosshair is not None:
            self._show_crosshair = show_crosshair
        if roi_visible is not None:
            self._roi_visible = dict(roi_visible)
        self.redraw()

    def reset_view(self) -> None:
        self._zoom_factor = 1.0
        self._pan_offset = (0.0, 0.0)
        self._measure_pts = []
        self.redraw()

    def set_highlighted_dwell(self, flat_idx: Optional[int]) -> None:
        self._highlighted_dwell_idx = flat_idx
        self.redraw()

    def set_data(
        self,
        ct: Optional[CTVolume] = None,
        structures: Optional[Dict[str, StructureMask]] = None,
        plan: Optional[BrachyPlan] = None,
        dose: Optional[DoseGrid] = None,
        diff_map: Optional[np.ndarray] = None,
        overlay_kind: str = "dose",
        overlay_label: str = "Dose (Gy)",
        rx_gy: float = 7.0,
        roi_visible: Optional[Dict[str, bool]] = None,
    ) -> None:
        if ct is not None:
            prev_shape = self._ct.shape_zyx if self._ct is not None else None
            self._ct = ct
            nz, ny, nx = ct.shape_zyx
            n_ax = nz if self.orientation == "axial" else (ny if self.orientation == "coronal" else nx)
            self.slider.blockSignals(True)
            self.slider.setMaximum(max(0, n_ax - 1))
            if prev_shape != (nz, ny, nx):
                self.slider.setValue(n_ax // 2)
                self._zoom_factor = 1.0
                self._pan_offset = (0.0, 0.0)
            else:
                self.slider.setValue(min(self.slider.value(), max(0, n_ax - 1)))
            self.slider.blockSignals(False)
        if structures is not None:
            self._structures = structures
        if roi_visible is not None:
            self._roi_visible = dict(roi_visible)
        if plan is not None:
            self._plan = plan
        self._dose = dose
        self._diff_map = diff_map
        self._overlay_kind = overlay_kind
        self._overlay_label = overlay_label
        self._rx_gy = max(float(rx_gy), 0.1)
        self.redraw()

    def set_crosshair_mm(self, x_mm: float, y_mm: float, z_mm: float, sync_slice: bool = True) -> None:
        self._crosshair_mm = (float(x_mm), float(y_mm), float(z_mm))
        if sync_slice and self._ct is not None:
            x0, y0, z0 = self._ct.origin_mm
            dx, dy, dz = self._ct.spacing_mm
            nz, ny, nx = self._ct.shape_zyx
            if self.orientation == "axial":
                idx = int(np.clip(round((z_mm - z0) / dz), 0, nz - 1))
            elif self.orientation == "coronal":
                idx = int(np.clip(round((y_mm - y0) / dy), 0, ny - 1))
            else:
                idx = int(np.clip(round((x_mm - x0) / dx), 0, nx - 1))
            self.slider.blockSignals(True)
            self.slider.setValue(idx)
            self.slider.blockSignals(False)
        self.redraw()

    def current_slice_coord_mm(self) -> float:
        if self._ct is None:
            return 0.0
        x0, y0, z0 = self._ct.origin_mm
        dx, dy, dz = self._ct.spacing_mm
        v = self.slider.value()
        if self.orientation == "axial":
            return z0 + v * dz
        if self.orientation == "coronal":
            return y0 + v * dy
        return x0 + v * dx

    def _on_slider_changed(self, _val: int) -> None:
        if self._ct is None:
            return
        cx, cy, cz = self._crosshair_mm
        sc = self.current_slice_coord_mm()
        if self.orientation == "axial":
            cz = sc
        elif self.orientation == "coronal":
            cy = sc
        else:
            cx = sc
        self._crosshair_mm = (cx, cy, cz)
        self.redraw()
        self.crosshair_clicked_mm.emit(cx, cy, cz)

    def _plane_xy_to_lps(self, u_mm: float, v_mm: float) -> Tuple[float, float, float]:
        sc = self.current_slice_coord_mm()
        if self.orientation == "axial":
            return (u_mm, v_mm, sc)
        if self.orientation == "coronal":
            return (u_mm, sc, v_mm)
        return (sc, u_mm, v_mm)

    def _on_mouse_press(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None or self._ct is None:
            return
        if event.button == 3 or (event.button == 1 and self._tool_mode == "zoom"):
            self._dragging_pan = True
            self._pan_start_px = (float(event.x), float(event.y))
            self._pan_origin_offset = self._pan_offset
            return
        if event.button != 1:
            return
        if self._tool_mode == "measure":
            pt = (float(event.xdata), float(event.ydata))
            if len(self._measure_pts) >= 2:
                self._measure_pts = [pt]
            else:
                self._measure_pts.append(pt)
            if len(self._measure_pts) == 2:
                d_mm = math.hypot(
                    self._measure_pts[1][0] - self._measure_pts[0][0],
                    self._measure_pts[1][1] - self._measure_pts[0][1],
                )
                self.measurement_updated.emit(f"Ruler ({self.orientation}): {d_mm:.2f} mm")
            self.redraw()
            return
        lx, ly, lz = self._plane_xy_to_lps(float(event.xdata), float(event.ydata))
        self._crosshair_mm = (lx, ly, lz)
        self.redraw()
        self.crosshair_clicked_mm.emit(lx, ly, lz)

    def _on_mouse_release(self, _event) -> None:
        self._dragging_pan = False
        self._pan_start_px = None

    def _on_mouse_move(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None or self._ct is None:
            return
        if self._dragging_pan and self._pan_start_px is not None:
            bbox = self.ax.bbox
            if bbox.width > 1.0 and bbox.height > 1.0:
                xlim = self.ax.get_xlim()
                ylim = self.ax.get_ylim()
                du = (float(event.x) - self._pan_start_px[0]) / float(bbox.width) * (xlim[1] - xlim[0])
                dv = (float(event.y) - self._pan_start_px[1]) / float(bbox.height) * (ylim[1] - ylim[0])
                self._pan_offset = (self._pan_origin_offset[0] - du, self._pan_origin_offset[1] - dv)
                self.redraw()
            return
        lx, ly, lz = self._plane_xy_to_lps(float(event.xdata), float(event.ydata))
        x0, y0, z0 = self._ct.origin_mm
        dx, dy, dz = self._ct.spacing_mm
        nz, ny, nx = self._ct.shape_zyx
        fx = (lx - x0) / dx
        fy = (ly - y0) / dy
        fz = (lz - z0) / dz
        if fx < -0.5 or fx > nx - 0.5 or fy < -0.5 or fy > ny - 0.5 or fz < -0.5 or fz > nz - 0.5:
            hu_val = float("nan")
        else:
            ix = int(np.clip(round(fx), 0, nx - 1))
            iy = int(np.clip(round(fy), 0, ny - 1))
            iz = int(np.clip(round(fz), 0, nz - 1))
            hu_val = float(self._ct.hu_zyx[iz, iy, ix])
        self.probe_hovered_mm.emit(lx, ly, lz, hu_val)

    def _on_scroll(self, event) -> None:
        if self._ct is None:
            return
        if event.key == "control" or self._tool_mode == "zoom":
            factor = 1.15 if event.button == "up" else (1.0 / 1.15)
            self._zoom_factor = float(np.clip(self._zoom_factor * factor, 0.5, 8.0))
            self.redraw()
        else:
            step = 1 if event.button == "up" else -1
            new_v = int(np.clip(self.slider.value() + step, 0, self.slider.maximum()))
            if new_v != self.slider.value():
                self.slider.setValue(new_v)

    def redraw(self) -> None:
        pal = DARK_PALETTE if self._dark else LIGHT_PALETTE
        self.fig.clear()
        self.fig.patch.set_facecolor(pal["viewport_bg"])
        self.ax = self.fig.add_subplot(1, 1, 1)
        self.ax.set_facecolor("#050912")
        self.ax.tick_params(colors="#CBD5E1", labelsize=7.5)
        for sp in self.ax.spines.values():
            sp.set_color("#334155")

        if self._ct is None:
            self.ax.text(
                0.5, 0.5, f"{self.orientation.title()} MPR\n(No CT Loaded)",
                transform=self.ax.transAxes, ha="center", va="center", color="#94A3B8", fontsize=9,
            )
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.canvas.draw_idle()
            return

        nz, ny, nx = self._ct.shape_zyx
        dx, dy, dz = self._ct.spacing_mm
        x0, y0, z0 = self._ct.origin_mm
        idx = int(np.clip(self.slider.value(), 0, self.slider.maximum()))
        hu = self._ct.hu_zyx
        vmin = self._level - 0.5 * self._window
        vmax = self._level + 0.5 * self._window

        if self.orientation == "axial":
            sl = hu[idx, :, :]
            u_min, u_max = x0 - 0.5 * dx, x0 + (nx - 0.5) * dx
            v_min, v_max = y0 - 0.5 * dy, y0 + (ny - 0.5) * dy
            extent = [u_min, u_max, v_max, v_min]  # Y increases Posterior (downward in radiological axial view!)
            origin_img = "upper"
            u_lbl, v_lbl = "LPS X (mm)", "LPS Y (mm)"
            tags = ("R", "L", "A", "P")
            ch_u, ch_v = self._crosshair_mm[0], self._crosshair_mm[1]
            self.lbl_slice_mm.setText(f"Z = {z0 + idx * dz:+.1f} mm  [{idx + 1}/{nz}]")
        elif self.orientation == "coronal":
            sl = hu[:, idx, :]
            u_min, u_max = x0 - 0.5 * dx, x0 + (nx - 0.5) * dx
            v_min, v_max = z0 - 0.5 * dz, z0 + (nz - 0.5) * dz
            extent = [u_min, u_max, v_min, v_max]  # Z increases Superior (upward!)
            origin_img = "lower"
            u_lbl, v_lbl = "LPS X (mm)", "LPS Z (mm)"
            tags = ("R", "L", "S", "I")
            ch_u, ch_v = self._crosshair_mm[0], self._crosshair_mm[2]
            self.lbl_slice_mm.setText(f"Y = {y0 + idx * dy:+.1f} mm  [{idx + 1}/{ny}]")
        else:
            sl = hu[:, :, idx]
            u_min, u_max = y0 - 0.5 * dy, y0 + (ny - 0.5) * dy
            v_min, v_max = z0 - 0.5 * dz, z0 + (nz - 0.5) * dz
            extent = [u_min, u_max, v_min, v_max]  # Y anterior->posterior left->right, Z superior up
            origin_img = "lower"
            u_lbl, v_lbl = "LPS Y (mm)", "LPS Z (mm)"
            tags = ("A", "P", "S", "I")
            ch_u, ch_v = self._crosshair_mm[1], self._crosshair_mm[2]
            self.lbl_slice_mm.setText(f"X = {x0 + idx * dx:+.1f} mm  [{idx + 1}/{nx}]")

        self.ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, extent=extent, origin=origin_img, aspect="equal")

        # Coordinate grids for contours (aligned exactly to voxel centers in mm!)
        xs_c = x0 + np.arange(nx) * dx
        ys_c = y0 + np.arange(ny) * dy
        zs_c = z0 + np.arange(nz) * dz
        if self.orientation == "axial":
            ug, vg = np.meshgrid(xs_c, ys_c)
        elif self.orientation == "coronal":
            ug, vg = np.meshgrid(xs_c, zs_c)
        else:
            ug, vg = np.meshgrid(ys_c, zs_c)

        # Dose / Difference / Gamma colorwash & isodose lines
        mappable = None
        if self._diff_map is not None and self._diff_map.shape == hu.shape and self._show_colorwash:
            ov = self._slice_3d(self._diff_map, idx)
            if self._overlay_kind == "gamma":
                mappable = self.ax.imshow(
                    ov, cmap="magma", vmin=0.0, vmax=2.0,
                    alpha=self._colorwash_opacity, extent=extent, origin=origin_img, aspect="equal",
                )
            else:
                mappable = self.ax.imshow(
                    ov, cmap="RdBu_r", vmin=-20.0, vmax=20.0,
                    alpha=self._colorwash_opacity, extent=extent, origin=origin_img, aspect="equal",
                )
        elif self._dose is not None:
            dg = self._dose
            dnz, dny, dnx = dg.shape_zyx
            ddx, ddy, ddz = dg.spacing_mm
            dx0, dy0, dz0 = dg.origin_mm
            sc_mm = self.current_slice_coord_mm()
            ov = None
            d_ext = extent
            dug, dvg = ug, vg
            if self.orientation == "axial":
                di = int(round((sc_mm - dz0) / max(ddz, 1e-6)))
                if 0 <= di < dnz:
                    ov = dg.dose_gy_zyx[di, :, :]
                    d_ext = [dx0 - 0.5 * ddx, dx0 + (dnx - 0.5) * ddx, dy0 + (dny - 0.5) * ddy, dy0 - 0.5 * ddy]
                    dug, dvg = np.meshgrid(dx0 + np.arange(dnx) * ddx, dy0 + np.arange(dny) * ddy)
            elif self.orientation == "coronal":
                di = int(round((sc_mm - dy0) / max(ddy, 1e-6)))
                if 0 <= di < dny:
                    ov = dg.dose_gy_zyx[:, di, :]
                    d_ext = [dx0 - 0.5 * ddx, dx0 + (dnx - 0.5) * ddx, dz0 - 0.5 * ddz, dz0 + (dnz - 0.5) * ddz]
                    dug, dvg = np.meshgrid(dx0 + np.arange(dnx) * ddx, dz0 + np.arange(dnz) * ddz)
            else:
                di = int(round((sc_mm - dx0) / max(ddx, 1e-6)))
                if 0 <= di < dnx:
                    ov = dg.dose_gy_zyx[:, :, di]
                    d_ext = [dy0 - 0.5 * ddy, dy0 + (dny - 0.5) * ddy, dz0 - 0.5 * ddz, dz0 + (dnz - 0.5) * ddz]
                    dug, dvg = np.meshgrid(dy0 + np.arange(dny) * ddy, dz0 + np.arange(dnz) * ddz)

            if ov is not None:
                fin_vals = dg.dose_gy_zyx[np.isfinite(dg.dose_gy_zyx)]
                p995 = float(np.percentile(fin_vals, 99.5)) if fin_vals.size > 0 else 1.0
                d_cap = max(self._rx_gy * 2.2, p995, 1.0)
                if self._show_colorwash:
                    masked = np.ma.masked_where(ov < 0.10 * self._rx_gy, ov)
                    mappable = self.ax.imshow(
                        masked, cmap="turbo", vmin=0.0, vmax=d_cap,
                        alpha=self._colorwash_opacity, extent=d_ext, origin=origin_img, aspect="equal",
                    )
                if self._show_isodose:
                    if self._custom_isodose_gy:
                        levels = sorted(set(float(g) for g in self._custom_isodose_gy))
                    else:
                        levels = [self._rx_gy * (p / 100.0) for p in sorted(self._isodose_pcts)]
                    valid_lvls = [lv for lv in levels if float(np.nanmin(ov)) < lv < float(np.nanmax(ov))]
                    if valid_lvls:
                        cols = [
                            "#22D3EE" if self._custom_isodose_gy else ISODOSE_COLORS.get(int(round(lv / self._rx_gy * 100)), "#22D3EE")
                            for lv in valid_lvls
                        ]
                        self.ax.contour(dug, dvg, ov, levels=valid_lvls, colors=cols, linewidths=1.1, alpha=0.95)

        # ROI contours
        for name, st in self._structures.items():
            if not self._roi_visible.get(name, True):
                continue
            if st.mask_zyx.shape != hu.shape:
                continue
            msl = self._slice_3d(st.mask_zyx, idx)
            if np.any(msl):
                col = ROI_COLORS.get(name, "#22D3EE")
                ls = "--" if st.source_origin == "segmented" else "-"
                self.ax.contour(ug, vg, msl.astype(float), levels=[0.5], colors=[col], linewidths=1.35, linestyles=ls)

        # Dwell / Seed projections within +/- 1.5 slice thickness
        if self._plan is not None:
            sc_mm = self.current_slice_coord_mm()
            tol = 1.5 * (dz if self.orientation == "axial" else (dy if self.orientation == "coronal" else dx))
            for flat_i, d in enumerate(self._plan.all_dwells):
                px, py, pz = d.position_mm
                dist_plane = abs((pz if self.orientation == "axial" else (py if self.orientation == "coronal" else px)) - sc_mm)
                if dist_plane <= tol:
                    pu = px if self.orientation in ("axial", "coronal") else py
                    pv = py if self.orientation == "axial" else pz
                    is_hl = (flat_i == self._highlighted_dwell_idx)
                    self.ax.scatter(
                        [pu], [pv],
                        s=55 if is_hl else 18,
                        c="#22D3EE" if is_hl else "#F8FAFC",
                        edgecolors="#0B1220" if is_hl else "#E11D48",
                        linewidths=1.2,
                        zorder=8,
                    )

        # Synchronized crosshair (data-space lines avoid Matplotlib transData inversion on hidden 0x0 panes!)
        if self._show_crosshair:
            self.ax.plot([ch_u, ch_u], [v_min, v_max], color="#22D3EE", lw=0.8, ls="--", alpha=0.75, zorder=9)
            self.ax.plot([u_min, u_max], [ch_v, ch_v], color="#22D3EE", lw=0.8, ls="--", alpha=0.75, zorder=9)

        # 2-point distance ruler
        if len(self._measure_pts) >= 1:
            xs_m = [p[0] for p in self._measure_pts]
            ys_m = [p[1] for p in self._measure_pts]
            self.ax.plot(xs_m, ys_m, color="#22D3EE", marker="+", lw=1.6, markersize=7, zorder=10)
            if len(self._measure_pts) == 2:
                d_mm = math.hypot(xs_m[1] - xs_m[0], ys_m[1] - ys_m[0])
                mx, my = 0.5 * (xs_m[0] + xs_m[1]), 0.5 * (ys_m[0] + ys_m[1])
                self.ax.text(
                    mx, my, f"{d_mm:.1f} mm", color="#F8FAFC", fontsize=8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#0B1220", ec="#22D3EE", alpha=0.88),
                    zorder=11,
                )

        # Apply zoom & pan centered cleanly
        u_mid = 0.5 * (u_min + u_max) + self._pan_offset[0]
        v_mid = 0.5 * (v_min + v_max) + self._pan_offset[1]
        u_hw = 0.5 * (u_max - u_min) / self._zoom_factor
        v_hw = 0.5 * (v_max - v_min) / self._zoom_factor
        self.ax.set_xlim(u_mid - u_hw, u_mid + u_hw)
        if self.orientation == "axial":
            self.ax.set_ylim(v_mid + v_hw, v_mid - v_hw)  # Posterior downward
        else:
            self.ax.set_ylim(v_mid - v_hw, v_mid + v_hw)

        # Anatomical orientation tags (R/L, A/P, S/I)
        self.ax.text(0.02, 0.50, tags[0], transform=self.ax.transAxes, color="#22D3EE", fontsize=8.5, fontweight="bold", va="center", ha="left")
        self.ax.text(0.98, 0.50, tags[1], transform=self.ax.transAxes, color="#22D3EE", fontsize=8.5, fontweight="bold", va="center", ha="right")
        self.ax.text(0.50, 0.97, tags[2], transform=self.ax.transAxes, color="#22D3EE", fontsize=8.5, fontweight="bold", va="top", ha="center")
        self.ax.text(0.50, 0.03, tags[3], transform=self.ax.transAxes, color="#22D3EE", fontsize=8.5, fontweight="bold", va="bottom", ha="center")

        self.ax.set_xlabel(u_lbl, color="#94A3B8", fontsize=7.5, labelpad=1)
        self.ax.set_ylabel(v_lbl, color="#94A3B8", fontsize=7.5, labelpad=1)

        if mappable is not None:
            self.fig.subplots_adjust(left=0.14, right=0.79, top=0.95, bottom=0.16)
            cax = self.fig.add_axes([0.81, 0.17, 0.028, 0.76])
            cb = self.fig.colorbar(mappable, cax=cax)
            cb.set_label(self._overlay_label, color="#CBD5E1", fontsize=6.8, labelpad=3)
            cb.ax.tick_params(colors="#CBD5E1", labelsize=6.3)
        else:
            self.fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.16)

        self.canvas.draw_idle()

    def _slice_3d(self, arr: np.ndarray, idx: int) -> np.ndarray:
        if self.orientation == "axial":
            return arr[idx, :, :]
        if self.orientation == "coronal":
            return arr[:, idx, :]
        return arr[:, :, idx]
