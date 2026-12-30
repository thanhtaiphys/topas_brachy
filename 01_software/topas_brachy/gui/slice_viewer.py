"""Synchronized 3-plane (Axial / Coronal / Sagittal) CT + ROI + Dose/Diff/Gamma viewer widget.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

from typing import Dict, Optional

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..models import CTVolume, DoseGrid, StructureMask
from .theme import DARK_PALETTE, LIGHT_PALETTE


ROI_COLORS = {
    "HR-CTV": "#E11D48",
    "Target": "#E11D48",
    "PTV": "#E11D48",
    "CTV": "#F97316",
    "Bladder": "#F59E0B",
    "Rectum": "#10B981",
    "Urethra": "#06B6D4",
    "Sigmoid": "#8B5CF6",
    "PelvicBone": "#38BDF8",
    "Calcification": "#FACC15",
    "Applicator": "#EC4899",
}


class TriPlanarViewer(QWidget):
    """Synchronized Axial / Coronal / Sagittal slice canvas with CT, ROIs, Dose, Diff %, or Gamma."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._ct: Optional[CTVolume] = None
        self._last_shape: Optional[tuple[int, int, int]] = None
        self._structures: Dict[str, StructureMask] = {}
        self._dose: Optional[DoseGrid] = None
        self._diff_map: Optional[np.ndarray] = None
        self._overlay_kind: str = "dose"  # "dose", "diff_pct", "gamma"
        self._overlay_label: str = "Dose (Gy)"
        self._dark = False

        self.fig = Figure(figsize=(10.5, 3.6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)

        self.sl_z = QSlider(Qt.Orientation.Horizontal)
        self.sl_y = QSlider(Qt.Orientation.Horizontal)
        self.sl_x = QSlider(Qt.Orientation.Horizontal)
        self.lbl_pos = QLabel("Slice: Z=0, Y=0, X=0")

        for sl in (self.sl_z, self.sl_y, self.sl_x):
            sl.setMinimum(0)
            sl.setMaximum(0)
            sl.valueChanged.connect(self.redraw)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Axial Z:"))
        ctrl.addWidget(self.sl_z)
        ctrl.addWidget(QLabel("Coronal Y:"))
        ctrl.addWidget(self.sl_y)
        ctrl.addWidget(QLabel("Sagittal X:"))
        ctrl.addWidget(self.sl_x)
        ctrl.addWidget(self.lbl_pos)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self.canvas, stretch=1)
        layout.addLayout(ctrl)

    def set_theme(self, dark: bool) -> None:
        self._dark = dark
        self.redraw()

    def set_data(
        self,
        ct: Optional[CTVolume] = None,
        structures: Optional[Dict[str, StructureMask]] = None,
        dose: Optional[DoseGrid] = None,
        diff_map: Optional[np.ndarray] = None,
        overlay_kind: str = "dose",
        overlay_label: Optional[str] = None,
    ) -> None:
        if ct is not None:
            self._ct = ct
            nz, ny, nx = ct.shape_zyx
            # Preserve user slider positions if CT dimensions are unchanged (e.g., after MAR!)
            shape_changed = self._last_shape != (nz, ny, nx)
            self._last_shape = (nz, ny, nx)
            for sl, n in ((self.sl_z, nz), (self.sl_y, ny), (self.sl_x, nx)):
                sl.blockSignals(True)
                sl.setMaximum(max(0, n - 1))
                if shape_changed:
                    sl.setValue(n // 2)
                else:
                    sl.setValue(min(sl.value(), max(0, n - 1)))
                sl.blockSignals(False)
        if structures is not None:
            self._structures = structures
        if dose is not None or diff_map is None:
            self._dose = dose
        self._diff_map = diff_map
        self._overlay_kind = overlay_kind
        if overlay_label is not None:
            self._overlay_label = overlay_label
        elif overlay_kind == "diff_pct":
            self._overlay_label = "Dose Diff (% Rx)"
        elif overlay_kind == "gamma":
            self._overlay_label = "3D Gamma"
        else:
            self._overlay_label = "Dose (Gy)"
        self.redraw()

    def redraw(self) -> None:
        pal = DARK_PALETTE if self._dark else LIGHT_PALETTE
        self.fig.clear()
        self.fig.patch.set_facecolor(pal["mpl_bg"])

        ax_ax = self.fig.add_subplot(1, 3, 1)
        ax_cor = self.fig.add_subplot(1, 3, 2)
        ax_sag = self.fig.add_subplot(1, 3, 3)

        for ax in (ax_ax, ax_cor, ax_sag):
            ax.set_facecolor(pal["mpl_bg"])
            ax.tick_params(colors=pal["mpl_fg"], labelsize=8)

        if self._ct is None:
            ax_ax.set_title("Axial (No CT loaded)", color=pal["mpl_fg"], fontsize=9)
            ax_cor.set_title("Coronal", color=pal["mpl_fg"], fontsize=9)
            ax_sag.set_title("Sagittal", color=pal["mpl_fg"], fontsize=9)
            self.canvas.draw_idle()
            return

        iz, iy, ix = self.sl_z.value(), self.sl_y.value(), self.sl_x.value()
        self.lbl_pos.setText(f"Z={iz}, Y={iy}, X={ix}")
        hu = self._ct.hu_zyx
        dx, dy, dz = self._ct.spacing_mm
        asp_ax = dy / max(dx, 1e-6)
        asp_cor = dz / max(dx, 1e-6)
        asp_sag = dz / max(dy, 1e-6)

        planes = [
            (ax_ax, f"Axial (Z={iz})", hu[iz, :, :], "z", iz, asp_ax),
            (ax_cor, f"Coronal (Y={iy})", hu[:, iy, :], "y", iy, asp_cor),
            (ax_sag, f"Sagittal (X={ix})", hu[:, :, ix], "x", ix, asp_sag),
        ]

        mappable = None
        for ax, title, ct_sl, axis_k, idx, aspect in planes:
            ax.imshow(ct_sl, cmap="gray", vmin=-300, vmax=600, origin="lower", aspect=aspect)

            if self._diff_map is not None and self._diff_map.shape == hu.shape:
                ov = (
                    self._diff_map[idx, :, :]
                    if axis_k == "z"
                    else (self._diff_map[:, idx, :] if axis_k == "y" else self._diff_map[:, :, idx])
                )
                if self._overlay_kind == "gamma":
                    mappable = ax.imshow(ov, cmap="magma", vmin=0.0, vmax=2.0, alpha=0.60, origin="lower", aspect=aspect)
                else:
                    mappable = ax.imshow(ov, cmap="coolwarm", vmin=-20.0, vmax=20.0, alpha=0.58, origin="lower", aspect=aspect)
            elif self._dose is not None and self._dose.shape_zyx == hu.shape:
                d_arr = self._dose.dose_gy_zyx
                ov = (
                    d_arr[idx, :, :]
                    if axis_k == "z"
                    else (d_arr[:, idx, :] if axis_k == "y" else d_arr[:, :, idx])
                )
                vmax = max(float(np.percentile(d_arr, 99.5)), 1.0)
                masked = np.ma.masked_where(ov < 0.08 * vmax, ov)
                mappable = ax.imshow(masked, cmap="turbo", vmin=0.0, vmax=vmax, alpha=0.50, origin="lower", aspect=aspect)

            for name, st in self._structures.items():
                if st.mask_zyx.shape != hu.shape:
                    continue
                msl = (
                    st.mask_zyx[idx, :, :]
                    if axis_k == "z"
                    else (st.mask_zyx[:, idx, :] if axis_k == "y" else st.mask_zyx[:, :, idx])
                )
                if np.any(msl):
                    col = ROI_COLORS.get(name, "#22D3EE")
                    ax.contour(msl.astype(float), levels=[0.5], colors=[col], linewidths=1.2)
            ax.set_title(title, color=pal["mpl_fg"], fontsize=9, fontweight="bold")

        if mappable is not None:
            self.fig.subplots_adjust(left=0.04, right=0.90, top=0.90, bottom=0.10, wspace=0.18)
            cax = self.fig.add_axes([0.92, 0.14, 0.015, 0.72])
            cb = self.fig.colorbar(mappable, cax=cax)
            cb.set_label(self._overlay_label, color=pal["mpl_fg"], fontsize=8)
            cb.ax.tick_params(colors=pal["mpl_fg"], labelsize=7)
        else:
            self.fig.tight_layout(pad=0.8)
        self.canvas.draw_idle()
