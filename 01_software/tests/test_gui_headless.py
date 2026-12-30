"""Headless PySide6 Qt6 GUI, WCAG 2.1 AA contrast, and PDF metadata verification tests."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from pypdf import PdfReader

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from topas_brachy.gui.main_window import TopasBrachyMainWindow  # noqa: E402
from topas_brachy.gui.theme import DARK_PALETTE, LIGHT_PALETTE, wcag_contrast_ratio  # noqa: E402
from topas_brachy.models import DoseGrid  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_wcag_21_aa_contrast_light_and_dark_palettes() -> None:
    """Verify WCAG 2.1 AA text >= 4.5:1 (including QProgressBar chunk) and UI input borders >= 3.0:1."""
    for name, pal in (("LIGHT", LIGHT_PALETTE), ("DARK", DARK_PALETTE)):
        for fg_key in ("text", "text_muted", "accent", "success", "warning", "danger"):
            for bg_key in ("surface", "surface_alt"):
                ratio = wcag_contrast_ratio(pal[fg_key], pal[bg_key])
                assert ratio >= 4.5, f"{name} {fg_key}/{bg_key} contrast {ratio:.2f}:1 < 4.5:1"
        pb_ratio = wcag_contrast_ratio(pal["text"], pal["progress_chunk"])
        assert pb_ratio >= 4.5, f"{name} text/progress_chunk contrast {pb_ratio:.2f}:1 < 4.5:1"
        for bg_key in ("bg", "surface", "surface_alt"):
            border_ratio = wcag_contrast_ratio(pal["input_border"], pal[bg_key])
            assert border_ratio >= 3.0, f"{name} input_border/{bg_key} contrast {border_ratio:.2f}:1 < 3.0:1"


def test_5tab_workstation_end_to_end_light_dark_mbdca_overlay_and_clean_pdf(
    qapp: QApplication, tmp_path: Path
) -> None:
    import topas_brachy
    win = TopasBrachyMainWindow()
    assert f"v{topas_brachy.__version__}" in win.windowTitle()
    assert win.tabs.count() == 5
    assert hasattr(win, "btn_run_wsl")
    assert hasattr(win, "btn_load_mbdca")
    assert hasattr(win, "cmb_overlay")

    win.load_synthetic_demo()
    assert win.ct is not None and win.plan is not None and win.dose_tg43 is not None
    assert win.tbl_rois.rowCount() >= 5
    assert win.tbl_dwells.rowCount() == 7
    assert win.tbl_eqd2.rowCount() >= 4
    assert "TsDicomPatient" in win.txt_pcf.toPlainText()
    assert "TrackLengthEstimator" in win.txt_pcf.toPlainText()

    # Apply MAR twice — _ct_raw must prevent iterative over-smoothing (Audit L5)
    win.run_mar()
    hu_mar1 = win.ct.hu_zyx.copy()
    win.run_mar()
    assert np.allclose(win.ct.hu_zyx, hu_mar1, atol=1e-5)

    # Attach synthetic MBDCA Dm,m & Dw,m and exercise all Tab 5 overlay switcher modes (Audit C3 & H3)
    dmm = DoseGrid((win.dose_tg43.dose_gy_zyx * 0.92).astype(np.float32), win.ct.origin_mm, win.ct.spacing_mm, "MBDCA_Dmm", "Dm,m")
    dwm = DoseGrid((win.dose_tg43.dose_gy_zyx * 0.95).astype(np.float32), win.ct.origin_mm, win.ct.spacing_mm, "MBDCA_Dwm", "Dw,m")
    win.set_mbdca_doses(dmm, dwm)
    assert "3D Global Gamma" in win.lbl_gamma.text()
    for oi in range(win.cmb_overlay.count()):
        win.cmb_overlay.setCurrentIndex(oi)
        qapp.processEvents()

    for idx in range(5):
        win.tabs.setCurrentIndex(idx)
        qapp.processEvents()

    assert win.dark_mode is True
    dark_png = tmp_path / "gui_dark.png"
    assert win.grab().save(str(dark_png)) and dark_png.stat().st_size > 10_000

    win.toggle_theme()
    assert win.dark_mode is False
    qapp.processEvents()
    light_png = tmp_path / "gui_light.png"
    assert win.grab().save(str(light_png)) and light_png.stat().st_size > 10_000

    # Export full dossier & verify ZERO matplotlib / library leak in PDF metadata (Audit H3 & H10)
    out = win.export_dossier(tmp_path / "dossier")
    assert out["rtdose"].exists() and out["rtdose"].stat().st_size > 10_000
    assert out["csv"].exists() and "NON-CLINICAL" in out["csv"].read_text(encoding="utf-8")
    assert out["pdf"].exists() and out["pdf"].stat().st_size > 5_000

    reader = PdfReader(str(out["pdf"]))
    meta = reader.metadata
    assert meta is not None
    assert meta.get("/Author") == "Thanh Tai Duong"
    assert meta.get("/Creator") == "Thanh Tai Duong"
    assert meta.get("/Producer") == "Thanh Tai Duong"
    assert "matplotlib" not in str(meta).lower()

    # Round 3 LOW-4 regression: spn_sk accepts LDR permanent-seed S_K (0.45 U) without clipping to 100 U!
    win.spn_sk.setValue(0.45)
    assert abs(win.spn_sk.value() - 0.45) < 1e-6

    # Round 3 LOW-1 regression: mismatched RTDOSE origin_mm MUST be rejected atomically without mutating state!
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from topas_brachy.dicom_io import write_rtdose

    bad_origin = (win.ct.origin_mm[0] + 10.0, win.ct.origin_mm[1], win.ct.origin_mm[2])
    bad_grid = DoseGrid(win.dose_tg43.dose_gy_zyx.copy(), bad_origin, win.ct.spacing_mm, "BAD", "Dm,m")
    bad_rd = write_rtdose(bad_grid, tmp_path / "RD_bad_origin.dcm")
    prev_dmm = win.dose_mbdca_dmm
    warns = []
    orig_get = QFileDialog.getOpenFileName
    orig_warn = QMessageBox.warning
    try:
        QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(bad_rd), "DICOM (*.dcm)"))
        QMessageBox.warning = staticmethod(lambda *a, **k: warns.append(a))
        win._browse_mbdca_rtdose()
    finally:
        QFileDialog.getOpenFileName = orig_get
        QMessageBox.warning = orig_warn
    assert len(warns) == 1
    assert win.dose_mbdca_dmm is prev_dmm

    # Round 5 LOW-3 regression: valid RTDOSE reload MUST clear stale dose_mbdca_dwm to None!
    good_grid = DoseGrid(
        win.dose_tg43.dose_gy_zyx.copy() * 0.95,
        win.ct.origin_mm,
        win.ct.spacing_mm,
        "GOOD",
        "Dm,m",
        frame_of_reference_uid=win.ct.frame_of_reference_uid,
    )
    good_rd = write_rtdose(good_grid, tmp_path / "RD_good_reload.dcm", ct=win.ct)
    win.dose_mbdca_dwm = win.dose_tg43
    try:
        QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(good_rd), "DICOM (*.dcm)"))
        QMessageBox.warning = staticmethod(lambda *a, **k: warns.append(a))
        win._browse_mbdca_rtdose()
    finally:
        QFileDialog.getOpenFileName = orig_get
        QMessageBox.warning = orig_warn
    assert len(warns) == 1
    assert win.dose_mbdca_dwm is None

    # Unknown applicator_id must fail closed with ValueError!
    import pytest
    from topas_brachy.dicom_io import create_synthetic_gyn_phantom_case
    with pytest.raises(ValueError):
        create_synthetic_gyn_phantom_case(shape_zyx=(11, 11, 11), applicator_id="UNKNOWN_APPLICATOR")

    win.close()
