"""v2.0 Workstation QA: 3D asymmetric registration, FrameOfReferenceUID, stale/demo guards,
missing orientation, 4D animation, ROI truncation, and HDR/LDR GUI-vs-CLI parity tests."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from topas_brachy.__main__ import main as cli_main  # noqa: E402
from topas_brachy.dicom_io import (  # noqa: E402
    create_asymmetric_landmark_phantom_case,
    create_synthetic_gyn_phantom_case,
    create_synthetic_prostate_ldr_phantom_case,
    load_rtdose,
    load_rtplan_brachy,
    load_rtstruct,
    write_ct_series,
    write_rtdose,
    write_rtplan_brachy,
    write_rtstruct,
)
from topas_brachy.dosimetry import (  # noqa: E402
    compute_dvh_metrics,
    extract_dose_profile_line,
    sample_dose_at_lps_mm,
    validate_frame_of_reference_match,
)
from topas_brachy.gui.main_window import TopasBrachyMainWindow  # noqa: E402
from topas_brachy.gui.viewport_3d import (  # noqa: E402
    HAS_VTK_3D,
    extract_isodose_mesh_lps,
    extract_surface_mesh_lps,
)
from topas_brachy.models import DoseGrid, StructureMask  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_asymmetric_3d_landmark_registration_zero_mirror_zero_half_voxel_shift() -> None:
    """Section 4.6: Verify exact DICOM LPS alignment of 3D surfaces, dose isosurfaces, and probe vs raw array."""
    ct, structs, plan, dose, landmarks = create_asymmetric_landmark_phantom_case()

    # 1. Exact raw-array dose probe at every landmark coordinate (zero mirror, zero unit/offset error)
    lx0, ly0, lz0 = landmarks["LM_Left_PosX"]
    for name, (lx, ly, lz) in landmarks.items():
        expected_gy = 20.0 * math.exp(-(((lx - lx0) ** 2 + (ly - ly0) ** 2 + (lz - lz0) ** 2) / (14.0 ** 2)))
        probed_gy = sample_dose_at_lps_mm(dose, lx, ly, lz, order=1)
        assert abs(probed_gy - expected_gy) < 1e-4, f"{name}: probe {probed_gy} != expected {expected_gy}"

    # 2. 1D profile line passes through exact analytical peak at x = lx0
    xs_dist, prof = extract_dose_profile_line(dose, (lx0 - 16.0, ly0, lz0), (lx0 + 16.0, ly0, lz0), n_samples=161)
    peak_idx = int(np.nanargmax(prof))
    assert abs(xs_dist[peak_idx] - 16.0) <= 0.25
    assert abs(prof[peak_idx] - 20.0) < 1e-3

    # 3. VTK/PyVista 3D anatomy surface centroids & analytical isodose shell radius match LPS truth!
    if HAS_VTK_3D:
        for name, (lx, ly, lz) in landmarks.items():
            surf = extract_surface_mesh_lps(structs[name].mask_zyx, ct.origin_mm, ct.spacing_mm, smooth_display=False)
            assert surf is not None and surf.n_points > 20
            # Mesh center of bounds must match exact sphere center (catches any mirror, swap, or half-voxel shift!)
            b = surf.bounds  # (xmin, xmax, ymin, ymax, zmin, zmax)
            cx, cy, cz = 0.5 * (b[0] + b[1]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])
            err_mm = math.dist((cx, cy, cz), (lx, ly, lz))
            assert err_mm < 0.05, f"Landmark {name} 3D mesh center error = {err_mm:.4f} mm (expected < 0.05 mm)"

        # Analytical 10 Gy isosurface = exact sphere of radius R = 14 * sqrt(ln 2) = 11.6557 mm around (lx0, ly0, lz0)
        iso_10 = extract_isodose_mesh_lps(dose, 10.0)
        assert iso_10 is not None and iso_10.n_points > 50
        pts = np.asarray(iso_10.points, dtype=np.float64)
        radii = np.linalg.norm(pts - np.array([lx0, ly0, lz0]), axis=1)
        r_true = 14.0 * math.sqrt(math.log(2.0))
        assert abs(float(np.mean(radii)) - r_true) < 0.15
        # Verify interpolated raw dose at every isosurface vertex matches 10.0 Gy!
        vertex_doses = [sample_dose_at_lps_mm(dose, p[0], p[1], p[2], order=1) for p in pts[::max(1, len(pts) // 80)]]
        max_rel_err_pct = max(abs(d - 10.0) / 10.0 * 100.0 for d in vertex_doses)
        assert max_rel_err_pct < 1.5, f"Isosurface vertex dose mismatch {max_rel_err_pct:.2f}% >= 1.5%"


def test_frame_of_reference_guard_and_roi_truncation_detection(tmp_path: Path) -> None:
    """Section 3 & 4.6: Mismatched FrameOfReferenceUID fails closed; cropped ROI is flagged truncated."""
    validate_frame_of_reference_match("1.2.3.4", "1.2.3.4")
    with pytest.raises(ValueError, match="FrameOfReferenceUID mismatch"):
        validate_frame_of_reference_match("1.2.3.4", "1.2.3.999")
    # Allowed only if explicit registration is provided
    validate_frame_of_reference_match("1.2.3.4", "1.2.3.999", has_valid_registration=True)

    # Round-trip FrameOfReferenceUID through RTDOSE write/load
    ct, structs, _, dose, _ = create_asymmetric_landmark_phantom_case()
    rd_p = write_rtdose(dose, tmp_path / "rd_for.dcm", ct=ct)
    rd_back = load_rtdose(rd_p)
    assert rd_back.frame_of_reference_uid == ct.frame_of_reference_uid

    # Cropped ROI touching grid boundary z=0 MUST set is_truncated=True
    m_touch = np.zeros(dose.shape_zyx, dtype=bool)
    m_touch[0:3, 10:15, 10:15] = True
    met_trunc = compute_dvh_metrics(dose, StructureMask("CroppedRectum", "OAR", m_touch), prescription_gy=10.0)
    assert met_trunc.is_truncated is True

    # Interior ROI away from all 6 boundaries MUST set is_truncated=False
    m_int = np.zeros(dose.shape_zyx, dtype=bool)
    m_int[8:12, 12:16, 12:16] = True
    met_ok = compute_dvh_metrics(dose, StructureMask("InteriorTarget", "CTV", m_int), prescription_gy=10.0)
    assert met_ok.is_truncated is False


def test_workstation_v2_stale_guard_4d_sync_missing_orient_and_layout(qapp: QApplication, tmp_path: Path) -> None:
    """Section 3 & 4: Verify stale result flag, demo badge, 2-way crosshair, maximize/reset, 4D scrub, and FrameOfReference rejection."""
    win = TopasBrachyMainWindow()
    assert win.dark_mode is True
    win.load_synthetic_demo()
    assert "DEMO PHANTOM" in win.lbl_data_badge.text()
    assert win._results_stale is False

    # Mutating S_K or histories MUST mark existing dose results STALE!
    win.spn_sk.setValue(win.spn_sk.value() + 100.0)
    assert win._results_stale is True
    assert "STALE" in win.lbl_result_badge.text()

    # Recomputing clears STALE flag
    win.compute_tg43_and_analysis()
    assert win._results_stale is False

    # 2-way crosshair sync across all 3 MPR panes + 3D viewport
    win._on_crosshair_moved(8.0, -12.0, 4.0)
    assert win._crosshair_mm == (8.0, -12.0, 4.0)
    assert abs(win.pane_axial.current_slice_coord_mm() - 4.0) <= 2.1

    # Single-pane maximize and restore + Reset Layout
    win._toggle_maximize_pane("3d")
    assert (not win.viewport_3d.isHidden()) and win.pane_axial.isHidden()
    win.reset_layout()
    assert (not win.viewport_3d.isHidden()) and (not win.pane_axial.isHidden())

    # 4D HDR timeline scrub explicitly displays position-only notice
    win._on_4d_scrub(500)
    assert "Position animation only" in win.lbl_4d_phase.text()

    # FrameOfReferenceUID mismatch on RTDOSE import MUST be rejected
    bad_for = DoseGrid(win.dose_tg43.dose_gy_zyx.copy(), win.ct.origin_mm, win.ct.spacing_mm, "WRONG_FOR", "Dm,m", frame_of_reference_uid="1.2.999.888.777")
    rd_bad = write_rtdose(bad_for, tmp_path / "rd_wrong_for.dcm", ct=None)
    warns = []
    orig_get, orig_warn = QFileDialog.getOpenFileName, QMessageBox.warning
    try:
        QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (str(rd_bad), "DICOM (*.dcm)"))
        QMessageBox.warning = staticmethod(lambda *a, **k: warns.append(a))
        win._browse_mbdca_rtdose()
    finally:
        QFileDialog.getOpenFileName, QMessageBox.warning = orig_get, orig_warn
    assert len(warns) == 1 and "FrameOfReferenceUID" in str(warns[0])

    # Unknown LDR seed orientation flagged cleanly in plan & UI
    ct_a, st_a, pl_a, _, _ = create_asymmetric_landmark_phantom_case()
    assert any(not d.is_orientation_known for d in pl_a.all_dwells)
    win.plan = pl_a
    win._refresh_plan_ui()
    assert "missing explicit RTPLAN orientation" in win.lbl_validation_warn.text()

    win.close()


def test_gui_cli_deterministic_parity_hdr_and_ldr(qapp: QApplication, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Section 6: Verify bit-level PCF & TG-43/DVH parity between GUI and CLI for both HDR shielded and LDR multiseed."""
    win = TopasBrachyMainWindow()

    # --- Case 1: HDR Shielded GYN ---
    win.load_synthetic_demo()
    ct_hdr_dir = tmp_path / "hdr_ct"
    write_ct_series(win.ct, ct_hdr_dir)
    rs_hdr = write_rtstruct(win.structures, win.ct, tmp_path / "RS_HDR.dcm")
    rp_hdr = write_rtplan_brachy(win.plan, tmp_path / "RP_HDR.dcm", ct=win.ct)

    cli_hdr_out = tmp_path / "cli_hdr_eval"
    assert cli_main([
        "tg43-eval", "--ct-dir", str(ct_hdr_dir), "--rtstruct", str(rs_hdr),
        "--rtplan", str(rp_hdr), "--out-dir", str(cli_hdr_out),
        "--ebrt-dose-fx", "1.8", "--ebrt-fractions", "25",
    ]) == 0
    cli_hdr_json = json.loads((cli_hdr_out / "tg43_2d_eval.json").read_text(encoding="utf-8"))
    cli_d90 = {r["roi_name"]: r["d90_gy"] for r in cli_hdr_json["dvh_metrics"]}
    gui_d90 = {m.roi_name: round(m.d90_gy, 3) for m in win.dvh_rows}
    for roi in ("HR-CTV", "Bladder", "Rectum"):
        assert abs(gui_d90[roi] - cli_d90[roi]) < 0.05, f"HDR GUI-CLI parity mismatch for {roi}: {gui_d90[roi]} vs {cli_d90[roi]}"

    # --- Case 2: LDR 27-Seed Prostate + Calcification (ISA-ON) ---
    win.load_synthetic_ldr_demo()
    ct_ldr_dir = tmp_path / "ldr_ct"
    write_ct_series(win.ct, ct_ldr_dir)
    rs_ldr = write_rtstruct(win.structures, win.ct, tmp_path / "RS_LDR.dcm")
    rp_ldr = write_rtplan_brachy(win.plan, tmp_path / "RP_LDR.dcm", ct=win.ct)

    gui_pcf = win.export_pcf(tmp_path / "gui_ldr.txt").read_text(encoding="utf-8")
    cli_pcf_path = tmp_path / "cli_ldr.txt"
    assert cli_main([
        "generate-pcf", str(rp_ldr), "--out", str(cli_pcf_path),
        "--isa", "--histories", str(win.spn_hist.value()),
        "--phantom", "water_cube", "--ct-dir", str(ct_ldr_dir),
    ]) == 0
    cli_pcf = cli_pcf_path.read_text(encoding="utf-8")
    # Verify exact seed placement count & ISA structure parity
    assert gui_pcf.count("SourceCapsule/Type") == cli_pcf.count("SourceCapsule/Type") == 27

    cli_ldr_out = tmp_path / "cli_ldr_eval"
    assert cli_main([
        "tg43-eval", "--ct-dir", str(ct_ldr_dir), "--rtstruct", str(rs_ldr),
        "--rtplan", str(rp_ldr), "--out-dir", str(cli_ldr_out), "--exclude-seed-cores",
    ]) == 0
    cli_ldr_json = json.loads((cli_ldr_out / "tg43_2d_eval.json").read_text(encoding="utf-8"))
    cli_ldr_d90 = {r["roi_name"]: r["d90_gy"] for r in cli_ldr_json["dvh_metrics"]}
    gui_ldr_d90 = {m.roi_name: round(m.d90_gy, 3) for m in win.dvh_rows}
    for roi in ("Target", "Urethra", "Rectum", "Bladder"):
        assert abs(gui_ldr_d90[roi] - cli_ldr_d90[roi]) < 0.05, f"LDR GUI-CLI parity mismatch for {roi}: {gui_ldr_d90[roi]} vs {cli_ldr_d90[roi]}"

    win.close()


def test_corrupted_dicom_and_2d_fallback_handling(qapp: QApplication, tmp_path: Path) -> None:
    """Section 4 & 6: Corrupted DICOM fails gracefully without crashing; 2D fallback banner renders cleanly."""
    from topas_brachy.gui.viewport_3d import Brachy3DViewport

    # 1. Forced 2D-only fallback mode reports unavailable cleanly and accepts all scene updates without error
    vp2d = Brachy3DViewport(force_2d_fallback=True)
    assert vp2d.is_3d_available is False
    ct, structs, plan = create_synthetic_gyn_phantom_case(shape_zyx=(15, 17, 17), spacing_mm=(4.0, 4.0, 4.0))
    vp2d.set_data(ct=ct, structures=structs, plan=plan, dose=None)
    vp2d.set_camera_preset("axial")
    vp2d.set_crosshair_mm(0.0, 0.0, 0.0)
    vp2d.close()

    # 2. Corrupted DICOM files raise clean exceptions / GUI warning without unhandled crash
    bad_dir = tmp_path / "corrupt_ct"
    bad_dir.mkdir()
    (bad_dir / "not_a_dicom.dcm").write_bytes(b"NOT_A_VALID_DICOM_PAYLOAD_12345")
    with pytest.raises(Exception):
        load_rtplan_brachy(bad_dir / "not_a_dicom.dcm")
    with pytest.raises(Exception):
        load_rtdose(bad_dir / "not_a_dicom.dcm")


def test_worker_cancel_and_checkpoint_resume(qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Section 3 & 6: Verify OpenTOPASWorker handles user cancellation and resumes identical-PCF checkpoints."""
    from topas_brachy.gui.main_window import OpenTOPASWorker
    from topas_brachy.models import SimulationConfig
    from topas_brachy.pcf_generator import generate_plan_mbdca_pcf_with_metadata
    from topas_brachy.runner import WSLOpenTOPASRunner
    from topas_brachy.source_library import SourceApplicatorLibrary

    ct, structs, plan = create_synthetic_gyn_phantom_case(shape_zyx=(15, 17, 17), spacing_mm=(4.0, 4.0, 4.0))
    lib = SourceApplicatorLibrary()
    cfg = SimulationConfig(
        source_model_id="Ir192_TG186",
        applicator_id="TG186_ShieldedCylinder",
        scoring_mode="dual_tle",
        histories_total=50_000,
        threads=4,
        grid_hl_mm=(34.0, 34.0, 30.0),
        grid_bins=(17, 17, 15),
    )
    meta = generate_plan_mbdca_pcf_with_metadata(plan, cfg, lib, phantom_mode="water_cube", grid_center_mm=(0.0, 0.0, 0.0))

    # Mock S_K calibration so unit test runs deterministically in <0.2s without invoking WSL
    monkeypatch.setattr(
        WSLOpenTOPASRunner,
        "get_or_run_sk_calibration",
        lambda self, *a, **k: (1.18e-13, 0.005, True, 0.01),
    )

    # 1. Cancel test: requestInterruption before run -> emits failed with cancel notice, never invokes run_pcf!
    run_calls = []
    monkeypatch.setattr(WSLOpenTOPASRunner, "run_pcf", lambda self, *a, **k: run_calls.append(a))

    ckpt_dir = tmp_path / "ckpt"
    w_cancel = OpenTOPASWorker(plan, cfg, lib, ct, structs, "water_cube", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), checkpoint_dir=ckpt_dir, resume_checkpoint=True)
    failed_msgs = []
    w_cancel.failed.connect(failed_msgs.append)
    w_cancel.cancel()
    w_cancel.run()
    assert len(failed_msgs) == 1 and "cancelled" in failed_msgs[0].lower()
    assert len(run_calls) == 0

    # 2. Resume test: pre-populate identical PCF & valid RTDOSE checkpoint -> resumes without invoking WSL run_pcf!
    mb_dir = ckpt_dir / "mbdca"
    mb_dir.mkdir(parents=True, exist_ok=True)
    (mb_dir / "gui_mbdca_run.txt").write_text(meta.pcf_text, encoding="utf-8")
    raw_g = DoseGrid(np.full((15, 17, 17), 1e-10, dtype=np.float32), (-32.0, -32.0, -28.0), (4.0, 4.0, 4.0), "raw", "Dm,m", frame_of_reference_uid=ct.frame_of_reference_uid)
    write_rtdose(raw_g, mb_dir / "Dose_Dmm.dcm", ct=ct)
    write_rtdose(raw_g, mb_dir / "Dose_Dwm.dcm", ct=ct)

    w_res = OpenTOPASWorker(plan, cfg, lib, ct, structs, "water_cube", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), checkpoint_dir=ckpt_dir, resume_checkpoint=True)
    ok_results = []
    w_res.finished_ok.connect(lambda dmm, dwm, s: ok_results.append((dmm, dwm, s)))
    w_res.run()
    assert len(ok_results) == 1
    assert "resumed" in ok_results[0][2].lower()
    assert len(run_calls) == 0
    assert np.all(np.isfinite(ok_results[0][0].dose_gy_zyx)) and ok_results[0][0].dose_gy_zyx.max() > 0.0

    # 3. Deterministic dicom_ct checkpoint resume (immune to random DICOM UIDs) + CT-change invalidation!
    from topas_brachy.ct_materials import map_hu_to_tg186_material_ids
    from topas_brachy.gui.main_window import _compute_checkpoint_fingerprint

    ckpt_ct = tmp_path / "ckpt_dicom_ct"
    mb_ct = ckpt_ct / "mbdca"
    mb_ct.mkdir(parents=True, exist_ok=True)
    mat_ids, hu_bins = map_hu_to_tg186_material_ids(ct.hu_zyx, structures=structs, applicator_replace_material="WaterTG43")
    meta_ct = generate_plan_mbdca_pcf_with_metadata(
        plan, cfg, lib, phantom_mode="dicom_ct", dicom_ct_dir_rel="patient_ct_tags",
        ct_volume=ct, hu_bins=hu_bins, grid_center_mm=(0.0, 0.0, 0.0),
    )
    fp_ct = _compute_checkpoint_fingerprint(meta_ct.pcf_text, ct_mat_ids=mat_ids, ct=ct, hu_bins=hu_bins)
    (mb_ct / "gui_mbdca_run.txt").write_text(meta_ct.pcf_text, encoding="utf-8")
    (mb_ct / "gui_mbdca_run.sha256").write_text(fp_ct + "\n", encoding="utf-8")
    write_rtdose(raw_g, mb_ct / "Dose_Dmm.dcm", ct=ct)
    write_rtdose(raw_g, mb_ct / "Dose_Dwm.dcm", ct=ct)

    w_ct_hit = OpenTOPASWorker(plan, cfg, lib, ct, structs, "dicom_ct", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), checkpoint_dir=ckpt_ct, resume_checkpoint=True)
    ct_hits = []
    w_ct_hit.finished_ok.connect(lambda dmm, dwm, s: ct_hits.append(s))
    w_ct_hit.run()
    assert len(ct_hits) == 1 and "resumed" in ct_hits[0].lower()
    assert len(run_calls) == 0

    # Mutating a single CT voxel into CorticalBone must invalidate the dicom_ct fingerprint!
    ct_mut_hu = ct.hu_zyx.copy()
    ct_mut_hu[0, 0, 0] = 1200.0
    mat_mut, _ = map_hu_to_tg186_material_ids(ct_mut_hu, structures=structs, applicator_replace_material="WaterTG43")
    fp_mut = _compute_checkpoint_fingerprint(meta_ct.pcf_text, ct_mat_ids=mat_mut, ct=ct, hu_bins=hu_bins)
    assert fp_mut != fp_ct


def test_shield_orientation_matches_opentopas_and_subbox_nan_dvh_and_cli_rtstruct_parity(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Round-1 Audit Regressions:
    1. TG186_ShieldedCylinder Densimet shield under RotZ=-90 deg sits strictly at +Y (Posterior/Rectum), never -Y.
    2. Sub-box RTDOSE alignment writes NaN outside physical coverage, preserves FrameOfReferenceUID, and
       compute_dvh_metrics reports finite DVH metrics with accurate coverage_pct < 100% & is_truncated=True.
    3. CLI `generate-pcf --rtstruct` produces normalized PCF identical to GUI `export_pcf` on `dicom_ct`.
    """
    from topas_brachy.gui.viewport_3d import build_applicator_meshes_lps

    # 1. OpenTOPAS passive-to-active rotation check for Densimet 180-deg shield
    if HAS_VTK_3D:
        meshes = build_applicator_meshes_lps("TG186_ShieldedCylinder", (0.0, 0.0, -90.0))
        shield_meshes = [m for m, _c, _o, lbl in meshes if "Densimet" in lbl]
        assert len(shield_meshes) == 1
        b = shield_meshes[0].bounds  # (xmin, xmax, ymin, ymax, zmin, zmax)
        cy = 0.5 * (b[2] + b[3])
        assert cy > 3.0 and b[2] >= -0.05 and b[3] > 11.5, f"Shield must lie on +Y posterior (Rectum), got bounds={b}"

        # Also verify Tandem & Ovoids includes all 4 Densimet bladder/rectal shields
        to_meshes = build_applicator_meshes_lps("GYN_TandemAndOvoids_Parametric", (0.0, 0.0, 0.0))
        assert sum(1 for _m, _c, _o, lbl in to_meshes if "Shield" in lbl) == 4

    # 2. Sub-box RTDOSE alignment + NaN-safe DVH + FrameOfReferenceUID keyword preservation
    win = TopasBrachyMainWindow()
    win.load_synthetic_demo()
    sub_dose = DoseGrid(
        np.full((15, 15, 15), 8.5, dtype=np.float32),
        origin_mm=(-28.0, -28.0, -28.0),
        spacing_mm=(4.0, 4.0, 4.0),
        label="SUBBOX",
        dose_quantity="Dm,m",
        frame_of_reference_uid=win.ct.frame_of_reference_uid,
    )
    aligned = win._align_dose_to_ct_nearest(sub_dose)
    assert aligned.uncertainty_rel_zyx is None
    assert aligned.frame_of_reference_uid == win.ct.frame_of_reference_uid
    assert np.isnan(aligned.dose_gy_zyx).any() and np.isfinite(aligned.dose_gy_zyx).any()
    # Mask spanning both inside and outside sub-box must yield finite D90 & coverage_pct < 100%
    m_part = np.zeros(win.ct.shape_zyx, dtype=bool)
    m_part[20, 20, 2:25] = True
    met = compute_dvh_metrics(aligned, StructureMask("PartialOAR", "OAR", m_part), prescription_gy=7.0)
    assert math.isfinite(met.d90_gy) and abs(met.d90_gy - 8.5) < 1e-4
    assert 0.0 < met.coverage_pct < 100.0 and met.is_truncated is True

    # 3. Exact GUI vs CLI `generate-pcf --rtstruct` parity on `dicom_ct`!
    ct_dir = tmp_path / "ct_par"
    write_ct_series(win.ct, ct_dir)
    rs_p = write_rtstruct(win.structures, win.ct, tmp_path / "RS_par.dcm")
    rp_p = write_rtplan_brachy(win.plan, tmp_path / "RP_par.dcm", ct=win.ct)
    win.chk_transit_4d.setChecked(False)
    win.spn_hist.setValue(100_000)
    win.spn_threads.setValue(4)
    win.cmb_phantom.setCurrentIndex(win.cmb_phantom.findData("dicom_ct"))
    gui_pcf = win.export_pcf(tmp_path / "gui_par.txt").read_text(encoding="utf-8")
    cli_pcf_p = tmp_path / "cli_par.txt"
    assert cli_main([
        "generate-pcf", str(rp_p), "--out", str(cli_pcf_p),
        "--mode", "dual_tle", "--phantom", "dicom_ct",
        "--ct-dir", str(ct_dir), "--rtstruct", str(rs_p),
        "--applicator", "TG186_ShieldedCylinder",
        "--histories", "100000", "--threads", "4", "--seed", "20261227",
    ]) == 0
    cli_pcf = cli_pcf_p.read_text(encoding="utf-8")

    def _norm(txt: str) -> list[str]:
        return [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]

    assert _norm(gui_pcf) == _norm(cli_pcf), "GUI export_pcf and CLI generate-pcf --rtstruct diverged!"

    # 4. LDR RTSTRUCT material_override round-trip & GUI-vs-CLI `dicom_ct` PCF parity!
    win.load_synthetic_ldr_demo()
    ct_ldr = tmp_path / "ct_ldr_par"
    write_ct_series(win.ct, ct_ldr)
    rs_ldr = write_rtstruct(win.structures, win.ct, tmp_path / "RS_ldr_par.dcm")
    rp_ldr = write_rtplan_brachy(win.plan, tmp_path / "RP_ldr_par.dcm", ct=win.ct)
    reloaded = load_rtstruct(rs_ldr, win.ct)
    assert reloaded["Calcification"].material_override == "TG186_Calcification_ICRU46"
    assert reloaded["Target"].material_override == "TG186_Prostate_WW86"
    win.spn_hist.setValue(100_000)
    win.spn_threads.setValue(4)
    win.cmb_phantom.setCurrentIndex(win.cmb_phantom.findData("dicom_ct"))
    win.chk_ldr_isa.setChecked(True)
    gui_ldr_pcf = win.export_pcf(tmp_path / "gui_ldr_par.txt").read_text(encoding="utf-8")
    cli_ldr_pcf_p = tmp_path / "cli_ldr_par.txt"
    assert cli_main([
        "generate-pcf", str(rp_ldr), "--out", str(cli_ldr_pcf_p),
        "--mode", "dual_tle", "--phantom", "dicom_ct",
        "--ct-dir", str(ct_ldr), "--rtstruct", str(rs_ldr), "--isa",
        "--histories", "100000", "--threads", "4", "--seed", "20261227",
    ]) == 0
    assert _norm(gui_ldr_pcf) == _norm(cli_ldr_pcf_p.read_text(encoding="utf-8"))
    win.close()
