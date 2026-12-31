"""Forensic P0 regression tests for topas_brachy v2.0.1 fixes.

Covers:
  1. compute_gamma_3d NaN->0 border false-pass fix (Pass 1 integer & Pass 2 trilinear).
  2. compute_tg43_3d_grid finite-capsule floor (no near-axis 1/rho explosion) & log-linear g_L(r).
  3. PCF generator ReferencedDicomPatient emission in dicom_ct mode.
  4. Safeguard #3 explicit warning log + GeneratedPCFMetadata.safeguard_warnings.
  5. Shared compute_safe_entry_offset_mm + proximal-to-distal 4D timeline ordering.
  6. CT HU material override: rectal/bowel gas -> TG186_RectalAir & deterministic high-Z priority.
  7. Cross-platform OpenTOPASRunner (WSL2 on Windows vs native bash on Linux/macOS).
  8. Public benchmark downloader SHA-256 verification against DOWNLOAD_MANIFEST.json.
  9. Cervical HDR Zenodo 15720996 downloader integrity check.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pytest

from topas_brachy.ct_materials import DEFAULT_TG186_HU_TABLE, map_hu_to_tg186_material_ids
from topas_brachy.dicom_io import create_synthetic_gyn_phantom_case
from topas_brachy.dosimetry import compute_gamma_3d, compute_tg43_dose_grid
from topas_brachy.models import BrachyPlan, CatheterChannel, DoseGrid, DwellPosition, SimulationConfig, StructureMask
from topas_brachy.pcf_generator import (
    build_4d_delivery_timeline,
    compute_safe_entry_offset_mm,
    generate_plan_mbdca_pcf_with_metadata,
)
from topas_brachy.runner import OpenTOPASRunner, WSLOpenTOPASRunner
from topas_brachy.source_library import SourceApplicatorLibrary


def test_gamma_3d_nan_border_never_fabricates_zero_passes() -> None:
    """NaN voxels in eval_grid MUST never be replaced with 0.0 Gy to manufacture fake trilinear matches."""
    shape = (9, 9, 9)
    ref_arr = np.full(shape, 5.0, dtype=np.float64)
    evl_arr = np.full(shape, 10.0, dtype=np.float64)
    # Place a NaN block adjacent to active voxels: previously trilinear interpolation between
    # 10.0 Gy and fabricated 0.0 Gy matched ref = 5.0 Gy exactly at half-step (gamma <= 1)!
    evl_arr[:, :, 4:] = np.nan

    ref_g = DoseGrid(ref_arr, origin_mm=(0.0, 0.0, 0.0), spacing_mm=(2.0, 2.0, 2.0))
    evl_g = DoseGrid(evl_arr, origin_mm=(0.0, 0.0, 0.0), spacing_mm=(2.0, 2.0, 2.0))

    gamma_map, pass_rate = compute_gamma_3d(
        ref_g, evl_g, dd_percent=2.0, dta_mm=2.0, dose_threshold_pct=10.0, subvoxel_interpolate=True
    )
    assert pass_rate == 0.0, f"Expected 0.0% pass rate (5 Gy vs 10 Gy + NaN), got {pass_rate}%"
    finite_g = gamma_map[np.isfinite(gamma_map)]
    assert finite_g.size > 0
    assert float(np.min(finite_g)) > 10.0


def test_tg43_2d_capsule_floor_and_log_linear_gl() -> None:
    """Near-axis voxels inside the active wire never spike to >1e4 cm^-2, and g_L(r) uses log-linear interpolation."""
    plan = BrachyPlan(
        plan_label="Single_I125",
        modality="LDR",
        source_model_id="I125_OncoSeed6711",
        isotope="I-125",
        air_kerma_strength_u=0.5,
        prescription_dose_gy=145.0,
        number_of_fractions=1,
        channels=[
            CatheterChannel(
                channel_number=1,
                channel_length_mm=100.0,
                transfer_tube_length_mm=0.0,
                dwells=[
                    DwellPosition(
                        channel_number=1,
                        index=0,
                        position_mm=(0.0, 0.0, 0.0),
                        orientation_vec=(0.0, 0.0, 1.0),
                        dwell_time_s=7.386e6,
                    )
                ],
            )
        ],
    )
    # Grid containing near-axis voxel at (x=0.0001 mm, y=0, z=1.5 mm) where sin_th ~ 6e-5 > 1e-6 and r <= half_l!
    grid = compute_tg43_dose_grid(
        plan=plan,
        shape_zyx=(3, 3, 3),
        origin_mm=(-0.0001, 0.0, 1.5),
        spacing_mm=(0.0002, 1.0, 1.0),
        dose_rate_constant_cgy_h_u=0.965,
        active_length_mm=3.0,
        anisotropy_mode="2d",
    )
    assert np.all(np.isfinite(grid.dose_gy_zyx))
    assert float(np.max(grid.dose_gy_zyx)) < 5e5  # No 1/rho explosion!

    # Check log-linear g_L(r) at r = 8.5 cm between 7.0 cm and 10.0 cm on transverse axis (theta=90 deg)
    grid_far = compute_tg43_dose_grid(
        plan=plan,
        shape_zyx=(1, 1, 2),
        origin_mm=(10.0, 0.0, 0.0),  # 1.0 cm and 8.5 cm
        spacing_mm=(75.0, 1.0, 1.0),
        dose_rate_constant_cgy_h_u=0.965,
        active_length_mm=3.0,
        anisotropy_mode="1d_constant",
        anisotropy_constant=1.0,
    )
    d1 = float(grid_far.dose_gy_zyx[0, 0, 0])
    d85 = float(grid_far.dose_gy_zyx[0, 0, 1])
    # Exact TG-43U1 geometric factor ratio at r=8.5 cm vs r=1.0 cm for L=0.3 cm
    from topas_brachy.dosimetry import _load_source_tg43_2d_table, tg43_line_geometry_factor
    g1 = float(tg43_line_geometry_factor(np.array([1.0]), np.array([math.pi / 2.0]), 0.3)[0])
    g85 = float(tg43_line_geometry_factor(np.array([8.5]), np.array([math.pi / 2.0]), 0.3)[0])
    tbl = _load_source_tg43_2d_table("I125_OncoSeed6711")
    assert tbl is not None
    gl_r = np.asarray(tbl["gL_r_cm"], dtype=np.float64)
    gl_v = np.asarray(tbl["gL_values"], dtype=np.float64)
    gl_loglin = float(np.exp(np.interp(8.5, gl_r, np.log(gl_v))))
    gl_lin = float(np.interp(8.5, gl_r, gl_v))
    expected_ratio = (g85 * gl_loglin) / (g1 * 1.0)
    got_ratio = d85 / d1
    assert abs(got_ratio - expected_ratio) / expected_ratio < 1e-4  # exact log-linear TG-43U1 match
    assert abs(gl_lin - gl_loglin) / gl_loglin > 0.03  # confirms old linear interpolation had >3% error


def test_pcf_emits_referenced_dicom_patient_in_dicom_ct_mode() -> None:
    """dicom_ct mode MUST bind ReferencedDicomPatient="PatientCT" on DoseDmm and DoseDwm scorers."""
    ct, _, plan = create_synthetic_gyn_phantom_case(shape_zyx=(11, 11, 11), spacing_mm=(4.0, 4.0, 4.0))
    lib = SourceApplicatorLibrary()
    cfg = SimulationConfig(source_model_id=plan.source_model_id, scoring_mode="dual_tle", histories_total=1000)
    meta_ct = generate_plan_mbdca_pcf_with_metadata(
        plan, cfg, lib, phantom_mode="dicom_ct", dicom_ct_dir_rel="patient_ct_tags", ct_volume=ct
    )
    assert 's:Sc/DoseDmm/ReferencedDicomPatient     = "PatientCT"' in meta_ct.pcf_text
    assert 's:Sc/DoseDwm/ReferencedDicomPatient     = "PatientCT"' in meta_ct.pcf_text

    meta_w = generate_plan_mbdca_pcf_with_metadata(plan, cfg, lib, phantom_mode="water_cube")
    assert "ReferencedDicomPatient" not in meta_w.pcf_text


def test_safeguard3_logs_warning_and_records_metadata(caplog: pytest.LogCaptureFixture) -> None:
    """MT Analog with g4em-penelope auto-switch must log a warning and populate meta.safeguard_warnings."""
    _, _, plan = create_synthetic_gyn_phantom_case(shape_zyx=(11, 11, 11), spacing_mm=(4.0, 4.0, 4.0))
    lib = SourceApplicatorLibrary()
    cfg = SimulationConfig(
        source_model_id="Co60_BEBIG_Co0A86",
        scoring_mode="analog",
        physics_list="g4em-penelope",
        threads=4,
        histories_total=1000,
    )
    with caplog.at_level(logging.WARNING, logger="topas_brachy.pcf_generator"):
        meta = generate_plan_mbdca_pcf_with_metadata(plan, cfg, lib, phantom_mode="water_cube")
    assert meta.effective_physics_list == "g4em-livermore"
    assert len(meta.safeguard_warnings) == 1
    assert "Safeguard #3" in meta.safeguard_warnings[0]
    assert any("Safeguard #3" in rec.message for rec in caplog.records)


def test_4d_proximal_to_distal_ordering_and_clamped_entry_offset() -> None:
    """Proximal-to-distal stepping enters from proximal dwell[0] and exits cleanly back to entry_pos."""
    plan = BrachyPlan(
        plan_label="ProxToDist",
        modality="HDR",
        source_model_id="Ir192_TG186",
        isotope="Ir-192",
        air_kerma_strength_u=40700.0,
        prescription_dose_gy=7.0,
        number_of_fractions=4,
        applicator_id="TG186_ShieldedCylinder",
        channels=[
            CatheterChannel(
                channel_number=1,
                channel_length_mm=100.0,
                transfer_tube_length_mm=0.0,
                dwells=[
                    DwellPosition(1, 0, (0.0, 0.0, -10.0), (0.0, 0.0, 1.0), 10.0, relative_position_mm=10.0),
                    DwellPosition(1, 1, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, relative_position_mm=20.0),
                    DwellPosition(1, 2, (0.0, 0.0, 10.0), (0.0, 0.0, 1.0), 10.0, relative_position_mm=30.0),
                ],
            )
        ],
    )
    lib = SourceApplicatorLibrary()
    off = compute_safe_entry_offset_mm(plan, lib=lib)
    assert 2.0 <= off <= 45.0
    segs, summary = build_4d_delivery_timeline(plan, entry_offset_mm=off)
    assert segs[0].kind == "TRANSIT_IN"
    # Entry starts proximal of dwell[0] at z = -10 - off and moves to z = -10
    assert math.isclose(segs[0].pos_start_mm[2], -10.0 - off, abs_tol=1e-6)
    assert math.isclose(segs[0].pos_end_mm[2], -10.0, abs_tol=1e-6)
    # Exit returns along polyline back to entry_pos
    assert segs[-1].kind == "TRANSIT_OUT"
    assert math.isclose(segs[-1].pos_end_mm[2], -10.0 - off, abs_tol=1e-6)
    assert math.isclose(summary["total_time_s"], summary["total_dwell_time_s"] + summary["total_transit_time_s"], rel_tol=1e-9)


def test_rectal_gas_maps_to_air_and_calcification_overrides_prostate() -> None:
    """Rectal gas (HU=-700) maps to TG186_RectalAir (not Lung), and Calcification always wins over Prostate."""
    hu = np.full((3, 3, 3), 30.0, dtype=np.float64)
    hu[0, 0, 0] = -700.0  # Rectal gas pocket (was previously left as InflatedLung!)
    rect_m = np.zeros((3, 3, 3), dtype=bool)
    rect_m[0, 0, 0] = True
    rect_m[0, 0, 1] = True
    prost_m = np.zeros((3, 3, 3), dtype=bool)
    prost_m[1, :, :] = True
    calc_m = np.zeros((3, 3, 3), dtype=bool)
    calc_m[1, 1, 1] = True

    # Deliberately put Calcification BEFORE Prostate in dict order to verify deterministic priority!
    structs = {
        "Calcification": StructureMask("Calcification", "OAR", calc_m, material_override="TG186_Calcification_ICRU46"),
        "Prostate": StructureMask("Prostate", "CTV", prost_m, material_override="TG186_Prostate_WW86"),
        "Rectum": StructureMask("Rectum", "OAR", rect_m, material_override="TG186_Rectum_ICRP23"),
    }
    ids, table = map_hu_to_tg186_material_ids(hu, bins=DEFAULT_TG186_HU_TABLE, structures=structs)
    idx_to_mat = {i: tb.topas_material for i, tb in enumerate(table)}
    assert idx_to_mat[int(ids[0, 0, 0])] == "TG186_RectalAir"
    assert idx_to_mat[int(ids[0, 0, 1])] == "TG186_Rectum_ICRP23"
    assert idx_to_mat[int(ids[1, 1, 1])] == "TG186_Calcification_ICRU46"
    assert idx_to_mat[int(ids[1, 0, 0])] == "TG186_Prostate_WW86"


def test_rectal_gas_maps_to_air_even_without_material_override() -> None:
    """Rectal/bowel gas (HU <= -500) maps to TG186_RectalAir even when material_override is None."""
    hu = np.full((3, 3, 3), 30.0, dtype=np.float64)
    hu[0, 0, 0] = -700.0  # In default HU table -700 HU would map to InflatedLung
    rect_m = np.zeros((3, 3, 3), dtype=bool)
    rect_m[0, 0, 0] = True
    rect_m[0, 0, 1] = True
    structs = {"Rectum": StructureMask("Rectum", "OAR", rect_m, material_override=None)}
    ids, table = map_hu_to_tg186_material_ids(hu, bins=DEFAULT_TG186_HU_TABLE, structures=structs)
    idx_to_mat = {i: tb.topas_material for i, tb in enumerate(table)}
    assert idx_to_mat[int(ids[0, 0, 0])] == "TG186_RectalAir"
    assert idx_to_mat[int(ids[0, 0, 1])] == "TG186_SoftTissue"


def test_cross_platform_runner_command_builder() -> None:
    """OpenTOPASRunner bridges through wsl.exe on Windows and uses native bash directly on Linux/macOS."""
    assert OpenTOPASRunner is WSLOpenTOPASRunner
    r_win = OpenTOPASRunner(use_wsl=True)
    r_nix = OpenTOPASRunner(use_wsl=False)
    assert r_win._build_shell_cmd("echo hi", ["a"])[:4] == ["wsl", "--exec", "bash", "-lc"]
    assert r_nix._build_shell_cmd("echo hi", ["a"])[:2] == ["bash", "-lc"]


def test_benchmark_download_scripts_have_verification_and_cervical_hdr() -> None:
    """Verify public benchmark downloaders enforce SHA-256 checks and include Cervical HDR Zenodo 15720996."""
    repo_root = Path(__file__).resolve().parents[2]
    dl_dir = repo_root / "05_open_source_test_cases"
    main_dl = (dl_dir / "download_open_source_test_cases.py").read_text(encoding="utf-8")
    assert "SHA-256 mismatch" in main_dl
    assert "--update-manifest" in main_dl
    cerv_dl = dl_dir / "download_wgdcab_cervical_hdr.py"
    assert cerv_dl.exists()
    cerv_txt = cerv_dl.read_text(encoding="utf-8")
    assert "15720996" in cerv_txt and "Varian.rar" in cerv_txt
