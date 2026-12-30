"""Unit tests for DICOM CT/RTSTRUCT/RTPLAN/RTDOSE roundtrip, LPS Euler transforms, Schneider HU, and MAR."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pydicom
import pytest

from topas_brachy.ct_materials import (
    DEFAULT_TG186_HU_TABLE,
    apply_brachy_mar,
    generate_topas_hu_material_block,
    map_hu_to_tg186_material_ids,
    schneider_hu_to_density,
    write_material_tag_dicom,
)
from topas_brachy.dicom_io import (
    create_synthetic_gyn_phantom_case,
    load_ct_series,
    load_rtdose,
    load_rtplan_brachy,
    load_rtstruct,
    write_ct_series,
    write_rtdose,
    write_rtplan_brachy,
    write_rtstruct,
)
from topas_brachy.dosimetry import compute_tg43_dose_grid
from topas_brachy.geometry_transform import (
    catheter_tangents_from_positions,
    topas_local_to_parent_matrix,
    unit_vector_to_topas_euler_deg,
)
from topas_brachy.models import BrachyPlan, CatheterChannel, DwellPosition, StructureMask
from topas_brachy.source_library import SourceApplicatorLibrary


@pytest.mark.parametrize(
    "vec",
    [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.3, -0.5, 0.8),
        (-0.7, 0.2, -0.6),
    ],
)
def test_topas_euler_rotation_roundtrip_matches_geant4_cpp(vec: tuple[float, float, float]) -> None:
    u_expected = np.array(vec, dtype=np.float64)
    u_expected /= np.linalg.norm(u_expected)

    rx, ry, rz = unit_vector_to_topas_euler_deg(vec)
    m_local_to_parent = topas_local_to_parent_matrix(rx, ry, rz)
    u_actual = m_local_to_parent @ np.array([0.0, 0.0, 1.0])
    assert np.allclose(u_actual, u_expected, atol=1e-12), f"Failed for {vec}: got {u_actual}"


def test_catheter_tangents_handle_distal_first_and_proximal_first_orders() -> None:
    # Distal-first (tip at Z=+20, rel_pos increases 0 -> 20)
    pts_dist = [(0.0, 0.0, 20.0), (0.0, 0.0, 10.0), (0.0, 0.0, 0.0)]
    for u in catheter_tangents_from_positions(pts_dist, [0.0, 10.0, 20.0]):
        assert np.allclose(u, (0.0, 0.0, 1.0), atol=1e-12)

    # Proximal-first TPS export (rel_pos decreases 20 -> 0 -> tip is still +Z!)
    pts_prox = [(0.0, 0.0, 0.0), (0.0, 0.0, 10.0), (0.0, 0.0, 20.0)]
    for u in catheter_tangents_from_positions(pts_prox, [20.0, 10.0, 0.0]):
        assert np.allclose(u, (0.0, 0.0, 1.0), atol=1e-12)


def test_tg186_hu_table_monotonic_and_material_tag_dicom(tmp_path: Path) -> None:
    # Verify strict HU & density monotonicity (fixes Round 1 Audit M4/MEDIUM-1)
    for a, b in zip(DEFAULT_TG186_HU_TABLE, DEFAULT_TG186_HU_TABLE[1:]):
        assert a.hu_max == b.hu_min
        assert a.density_g_cm3 < b.density_g_cm3

    # 0 HU water maps to WaterTG43; 25 HU soft tissue maps to TG186_SoftTissue
    ids, table = map_hu_to_tg186_material_ids(np.array([[[0.0, 25.0, 950.0, -980.0]]]))
    assert table[int(ids[0, 0, 0])].topas_material == "WaterTG43"
    assert table[int(ids[0, 0, 1])].topas_material == "TG186_SoftTissue"
    assert table[int(ids[0, 0, 2])].topas_material == "TG186_CorticalBone"
    assert table[int(ids[0, 0, 3])].topas_material == "TG186_RectalAir"

    # C++-exact TsImagingToMaterialByTagNumber keys
    blk = generate_topas_hu_material_block(table)
    assert "iv:Ge/PatientCT/MaterialTagNumbers" in blk
    assert "sv:Ge/PatientCT/MaterialNames" in blk
    assert "HounsfieldBins" not in blk

    ct, structures, _ = create_synthetic_gyn_phantom_case(shape_zyx=(15, 21, 21), spacing_mm=(6.0, 6.0, 6.0))
    written, _ = write_material_tag_dicom(ct, tmp_path / "ct_tags", structures=structures)
    assert len(written) == 15
    ds0 = pydicom.dcmread(str(written[0]))
    assert float(ds0.RescaleIntercept) == 0.0 and float(ds0.RescaleSlope) == 1.0


def test_synthetic_gyn_phantom_geometry_zero_pmma_overlap_and_lps_alignment() -> None:
    ct, structures, _ = create_synthetic_gyn_phantom_case(shape_zyx=(51, 51, 51), spacing_mm=(4.0, 4.0, 4.0))
    app = structures["Applicator"].mask_zyx
    hr_ctv = structures["HR-CTV"].mask_zyx
    sigmoid = structures["Sigmoid"].mask_zyx
    bladder = structures["Bladder"].mask_zyx
    rectum = structures["Rectum"].mask_zyx

    # CRITICAL-1 regression check: 0 voxels of HR-CTV or Sigmoid inside Applicator (R = 18 mm)
    assert int(np.count_nonzero(hr_ctv & app)) == 0
    assert int(np.count_nonzero(sigmoid & app)) == 0
    assert int(np.count_nonzero(hr_ctv)) > 200

    # Strict DICOM LPS check: Bladder anterior (-Y), HR-CTV strictly anterior (Y <= -2.0 mm), Rectum posterior (+Y)
    nz, ny, nx = ct.shape_zyx
    x0, y0, z0 = ct.origin_mm
    dx, dy, dz = ct.spacing_mm
    ys = y0 + np.arange(ny) * dy
    Y = np.broadcast_to(ys[None, :, None], ct.shape_zyx)
    assert float(np.max(Y[hr_ctv])) <= -2.0 + 1e-6
    assert float(np.mean(Y[bladder])) < -25.0
    assert float(np.mean(Y[rectum])) > 20.0


def test_all_three_gyn_applicator_phantoms_and_three_severity_mar_robustness(tmp_path: Path) -> None:
    """Verify 0 applicator overlap across all 3 public GYN applicators & >=95% MAR recall across 3 severities."""
    from topas_brachy.ct_materials import write_material_tag_dicom
    from topas_brachy.dicom_io import _parse_isotope_name

    # All 7 full isotope names in _parse_isotope_name (Round 3 LOW-5 coverage)
    expected_isos = {
        "Iridium-192": "Ir-192",
        "Cobalt 60": "Co-60",
        "Ytterbium169": "Yb-169",
        "Iodine-125": "I-125",
        "Palladium 103": "Pd-103",
        "Cesium-131": "Cs-131",
        "Selenium-75": "Se-75",
    }
    for raw_name, canonical in expected_isos.items():
        assert _parse_isotope_name(raw_name)[0] == canonical

    # All 3 public GYN applicators: 0% overlap with HR-CTV, Bladder, Rectum, Sigmoid
    for app_id, min_ch in [
        ("TG186_ShieldedCylinder", 1),
        ("GYN_Multichannel_VaginalCylinder", 3),
        ("GYN_TandemAndOvoids_Parametric", 3),
    ]:
        ct, sts, pl = create_synthetic_gyn_phantom_case(
            shape_zyx=(51, 51, 51), spacing_mm=(4.0, 4.0, 4.0), applicator_id=app_id
        )
        app_m = sts["Applicator"].mask_zyx
        assert len(pl.channels) == min_ch
        for rname in ("HR-CTV", "Bladder", "Rectum", "Sigmoid"):
            assert int(np.count_nonzero(sts[rname].mask_zyx & app_m)) == 0, f"{app_id} overlaps {rname}"
            assert int(np.count_nonzero(sts[rname].mask_zyx)) > 100

    # 3-severity MAR robustness stress test (mild, standard, severe)
    ct_clean, sts_c, _ = create_synthetic_gyn_phantom_case(
        shape_zyx=(51, 51, 51), spacing_mm=(4.0, 4.0, 4.0), inject_metal_streaks=False
    )
    bone_m = sts_c["PelvicBone"].mask_zyx
    gas_m = ct_clean.hu_zyx < -900.0
    for sev in ("mild", "standard", "severe"):
        ct_s, sts_s, _ = create_synthetic_gyn_phantom_case(
            shape_zyx=(51, 51, 51), spacing_mm=(4.0, 4.0, 4.0), inject_metal_streaks=True, streak_severity=sev
        )
        gt = np.abs(ct_s.hu_zyx - ct_clean.hu_zyx) > 10.0
        cleaned, art = apply_brachy_mar(ct_s, preserve_bone_mask=sts_s["PelvicBone"].mask_zyx)
        recall = np.count_nonzero(gt & art) / float(np.count_nonzero(gt))
        assert recall >= 0.95, f"MAR recall failed on severity={sev}: {recall*100:.1f}%"
        assert np.allclose(cleaned.hu_zyx[bone_m], ct_s.hu_zyx[bone_m], atol=1e-5)
        assert np.allclose(cleaned.hu_zyx[gas_m], ct_s.hu_zyx[gas_m], atol=1e-5)

    # Stale CT_TAG_*.dcm cleanup regression test (Round 3 LOW-5)
    tag_dir = tmp_path / "tags_clean"
    tag_dir.mkdir()
    stale_f = tag_dir / "CT_TAG_9999.dcm"
    stale_f.write_bytes(b"STALE")
    ct_small, _, _ = create_synthetic_gyn_phantom_case(shape_zyx=(5, 11, 11), spacing_mm=(4.0, 4.0, 4.0))
    write_material_tag_dicom(ct_small, tag_dir)
    assert not stale_f.exists(), "Stale CT_TAG_9999.dcm was not purged!"
    assert len(list(tag_dir.glob("CT_TAG_*.dcm"))) == 5


def test_schneider_hu_and_mar_reduces_streaks_without_corrupting_bone() -> None:
    ct_clean_ref, _, _ = create_synthetic_gyn_phantom_case(
        shape_zyx=(51, 51, 51), spacing_mm=(4.0, 4.0, 4.0), inject_metal_streaks=False
    )
    ct, structures, _ = create_synthetic_gyn_phantom_case(
        shape_zyx=(51, 51, 51), spacing_mm=(4.0, 4.0, 4.0), inject_metal_streaks=True
    )
    gt_streaks = np.abs(ct.hu_zyx - ct_clean_ref.hu_zyx) > 10.0
    assert int(np.count_nonzero(gt_streaks)) >= 100

    rho = schneider_hu_to_density(ct.hu_zyx)
    assert float(rho.min()) >= 0.001
    assert float(rho.max()) <= 3.0

    cleaned, art_mask = apply_brachy_mar(ct, preserve_bone_mask=structures["PelvicBone"].mask_zyx)
    assert cleaned.mar_applied
    assert int(np.count_nonzero(art_mask)) == cleaned.mar_affected_voxels

    # Round 2 CRITICAL-2 / MEDIUM-2 regression: >=95% recall on ALL injected bright & dark streaks,
    # zero cortical-bone corruption, and zero rectal gas (-980 HU) corruption!
    recall = np.count_nonzero(gt_streaks & art_mask) / float(np.count_nonzero(gt_streaks))
    assert recall >= 0.95, f"MAR streak recall too low: {recall*100:.1f}%"

    orig_dev = float(np.mean(np.abs(ct.hu_zyx[gt_streaks] - 25.0)))
    clean_dev = float(np.mean(np.abs(cleaned.hu_zyx[gt_streaks] - 25.0)))
    assert clean_dev < 0.15 * orig_dev

    bone_mask = structures["PelvicBone"].mask_zyx
    assert np.allclose(cleaned.hu_zyx[bone_mask], ct.hu_zyx[bone_mask], atol=1e-5)
    rectal_gas_mask = ct_clean_ref.hu_zyx < -900.0
    assert np.allclose(cleaned.hu_zyx[rectal_gas_mask], ct.hu_zyx[rectal_gas_mask], atol=1e-5)


def test_rtstruct_xor_hole_parity_preserves_hollow_cavity(tmp_path: Path) -> None:
    """Regression test for Round 1 Audit C4: hollow ROI must NOT fill inner hole solid!"""
    ct, _, _ = create_synthetic_gyn_phantom_case(shape_zyx=(15, 41, 41), spacing_mm=(3.0, 3.0, 4.0))
    nz, ny, nx = ct.shape_zyx
    x0, y0, z0 = ct.origin_mm
    dx, dy, dz = ct.spacing_mm
    Z, Y, X = np.meshgrid(z0 + np.arange(nz) * dz, y0 + np.arange(ny) * dy, x0 + np.arange(nx) * dx, indexing="ij")
    r_xy = np.sqrt(X * X + Y * Y)
    hole = (r_xy <= 14.0) & (np.abs(Z) <= 12.0)
    ring = (r_xy <= 30.0) & (~hole) & (np.abs(Z) <= 12.0)

    rs_path = write_rtstruct({"HollowRing": StructureMask("HollowRing", "CTV", ring)}, ct, tmp_path / "RS_hole.dcm")
    rs_rt = load_rtstruct(rs_path, ct)
    rt_mask = rs_rt["HollowRing"].mask_zyx

    # Inner cavity must stay completely hollow (0 overlap with center hole!)
    assert int(np.count_nonzero(rt_mask & (r_xy <= 10.0) & (np.abs(Z) <= 12.0))) == 0
    dice = 2.0 * np.count_nonzero(rt_mask & ring) / (np.count_nonzero(rt_mask) + np.count_nonzero(ring))
    assert dice >= 0.95, f"Hollow RTSTRUCT roundtrip Dice too low: {dice:.4f}"


def test_dicom_full_suite_all_catalog_sources_ldr_and_negative_rtdose_offsets(tmp_path: Path) -> None:
    ct, structures, plan = create_synthetic_gyn_phantom_case(shape_zyx=(19, 25, 25), spacing_mm=(6.0, 6.0, 6.0))
    dose = compute_tg43_dose_grid(plan, ct.shape_zyx, ct.origin_mm, ct.spacing_mm)

    ct_dir = tmp_path / "ct"
    write_ct_series(ct, ct_dir)
    ct_rt = load_ct_series(ct_dir)
    assert ct_rt.shape_zyx == ct.shape_zyx
    assert np.allclose(ct_rt.origin_mm, ct.origin_mm, atol=1e-2)

    # All catalog sources must roundtrip without 16-char SH SourceModelID truncation failure (Audit H4)
    lib = SourceApplicatorLibrary()
    for sid in lib.list_source_ids():
        info = lib.get_source_info(sid)
        plan.source_model_id = sid
        plan.isotope = str(info["isotope"])
        plan.channels[0].dwells[0].orientation_vec = (0.3333333333333333, -0.6666666666666666, 0.6666666666666666)
        rp_path = write_rtplan_brachy(plan, tmp_path / f"RP_{sid}.dcm", ct=ct)
        rp_rt = load_rtplan_brachy(rp_path)
        assert rp_rt.source_model_id == sid
        assert lib.get_source_info(rp_rt.source_model_id)["isotope"] == info["isotope"]
        assert np.allclose(rp_rt.channels[0].dwells[0].orientation_vec, plan.channels[0].dwells[0].orientation_vec, atol=1e-5)

    # LDR permanent seed plan roundtrip (Audit H5)
    ldr_plan = BrachyPlan(
        plan_label="PROSTATE_LDR_I125",
        modality="LDR",
        source_model_id="I125_Generic_LDR",
        isotope="I-125",
        air_kerma_strength_u=0.45,
        prescription_dose_gy=145.0,
        number_of_fractions=1,
        channels=[
            CatheterChannel(
                1, 150.0, 0.0,
                dwells=[
                    DwellPosition(1, 0, (10.0, 0.0, -5.0), (0.0, 0.0, 1.0), 0.0, 0.0),
                    DwellPosition(1, 1, (10.0, 0.0, 5.0), (0.0, 0.0, 1.0), 0.0, 10.0),
                ],
            )
        ],
    )
    rp_ldr = write_rtplan_brachy(ldr_plan, tmp_path / "RP_LDR.dcm", ct=ct)
    ldr_rt = load_rtplan_brachy(rp_ldr)
    assert ldr_rt.modality == "LDR" and ldr_rt.isotope == "I-125"
    assert len(ldr_rt.all_dwells) == 2
    assert ldr_rt.all_dwells[0].dwell_time_s > 7.0e6  # effective lifetime ~7.4e6 s for I-125

    # Round 2 MEDIUM-4 regression: double-roundtrip LDR plan must NOT N-fold dwell time!
    rp_ldr2 = write_rtplan_brachy(ldr_rt, tmp_path / "RP_LDR_2.dcm", ct=ct)
    ldr_rt2 = load_rtplan_brachy(rp_ldr2)
    assert math.isclose(ldr_rt2.all_dwells[0].dwell_time_s, ldr_rt.all_dwells[0].dwell_time_s, rel_tol=1e-6)
    assert math.isclose(ldr_rt2.total_dwell_time_s, ldr_rt.total_dwell_time_s, rel_tol=1e-6)

    # RTDOSE descending/negative GridFrameOffsetVector must sort ascending with dz > 0 (Audit H6)
    rd_path = write_rtdose(dose, tmp_path / "RD.dcm", ct=ct)
    ds = pydicom.dcmread(str(rd_path))
    nz = dose.shape_zyx[0]
    dz = dose.spacing_mm[2]
    z_top = dose.origin_mm[2] + (nz - 1) * dz
    ds.ImagePositionPatient = [f"{dose.origin_mm[0]:.4f}", f"{dose.origin_mm[1]:.4f}", f"{z_top:.4f}"]
    ds.GridFrameOffsetVector = [f"{-k * dz:.4f}" for k in range(nz)]
    flipped_arr = ds.pixel_array[::-1, :, :]
    ds.PixelData = flipped_arr.tobytes()
    rd_desc = tmp_path / "RD_desc.dcm"
    ds.save_as(str(rd_desc), enforce_file_format=True)

    rd_rt = load_rtdose(rd_desc)
    assert rd_rt.spacing_mm[2] > 0.0
    assert math.isclose(rd_rt.origin_mm[2], dose.origin_mm[2], abs_tol=1e-2)
    assert np.allclose(rd_rt.dose_gy_zyx, dose.dose_gy_zyx, rtol=1e-4, atol=1e-5)

    # Real-world WG-MBDCA & CLRP interoperability: SourceIsotopeName="TG-186" and empty Type-2 ChannelLength=None
    ds_rp = pydicom.dcmread(str(rp_ldr))
    ds_rp.SourceSequence[0].SourceIsotopeName = "TG-186"
    ds_rp.SourceSequence[0].SourceIsotopeHalfLife = "73.83"
    ds_rp.SourceSequence[0].SourceDescription = ""
    ds_rp.SourceSequence[0].SourceModelID = ""
    ds_rp.ApplicationSetupSequence[0].ChannelSequence[0].ChannelLength = None
    ds_rp.ApplicationSetupSequence[0].ChannelSequence[0].TransferTubeLength = None
    rp_interop = tmp_path / "RP_wgmbdca_type2_empty.dcm"
    ds_rp.save_as(str(rp_interop), enforce_file_format=True)
    interop_rt = load_rtplan_brachy(rp_interop)
    assert interop_rt.isotope == "Ir-192" and interop_rt.source_model_id == "Ir192_TG186"
    assert interop_rt.channels[0].channel_length_mm == 120.0
