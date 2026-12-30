"""v1.5.0 regression tests: Dale (1985) LDR radiobiology, long-segment clearance, GUI LDR ISA-ON, and CLI."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from pypdf import PdfReader

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

import topas_brachy  # noqa: E402
from topas_brachy.__main__ import main as cli_main  # noqa: E402
from topas_brachy.dicom_io import (  # noqa: E402
    create_synthetic_gyn_phantom_case,
    create_synthetic_prostate_ldr_phantom_case,
    write_ct_series,
    write_rtplan_brachy,
    write_rtstruct,
)
from topas_brachy.dosimetry import build_seed_core_exclusion_mask  # noqa: E402
from topas_brachy.gui.main_window import TopasBrachyMainWindow  # noqa: E402
from topas_brachy.models import DVHMetrics, DoseGrid, SimulationConfig  # noqa: E402
from topas_brachy.pcf_generator import (  # noqa: E402
    _segment_segment_distance_mm,
    compute_min_interseed_clearance_mm,
    generate_plan_mbdca_pcf_with_metadata,
)
from topas_brachy.radiobiology import (  # noqa: E402
    compute_bed,
    compute_ldr_permanent_bed,
    compute_ldr_permanent_eqd2,
    enrich_dvh_with_ldr_dale_eqd2,
)
from topas_brachy.source_library import SourceApplicatorLibrary  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_dale_1985_permanent_ldr_bed_eqd2_exact_and_asymptotic_limits() -> None:
    """Verify exact Dale (1985) permanent LDR BED/EQD2 and both analytical asymptotic limits."""
    # Exact hand check: I-125 D=145 Gy, T_1/2=59.40 d, alpha/beta=3.1 Gy, T_rep=1.5 h
    d_gy = 145.0
    t_half_d = 59.40
    ab = 3.1
    t_rep_h = 1.5
    lam = math.log(2.0) / (t_half_d * 24.0)
    mu = math.log(2.0) / t_rep_h
    exp_bed = d_gy * (1.0 + (lam / (mu + lam)) * d_gy / ab)
    exp_eqd2 = exp_bed / (1.0 + 2.0 / ab)

    got_bed = compute_ldr_permanent_bed(d_gy, t_half_d, ab, repair_half_time_h=t_rep_h)
    got_eqd2 = compute_ldr_permanent_eqd2(d_gy, t_half_d, ab, repair_half_time_h=t_rep_h)
    assert got_bed == pytest.approx(exp_bed, rel=1e-12)
    assert got_eqd2 == pytest.approx(exp_eqd2, rel=1e-12)
    # Pd-103 decays 3.5x faster than I-125 -> higher BED for identical physical dose!
    bed_pd = compute_ldr_permanent_bed(d_gy, 16.991, ab, repair_half_time_h=t_rep_h)
    assert bed_pd > got_bed

    # Asymptotic limit 1: T_1/2 -> 0 (lambda >> mu) reproduces exact acute single-fraction BED
    bed_acute_lim = compute_ldr_permanent_bed(10.0, 1e-10, 3.0, repair_half_time_h=1.5)
    assert bed_acute_lim == pytest.approx(compute_bed(10.0, 1, 3.0, g_factor=1.0), rel=1e-6)

    # Asymptotic limit 2: T_1/2 -> inf (lambda -> 0) converges to pure linear term D
    bed_slow_lim = compute_ldr_permanent_bed(145.0, 1e9, 3.1, repair_half_time_h=1.5)
    assert bed_slow_lim == pytest.approx(145.0, rel=1e-6)

    # Array input & enrich_dvh_with_ldr_dale_eqd2
    arr_bed = compute_ldr_permanent_bed(np.array([0.0, 145.0]), t_half_d, ab, t_rep_h)
    assert arr_bed.shape == (2,) and arr_bed[0] == 0.0 and arr_bed[1] == pytest.approx(exp_bed, rel=1e-12)

    m0 = DVHMetrics("Target", "CTV", 35.0, 180.0, 400.0, 130.0, 145.0, 175.0, 220.0, 240.0, 280.0, 95.0, 60.0, 25.0, 3.1)
    m_ldr = enrich_dvh_with_ldr_dale_eqd2(m0, half_life_days=t_half_d, repair_half_time_h=t_rep_h)
    assert m_ldr.brachy_bed_d90_gy == pytest.approx(exp_bed, rel=1e-12)
    assert m_ldr.total_eqd2_d90_gy == pytest.approx(exp_eqd2, rel=1e-12)
    assert m_ldr.ebrt_eqd2_gy == 0.0

    # Fail-closed validation guards
    with pytest.raises(ValueError):
        compute_ldr_permanent_bed(-1.0, t_half_d, ab)
    with pytest.raises(ValueError):
        compute_ldr_permanent_bed(100.0, 0.0, ab)
    with pytest.raises(ValueError):
        compute_ldr_permanent_bed(100.0, t_half_d, 0.0)
    with pytest.raises(ValueError):
        compute_ldr_permanent_bed(100.0, t_half_d, ab, repair_half_time_h=0.0)


def test_scale_invariant_long_parallel_segment_distance_accuracy() -> None:
    """Verify Round 13 Physics LOW-1 fix: long parallel segments (L = 10-50 mm) at large coords match to 1e-12 mm."""
    rng = np.random.default_rng(20261501)
    for seg_len in (8.0, 15.0, 30.0, 50.0):
        for _ in range(100):
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            # Construct exact perpendicular separation vector
            v = rng.normal(size=3)
            v -= np.dot(v, u) * u
            v /= np.linalg.norm(v)
            sep = float(rng.uniform(0.5, 12.0))
            base = rng.uniform(-800.0, 800.0, size=3)
            p0 = tuple((base - 0.5 * seg_len * u).tolist())
            p1 = tuple((base + 0.5 * seg_len * u).tolist())
            # Overlapping parallel segment shifted perpendicular by sep and axially by small offset
            ax_shift = float(rng.uniform(-0.4 * seg_len, 0.4 * seg_len))
            q0 = tuple((base + sep * v + (ax_shift - 0.5 * seg_len) * u).tolist())
            q1 = tuple((base + sep * v + (ax_shift + 0.5 * seg_len) * u).tolist())
            got = _segment_segment_distance_mm(p0, p1, q0, q1)
            assert got == pytest.approx(sep, abs=1e-11)


def test_synthetic_prostate_ldr_phantom_seed_mask_and_isa_pcf() -> None:
    """Verify synthetic 27-seed prostate LDR phantom, clearance metrics, seed-core mask, and ISA-ON PCF."""
    ct, structs, plan = create_synthetic_prostate_ldr_phantom_case()
    assert plan.modality == "LDR"
    assert len(plan.all_dwells) == 27
    assert "Target" in structs and "Calcification" in structs
    assert int(np.count_nonzero(structs["Calcification"].mask_zyx)) > 10

    clr = compute_min_interseed_clearance_mm(plan, outer_diameter_mm=0.80, capsule_half_length_mm=2.275)
    assert clr["n_seeds"] == 27
    assert clr["has_collision"] is False
    assert clr["min_center_dist_mm"] >= 6.0
    assert clr["min_surface_gap_mm"] > 1.0

    sc_mask = build_seed_core_exclusion_mask(ct.shape_zyx, ct.origin_mm, ct.spacing_mm, plan)
    assert sc_mask.shape == ct.shape_zyx
    assert 0 < int(np.count_nonzero(sc_mask)) < int(np.count_nonzero(structs["Target"].mask_zyx))

    lib = SourceApplicatorLibrary()
    cfg = SimulationConfig(
        source_model_id="I125_OncoSeed6711",
        applicator_id=None,
        scoring_mode="dual_tle",
        histories_total=27_000,
        interseed_attenuation=True,
    )
    meta = generate_plan_mbdca_pcf_with_metadata(plan, cfg, lib, phantom_mode="water_cube")
    assert meta.interseed_attenuation is True
    assert "Ge/Seed_000_SourceCapsule/Type" in meta.pcf_text
    assert "Ge/Seed_026_SourceCapsule/Type" in meta.pcf_text


def test_gui_prostate_ldr_isa_mode_dale1985_pcf_export_and_pdf(qapp: QApplication, tmp_path: Path) -> None:
    """Verify 5-tab PySide6 GUI end-to-end in Permanent Prostate LDR ISA-ON + Dale-1985 mode."""
    win = TopasBrachyMainWindow()
    assert f"v{topas_brachy.__version__}" in win.windowTitle()
    assert hasattr(win, "btn_load_synth_ldr")
    assert hasattr(win, "chk_ldr_isa")
    assert hasattr(win, "chk_mar_3d")
    assert hasattr(win, "btn_save_pcf")
    assert hasattr(win, "spn_ldr_trep")
    assert hasattr(win, "chk_exclude_seed_cores")

    win.load_synthetic_ldr_demo()
    assert win.plan is not None and win.plan.modality == "LDR"
    assert win.chk_ldr_isa.isEnabled() and win.chk_ldr_isa.isChecked()
    assert not win.chk_transit_4d.isEnabled() and not win.chk_transit_4d.isChecked()
    assert win.cmb_applicator.currentData() is None
    assert "Permanent LDR" in win.lbl_timeline.text()
    assert "Dale (1985)" in win.lbl_rb_model.text()
    assert "Ge/Seed_026_SourceCapsule/Type" in win.txt_pcf.toPlainText()
    assert win.tbl_eqd2.rowCount() >= 4

    # Export PCF directly for HPC/Linux workflows
    pcf_out = win.export_pcf(tmp_path / "prostate_ldr_isa.txt")
    assert pcf_out.exists() and "Ge/Seed_000_SourceCapsule/Type" in pcf_out.read_text(encoding="utf-8")

    # Export clean LDR Dale-1985 dossier PDF/CSV/RTDOSE
    out = win.export_dossier(tmp_path / "ldr_dossier")
    assert out["rtdose"].exists() and out["csv"].exists() and out["pdf"].exists()
    reader = PdfReader(str(out["pdf"]))
    assert reader.metadata is not None
    assert reader.metadata.get("/Author") == "Thanh Tai Duong"
    assert reader.metadata.get("/Creator") == "Thanh Tai Duong"
    assert reader.metadata.get("/Producer") == "Thanh Tai Duong"
    pdf_txt = "\n".join((p.extract_text() or "") for p in reader.pages)
    assert "Dale (1985)" in pdf_txt

    # Switch back to Synthetic GYN HDR -> controls re-enable HDR 4D transit & GEC-ESTRO cleanly
    win.load_synthetic_demo()
    assert win.plan.modality == "HDR"
    assert not win.chk_ldr_isa.isEnabled() and not win.chk_ldr_isa.isChecked()
    assert win.chk_transit_4d.isEnabled()
    assert "GEC-ESTRO" in win.lbl_rb_model.text()
    win.close()


def test_cli_catalog_verbose_inspect_plan_generate_pcf_and_tg43_eval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify full v1.5.0 production CLI subcommands end-to-end on both HDR and LDR DICOMs."""
    # 1. catalog --verbose
    assert cli_main(["catalog", "--verbose"]) == 0
    cat = json.loads(capsys.readouterr().out)
    assert cat["version"] == topas_brachy.__version__
    assert len(cat["sources"]) == 8 and len(cat["applicators"]) == 3

    # 2. Build Zero-PHI LDR DICOM case on disk & exercise inspect-plan, generate-pcf --isa, and tg43-eval
    ct, structs, plan = create_synthetic_prostate_ldr_phantom_case(shape_zyx=(21, 27, 27), spacing_mm=(3.0, 3.0, 3.0))
    ct_dir = tmp_path / "ct"
    write_ct_series(ct, ct_dir)
    rs_path = write_rtstruct(structs, ct, tmp_path / "RS.dcm")
    rp_path = write_rtplan_brachy(plan, tmp_path / "RP_LDR.dcm")

    assert cli_main(["inspect-plan", str(rp_path)]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["modality"] == "LDR"
    assert insp["n_dwells_or_seeds"] == 27
    assert insp["interseed_clearance"]["has_collision"] is False

    pcf_file = tmp_path / "cli_ldr_isa.txt"
    assert cli_main([
        "generate-pcf", str(rp_path), "--out", str(pcf_file),
        "--isa", "--histories", "27000", "--ct-dir", str(ct_dir),
    ]) == 0
    pcf_meta = json.loads(capsys.readouterr().out)
    assert pcf_meta["interseed_attenuation"] is True
    assert pcf_file.exists() and "Ge/Seed_026_SourceCapsule/Type" in pcf_file.read_text(encoding="utf-8")

    eval_dir = tmp_path / "tg43_eval_out"
    assert cli_main([
        "tg43-eval", "--ct-dir", str(ct_dir), "--rtstruct", str(rs_path),
        "--rtplan", str(rp_path), "--out-dir", str(eval_dir), "--exclude-seed-cores",
    ]) == 0
    ev = json.loads(capsys.readouterr().out)
    assert ev["radiobiology_model"] == "Dale_1985_LDR"
    assert ev["seed_cores_excluded"] is True
    assert (eval_dir / "tg43_2d_rtdose.dcm").exists()
    assert (eval_dir / "tg43_2d_dvh_summary.csv").exists()
    assert (eval_dir / "tg43_2d_eval.json").exists()
    assert len(ev["dvh_metrics"]) >= 4

    # 3. Also test inspect-plan on HDR RTPLAN
    _, _, hdr_plan = create_synthetic_gyn_phantom_case(shape_zyx=(21, 21, 21))
    rp_hdr = write_rtplan_brachy(hdr_plan, tmp_path / "RP_HDR.dcm")
    assert cli_main(["inspect-plan", str(rp_hdr)]) == 0
    insp_hdr = json.loads(capsys.readouterr().out)
    assert insp_hdr["modality"] == "HDR"
    assert "timeline_4d" in insp_hdr


def test_round14_structure_aware_tg186_materials_and_prostate_geometry(tmp_path: Path) -> None:
    """Verify PHYS HIGH-1 / SW HIGH-1: TG186_Materials.txt override names + dynamic TsDicomPatient tagging."""
    from topas_brachy.ct_materials import build_structure_aware_hu_table, write_material_tag_dicom

    ct, structs, plan = create_synthetic_prostate_ldr_phantom_case()
    # Exact TG186_Materials.txt names (not undefined prostate/calcification aliases)
    assert structs["Target"].material_override == "TG186_Prostate_WW86"
    assert structs["Rectum"].material_override == "TG186_Rectum_ICRP23"
    assert structs["Bladder"].material_override == "TG186_Bladder_ICRU46"
    assert structs["Calcification"].material_override == "TG186_Calcification_ICRU46"
    # Zero anatomical overlap between Urethra and Bladder
    assert int(np.count_nonzero(structs["Urethra"].mask_zyx & structs["Bladder"].mask_zyx)) == 0

    hu_bins = build_structure_aware_hu_table(structs)
    names = [b.topas_material for b in hu_bins]
    assert "TG186_Calcification_ICRU46" in names
    assert "TG186_Prostate_WW86" in names

    # Material tag DICOM slices actually emit the dynamic override material IDs!
    tag_files, tag_table = write_material_tag_dicom(ct, tmp_path / "tags", structures=structs)
    assert len(tag_files) == ct.shape_zyx[0]
    calc_idx = [b.topas_material for b in tag_table].index("TG186_Calcification_ICRU46")
    import pydicom
    stacked = np.stack([pydicom.dcmread(str(p)).pixel_array for p in tag_files], axis=0)
    assert int(np.count_nonzero(stacked == calc_idx)) == int(np.count_nonzero(structs["Calcification"].mask_zyx))

    # Generated dicom_ct PCF includes TG186_Calcification_ICRU46 in PatientCT ImagingToMaterialConverter!
    lib = SourceApplicatorLibrary()
    cfg = SimulationConfig(
        source_model_id="I125_OncoSeed6711",
        applicator_id=None,
        scoring_mode="dual_tle",
        histories_total=27_000,
        interseed_attenuation=True,
    )
    meta = generate_plan_mbdca_pcf_with_metadata(
        plan, cfg, lib, phantom_mode="dicom_ct", dicom_ct_dir_rel="patient_ct_tags", ct_volume=ct, hu_bins=tag_table
    )
    assert "TG186_Calcification_ICRU46" in meta.pcf_text
    assert "TG186_Prostate_WW86" in meta.pcf_text


def test_round14_exact_hemispherical_and_flat_capsule_clearance_and_submm_segments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify PHYS HIGH-2 & MED-2: coaxial I-125, coaxial/45-deg flat Pd-103 rims, sub-mm T-junctions & single-seed JSON."""
    from topas_brachy.models import BrachyPlan, CatheterChannel, DwellPosition
    from topas_brachy.pcf_generator import _capsule_surface_gap_mm

    # 1. Sub-mm perpendicular T-junction (L = 5e-4 mm, previously snapped sc -> 0.0 under eps=1e-12)
    d_sub = _segment_segment_distance_mm(
        (0.0, 0.0, 0.0), (5e-4, 0.0, 0.0), (2.5e-4, 1e-4, 0.0), (2.5e-4, 6e-4, 0.0)
    )
    assert d_sub == pytest.approx(1e-4, abs=1e-12)

    # 2. Hemispherical I-125 OncoSeed 6711 (OD=0.80, HL=2.275 => length 4.55 mm):
    # Coaxial at z=0 and z=4.60 mm => exact physical tip gap = 4.60 - 4.55 = +0.050 mm (NO false collision!)
    gap_i125_ok, _ = _capsule_surface_gap_mm(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 4.60), (0.0, 0.0, 1.0),
        outer_diameter_mm=0.80, capsule_half_length_mm=2.275, endcap_shape="hemispherical",
    )
    assert gap_i125_ok == pytest.approx(0.050, abs=1e-9)

    # Coaxial at z=4.54 mm => physical overlap (-0.010 mm < 0.02 mm tolerance -> collision)
    gap_i125_hit, _ = _capsule_surface_gap_mm(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 4.54), (0.0, 0.0, 1.0),
        outer_diameter_mm=0.80, capsule_half_length_mm=2.275, endcap_shape="hemispherical",
    )
    assert gap_i125_hit == pytest.approx(-0.010, abs=1e-9)

    # 3. Flat-ended Pd-103 TheraSeed 200 (OD=0.826, R=0.413, HL=2.250 => length 4.500 mm):
    # Coaxial at z=4.55 mm => exact physical gap = +0.050 mm
    gap_pd_coax, _ = _capsule_surface_gap_mm(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 4.55), (0.0, 0.0, 1.0),
        outer_diameter_mm=0.826, capsule_half_length_mm=2.250, endcap_shape="flat",
    )
    assert gap_pd_coax == pytest.approx(0.050, abs=1e-7)

    # 45-degree oblique flat-rim touch:
    # Seed 1 along Z at origin; top rim point at (+R, 0, +HL) = (0.413, 0, 2.250).
    # Seed 2 tilted 45 deg in XZ: u2 = (s, 0, s), radial inward normal w2 = (-s, 0, s), s = 1/sqrt(2).
    # Place Seed 2 so its bottom-left rim point c2 - HL*u2 + R*w2 coincides EXACTLY with (R, 0, HL):
    #   c2 = (R, 0, HL) + HL*u2 - R*w2.
    # Centerline distance is > 2*R, yet the flat circular rims physically touch (gap == 0.0)!
    s = 1.0 / math.sqrt(2.0)
    r_pd, hl_pd = 0.413, 2.250
    c2_touch = (r_pd + hl_pd * s + r_pd * s, 0.0, hl_pd + hl_pd * s - r_pd * s)
    gap_rim_touch, _ = _capsule_surface_gap_mm(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), c2_touch, (s, 0.0, s),
        outer_diameter_mm=0.826, capsule_half_length_mm=2.250, endcap_shape="flat",
    )
    gap_if_hemi, _ = _capsule_surface_gap_mm(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), c2_touch, (s, 0.0, s),
        outer_diameter_mm=0.826, capsule_half_length_mm=2.250, endcap_shape="hemispherical",
    )
    assert gap_rim_touch <= 1e-6  # Exact flat-rim contact caught!
    assert gap_if_hemi > 0.15  # Spherocylinder approximation would have missed this flat-rim touch!

    # Round 15 H1/L1 regression: tilted flat-ended Pd-103 facing end-face (ang=0.1 rad) & near-parallel (1e-3 rad)
    # Previously, float64 noise in _cylinder_support_point corrupted dual_lb > dist and missed collisions!
    ang = 0.1
    u_tilt = (math.sin(ang), 0.0, math.cos(ang))
    for z2, exp_gap in [(4.550, 0.020009), (4.540, 0.010009), (4.535, 0.005009), (4.525, 0.0)]:
        g_tilt, _ = _capsule_surface_gap_mm(
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, z2), u_tilt,
            outer_diameter_mm=0.826, capsule_half_length_mm=2.250, endcap_shape="flat",
        )
        assert g_tilt == pytest.approx(exp_gap, abs=1e-5)
    # Near-parallel side-by-side warm-start check (ang=1e-3 rad)
    ang_np = 1e-3
    g_np, _ = _capsule_surface_gap_mm(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.876, 0.0, 0.0), (math.sin(ang_np), 0.0, math.cos(ang_np)),
        outer_diameter_mm=0.826, capsule_half_length_mm=2.250, endcap_shape="flat",
    )
    assert g_np == pytest.approx(0.876 - 2.0 * r_pd - hl_pd * math.sin(ang_np), abs=1e-4)

    # 4. Single-seed plan returns None (RFC 8259 JSON null), never float("inf"), in both API and CLI
    single_plan = BrachyPlan(
        plan_label="ONE_SEED",
        modality="LDR",
        source_model_id="I125_OncoSeed6711",
        isotope="I-125",
        air_kerma_strength_u=0.58,
        prescription_dose_gy=145.0,
        number_of_fractions=1,
        channels=[
            CatheterChannel(
                channel_number=1,
                channel_length_mm=5.0,
                transfer_tube_length_mm=0.0,
                dwells=[DwellPosition(1, 0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0)],
            )
        ],
    )
    clr1 = compute_min_interseed_clearance_mm(single_plan, endcap_shape="hemispherical")
    assert clr1["n_seeds"] == 1
    assert clr1["min_center_dist_mm"] is None and clr1["min_surface_gap_mm"] is None
    json.dumps(clr1, allow_nan=False)  # Must not raise ValueError on Infinity!
    rp_one = write_rtplan_brachy(single_plan, tmp_path / "RP_ONE_SEED.dcm")
    assert cli_main(["inspect-plan", str(rp_one)]) == 0
    insp_one = json.loads(capsys.readouterr().out)
    assert insp_one["interseed_clearance"]["min_center_dist_mm"] is None


def test_round14_cli_fail_closed_guards_and_mar_persistence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify SW HIGH-4, MED-2, MED-4, LOW-4, PHYS MED-1/LOW-4: fail-closed CLI guards & MAR export."""
    # Dale-1985 negative/NaN EBRT fail-closed validation
    m0 = DVHMetrics("Target", "CTV", 35.0, 180.0, 400.0, 130.0, 145.0, 175.0, 220.0, 240.0, 280.0, 95.0, 60.0, 25.0, 3.1)
    with pytest.raises(ValueError):
        enrich_dvh_with_ldr_dale_eqd2(m0, half_life_days=59.40, ebrt_fractions=-1)
    with pytest.raises(ValueError):
        enrich_dvh_with_ldr_dale_eqd2(m0, half_life_days=59.40, ebrt_fractions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        enrich_dvh_with_ldr_dale_eqd2(m0, half_life_days=59.40, ebrt_dose_per_fx_gy=float("nan"))

    # Seed-core mask invalid spacing / NaN radius fail-closed validation
    ct, structs, plan = create_synthetic_prostate_ldr_phantom_case(shape_zyx=(19, 25, 25), spacing_mm=(3.0, 3.0, 3.0))
    with pytest.raises(ValueError):
        build_seed_core_exclusion_mask(ct.shape_zyx, ct.origin_mm, (0.0, 3.0, 3.0), plan)
    with pytest.raises(ValueError):
        build_seed_core_exclusion_mask(ct.shape_zyx, ct.origin_mm, ct.spacing_mm, plan, radius_xy_mm=float("nan"))

    ct_dir = tmp_path / "ct_ldr"
    write_ct_series(ct, ct_dir)
    rs_ldr = write_rtstruct(structs, ct, tmp_path / "RS_LDR.dcm")
    rp_ldr = write_rtplan_brachy(plan, tmp_path / "RP_LDR.dcm")

    # CLI fail-closed exit code 2 on conflicting flags & invalid params (no raw traceback!)
    assert cli_main(["generate-pcf", str(rp_ldr), "-o", str(tmp_path / "x.txt"), "--isa", "--applicator", "TG186_ShieldedCylinder"]) == 2
    assert "incompatible" in capsys.readouterr().err.lower()

    assert cli_main(["generate-pcf", str(rp_ldr), "-o", str(tmp_path / "x.txt"), "--isa", "--transit-4d"]) == 2
    assert "cannot be combined" in capsys.readouterr().err.lower()

    assert cli_main(["generate-pcf", str(rp_ldr), "-o", str(tmp_path / "x.txt"), "--phantom", "dicom_ct"]) == 2
    assert "--ct-dir" in capsys.readouterr().err

    assert cli_main(["generate-pcf", str(rp_ldr), "-o", str(tmp_path / "x.txt"), "--bins", "0"]) == 2
    assert "--bins" in capsys.readouterr().err

    assert cli_main(["generate-pcf", str(rp_ldr), "-o", str(tmp_path / "x.txt"), "--source", "Ir192_TG186"]) == 2
    assert "incompatible" in capsys.readouterr().err.lower()

    assert cli_main([
        "tg43-eval", "--ct-dir", str(ct_dir), "--rtstruct", str(rs_ldr), "--rtplan", str(rp_ldr),
        "-o", str(tmp_path / "bad_eval"), "--source", "Ir192_TG186",
    ]) == 2
    assert "incompatible" in capsys.readouterr().err.lower()

    # Round 15 LOW-2 regression: CLI prefix alias normalizes to canonical catalog ID
    assert cli_main([
        "tg43-eval", "--ct-dir", str(ct_dir), "--rtstruct", str(rs_ldr), "--rtplan", str(rp_ldr),
        "-o", str(tmp_path / "alias_eval"), "--source", "I125_OncoSeed671",
    ]) == 0
    ev_alias = json.loads(capsys.readouterr().out)
    assert ev_alias["source_model_id"] == "I125_OncoSeed6711"

    # CLI tg43-eval --apply-mar on GYN metal-streak phantom persists bone-preserving ct_mar/!
    ct_gyn, st_gyn, pl_gyn = create_synthetic_gyn_phantom_case(shape_zyx=(21, 21, 21), inject_metal_streaks=True)
    gyn_ct_dir = tmp_path / "ct_gyn"
    write_ct_series(ct_gyn, gyn_ct_dir)
    gyn_rs = write_rtstruct(st_gyn, ct_gyn, tmp_path / "RS_GYN.dcm")
    gyn_rp = write_rtplan_brachy(pl_gyn, tmp_path / "RP_GYN.dcm")
    mar_eval_dir = tmp_path / "gyn_eval_mar"
    assert cli_main([
        "tg43-eval", "--ct-dir", str(gyn_ct_dir), "--rtstruct", str(gyn_rs), "--rtplan", str(gyn_rp),
        "-o", str(mar_eval_dir), "--apply-mar",
    ]) == 0
    ev_gyn = json.loads(capsys.readouterr().out)
    assert ev_gyn["mar_applied"] is True
    assert ev_gyn["mar_affected_voxels"] > 0
    assert ev_gyn["mar_ct_dir"] is not None and Path(ev_gyn["mar_ct_dir"]).is_dir()
    assert len(list(Path(ev_gyn["mar_ct_dir"]).glob("CT_*.dcm"))) == ct_gyn.shape_zyx[0]


def test_round14_gui_cross_modality_guard_initial_state_and_ldr_pdf_parity(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify SW HIGH-1/2/3, MED-2/3, LOW-1/2/3: initial LDR controls, modality guard, PCF calc tags, LDR PDF."""
    win = TopasBrachyMainWindow()
    # Initial LDR controls disabled on clean startup
    assert not win.spn_ldr_trep.isEnabled()
    assert not win.chk_exclude_seed_cores.isEnabled()

    # Round 16 HIGH-1 regression: interactive Qt6 click() signal on btn_load_synth_ldr passes checked=False
    # and must NOT raise TypeError inside slot binding; also verify advise_physics_regime canonicalizes alias.
    import sys

    slot_errors: list[BaseException] = []
    old_hook = sys.excepthook
    sys.excepthook = lambda _t, exc, _tb: slot_errors.append(exc)
    try:
        win.btn_load_synth_ldr.click()
        qapp.processEvents()
    finally:
        sys.excepthook = old_hook
    assert not slot_errors, f"Unhandled Qt slot exception on btn_load_synth_ldr.click(): {slot_errors}"
    assert win.plan is not None and win.plan.modality == "LDR"
    assert not win.cmb_applicator.isEnabled()
    assert "TG186_Calcification_ICRU46" in win.txt_pcf.toPlainText()
    assert "I-125" in win.lbl_cpe_advice.text() and "MODALITY MISMATCH" not in win.lbl_cpe_advice.text()
    assert win.lib.advise_physics_regime("I125_OncoSeed671").source_model_id == "I125_OncoSeed6711"

    # Round 15 LOW-1 regression: switching LDR source to Pd-103 refreshes lbl_timeline isotope & clearance
    idx_pd = win.cmb_source.findData("Pd103_Theraseed200")
    assert idx_pd >= 0
    win.cmb_source.setCurrentIndex(idx_pd)
    assert "Pd-103" in win.lbl_timeline.text()

    # Switching cmb_source to an HDR source while LDR plan is loaded keeps LDR modality authoritative
    # and raises fail-closed ValueError in refresh_pcf_preview / compute_tg43_and_analysis!
    idx_ir = win.cmb_source.findData("Ir192_TG186")
    assert idx_ir >= 0
    win.cmb_source.setCurrentIndex(idx_ir)
    assert "MODALITY MISMATCH" in win.lbl_cpe_advice.text()
    assert "Dale (1985)" in win.lbl_rb_model.text()
    with pytest.raises(ValueError, match="incompatible"):
        win.refresh_pcf_preview()
    with pytest.raises(ValueError, match="incompatible"):
        win.compute_tg43_and_analysis()

    # Round 15 MEDIUM-1 regression: loading HDR synthetic demo clears MODALITY MISMATCH & refreshes CPE advice!
    win.load_synthetic_demo()
    assert "Ir-192" in win.lbl_cpe_advice.text() and "MODALITY MISMATCH" not in win.lbl_cpe_advice.text()

    # Reload LDR demo and verify LDR PDF title & axis label!
    win.load_synthetic_ldr_demo()
    out = win.export_dossier(tmp_path / "ldr_pdf_check")
    reader = PdfReader(str(out["pdf"]))
    assert "Dale (1985)" in str(reader.metadata.get("/Title", ""))
    pdf_txt = "\n".join((p.extract_text() or "") for p in reader.pages)
    assert "Total Permanent Implant Dose (Gy)" in pdf_txt

    # Verify _clear_derived_dose_state wipes stale Tab 4/5 outputs cleanly
    win._clear_derived_dose_state()
    assert win.dose_tg43 is None and win.dvh_rows == [] and win.tbl_eqd2.rowCount() == 0
    win.close()
