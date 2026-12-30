"""Regression tests for v1.3 technical upgrades:
- Adaptive 3D Brachy-MAR (off-plane streak recovery, 0 FP, 0.0 HU bone/air drift)
- LDR paired-control-point deduplication, TG-186 isotope parsing & empty Type-2 tags
- Oblique DICOM RTDOSE IOP fail-closed default + opt-in trilinear axial LPS resampling
- Full LDR seed catalog (I-125 OncoSeed 6711, Pd-103 TheraSeed 200), pure nested mass-world PCFs & delta = 5 keV S_K cutoff
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import pytest

from topas_brachy.ct_materials import apply_brachy_mar
from topas_brachy.dicom_io import load_rtdose, load_rtplan_brachy
from topas_brachy.models import CTVolume
from topas_brachy.pcf_generator import generate_sk_calibration_pcf
from topas_brachy.source_library import SourceApplicatorLibrary


def test_adaptive_3d_mar_catches_offplane_streaks_with_zero_fp() -> None:
    shape = (21, 41, 41)
    spacing = (2.0, 2.0, 2.0)  # dx, dy, dz
    origin = (-40.0, -40.0, -20.0)
    hu = np.zeros(shape, dtype=np.float32)

    # Metal applicator centered at (x=0, y=0) spanning slices z=8..12 only
    hu[8:13, 19:22, 19:22] = 3200.0

    # Off-plane dark & bright streak artifacts on slices z=6,7,13,14 (no metal on-slice!)
    streak_mask = np.zeros(shape, dtype=bool)
    streak_mask[[6, 7, 13, 14], 18:23, 23:27] = True
    hu[[6, 7], 18:23, 23:27] = -340.0
    hu[[13, 14], 18:23, 23:27] = 560.0

    # Distant cortical bone (+1100 HU) and rectal air (-980 HU) that must stay 100% untouched
    bone_mask = np.zeros(shape, dtype=bool)
    bone_mask[:, 3:7, 3:7] = True
    hu[bone_mask] = 1100.0

    air_mask = np.zeros(shape, dtype=bool)
    air_mask[:, 34:38, 34:38] = True
    hu[air_mask] = -980.0

    ct = CTVolume(hu_zyx=hu, spacing_mm=spacing, origin_mm=origin)

    # 3D Adaptive MAR catches 100% of off-plane streaks with 0 FP and 0.0 HU bone/air drift
    ct3d, mask3d = apply_brachy_mar(ct, streak_radius_mm=20.0, use_3d_proximity=True)
    tp_3d = int(np.count_nonzero(mask3d & streak_mask))
    fp_3d = int(np.count_nonzero(mask3d & (~streak_mask)))
    assert tp_3d == int(np.count_nonzero(streak_mask))
    assert fp_3d == 0
    assert float(np.max(np.abs(ct3d.hu_zyx[bone_mask] - 1100.0))) == 0.0
    assert float(np.max(np.abs(ct3d.hu_zyx[air_mask] - (-980.0)))) == 0.0

    # Legacy 2D per-slice mode misses off-plane slices where no metal sits in-plane
    _, mask2d = apply_brachy_mar(ct, streak_radius_mm=20.0, use_3d_proximity=False)
    assert int(np.count_nonzero(mask2d & streak_mask)) == 0


def _make_minimal_rtplan(
    out_path: Path,
    *,
    isotope_name: str,
    half_life_days: float,
    source_movement_type: str,
    channel_coords: list[list[tuple[float, float, float]]],
    empty_channel_length: bool = False,
) -> Path:
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.5"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(out_path), {}, file_meta=fm, preamble=b"\0" * 128)
    ds.SOPClassUID = fm.MediaStorageSOPClassUID
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = "RTPLAN"
    ds.RTPlanLabel = "SYNTH_TEST"
    ds.BrachyTreatmentType = "LDR" if source_movement_type == "FIXED" else "HDR"

    src = Dataset()
    src.SourceNumber = 1
    src.SourceType = "LINE"
    src.SourceIsotopeName = isotope_name
    src.SourceIsotopeHalfLife = half_life_days
    src.ReferenceAirKermaRate = 1.0 if source_movement_type == "FIXED" else 40700.0
    src.SourceStrengthReferenceDate = "20260101"
    src.SourceStrengthReferenceTime = "000000"
    src.SourceModelID = "I125_OncoSeed671" if source_movement_type == "FIXED" else "Ir192_TG186"
    ds.SourceSequence = Sequence([src])

    app = Dataset()
    app.ApplicationSetupNumber = 1
    channels = []
    for ch_idx, pts in enumerate(channel_coords, start=1):
        ch = Dataset()
        ch.ChannelNumber = ch_idx
        ch.ChannelLength = "" if empty_channel_length else 200.0
        ch.ChannelTotalTime = 100.0
        ch.SourceMovementType = source_movement_type
        ch.NumberOfControlPoints = len(pts)
        ch.FinalCumulativeTimeWeight = 1.0
        ch.ReferencedSourceNumber = 1
        cps = []
        for cp_i, (x, y, z) in enumerate(pts):
            cp = Dataset()
            cp.ControlPointIndex = cp_i
            cp.ControlPointRelativePosition = 0.0 if source_movement_type == "FIXED" else float(cp_i * 5.0)
            cp.ControlPoint3DPosition = [float(x), float(y), float(z)]
            cp.CumulativeTimeWeight = 0.0 if cp_i == 0 else float(cp_i) / max(len(pts) - 1, 1)
            cps.append(cp)
        ch.BrachyControlPointSequence = Sequence(cps)
        channels.append(ch)
    app.ChannelSequence = Sequence(channels)
    ds.ApplicationSetupSequence = Sequence([app])
    ds.save_as(str(out_path), enforce_file_format=True)
    return out_path


def test_ldr_paired_cp_deduplication_and_tg186_empty_tags(tmp_path: Path) -> None:
    # 3 LDR FIXED channels with paired identical-coord CPs (0.05 mm apart) + empty Type-2 ChannelLength
    p_ldr = _make_minimal_rtplan(
        tmp_path / "RP_LDR.dcm",
        isotope_name="I-125",
        half_life_days=59.4,
        source_movement_type="FIXED",
        channel_coords=[
            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.04)],
            [(10.0, 0.0, 0.0), (10.0, 0.0, 0.02)],
            [(0.0, 10.0, 0.0), (0.0, 10.0, 0.00)],
        ],
        empty_channel_length=True,
    )
    plan_ldr = load_rtplan_brachy(p_ldr)
    assert plan_ldr.isotope == "I-125"
    assert len(plan_ldr.channels) == 3
    assert len(plan_ldr.all_dwells) == 3  # exact 3 seeds, NOT 6!
    assert all(ch.channel_length_mm == 120.0 for ch in plan_ldr.channels)

    # WG-MBDCA SourceIsotopeName="TG-186" with Ir-192 half-life (73.83 d)
    p_tg186 = _make_minimal_rtplan(
        tmp_path / "RP_TG186.dcm",
        isotope_name="TG-186",
        half_life_days=73.83,
        source_movement_type="STEPWISE",
        channel_coords=[[(0.0, 0.0, 0.0), (0.0, 0.0, 5.0)]],
    )
    plan_tg186 = load_rtplan_brachy(p_tg186)
    assert plan_tg186.isotope == "Ir-192"
    assert len(plan_tg186.all_dwells) == 1


def test_oblique_rtdose_fail_closed_and_optin_resample(tmp_path: Path) -> None:
    theta = math.radians(25.0)
    c, s = math.cos(theta), math.sin(theta)
    row_dir = np.array([1.0, 0.0, 0.0])
    col_dir = np.array([0.0, c, s])
    slice_dir = np.cross(row_dir, col_dir)

    nz, ny, nx = 25, 25, 25
    dx, dy, dz = 2.0, 2.0, 2.0
    ipp = np.array([-24.0, -24.0 * c + 24.0 * s, -24.0 * s - 24.0 * c])
    target_lps = np.array([6.0, -4.0, 8.0])

    # Build analytical 3D Gaussian on oblique grid
    dose = np.zeros((nz, ny, nx), dtype=np.float64)
    sigma = 7.5
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                p = ipp + ix * dx * row_dir + iy * dy * col_dir + iz * dz * slice_dir
                dose[iz, iy, ix] = 10.0 * math.exp(-0.5 * float(np.sum((p - target_lps) ** 2)) / (sigma ** 2))

    out_dcm = tmp_path / "RD_oblique.dcm"
    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(out_dcm), {}, file_meta=fm, preamble=b"\0" * 128)
    ds.SOPClassUID = fm.MediaStorageSOPClassUID
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.Modality = "RTDOSE"
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0
    ds.Rows = ny
    ds.Columns = nx
    ds.NumberOfFrames = nz
    ds.PixelSpacing = [dy, dx]
    ds.ImagePositionPatient = [float(v) for v in ipp]
    ds.ImageOrientationPatient = [float(v) for v in np.concatenate([row_dir, col_dir])]
    ds.GridFrameOffsetVector = [float(iz * dz) for iz in range(nz)]
    scaling = float(dose.max()) / 1e6
    ds.DoseGridScaling = scaling
    ds.PixelData = np.round(dose / scaling).astype(np.uint32).tobytes()
    ds.save_as(str(out_dcm), enforce_file_format=True)

    # 1. Fail-closed default MUST reject oblique IOP
    with pytest.raises(ValueError, match="non-axial/non-LPS ImageOrientationPatient"):
        load_rtdose(out_dcm)

    # 2. Opt-in resampling produces canonical axial LPS grid with sub-0.15 mm COM accuracy
    rd = load_rtdose(out_dcm, allow_oblique_resample=True)
    assert all(s > 0.0 for s in rd.spacing_mm)
    x0, y0, z0 = rd.origin_mm
    rdx, rdy, rdz = rd.spacing_mm
    rnz, rny, rnx = rd.shape_zyx
    zz, yy, xx = np.meshgrid(
        z0 + np.arange(rnz) * rdz,
        y0 + np.arange(rny) * rdy,
        x0 + np.arange(rnx) * rdx,
        indexing="ij",
    )
    w = np.where(rd.dose_gy_zyx > 5.0, rd.dose_gy_zyx, 0.0)
    com = np.array([np.sum(w * xx), np.sum(w * yy), np.sum(w * zz)]) / np.sum(w)
    assert float(np.linalg.norm(com - target_lps)) < 0.15
    assert abs(float(rd.dose_gy_zyx.max()) - 10.0) / 10.0 < 0.03


def test_ldr_catalog_nested_mass_world_and_5kev_sk_cutoff() -> None:
    lib = SourceApplicatorLibrary()
    src_ids = lib.list_source_ids()
    assert len(src_ids) >= 8
    for ldr_id in ("I125_OncoSeed6711", "Pd103_Theraseed200"):
        assert ldr_id in src_ids
        pcf_txt = lib.get_source_pcf_path(ldr_id).read_text(encoding="utf-8")
        assert 's:Ge/SourceCapsule/Type   = "Group"' in pcf_txt
        active_lines = [ln for ln in pcf_txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        assert not any("IsParallel" in ln for ln in active_lines)
        assert "SPDX-License-Identifier: MIT" in pcf_txt

        sk_pcf = generate_sk_calibration_pcf(ldr_id, lib=lib, histories=1000)
        assert "OnlyIncludeIfIncidentParticleKEAbove = 5.0 keV" in sk_pcf
        assert 's:Ge/SKRing/Type       = "TsSphere"' in sk_pcf
        assert "d:Ge/SKRing/STheta     = 82.4 deg" in sk_pcf

    sk_hdr = generate_sk_calibration_pcf("Ir192_TG186", lib=lib, histories=1000)
    assert "OnlyIncludeIfIncidentParticleKEAbove = 10.0 keV" in sk_hdr
    assert 's:Ge/SKRing/Type       = "TsCylinder"' in sk_hdr


def test_opentopas_tsbox_offcenter_rtdose_origin_correction(tmp_path: Path) -> None:
    """Verify load_rtdose corrects OpenTOPAS 4.0 TsBox WriteToDicom omitted TransX/Y/Z header safely."""
    from topas_brachy.dicom_io import write_rtdose
    from topas_brachy.models import DoseGrid

    # Simulate an OpenTOPAS 4.0 TsBox DICOM export centered at ~(0, 0, 0) with 0.04 mm DS rounding
    raw = DoseGrid(
        dose_gy_zyx=np.ones((11, 11, 11), dtype=np.float32) * 5.0,
        origin_mm=(-10.04, -9.97, -10.03),
        spacing_mm=(2.0, 2.0, 2.0),
    )
    p_topas = tmp_path / "Dose_Dmm_TOPAS.dcm"
    write_rtdose(raw, p_topas)
    # Tag Manufacturer = TOPAS as emitted by real OpenTOPAS 4.0 TsVBinnedScorer::WriteToDicom()
    ds = pydicom.dcmread(str(p_topas))
    ds.Manufacturer = "TOPAS"
    ds.ManufacturerModelName = "TOPAS 4.0"
    ds.save_as(str(p_topas), enforce_file_format=True)

    # Without expected_grid_center_mm, origin stays unchanged
    rd_raw = load_rtdose(p_topas)
    assert np.allclose(rd_raw.origin_mm, (-10.04, -9.97, -10.03), atol=1e-3)

    # With expected_grid_center_mm=(-46.0, -193.0, -12.5), origin shifts to exact World LPS center (-46, -193, -12.5)
    rd_corr = load_rtdose(p_topas, expected_grid_center_mm=(-46.0, -193.0, -12.5))
    assert np.allclose(rd_corr.origin_mm, (-56.0, -203.0, -22.5), atol=1e-3)

    # Non-TOPAS TPS RTDOSE legitimately centered at (0, 0, 0) MUST NOT be shifted when require_topas_manufacturer=True!
    p_tps = tmp_path / "Dose_TPS_Origin.dcm"
    write_rtdose(raw, p_tps)
    ds_tps = pydicom.dcmread(str(p_tps))
    ds_tps.Manufacturer = "Varian Medical Systems"
    ds_tps.ManufacturerModelName = "BrachyVision"
    ds_tps.save_as(str(p_tps), enforce_file_format=True)
    rd_tps = load_rtdose(p_tps, expected_grid_center_mm=(-46.0, -193.0, -12.5))
    assert np.allclose(rd_tps.origin_mm, (-10.04, -9.97, -10.03), atol=1e-3)

    # Already-shifted TOPAS RTDOSE MUST NOT double-shift
    p2 = tmp_path / "Dose_AlreadyShifted.dcm"
    write_rtdose(rd_corr, p2)
    ds2 = pydicom.dcmread(str(p2))
    ds2.Manufacturer = "TOPAS"
    ds2.save_as(str(p2), enforce_file_format=True)
    rd_no_double = load_rtdose(p2, expected_grid_center_mm=(-46.0, -193.0, -12.5))
    assert np.allclose(rd_no_double.origin_mm, (-56.0, -203.0, -22.5), atol=1e-3)


def test_round1_audit_hardening_hdr_type2_tags_mar_bounds_iop_and_sk_cache(tmp_path: Path) -> None:
    """Regression tests for Round 1 Audit findings (H2, M2, M3, L1, L2)."""
    from topas_brachy.dicom_io import _parse_isotope_name, _resample_oblique_volume_to_axial_lps
    from topas_brachy.runner import SKCalibrationCache

    # M2: half-life overrides generic "TG-186" label (e.g., Co-60 TG-186)
    assert _parse_isotope_name("TG-186", half_life_days=1925.28)[0] == "Co-60"
    assert _parse_isotope_name("TG-186", half_life_days=None)[0] == "Ir-192"
    assert _parse_isotope_name("I-125") == ("I-125", "I125_OncoSeed6711")
    assert _parse_isotope_name("Pd-103") == ("Pd-103", "Pd103_Theraseed200")

    # H2: HDR stepwise RTPLAN with empty/None Type-2 & Type-2C tags parses cleanly
    p_hdr = _make_minimal_rtplan(
        tmp_path / "RP_HDR_empty_type2.dcm",
        isotope_name="Ir-192",
        half_life_days=73.83,
        source_movement_type="STEPWISE",
        channel_coords=[[(0.0, 0.0, 0.0), (0.0, 0.0, 5.0)]],
    )
    ds = pydicom.dcmread(str(p_hdr))
    ds.SourceSequence[0].SourceDescription = None
    ch0 = ds.ApplicationSetupSequence[0].ChannelSequence[0]
    ch0.FinalCumulativeTimeWeight = ""
    ch0.BrachyControlPointSequence[0].ControlPointOrientation = None
    ch0.BrachyControlPointSequence[1].ControlPointOrientation = None
    ds.save_as(str(p_hdr), enforce_file_format=True)
    plan_hdr = load_rtplan_brachy(p_hdr)
    assert plan_hdr.isotope == "Ir-192" and len(plan_hdr.all_dwells) == 1

    # M3: Degenerate/non-orthogonal IOP raises ValueError; 90-deg coronal preserves finest axis spacing
    arr = np.zeros((4, 8, 8), dtype=np.float64)
    with pytest.raises(ValueError, match="Degenerate"):
        _resample_oblique_volume_to_axial_lps(arr, (0, 0, 0), 1.0, 1.0, 4.0, np.array([0, 0, 0, 0, 1, 0], float))
    with pytest.raises(ValueError, match="Non-orthogonal"):
        _resample_oblique_volume_to_axial_lps(arr, (0, 0, 0), 1.0, 1.0, 4.0, np.array([1, 0, 0, 0.5, 0.866, 0], float))
    _, _, sp_cor = _resample_oblique_volume_to_axial_lps(arr, (0, 0, 0), 1.0, 1.0, 4.0, np.array([1, 0, 0, 0, 0, 1], float))
    assert sp_cor == (1.0, 4.0, 1.0)  # Z axis (mapped from 1 mm col_cos) is NOT aliased to 4.0 mm!

    # L1: apply_brachy_mar rejects negative streak_radius_mm & NaN spacing
    ct_ok = CTVolume(hu_zyx=np.zeros((5, 5, 5), dtype=np.float32), spacing_mm=(2.0, 2.0, 2.0), origin_mm=(0, 0, 0))
    with pytest.raises(ValueError, match="streak_radius_mm"):
        apply_brachy_mar(ct_ok, streak_radius_mm=-5.0)
    ct_nan = CTVolume(hu_zyx=np.zeros((5, 5, 5), dtype=np.float32), spacing_mm=(float("nan"), 2.0, 2.0), origin_mm=(0, 0, 0))
    with pytest.raises(ValueError, match="finite"):
        apply_brachy_mar(ct_nan)

    # L2: SKCalibrationCache hashes resolved canonical ID (16-char DICOM SH alias == full ID) and separates LDR schema
    lib = SourceApplicatorLibrary()
    cache = SKCalibrationCache(cache_file=tmp_path / "sk_cache.json")
    k_full = cache.make_key(lib, "I125_OncoSeed6711", "g4em-penelope", 1000, 42)
    k_short = cache.make_key(lib, "I125_OncoSeed671", "g4em-penelope", 1000, 42)
    assert k_full == k_short
    assert "d:Ph/Default/CutForGamma = 0.0050 mm" in generate_sk_calibration_pcf("I125_OncoSeed6711", lib=lib, histories=1000)

    # R2-M1/L1/L2/L3: Public load_rtdose rejects degenerate/collinear multi-frame IOP without RuntimeWarning,
    # handles empty single-frame SliceThickness, handles small off-center shift, and parse_sk_air_kerma_csv checks radius
    from topas_brachy.dicom_io import write_rtdose
    from topas_brachy.models import DoseGrid
    from topas_brachy.runner import parse_sk_air_kerma_csv

    p_deg = tmp_path / "RD_degenerate_iop.dcm"
    write_rtdose(DoseGrid(np.ones((4, 4, 4), dtype=np.float32), (0.0, 0.0, 0.0), (2.0, 2.0, 2.0)), p_deg)
    ds_deg = pydicom.dcmread(str(p_deg))
    ds_deg.ImageOrientationPatient = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds_deg.save_as(str(p_deg), enforce_file_format=True)
    with pytest.raises(ValueError, match="Degenerate"):
        load_rtdose(p_deg, allow_oblique_resample=True)

    ds_deg.ImageOrientationPatient = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    ds_deg.save_as(str(p_deg), enforce_file_format=True)
    with pytest.raises(ValueError, match="Non-orthogonal|Collinear"):
        load_rtdose(p_deg, allow_oblique_resample=True)

    p_sf = tmp_path / "RD_single_frame_empty_st.dcm"
    write_rtdose(DoseGrid(np.ones((1, 4, 4), dtype=np.float32), (-3.0, -3.0, 0.0), (2.0, 2.0, 2.0)), p_sf)
    ds_sf = pydicom.dcmread(str(p_sf))
    ds_sf.Manufacturer = "TOPAS"
    ds_sf.SliceThickness = ""
    ds_sf.save_as(str(p_sf), enforce_file_format=True)
    rd_sf = load_rtdose(p_sf, expected_grid_center_mm=(0.2, 0.0, 0.0))
    assert rd_sf.spacing_mm[2] == pytest.approx(2.0)
    assert rd_sf.origin_mm[0] + 0.5 * (rd_sf.shape_zyx[2] - 1) * rd_sf.spacing_mm[0] == pytest.approx(0.2, abs=1e-4)

    sk_csv = tmp_path / "sk_test.csv"
    sk_csv.write_text("# header\n1.0e-17, 1.0e-19\n", encoding="utf-8")
    sk_50, _ = parse_sk_air_kerma_csv(sk_csv, n_histories=100, scoring_radius_cm=50.0)
    assert sk_50 == pytest.approx(1.0e-17 * 2500.0)
    with pytest.raises(ValueError, match="scoring_radius_cm"):
        parse_sk_air_kerma_csv(sk_csv, n_histories=100, scoring_radius_cm=-1.0)
    with pytest.raises(ValueError, match="scoring_radius_cm"):
        parse_sk_air_kerma_csv(sk_csv, n_histories=100, scoring_radius_cm=float("nan"))
