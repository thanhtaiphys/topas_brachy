"""Unit & regression tests for topas_brachy v1.4.0 multi-seed LDR Interseed Attenuation (ISA),
WG-DCAB Prostate LDR ICRU-46/WW-86/ICRP-23 tissues, and zero-weight LDR RTPLAN CP filtering.

# SPDX-License-Identifier: MIT
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import pytest

import topas_brachy
from topas_brachy.dicom_io import load_rtplan_brachy
from topas_brachy.models import BrachyPlan, CatheterChannel, DwellPosition, SimulationConfig
from topas_brachy.pcf_generator import generate_plan_mbdca_pcf_with_metadata
from topas_brachy.source_library import SourceApplicatorLibrary


def _make_wgdcab_style_4cp_ldr_rtplan(path: Path, n_seeds: int = 5) -> Path:
    """Create a WG-DCAB/Oncentra-style LDR RTPLAN where each FIXED channel has 2 active CPs + 2 zero-weight dummy CPs."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.5"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "RTPLAN"
    ds.BrachyTreatmentType = "LDR"
    ds.RTPlanLabel = "WGDCAB_4CP_LDR"

    src = Dataset()
    src.SourceNumber = 1
    src.SourceIsotopeName = "I-125"
    src.SourceIsotopeHalfLife = 59.407
    src.ReferenceAirKermaRate = 0.5566
    ds.SourceSequence = Sequence([src])

    app = Dataset()
    app.ApplicationSetupNumber = 1
    channels = []
    for k in range(n_seeds):
        ch = Dataset()
        ch.ChannelNumber = k + 1
        ch.ReferencedSourceNumber = 1
        ch.SourceMovementType = "FIXED"
        ch.ChannelTotalTime = 7404142.0
        ch.FinalCumulativeTimeWeight = 100.0
        pos_active = [float(k * 10.0), 100.0, -740.0]
        pos_dummy = [float(k * 10.0), 100.0, -739.0]  # 1 mm away, zero-weight dummy!
        cps = []
        for idx_cp, (pos, w) in enumerate([(pos_active, 0.0), (pos_active, 100.0), (pos_dummy, 0.0), (pos_dummy, 0.0)]):
            cp = Dataset()
            cp.ControlPointIndex = idx_cp
            cp.ControlPoint3DPosition = pos
            cp.ControlPointRelativePosition = 0.0
            cp.CumulativeTimeWeight = w
            cps.append(cp)
        ch.BrachyControlPointSequence = Sequence(cps)
        channels.append(ch)
    app.ChannelSequence = Sequence(channels)
    ds.ApplicationSetupSequence = Sequence([app])
    ds.save_as(str(path), enforce_file_format=True)
    return path


def test_tg186_materials_all_29_sum_to_unity_including_prostate_ldr_tissues() -> None:
    lib = SourceApplicatorLibrary()
    mat_txt = (lib.lib_root / "materials" / "TG186_Materials.txt").read_text(encoding="utf-8")
    comps = {}
    fracs = {}
    for ln in mat_txt.splitlines():
        s = ln.strip()
        m_c = re.match(r"^sv:Ma/([A-Za-z0-9_]+)/Components\s*=\s*(\d+)\s+(.+)$", s)
        if m_c:
            comps[m_c.group(1)] = int(m_c.group(2))
        m_f = re.match(r"^uv:Ma/([A-Za-z0-9_]+)/Fractions\s*=\s*(\d+)\s+(.+)$", s)
        if m_f:
            vals = [float(x) for x in m_f.group(3).split()]
            assert len(vals) == int(m_f.group(2)), f"Count mismatch for {m_f.group(1)}"
            fracs[m_f.group(1)] = sum(vals)

    assert len(fracs) == 29
    for req in (
        "TG186_MaleSoftTissue_ICRU46",
        "TG186_Prostate_WW86",
        "TG186_Bladder_ICRU46",
        "TG186_Rectum_ICRP23",
        "TG186_Calcification_ICRU46",
    ):
        assert req in fracs, f"Missing WG-DCAB prostate material: {req}"
    for name, total in fracs.items():
        assert abs(total - 1.0) < 1e-5, f"Material {name} fractions sum to {total} != 1.0"


def test_ldr_fixed_rtplan_filters_zero_weight_dummy_control_points(tmp_path: Path) -> None:
    rp_path = _make_wgdcab_style_4cp_ldr_rtplan(tmp_path / "RP_4CP_LDR.dcm", n_seeds=5)
    plan = load_rtplan_brachy(rp_path)
    assert plan.isotope == "I-125"
    assert plan.source_model_id == "I125_OncoSeed6711"
    assert len(plan.channels) == 5
    # Must emit EXACTLY 5 active seeds (NOT 10!) at z = -740.0 mm
    assert len(plan.all_dwells) == 5
    for k, d in enumerate(plan.all_dwells):
        assert d.position_mm == pytest.approx((float(k * 10.0), 100.0, -740.0), abs=1e-4)
        assert d.dwell_time_s == pytest.approx(7404142.0, rel=1e-6)
    assert plan.total_dwell_time_s == pytest.approx(5.0 * 7404142.0, rel=1e-6)


@pytest.mark.parametrize("src_id,iso", [("I125_OncoSeed6711", "I-125"), ("Pd103_Theraseed200", "Pd-103")])
def test_multiseed_ldr_interseed_attenuation_pcf_water_and_dicom_ct(src_id: str, iso: str) -> None:
    lib = SourceApplicatorLibrary()
    channels = [
        CatheterChannel(
            channel_number=k + 1,
            channel_length_mm=200.0,
            transfer_tube_length_mm=0.0,
            dwells=[
                DwellPosition(
                    channel_number=k + 1,
                    index=0,
                    position_mm=(float(k * 10.0), 5.0, -740.0),
                    dwell_time_s=1000.0,
                    orientation_vec=(0.0, 0.0, 1.0),
                )
            ],
        )
        for k in range(3)
    ]
    plan = BrachyPlan(
        plan_label=f"ISA_{src_id}",
        isotope=iso,
        source_model_id=src_id,
        air_kerma_strength_u=0.5566,
        prescription_dose_gy=145.0,
        channels=channels,
        modality="LDR",
    )

    # 1. Homogeneous water_cube with ISA-ON (simultaneous capsules directly in World, auto-expanded World >= 80 cm)
    cfg_w = SimulationConfig(
        source_model_id=src_id,
        applicator_id=None,
        scoring_mode="dual_tle",
        histories_total=30_000,
        threads=4,
        grid_hl_mm=(30.0, 30.0, 30.0),
        grid_bins=(15, 15, 15),
        interseed_attenuation=True,
        check_for_overlaps=True,
    )
    meta_w = generate_plan_mbdca_pcf_with_metadata(
        plan, cfg_w, lib, phantom_mode="water_cube", grid_center_mm=(10.0, 5.0, -740.0)
    )
    assert meta_w.interseed_attenuation is True
    assert meta_w.total_scheduled_histories == 30_000
    assert meta_w.n_steps == 3
    m_hlz = re.search(r"d:Ge/World/HLZ\s*=\s*([0-9.]+)\s*cm", meta_w.pcf_text)
    assert m_hlz is not None and float(m_hlz.group(1)) >= 80.0
    assert "TimeFeature" not in meta_w.pcf_text and "Tf/TimelineStart" not in meta_w.pcf_text
    assert f"includeFile = sources/{src_id}.txt" not in meta_w.pcf_text
    assert 'b:Ge/CheckForOverlaps = "T"' in meta_w.pcf_text
    assert "d:Ph/Default/CutForGamma = 0.0050 mm" in meta_w.pcf_text
    for k in range(3):
        assert f's:Ge/Seed_{k:03d}_SourceCapsule/Type' in meta_w.pcf_text
        assert f's:So/Source_{k:03d}/Component' in meta_w.pcf_text
        assert f'i:So/Source_{k:03d}/NumberOfHistoriesInRun = 10000' in meta_w.pcf_text

    # 2. Voxelized dicom_ct with ISA-ON -> all 3 capsules placed in LayeredMassGeometry SourceWorld
    #    AND World auto-expands for off-origin seeds even when ct_volume=None and grid_center_mm=(0,0,0)!
    meta_ct = generate_plan_mbdca_pcf_with_metadata(
        plan, cfg_w, lib, phantom_mode="dicom_ct", dicom_ct_dir_rel="ct_tags", grid_center_mm=(0.0, 0.0, 0.0)
    )
    assert 'sv:Ph/Default/LayeredMassGeometryWorlds = 1 "SourceWorld"' in meta_ct.pcf_text
    assert 's:Ge/Seed_002_TitaniumCylinder/ParallelWorldName = "SourceWorld"' in meta_ct.pcf_text
    m_ct_hlz = re.search(r"d:Ge/World/HLZ\s*=\s*([0-9.]+)\s*cm", meta_ct.pcf_text)
    assert m_ct_hlz is not None and float(m_ct_hlz.group(1)) >= 80.0

    # 3. Fail-closed guards: HDR isotope, 4D transit, transit_only, GYN applicator, histories < n_seeds, and 3D capsule overlaps
    cfg_bad_hdr = SimulationConfig(source_model_id="Ir192_TG186", applicator_id=None, interseed_attenuation=True)
    with pytest.raises(ValueError, match="LDR isotopes"):
        generate_plan_mbdca_pcf_with_metadata(plan, cfg_bad_hdr, lib)

    cfg_bad_4d = SimulationConfig(source_model_id=src_id, applicator_id=None, interseed_attenuation=True, enable_4d_transit=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_plan_mbdca_pcf_with_metadata(plan, cfg_bad_4d, lib)

    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_plan_mbdca_pcf_with_metadata(plan, cfg_w, lib, transit_only=True)

    cfg_bad_app = SimulationConfig(source_model_id=src_id, applicator_id="TG186_ShieldedCylinder", interseed_attenuation=True)
    with pytest.raises(ValueError, match="applicator_id=None"):
        generate_plan_mbdca_pcf_with_metadata(plan, cfg_bad_app, lib)

    cfg_too_few = SimulationConfig(source_model_id=src_id, applicator_id=None, histories_total=2, interseed_attenuation=True)
    with pytest.raises(ValueError, match="must be >= number of seeds"):
        generate_plan_mbdca_pcf_with_metadata(plan, cfg_too_few, lib)

    # Transverse overlap (0.2 mm), coaxial overlap (2.0 mm along Z < 4.5 mm length), & oblique tip collision
    for bad_pos2, bad_vec2 in [
        ((0.2, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, 2.0), (0.0, 0.0, 1.0)),
        ((1.5, 0.0, 1.5), (0.70710678, 0.0, -0.70710678)),
    ]:
        overlap_plan = BrachyPlan(
            plan_label="OVERLAP_SEEDS",
            isotope=iso,
            source_model_id=src_id,
            air_kerma_strength_u=0.5566,
            prescription_dose_gy=145.0,
            channels=[
                CatheterChannel(1, 200.0, 0.0, [DwellPosition(1, 0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 100.0)]),
                CatheterChannel(2, 200.0, 0.0, [DwellPosition(2, 0, bad_pos2, bad_vec2, 100.0)]),
            ],
            modality="LDR",
        )
        with pytest.raises(ValueError, match="Overlapping LDR seed capsules"):
            generate_plan_mbdca_pcf_with_metadata(overlap_plan, cfg_w, lib)

    # 4. Unequal dwell weights + rotated non-overlapping seeds under ISA-ON
    uneq_plan = BrachyPlan(
        plan_label="UNEQ_ROT_ISA",
        isotope=iso,
        source_model_id=src_id,
        air_kerma_strength_u=0.5566,
        prescription_dose_gy=145.0,
        channels=[
            CatheterChannel(1, 200.0, 0.0, [DwellPosition(1, 0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 100.0)]),
            CatheterChannel(2, 200.0, 0.0, [DwellPosition(2, 0, (10.0, 0.0, 0.0), (0.5, 0.0, 0.8660254), 300.0)]),
        ],
        modality="LDR",
    )
    meta_u = generate_plan_mbdca_pcf_with_metadata(
        uneq_plan, cfg_w, lib, phantom_mode="water_cube", grid_center_mm=(5.0, 0.0, 0.0)
    )
    from topas_brachy.geometry_transform import topas_local_to_parent_matrix
    assert meta_u.step_histories == (7500, 22500)
    assert meta_u.total_time_s == pytest.approx(400.0)
    m_rx = re.search(r"d:Ge/Seed_001_SourceCapsule/RotX\s*=\s*([-0-9.]+)\s*deg", meta_u.pcf_text)
    m_ry = re.search(r"d:Ge/Seed_001_SourceCapsule/RotY\s*=\s*([-0-9.]+)\s*deg", meta_u.pcf_text)
    assert m_rx is not None and m_ry is not None
    rx_val, ry_val = float(m_rx.group(1)), float(m_ry.group(1))
    assert abs(ry_val) == pytest.approx(30.0, abs=1e-3)
    axis_rt = topas_local_to_parent_matrix(rx_val, ry_val, 0.0) @ np.array([0.0, 0.0, 1.0])
    assert np.allclose(axis_rt, np.array([0.5, 0.0, 0.8660254]), atol=1e-4)
    assert topas_brachy.__version__ == "2.0.0"


def test_ldr_dicom_edge_cases_multiseed_channel_manual_days_missing_negative_and_spacer(tmp_path: Path) -> None:
    """Round 1 Audit regressions: multi-seed ChannelTotalTime=0, MANUAL LDR + day-unit conversion,
    missing intermediate CumulativeTimeWeight, negative weight rejection, and spacer vs weightless dedup."""
    import math

    def _build_plan(path: Path, b_type: str, channels_spec: list) -> Path:
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.5"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Modality = "RTPLAN"
        ds.BrachyTreatmentType = b_type
        ds.RTPlanLabel = "EDGE_LDR"
        src = Dataset()
        src.SourceNumber = 1
        src.SourceIsotopeName = "I-125"
        src.SourceIsotopeHalfLife = 59.40
        src.ReferenceAirKermaRate = 0.597
        ds.SourceSequence = Sequence([src])
        app = Dataset()
        app.ApplicationSetupNumber = 1
        ch_list = []
        for idx_ch, spec in enumerate(channels_spec, start=1):
            ch = Dataset()
            ch.ChannelNumber = idx_ch
            ch.ReferencedSourceNumber = 1
            ch.SourceMovementType = "FIXED"
            ch.ChannelTotalTime = spec["ch_time"]
            if spec.get("fin_w") is not None:
                ch.FinalCumulativeTimeWeight = spec["fin_w"]
            cps = []
            for idx_cp, (pos, w) in enumerate(spec["cps"]):
                cp = Dataset()
                cp.ControlPointIndex = idx_cp
                cp.ControlPoint3DPosition = pos
                cp.ControlPointRelativePosition = 0.0
                if w is not None:
                    cp.CumulativeTimeWeight = w
                cps.append(cp)
            ch.BrachyControlPointSequence = Sequence(cps)
            ch_list.append(ch)
        app.ChannelSequence = Sequence(ch_list)
        ds.ApplicationSetupSequence = Sequence([app])
        ds.save_as(str(path), enforce_file_format=True)
        return path

    tau_s = 59.40 * 86400.0 / math.log(2.0)

    # 1. Multi-seed-per-channel with ChannelTotalTime=0 + positive weights -> 3 seeds * tau (NOT tau!)
    #    PLUS an explicit all-zero spacer needle in the same weighted plan -> 0 seeds!
    p1 = _build_plan(
        tmp_path / "RP_multiseed_zero_time.dcm",
        "MANUAL",
        [
            {
                "ch_time": 0.0,
                "fin_w": 300.0,
                "cps": [
                    ([0.0, 0.0, 0.0], 0.0), ([0.0, 0.0, 0.0], 100.0),
                    ([0.0, 0.0, 10.0], 100.0), ([0.0, 0.0, 10.0], 200.0),
                    ([0.0, 0.0, 20.0], 200.0), ([0.0, 0.0, 20.0], 300.0),
                ],
            },
            {
                "ch_time": 0.0,
                "fin_w": 0.0,
                "cps": [([5.0, 0.0, 0.0], 0.0), ([5.0, 0.0, 0.0], 0.0)],
            },
        ],
    )
    pl1 = load_rtplan_brachy(p1)
    assert pl1.modality == "LDR"
    assert len(pl1.all_dwells) == 3
    assert pl1.total_dwell_time_s == pytest.approx(3.0 * tau_s, rel=1e-6)

    # 2. Nucletron MANUAL day-unit ChannelTotalTime = 85.6961 d -> auto-converted to seconds!
    p2 = _build_plan(
        tmp_path / "RP_nucletron_days.dcm",
        "MANUAL",
        [{"ch_time": 59.40 / math.log(2.0), "fin_w": 1.0, "cps": [([0.0, 0.0, 0.0], 0.0), ([0.0, 0.0, 0.0], 1.0)]}],
    )
    pl2 = load_rtplan_brachy(p2)
    assert pl2.modality == "LDR"
    assert pl2.all_dwells[0].dwell_time_s == pytest.approx(tau_s, rel=1e-5)

    # 3. Missing intermediate CumulativeTimeWeight [0, 100, None, 100] must NOT emit phantom second seed!
    p3 = _build_plan(
        tmp_path / "RP_missing_mid_w.dcm",
        "LDR",
        [{"ch_time": tau_s, "fin_w": 100.0, "cps": [([0.0, 0.0, 0.0], 0.0), ([0.0, 0.0, 0.0], 100.0), ([0.0, 0.0, 5.0], None), ([0.0, 0.0, 5.0], 100.0)]}],
    )
    pl3 = load_rtplan_brachy(p3)
    assert len(pl3.all_dwells) == 1
    assert pl3.total_dwell_time_s == pytest.approx(tau_s, rel=1e-6)

    # 4. Weightless paired CPs (no CumulativeTimeWeight tag) -> deduplicated cleanly via 0.1 mm threshold
    p4 = _build_plan(
        tmp_path / "RP_weightless_paired.dcm",
        "LDR",
        [{"ch_time": 0.0, "fin_w": None, "cps": [([1.0, 2.0, 3.0], None), ([1.02, 2.0, 3.0], None), ([1.0, 2.0, 13.0], None), ([1.0, 2.0, 13.02], None)]}],
    )
    pl4 = load_rtplan_brachy(p4)
    assert len(pl4.all_dwells) == 2
    assert pl4.total_dwell_time_s == pytest.approx(2.0 * tau_s, rel=1e-6)

    # 5. Negative CumulativeTimeWeight must fail closed with ValueError
    p5 = _build_plan(
        tmp_path / "RP_neg_w.dcm",
        "LDR",
        [{"ch_time": tau_s, "fin_w": 100.0, "cps": [([0.0, 0.0, 0.0], -10.0), ([0.0, 0.0, 0.0], 0.0)]}],
    )
    with pytest.raises(ValueError, match="Negative CumulativeTimeWeight"):
        load_rtplan_brachy(p5)

    # 6. Positive-weight CP missing ControlPoint3DPosition must be filtered before weight normalization
    p6 = tmp_path / "RP_missing_pos.dcm"
    p6_raw = _build_plan(
        p6,
        "LDR",
        [{"ch_time": 0.0, "fin_w": None, "cps": [([0.0, 0.0, 0.0], 0.0), ([0.0, 0.0, 0.0], 50.0), ([0.0, 0.0, 10.0], 50.0), ([0.0, 0.0, 10.0], 100.0)]}],
    )
    ds6 = pydicom.dcmread(p6_raw)
    del ds6.ApplicationSetupSequence[0].ChannelSequence[0].BrachyControlPointSequence[3].ControlPoint3DPosition
    ds6.save_as(p6_raw)
    pl6 = load_rtplan_brachy(p6_raw)
    assert len(pl6.all_dwells) == 1
    assert pl6.total_dwell_time_s == pytest.approx(tau_s, rel=1e-6)


def test_segment_segment_distance_degenerate_edge_cases() -> None:
    """Verify _segment_segment_distance_mm handles degenerate zero-length point-to-segment and point-to-point inputs."""
    import math
    from topas_brachy.pcf_generator import _segment_segment_distance_mm

    # Degenerate second segment (point (2, 3, 4)) vs segment (0,0,0)-(1,0,0): closest point is (1,0,0) -> sqrt(1+9+16)=sqrt(26)
    d1 = _segment_segment_distance_mm((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 3.0, 4.0), (2.0, 3.0, 4.0))
    assert d1 == pytest.approx(math.sqrt(26.0), abs=1e-12)
    # Symmetric: degenerate first segment vs segment (0,0,0)-(1,0,0)
    d2 = _segment_segment_distance_mm((0.5, 3.0, 4.0), (0.5, 3.0, 4.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert d2 == pytest.approx(5.0, abs=1e-12)
    # Both degenerate points
    d3 = _segment_segment_distance_mm((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (3.0, 4.0, 0.0), (3.0, 4.0, 0.0))
    assert d3 == pytest.approx(5.0, abs=1e-12)
