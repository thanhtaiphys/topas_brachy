"""Unit tests for source/applicator catalog, densified Muen tables, LPS orientation, and CPE advisor."""
from __future__ import annotations

import json
import math

import pytest

from topas_brachy.source_library import SourceApplicatorLibrary


def test_source_and_applicator_catalog_complete_with_references_and_lps() -> None:
    lib = SourceApplicatorLibrary()
    src_ids = lib.list_source_ids()
    assert len(src_ids) >= 6
    for expected in (
        "Ir192_TG186",
        "Ir192_Varian_GammaMedPlus",
        "Ir192_Varian_VS2000",
        "Co60_BEBIG_Co0A86",
        "Co60_BEBIG_GK60M21",
        "Yb169_Model4140",
    ):
        assert expected in src_ids
        pcf = lib.get_source_pcf_path(expected)
        assert pcf.exists()
        txt = pcf.read_text(encoding="utf-8")
        assert 's:Ge/SourceCapsule/Type   = "Group"' in txt
        assert "BeamEnergySpectrumValues" in txt
        assert "SPDX-License-Identifier: MIT" in txt
        # Verify 16-char DICOM SH prefix resolution works
        assert lib.resolve_source_id(expected[:16]) == expected
        # Round 2 H3 regression: verify catalog proximal_cable_end_mm matches exact PCF z_min!
        import re
        info = lib.get_source_info(expected)
        z_mins = []
        tz_map = {m.group(1): float(m.group(2)) for m in re.finditer(r"d:Ge/([A-Za-z0-9_]+)/TransZ\s*=\s*([+-]?\d+\.?\d*)\s*mm", txt)}
        hl_map = {m.group(1): float(m.group(2)) for m in re.finditer(r"d:Ge/([A-Za-z0-9_]+)/HL\s*=\s*([+-]?\d+\.?\d*)\s*mm", txt)}
        for comp, hl in hl_map.items():
            z_mins.append(tz_map.get(comp, 0.0) - hl)
        assert z_mins, f"No TsCylinder components found in {expected}"
        assert math.isclose(float(info["proximal_cable_end_mm"]), min(z_mins), abs_tol=0.15), (
            f"{expected}: catalog proximal_cable_end_mm={info['proximal_cable_end_mm']} vs PCF min z={min(z_mins)}"
        )

    app_ids = lib.list_applicator_ids()
    assert len(app_ids) >= 3
    for app in app_ids:
        info = lib.get_applicator_info(app)
        assert len(info.get("references", [])) >= 1
        assert lib.get_applicator_pcf_path(app).exists()
    assert lib.get_materials_pcf_path().exists()

    # Verify canonical WG-MBDCA +X shield and DICOM LPS +Y posterior rectal shields (Audit CRITICAL-3 / H7)
    tg186_txt = lib.get_applicator_pcf_path("TG186_ShieldedCylinder").read_text(encoding="utf-8")
    assert "d:Ge/DensimetShield/SPhi         = 270. deg" in tg186_txt
    assert "d:Ge/HalfCylinderAir/SPhi         = 90. deg" in tg186_txt
    assert "d:Ge/AirChannel/RMax             = 0.505 mm" in tg186_txt

    mcvc_txt = lib.get_applicator_pcf_path("GYN_Multichannel_VaginalCylinder").read_text(encoding="utf-8")
    assert "d:Ge/MCVC_RectalShield/SPhi     = 30. deg" in mcvc_txt

    to_txt = lib.get_applicator_pcf_path("GYN_TandemAndOvoids_Parametric").read_text(encoding="utf-8")
    assert "d:Ge/Ovoid_Left/TransX   = 15.0 mm" in to_txt
    assert "d:Ge/Ovoid_Left_BladderShield/SPhi     = 225. deg" in to_txt
    assert "d:Ge/Ovoid_Left_RectalShield/SPhi     = 45. deg" in to_txt


def test_muen_tables_exist_and_mid_interval_jensen_error_under_0_01_pct() -> None:
    lib = SourceApplicatorLibrary()
    for mode in ("medium", "water", "dryair"):
        p = lib.get_muen_path(mode)
        assert p.exists() and p.stat().st_size > 100_000

    manifest = json.loads((lib.lib_root / "data" / "muen_tables_manifest.json").read_text(encoding="utf-8"))
    assert manifest["max_water_continuum_err_pct_1keV_20MeV"] < 0.01
    assert manifest["max_dryair_continuum_err_pct_10keV_20MeV"] < 0.01
    assert manifest["max_dryair_continuum_err_pct_1keV_20MeV"] < 0.01
    ar_k = manifest["argon_k_edge_3_2029keV_preserved"]
    assert ar_k["below_edge_rel_err_pct"] < 0.01 and ar_k["above_edge_rel_err_pct"] < 0.01
    assert "0.06312_MeV" in manifest["spot_checks"]
    assert "0.06886_MeV" in manifest["spot_checks"]
    for energy_key, vals in manifest["spot_checks"].items():
        assert vals["water_identity_rel_err_pct"] < 0.01, f"Water drift at {energy_key}: {vals}"
        assert vals["dryair_identity_rel_err_pct"] < 0.01, f"DryAir drift at {energy_key}: {vals}"


def test_yb169_spectrum_delta_10kev_cutoff_enforced() -> None:
    lib = SourceApplicatorLibrary()
    txt = lib.get_source_pcf_path("Yb169_Model4140").read_text(encoding="utf-8")
    for line in txt.splitlines():
        if line.startswith("dv:So/Source/BeamEnergySpectrumValues"):
            toks = line.split("=")[1].strip().split()
            n = int(toks[0])
            energies_kev = [float(v) for v in toks[1 : 1 + n]]
            assert min(energies_kev) >= 10.0
            assert max(energies_kev) > 700.0
        if line.startswith("uv:So/Source/BeamEnergySpectrumWeights"):
            toks = line.split("=")[1].strip().split()
            n = int(toks[0])
            weights = [float(v) for v in toks[1 : 1 + n]]
            assert math.isclose(sum(weights), 1.0, rel_tol=1e-5)


def test_physics_regime_advisor_distinguishes_isotopes_and_guards_negative_distance() -> None:
    lib = SourceApplicatorLibrary()
    adv_co60 = lib.advise_physics_regime("Co60_BEBIG_Co0A86", min_clinical_distance_mm=4.0, has_high_z_shield=True)
    assert adv_co60.recommended_engine_mode == "analog"
    assert adv_co60.cpe_buildup_radius_mm >= 5.0

    adv_yb169 = lib.advise_physics_regime("Yb169_Model4140", min_clinical_distance_mm=3.0, has_high_z_shield=True)
    assert adv_yb169.recommended_engine_mode == "dual_tle"
    assert "10 keV" in adv_yb169.warning_message

    adv_ir192_far = lib.advise_physics_regime("Ir192_TG186", min_clinical_distance_mm=5.0, has_high_z_shield=True)
    assert adv_ir192_far.recommended_engine_mode == "dual_tle"

    with pytest.raises(ValueError):
        lib.advise_physics_regime("Ir192_TG186", min_clinical_distance_mm=-1.0)
