"""Unit tests for OpenTOPAS PCF generation, DICOM CT + LayeredMass, 4D Transit, and WSL runner safety."""
from __future__ import annotations

import math

import numpy as np
import pytest

from topas_brachy.dicom_io import create_synthetic_gyn_phantom_case
from topas_brachy.dosimetry import analytical_transit_dose_inverse_square
from topas_brachy.models import BrachyPlan, CatheterChannel, DwellPosition, SimulationConfig
from topas_brachy.pcf_generator import (
    build_4d_delivery_timeline,
    generate_plan_mbdca_pcf,
    generate_plan_mbdca_pcf_with_metadata,
    generate_sk_calibration_pcf,
)
from topas_brachy.runner import (
    parse_topas_log_forensics,
    validate_safe_filename,
    validate_safe_run_name,
)
from topas_brachy.source_library import SourceApplicatorLibrary


def test_4d_delivery_timeline_strict_time_conservation_and_curved_polyline() -> None:
    # Curved 3-dwell catheter -> TRANSIT_IN must traverse polyline (entry -> d2 -> d1 -> d0), not chord!
    ch = CatheterChannel(
        1, 120.0, 1000.0,
        dwells=[
            DwellPosition(1, 0, (10.0, 0.0, 20.0), (0.0, 0.0, 1.0), 30.0, 0.0),
            DwellPosition(1, 1, (5.0, 0.0, 10.0), (0.0, 0.0, 1.0), 30.0, 11.2),
            DwellPosition(1, 2, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 30.0, 22.4),
        ],
        transit_speed_cm_s=40.0,
        inter_dwell_speed_cm_s=30.0,
    )
    plan = BrachyPlan("CURVED", "HDR", "Ir192_TG186", "Ir-192", 40700.0, 7.0, 4, [ch])
    segs, summary = build_4d_delivery_timeline(plan, entry_offset_mm=40.0, transit_speed_cm_s_override=20.0)
    in_segs = [s for s in segs if s.kind == "TRANSIT_IN"]
    assert len(in_segs) == 3  # entry->d2, d2->d1, d1->d0 (follows polyline!)
    assert math.isclose(
        summary["total_time_s"],
        summary["total_dwell_time_s"] + summary["total_transit_time_s"],
        rel_tol=1e-12,
    )
    for i in range(len(segs) - 1):
        assert math.isclose(segs[i].t_end_s, segs[i + 1].t_start_s, abs_tol=1e-12)


def test_pcf_generator_dual_tle_analog_dicom_ct_layered_and_validation() -> None:
    lib = SourceApplicatorLibrary()
    ct, _, plan = create_synthetic_gyn_phantom_case(shape_zyx=(21, 21, 21), spacing_mm=(5.0, 5.0, 5.0))

    sk_pcf = generate_sk_calibration_pcf("Yb169_Model4140", lib)
    assert "Muen_dryair_allZ.dat" in sk_pcf
    assert "OnlyIncludeIfIncidentParticleKEAbove = 10.0 keV" in sk_pcf
    assert 'OnlyIncludeParticlesNamed = 1 "gamma"' in sk_pcf

    # Real DICOM CT + LayeredMassGeometry mode (Audit C1 & C2!)
    cfg_ct = SimulationConfig(
        source_model_id="Ir192_TG186",
        applicator_id="TG186_ShieldedCylinder",
        scoring_mode="dual_tle",
        histories_total=500_000,
        enable_4d_transit=True,
        transit_speed_cm_s=25.0,
    )
    meta = generate_plan_mbdca_pcf_with_metadata(
        plan, cfg_ct, lib, phantom_mode="dicom_ct", dicom_ct_dir_rel="patient_ct_tags", ct_volume=ct
    )
    assert meta.total_scheduled_histories == 500_000  # Exact largest-remainder conservation!
    assert 's:Ge/PatientCT/Type           = "TsDicomPatient"' in meta.pcf_text
    assert 's:Ge/PatientCT/ImagingToMaterialConverter = "MaterialTagNumber"' in meta.pcf_text
    assert "iv:Ge/PatientCT/MaterialTagNumbers" in meta.pcf_text
    assert 'sv:Ph/Default/LayeredMassGeometryWorlds = 2 "ApplicatorWorld" "SourceWorld"' in meta.pcf_text
    assert 's:Ge/SourceCapsule/Parent = "World"' in meta.pcf_text

    # Invalid modes must fail closed with ValueError (Audit C1 / M2)
    with pytest.raises(ValueError):
        generate_plan_mbdca_pcf(plan, cfg_ct, lib, phantom_mode="invalid_mode")
    with pytest.raises(ValueError):
        generate_plan_mbdca_pcf(plan, SimulationConfig(scoring_mode="bogus"), lib)

    # Analog mode MUST NOT filter to gamma only, scales pre-init inside small phantom bounds,
    # and automatically applies Safeguard #3 (g4em-livermore on MT Analog DoseToWater to prevent em0100)
    cfg_ana = SimulationConfig(source_model_id="Co60_BEBIG_Co0A86", scoring_mode="analog", threads=8, enable_4d_transit=False)
    pcf_ana = generate_plan_mbdca_pcf(plan, cfg_ana, lib, phantom_hl_cm=10.0)
    assert 'Quantity                   = "DoseToMedium"' in pcf_ana
    assert 'Quantity                   = "DoseToWater"' in pcf_ana
    assert "OnlyIncludeParticlesNamed" not in pcf_ana
    assert "-9.50 cm" in pcf_ana  # Scaled inside 10 cm phantom!
    assert 'sv:Ph/Default/Modules = 1 "g4em-livermore"' in pcf_ana

    # Single-threaded Analog preserves explicit g4em-penelope; threads=0 ("all cores") switches to g4em-livermore
    cfg_ana_1t = SimulationConfig(source_model_id="Co60_BEBIG_Co0A86", scoring_mode="analog", threads=1, enable_4d_transit=False)
    meta_1t = generate_plan_mbdca_pcf_with_metadata(plan, cfg_ana_1t, lib, phantom_hl_cm=10.0)
    assert meta_1t.effective_physics_list == "g4em-penelope"
    assert 'sv:Ph/Default/Modules = 1 "g4em-penelope"' in meta_1t.pcf_text

    cfg_ana_0t = SimulationConfig(source_model_id="Co60_BEBIG_Co0A86", scoring_mode="analog", threads=0, enable_4d_transit=False)
    meta_0t = generate_plan_mbdca_pcf_with_metadata(plan, cfg_ana_0t, lib, phantom_hl_cm=10.0)
    assert meta_0t.effective_physics_list == "g4em-livermore"

    # Round 2 MEDIUM-1 & Round 3 LOW-2 regression: non-centered clinical CT (cz=+450 mm) must expand
    # World HL >= 60 cm in BOTH dicom_ct AND water_cube modes!
    from topas_brachy.models import CTVolume
    import topas_brachy
    assert topas_brachy.__version__ == "2.0.1"
    shifted_ct = CTVolume(ct.hu_zyx, origin_mm=(0.0, 0.0, 350.0), spacing_mm=(5.0, 5.0, 10.0))
    for pmode, drel in (("dicom_ct", "patient_ct_tags"), ("water_cube", None)):
        meta_sh = generate_plan_mbdca_pcf_with_metadata(
            plan, cfg_ct, lib, phantom_mode=pmode, dicom_ct_dir_rel=drel, ct_volume=shifted_ct,
            grid_center_mm=(0.0, 0.0, 450.0),
        )
        hlz = float(
            [l.split("=")[1].strip().split()[0] for l in meta_sh.pcf_text.splitlines() if l.startswith("d:Ge/World/HLZ")][0]
        )
        assert hlz >= 60.0, f"World/HLZ not expanded in {pmode}: {hlz}"


def test_runner_shell_safety_and_case_insensitive_log_forensics() -> None:
    assert validate_safe_run_name("exp1d_case4_v2.0") == "exp1d_case4_v2.0"
    for bad in ("run; rm -rf /", "../escape", "a b", "$(whoami)", "a/b", "..", ""):
        with pytest.raises(ValueError):
            validate_safe_run_name(bad)
        with pytest.raises(ValueError):
            validate_safe_filename(bad)

    sample_log = (
        "Topas is exiting due to a serious error.\n"
        "Topas quitting.\n"
        "WARNING: Topas killed a stuck track\n"
        "TOPAS omitted scoring of 162 hits because Geant4 navigation gets into a corrupted state\n"
        "Scorer DoseDwm has omitted a hit that had energy: 1.05864e-05 MeV.\n"
        "G4Exception : em0100\n"
    )
    f = parse_topas_log_forensics(sample_log)
    assert len(f["g4_exceptions"]) == 1
    assert len(f["abort_lines"]) >= 3
    assert f["omitted_hits_count"] == 163
    assert len(f["omitted_scoring_lines"]) == 2


def test_analytical_transit_dose_matches_numerical_quadrature() -> None:
    d_cm = 1.5
    z1, z2 = -5.0, 5.0
    v_cm_s = 40.0
    sk_u = 40700.0
    lam = 1.110

    exact = analytical_transit_dose_inverse_square(d_cm, z1, z2, v_cm_s, sk_u, lam)
    zs = np.linspace(z1, z2, 20001)
    rate_gy_s = (sk_u * lam * 1e-2 / 3600.0) / (d_cm**2 + zs**2)
    numeric = float(np.trapezoid(rate_gy_s / v_cm_s, zs))
    assert math.isclose(exact, numeric, rel_tol=1e-7)


def test_sk_calibration_cache_and_parallel_shard_runner(tmp_path) -> None:
    """Verify SHA-256 S_K cache hit/miss/invalidation, CSV parser, and deterministic sharded execution."""
    from pathlib import Path
    from topas_brachy.runner import OpenTOPASRunResult, SKCalibrationCache, WSLOpenTOPASRunner, parse_sk_air_kerma_csv

    lib = SourceApplicatorLibrary()
    cache = SKCalibrationCache(cache_file=tmp_path / "sk_cache.json")
    k1 = cache.make_key(lib, "Ir192_TG186", "g4em-penelope", 1_000_000, 42)
    k2 = cache.make_key(lib, "Ir192_TG186", "g4em-penelope", 1_000_000, 42)
    k_diff_phys = cache.make_key(lib, "Ir192_TG186", "g4em-livermore", 1_000_000, 42)
    k_diff_src = cache.make_key(lib, "Co60_BEBIG_Co0A86", "g4em-penelope", 1_000_000, 42)
    assert k1 == k2 and k1 != k_diff_phys and k1 != k_diff_src

    csv_f = tmp_path / "SK_AirKerma_Ir192_TG186.csv"
    csv_f.write_text("# TOPAS CSV\n0, 0, 0, 1.18e-17, 1.18e-15\n", encoding="utf-8")
    sk_mc, sk_rel = parse_sk_air_kerma_csv(csv_f, 1_000_000)
    assert math.isclose(sk_mc, 1.18e-13, rel_tol=1e-9)
    assert math.isclose(sk_rel, 0.1, rel_tol=1e-9)

    cache.put(k1, {"sk_mc": sk_mc, "sk_rel_sem": sk_rel})
    cache_reloaded = SKCalibrationCache(cache_file=tmp_path / "sk_cache.json")
    runner = WSLOpenTOPASRunner(lib=lib, sk_cache=cache_reloaded)
    hit_sk, hit_rel, is_hit, dt = runner.get_or_run_sk_calibration(
        "Ir192_TG186", tmp_path / "sk_out", histories=1_000_000, seed=42, physics_list="g4em-penelope"
    )
    assert is_hit and math.isclose(hit_sk, sk_mc, rel_tol=1e-12) and math.isclose(hit_rel, sk_rel, rel_tol=1e-12)

    # Test deterministic shard splitting & disk checkpoint resume using monkeypatched run_pcf
    call_log = []

    def fake_run_pcf(run_name, pcf_content, local_out_dir, retrieve_filenames, extra_dirs=None, timeout_s=None):
        call_log.append((run_name, pcf_content))
        local_out_dir = Path(local_out_dir)
        local_out_dir.mkdir(parents=True, exist_ok=True)
        (local_out_dir / f"{run_name}.txt").write_text(pcf_content, encoding="utf-8")
        (local_out_dir / f"{run_name}.log").write_text("clean run ok\n", encoding="utf-8")
        out_map = {}
        for fn in retrieve_filenames:
            p = local_out_dir / fn
            p.write_text(f"payload:{run_name}", encoding="utf-8")
            out_map[fn] = p
        return OpenTOPASRunResult(run_name, 0, 0.01, "ok", "", [], [], out_map)

    runner.run_pcf = fake_run_pcf  # type: ignore[method-assign]
    builder_v1 = lambda idx, nh, sd: f"i:So/S/N = {nh}\ni:Ts/Seed = {sd}\n"
    res1 = runner.run_pcf_parallel_shards(
        "test_shards",
        builder_v1,
        tmp_path / "shards",
        ["out.csv"],
        total_histories=1003,
        n_shards=4,
        max_workers=2,
        resume_existing=True,
    )
    assert sum(nh for _, nh, _ in res1) == 1003
    assert [nh for _, nh, _ in res1] == [251, 251, 251, 250]
    assert len(call_log) == 4
    # Identical PCF with resume_existing=True skips all 4 completed shards (0 extra calls!)
    res2 = runner.run_pcf_parallel_shards(
        "test_shards",
        builder_v1,
        tmp_path / "shards",
        ["out.csv"],
        total_histories=1003,
        n_shards=4,
        max_workers=2,
        resume_existing=True,
    )
    assert len(call_log) == 4 and len(res2) == 4
    # Changed PCF / physics MUST invalidate stale checkpoint and re-run all 4 shards!
    builder_v2 = lambda idx, nh, sd: f"i:So/S/N = {nh}\ni:Ts/Seed = {sd}\n# changed\n"
    res3 = runner.run_pcf_parallel_shards(
        "test_shards",
        builder_v2,
        tmp_path / "shards",
        ["out.csv"],
        total_histories=1003,
        n_shards=4,
        max_workers=2,
        resume_existing=True,
    )
    assert len(call_log) == 8 and len(res3) == 4
    # Duplicate seed_stride=0 must fail closed!
    with pytest.raises(ValueError):
        runner.run_pcf_parallel_shards("bad_stride", builder_v1, tmp_path / "bad", ["out.csv"], 100, n_shards=2, seed_stride=0)

    # Round 5 LOW-2 regression: real run_pcf MUST purge stale expected output files before launching OpenTOPAS!
    import subprocess
    runner_real = WSLOpenTOPASRunner(lib=lib)
    stale_dir = tmp_path / "stale_purge"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale_file = stale_dir / "Dose.csv"
    stale_file.write_text("stale_payload", encoding="utf-8")

    sub_calls = [0]

    def fake_subproc_fail(*args, **kwargs):
        sub_calls[0] += 1
        rc = 0 if sub_calls[0] == 1 else 1  # stage ok, OpenTOPAS execution fails
        return subprocess.CompletedProcess(args=args[0], returncode=rc, stdout=b"", stderr=b"simulated_failure")

    orig_sub_run = subprocess.run
    try:
        subprocess.run = fake_subproc_fail  # type: ignore[assignment]
        res_fail = runner_real.run_pcf("stale_test", "i:Ts/Seed = 1\n", stale_dir, ["Dose.csv"])
    finally:
        subprocess.run = orig_sub_run  # type: ignore[assignment]
    assert res_fail.exit_code == 1
    assert not stale_file.exists()
    assert res_fail.output_files == {}
