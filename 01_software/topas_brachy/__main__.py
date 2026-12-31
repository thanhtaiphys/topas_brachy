"""CLI & GUI entry point for `python -m topas_brachy` / `topas-brachy`.

Provides scriptable headless brachytherapy workflows (`catalog`, `advise`, `inspect-plan`,
`generate-pcf`, `tg43-eval`) alongside the PySide6 Qt6 + VTK/PyVistaQt 3D workstation (`gui`).

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only. Strict Zero-PHI governance.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional

from . import __version__
from .ct_materials import apply_brachy_mar, build_structure_aware_hu_table, write_material_tag_dicom
from .dicom_io import load_ct_series, load_rtplan_brachy, load_rtstruct, write_ct_series, write_rtdose
from .dosimetry import build_seed_core_exclusion_mask, compute_dvh_metrics, compute_tg43_dose_grid
from .models import SimulationConfig, StructureMask
from .pcf_generator import (
    build_4d_delivery_timeline,
    compute_min_interseed_clearance_mm,
    generate_plan_mbdca_pcf_with_metadata,
)
from .radiobiology import (
    LDR_HALF_LIVES_DAYS,
    enrich_dvh_with_gec_estro_eqd2,
    enrich_dvh_with_ldr_dale_eqd2,
)
from .source_library import SourceApplicatorLibrary


def _cmd_catalog(args: argparse.Namespace) -> int:
    lib = SourceApplicatorLibrary()
    if args.verbose:
        payload = {
            "version": __version__,
            "sources": {sid: lib.get_source_info(sid) for sid in lib.list_source_ids()},
            "applicators": {aid: lib.get_applicator_info(aid) for aid in lib.list_applicator_ids()},
        }
    else:
        payload = {"sources": lib.list_source_ids(), "applicators": lib.list_applicator_ids()}
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_advise(args: argparse.Namespace) -> int:
    lib = SourceApplicatorLibrary()
    adv = lib.advise_physics_regime(
        args.source_id,
        min_clinical_distance_mm=args.min_dist_mm,
        has_high_z_shield=not args.no_high_z_shield,
    )
    print(json.dumps(adv.__dict__, indent=2))
    return 0


def _cmd_inspect_plan(args: argparse.Namespace) -> int:
    lib = SourceApplicatorLibrary()
    plan = load_rtplan_brachy(Path(args.rtplan))
    src_info = lib.get_source_info(plan.source_model_id) if plan.source_model_id in lib.list_source_ids() else {}
    out: Dict[str, object] = {
        "plan_label": plan.plan_label,
        "modality": plan.modality,
        "isotope": plan.isotope,
        "source_model_id": plan.source_model_id,
        "air_kerma_strength_u": round(float(plan.air_kerma_strength_u), 4),
        "prescription_dose_gy": round(float(plan.prescription_dose_gy), 3),
        "number_of_fractions": int(plan.number_of_fractions),
        "n_channels": len(plan.channels),
        "n_dwells_or_seeds": len(plan.all_dwells),
        "total_dwell_time_s": round(float(plan.total_dwell_time_s), 3),
    }
    if plan.modality.upper() == "LDR":
        outer_d = float(src_info.get("outer_diameter_mm", 0.80))
        hl_mm = abs(float(src_info.get("proximal_cable_end_mm", -2.275)))
        endcap = str(src_info.get("endcap_shape", "hemispherical"))
        clr = compute_min_interseed_clearance_mm(
            plan,
            outer_diameter_mm=outer_d,
            capsule_half_length_mm=hl_mm,
            endcap_shape=endcap,
        )
        out["interseed_clearance"] = clr
    else:
        _, tl_sum = build_4d_delivery_timeline(plan)
        out["timeline_4d"] = tl_sum
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


def _cmd_generate_pcf(args: argparse.Namespace) -> int:
    lib = SourceApplicatorLibrary()
    plan = load_rtplan_brachy(Path(args.rtplan))
    src_id = lib.resolve_source_id(args.source or plan.source_model_id)
    src_info = lib.get_source_info(src_id)
    src_mod = str(src_info.get("modality", "HDR")).upper()
    if src_mod != plan.modality.upper():
        raise ValueError(
            f"Source '{src_id}' ({src_mod}) is incompatible with {plan.modality} RTPLAN '{plan.plan_label}'."
        )
    plan.source_model_id = src_id
    plan.isotope = str(src_info["isotope"])

    if int(args.histories) < 1:
        raise ValueError(f"--histories must be >= 1, got {args.histories}")
    if int(args.threads) < 1:
        raise ValueError(f"--threads must be >= 1, got {args.threads}")
    if int(args.bins) < 1:
        raise ValueError(f"--bins must be >= 1, got {args.bins}")
    if not math.isfinite(float(args.half_length_mm)) or float(args.half_length_mm) <= 0.0:
        raise ValueError(f"--half-length-mm must be finite and > 0, got {args.half_length_mm}")

    raw_app = None if args.applicator in (None, "", "none", "None") else str(args.applicator)
    if args.isa and raw_app is not None:
        raise ValueError(
            f"--isa is incompatible with --applicator '{raw_app}'; omit --applicator for multi-seed LDR ISA."
        )
    if args.isa and args.transit_4d:
        raise ValueError("--isa cannot be combined with --transit-4d (permanent LDR seeds have no HDR transit).")
    if args.phantom == "dicom_ct" and not args.ct_dir:
        raise ValueError(
            "--phantom dicom_ct requires --ct-dir so PatientCT and DoseGrid geometry are aligned."
        )

    ct = load_ct_series(Path(args.ct_dir)) if args.ct_dir else None
    structs = load_rtstruct(Path(args.rtstruct), ct) if (args.rtstruct and ct is not None) else None
    if args.rtstruct and ct is None:
        raise ValueError("--rtstruct requires --ct-dir so contours can be rasterized onto the CT grid.")

    if ct is not None:
        nz, ny, nx = ct.shape_zyx
        dx, dy, dz = ct.spacing_mm
        x0, y0, z0 = ct.origin_mm
        grid_hl = (0.5 * nx * dx, 0.5 * ny * dy, 0.5 * nz * dz)
        grid_bins = (nx, ny, nz)
        grid_center = (x0 + 0.5 * (nx - 1) * dx, y0 + 0.5 * (ny - 1) * dy, z0 + 0.5 * (nz - 1) * dz)
    else:
        grid_hl = (float(args.half_length_mm), float(args.half_length_mm), float(args.half_length_mm))
        grid_bins = (int(args.bins), int(args.bins), int(args.bins))
        grid_center = (0.0, 0.0, 0.0)

    app_id: Optional[str] = raw_app
    app_rot = (0.0, 0.0, -90.0) if app_id == "TG186_ShieldedCylinder" else (0.0, 0.0, 0.0)

    hu_bins = None
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.phantom == "dicom_ct" and ct is not None:
        if args.write_ct_tags:
            tag_dir = out_path.parent / str(args.dicom_ct_rel)
            app_rep = "WaterTG43" if app_id else None
            _, hu_bins = write_material_tag_dicom(
                ct, tag_dir, structures=structs, applicator_replace_material=app_rep
            )
        elif structs is not None:
            hu_bins = build_structure_aware_hu_table(structs)

    cfg = SimulationConfig(
        source_model_id=src_id,
        applicator_id=app_id,
        scoring_mode=str(args.mode),
        physics_list=str(args.physics),
        histories_total=int(args.histories),
        threads=int(args.threads),
        seed=int(args.seed),
        enable_4d_transit=bool(args.transit_4d),
        grid_hl_mm=grid_hl,
        grid_bins=grid_bins,
        interseed_attenuation=bool(args.isa),
        check_for_overlaps=bool(args.check_overlaps),
    )
    meta = generate_plan_mbdca_pcf_with_metadata(
        plan=plan,
        config=cfg,
        lib=lib,
        phantom_mode=str(args.phantom),
        dicom_ct_dir_rel=args.dicom_ct_rel if args.phantom == "dicom_ct" else None,
        ct_volume=ct,
        hu_bins=hu_bins,
        applicator_rot_deg=app_rot,
        grid_center_mm=grid_center,
    )
    out_path.write_text(meta.pcf_text, encoding="utf-8")
    summary = {
        "pcf_path": str(out_path),
        "source_model_id": src_id,
        "modality": plan.modality,
        "scoring_mode": meta.scoring_mode,
        "phantom_mode": meta.phantom_mode,
        "interseed_attenuation": meta.interseed_attenuation,
        "effective_physics_list": meta.effective_physics_list,
        "safeguard_warnings": list(meta.safeguard_warnings),
        "n_steps": meta.n_steps,
        "total_scheduled_histories": meta.total_scheduled_histories,
        "total_time_s": round(meta.total_time_s, 3),
        "grid_center_mm": [round(v, 4) for v in meta.grid_center_mm],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_tg43_eval(args: argparse.Namespace) -> int:
    lib = SourceApplicatorLibrary()
    ct = load_ct_series(Path(args.ct_dir))
    structs = load_rtstruct(Path(args.rtstruct), ct)
    plan = load_rtplan_brachy(Path(args.rtplan))
    src_id = lib.resolve_source_id(args.source or plan.source_model_id)
    src_info = lib.get_source_info(src_id)
    src_mod = str(src_info.get("modality", "HDR")).upper()
    if src_mod != plan.modality.upper():
        raise ValueError(
            f"Source '{src_id}' ({src_mod}) is incompatible with {plan.modality} RTPLAN '{plan.plan_label}'."
        )
    plan.source_model_id = src_id
    plan.isotope = str(src_info["isotope"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mar_ct_dir: Optional[str] = None
    if args.apply_mar:
        bone_mask = structs["PelvicBone"].mask_zyx if "PelvicBone" in structs else None
        ct, _ = apply_brachy_mar(ct, preserve_bone_mask=bone_mask, use_3d_proximity=True)
        mar_out = out_dir / "ct_mar"
        write_ct_series(ct, mar_out)
        mar_ct_dir = str(mar_out)

    dose = compute_tg43_dose_grid(
        plan,
        ct.shape_zyx,
        ct.origin_mm,
        ct.spacing_mm,
        dose_rate_constant_cgy_h_u=float(src_info["ref_drc_consensus_cGy_h_U"]),
        active_length_mm=float(src_info["active_length_mm"]),
        anisotropy_mode="2d",
    )

    is_ldr = plan.modality.upper() == "LDR"
    seed_core = (
        build_seed_core_exclusion_mask(ct.shape_zyx, ct.origin_mm, ct.spacing_mm, plan)
        if (is_ldr and args.exclude_seed_cores)
        else None
    )
    hl_days = float(src_info.get("half_life_days", LDR_HALF_LIVES_DAYS.get(plan.isotope, 59.40)))

    rows: List[Dict[str, object]] = []
    for name, st in structs.items():
        if st.roi_type.upper() in ("APPLICATOR", "BRACHY_SRC_APP"):
            continue
        eval_st = (
            StructureMask(st.name, st.roi_type, st.mask_zyx & (~seed_core), st.material_override, st.alpha_beta_gy)
            if (seed_core is not None and name.lower() != "calcification")
            else st
        )
        m = compute_dvh_metrics(dose, eval_st, prescription_gy=plan.prescription_dose_gy)
        if is_ldr:
            m = enrich_dvh_with_ldr_dale_eqd2(
                m,
                half_life_days=hl_days,
                repair_half_time_h=float(args.ldr_repair_t_half_h),
                ebrt_dose_per_fx_gy=float(args.ebrt_dose_fx),
                ebrt_fractions=int(args.ebrt_fractions),
            )
        else:
            m = enrich_dvh_with_gec_estro_eqd2(
                m,
                brachy_fractions=int(args.brachy_fractions or plan.number_of_fractions),
                ebrt_dose_per_fx_gy=float(args.ebrt_dose_fx),
                ebrt_fractions=int(args.ebrt_fractions),
            )
        rows.append({
            "roi_name": m.roi_name,
            "roi_type": m.roi_type,
            "alpha_beta_gy": m.alpha_beta_gy,
            "volume_cc": round(m.volume_cc, 3),
            "mean_gy": round(m.mean_gy, 3),
            "d98_gy": round(m.d98_gy, 3),
            "d90_gy": round(m.d90_gy, 3),
            "d2cc_gy": round(m.d2cc_gy, 3),
            "d0_1cc_gy": round(m.d0_1cc_gy, 3),
            "v100_pct": round(m.v100_pct, 2),
            "brachy_bed_d90_gy": round(m.brachy_bed_d90_gy, 2),
            "total_eqd2_d90_gy": round(m.total_eqd2_d90_gy, 2),
            "total_eqd2_d2cc_gy": round(m.total_eqd2_d2cc_gy, 2),
        })

    rd_out = write_rtdose(dose, out_dir / "tg43_2d_rtdose.dcm", ct=ct)
    csv_out = out_dir / "tg43_2d_dvh_summary.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        fh.write("# NON-CLINICAL RESEARCH & EDUCATIONAL OUTPUT ONLY (ZERO-PHI) - topas_brachy\n")
        if rows:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    payload = {
        "version": __version__,
        "plan_label": plan.plan_label,
        "modality": plan.modality,
        "source_model_id": src_id,
        "radiobiology_model": "Dale_1985_LDR" if is_ldr else "GEC_ESTRO_HDR",
        "seed_cores_excluded": bool(seed_core is not None),
        "mar_applied": bool(ct.mar_applied),
        "mar_affected_voxels": int(ct.mar_affected_voxels),
        "mar_ct_dir": mar_ct_dir,
        "rtdose_path": str(rd_out),
        "csv_path": str(csv_out),
        "dvh_metrics": rows,
    }
    json_out = out_dir / "tg43_2d_eval.json"
    json_out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="topas_brachy",
        description=(
            f"topas_brachy v{__version__} — OpenTOPAS Brachytherapy MBDCA, Multi-Seed LDR ISA & 4D Transit Platform "
            "(NON-CLINICAL RESEARCH & EDUCATIONAL SOFTWARE ONLY — STRICT ZERO-PHI)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"topas_brachy {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("gui", help="Launch PySide6 Qt6 + VTK/PyVistaQt 3D Workstation")

    p_cat = sub.add_parser("catalog", help="Print verified public HDR & LDR source and applicator library catalog")
    p_cat.add_argument("--verbose", action="store_true", help="Include full source/applicator metadata and references")

    p_adv = sub.add_parser("advise", help="Run Physics-Aware CPE Regime Advisor for a source")
    p_adv.add_argument("source_id", type=str)
    p_adv.add_argument("--min-dist-mm", type=float, default=5.0)
    p_adv.add_argument(
        "--no-high-z-shield",
        action="store_true",
        help="Evaluate CPE advice without a high-Z tungsten/titanium applicator shield",
    )

    p_insp = sub.add_parser("inspect-plan", help="Inspect a DICOM HDR or LDR RTPLAN (dwells, seeds, clearance, 4D transit)")
    p_insp.add_argument("rtplan", type=str, help="Path to de-identified DICOM RTPLAN (.dcm)")

    p_pcf = sub.add_parser("generate-pcf", help="Generate an OpenTOPAS PCF (.txt) headlessly from a DICOM RTPLAN")
    p_pcf.add_argument("rtplan", type=str, help="Path to de-identified DICOM RTPLAN (.dcm)")
    p_pcf.add_argument("--out", "-o", required=True, type=str, help="Output OpenTOPAS PCF path (.txt)")
    p_pcf.add_argument("--source", type=str, default=None, help="Override catalog source_model_id")
    p_pcf.add_argument("--applicator", type=str, default=None, help="Catalog applicator_id (None for bare/LDR ISA)")
    p_pcf.add_argument("--mode", choices=["dual_tle", "tle_dmm", "analog"], default="dual_tle")
    p_pcf.add_argument("--physics", choices=["g4em-penelope", "g4em-livermore", "g4em-standard_opt4"], default="g4em-penelope")
    p_pcf.add_argument("--phantom", choices=["water_cube", "dicom_ct"], default="water_cube")
    p_pcf.add_argument("--ct-dir", type=str, default=None, help="Optional DICOM CT folder to align scoring grid")
    p_pcf.add_argument("--rtstruct", type=str, default=None, help="Optional DICOM RTSTRUCT for structure-aware TG-186 HU bins")
    p_pcf.add_argument("--write-ct-tags", action="store_true", help="Write material-tagged DICOM CT slices into --dicom-ct-rel")
    p_pcf.add_argument("--dicom-ct-rel", type=str, default="patient_ct_tags", help="Relative CT tag dir in PCF")
    p_pcf.add_argument("--histories", type=int, default=1_000_000)
    p_pcf.add_argument("--threads", type=int, default=8)
    p_pcf.add_argument("--seed", type=int, default=20261227)
    p_pcf.add_argument("--half-length-mm", type=float, default=100.0)
    p_pcf.add_argument("--bins", type=int, default=51)
    p_pcf.add_argument("--isa", action="store_true", help="Enable simultaneous multi-seed LDR interseed attenuation")
    p_pcf.add_argument("--transit-4d", action="store_true", help="Enable 4D TimeFeature inter-dwell transit (HDR)")
    p_pcf.add_argument("--check-overlaps", action="store_true", help="Enable Geant4 CheckForOverlaps = T")

    p_eval = sub.add_parser("tg43-eval", help="Run headless TG-43 2D + DVH + GEC-ESTRO/Dale-1985 EQD2 evaluation")
    p_eval.add_argument("--ct-dir", required=True, type=str, help="De-identified DICOM CT folder")
    p_eval.add_argument("--rtstruct", required=True, type=str, help="De-identified DICOM RTSTRUCT (.dcm)")
    p_eval.add_argument("--rtplan", required=True, type=str, help="De-identified DICOM RTPLAN (.dcm)")
    p_eval.add_argument("--out-dir", "-o", required=True, type=str, help="Output directory for RTDOSE, CSV, and JSON")
    p_eval.add_argument("--source", type=str, default=None, help="Override catalog source_model_id")
    p_eval.add_argument("--apply-mar", action="store_true", help="Apply Adaptive 3D Brachy-MAR to CT")
    p_eval.add_argument("--exclude-seed-cores", action="store_true", help="Exclude LDR seed capsule cores from tissue DVH")
    p_eval.add_argument("--brachy-fractions", type=int, default=0, help="Override HDR brachy fractions (0 = use RTPLAN)")
    p_eval.add_argument("--ebrt-dose-fx", type=float, default=0.0, help="EBRT dose per fraction (Gy)")
    p_eval.add_argument("--ebrt-fractions", type=int, default=0, help="Number of EBRT fractions")
    p_eval.add_argument("--ldr-repair-t-half-h", type=float, default=1.5, help="Dale (1985) sublethal repair half-time (h)")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "catalog":
            return _cmd_catalog(args)
        if args.cmd == "advise":
            return _cmd_advise(args)
        if args.cmd == "inspect-plan":
            return _cmd_inspect_plan(args)
        if args.cmd == "generate-pcf":
            return _cmd_generate_pcf(args)
        if args.cmd == "tg43-eval":
            return _cmd_tg43_eval(args)
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        from PySide6.QtWidgets import QApplication
        from .gui.main_window import TopasBrachyMainWindow
    except ImportError as exc:
        print(
            "PySide6 GUI dependencies are not installed. Install them with:\n"
            "  pip install 'topas-brachy[gui]'\n"
            f"(Original error: {exc})",
            file=sys.stderr,
        )
        return 2

    app = QApplication([sys.argv[0]])
    win = TopasBrachyMainWindow()
    win.load_synthetic_demo()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
