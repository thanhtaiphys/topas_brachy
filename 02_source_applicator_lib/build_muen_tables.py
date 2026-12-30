"""Build OpenTOPAS-compatible densified NIST mass energy-absorption coefficient tables.

Generates:
  1. `data/Muen_water_allZ.dat`  — Liquid water (H2O: 11.1898% H, 88.8102% O) mu_en/rho across all Z=1..92
     for simultaneous correlated Dual-TLE large-cavity Dw,m scoring alongside Dm,m (Muen.dat).
  2. `data/Muen_dryair_allZ.dat` — AAPM TG-43U1 dry air (C, N, O, Ar) mu_en/rho across all Z=1..92
     for self-consistent in-vacuum S_K calibration at d = 100 cm (delta = 10 keV).

Why densification is mandatory:
  OpenTOPAS `TsScoreTrackLengthEstimator::LinLogLogInterpolate` performs **log-log (power-law)**
  interpolation of mu_en/rho between tabulated energies. While linear interpolation commutes
  identically with elemental mass-fraction sums, log-log interpolation does NOT commute with
  linear mixture sums (Jensen's inequality) in the 30-100 keV photoelectric-Compton crossover
  regime! On the coarse native NIST grid, this produces up to ~0.31% (water) / ~0.47% (dry air)
  mid-interval bias (~0.08% integrated over Yb-169). Inserting 12 log-spaced sub-nodes per NIST
  interval while preserving duplicate elemental absorption-edge discontinuities (e.g., Argon K-edge
  at 3.2029 keV) cuts full-continuum log-log Jensen bias by ~94x (water <= 0.0033%) and ~117x
  (dry air E >= 10 keV <= 0.0040%).

# SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Dict, List, Tuple

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def parse_muen(text: str) -> Dict[int, List[Tuple[float, float, float]]]:
    """Parse OpenTOPAS Muen.dat into {Z: [(E_MeV, mu_over_rho, mu_en_over_rho), ...]}."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    idx = 0
    if lines[0].startswith("0"):
        idx = 1
    tables: Dict[int, List[Tuple[float, float, float]]] = {}
    while idx < len(lines):
        parts = lines[idx].split()
        z = int(parts[0])
        n = int(parts[1])
        idx += 1
        rows: List[Tuple[float, float, float]] = []
        for _ in range(n):
            e_s, mu_s, muen_s = lines[idx].split()[:3]
            rows.append((float(e_s), float(mu_s), float(muen_s)))
            idx += 1
        tables[z] = rows
    return tables


def loglog_interp(rows: List[Tuple[float, float, float]], e: float, side: str = "right") -> Tuple[float, float]:
    """Exact log-log interpolation matching OpenTOPAS `LinLogLogInterpolate`, with absorption-edge side control.

    When an absorption edge has two identical energies `rows[k][0] == rows[k+1][0]`:
      - `side == "left"` evaluates the below-edge limit `rows[k]`
      - `side == "right"` evaluates the above-edge limit `rows[k+1]`
    """
    if e <= rows[0][0]:
        return rows[0][1], rows[0][2]
    if e >= rows[-1][0]:
        return rows[-1][1], rows[-1][2]

    # Check exact match (including duplicate absorption-edge nodes)
    matches = [i for i, r in enumerate(rows) if abs(r[0] - e) <= 1e-12 * max(1.0, e)]
    if matches:
        pick = matches[0] if side == "left" else matches[-1]
        return rows[pick][1], rows[pick][2]

    # Binary search for bracketing non-degenerate interval [e1, e2] with e1 < e < e2
    lo, hi = 0, len(rows) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if rows[mid][0] < e:
            lo = mid + 1
        else:
            hi = mid
    idx = lo - 1
    # Advance idx past any left-side duplicate if needed so rows[idx][0] < e < rows[idx+1][0]
    while idx + 1 < len(rows) and rows[idx + 1][0] <= e:
        idx += 1
    e1, m1, d1 = rows[idx]
    e2, m2, d2 = rows[idx + 1]
    if abs(e2 - e1) <= 1e-15 * max(1.0, e1):
        return (m1, d1) if side == "left" else (m2, d2)
    t = math.log10(e / e1) / math.log10(e2 / e1)
    mu = 10.0 ** (math.log10(m1) * (1.0 - t) + math.log10(m2) * t) if (m1 > 0 and m2 > 0) else (m1 * (1 - t) + m2 * t)
    mu_en = 10.0 ** (math.log10(d1) * (1.0 - t) + math.log10(d2) * t) if (d1 > 0 and d2 > 0) else (d1 * (1 - t) + d2 * t)
    return mu, mu_en


def build_mixture_energy_nodes(
    tables: Dict[int, List[Tuple[float, float, float]]],
    weights: Dict[int, float],
    subdivisions: int = 12,
) -> List[Tuple[float, str]]:
    """Build densified sorted `(energy_MeV, edge_side)` list preserving ALL constituent absorption edges."""
    # Identify all unique energies and which energies are duplicate absorption edges in any constituent
    edge_energies = set()
    all_unique = set()
    for z in weights:
        es = [r[0] for r in tables[z]]
        for i, e in enumerate(es):
            all_unique.add(e)
            if i + 1 < len(es) and abs(es[i + 1] - e) <= 1e-12 * max(1.0, e):
                edge_energies.add(e)

    sorted_base = sorted(all_unique)
    nodes: List[Tuple[float, str]] = []
    for i, e1 in enumerate(sorted_base):
        if e1 in edge_energies:
            nodes.append((e1, "left"))
            nodes.append((e1, "right"))
        else:
            nodes.append((e1, "right"))
        if i + 1 < len(sorted_base):
            e2 = sorted_base[i + 1]
            if e2 > e1 * (1.0 + 1e-5) and e1 > 0.0:
                log_e1 = math.log10(e1)
                log_e2 = math.log10(e2)
                for k in range(1, subdivisions):
                    ek = 10.0 ** (log_e1 + (log_e2 - log_e1) * (k / subdivisions))
                    nodes.append((ek, "right"))
    return nodes


def build_mixture_all_z(
    tables: Dict[int, List[Tuple[float, float, float]]],
    weights: Dict[int, float],
    max_z: int = 92,
    subdivisions: int = 12,
) -> str:
    w_sum = sum(weights.values())
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"Weight fractions must sum to 1.0, got {w_sum}")

    nodes = build_mixture_energy_nodes(tables, weights, subdivisions=subdivisions)
    mix_rows: List[Tuple[float, float, float]] = []
    for e, side in nodes:
        mu_mix = 0.0
        mu_en_mix = 0.0
        for z, w in weights.items():
            m_val, d_val = loglog_interp(tables[z], e, side=side)
            mu_mix += w * m_val
            mu_en_mix += w * d_val
        mix_rows.append((e, mu_mix, mu_en_mix))

    lines = ["0 0"]
    for z in range(1, max_z + 1):
        lines.append(f"{z} {len(mix_rows)}")
        for e, m_val, d_val in mix_rows:
            lines.append(f"{e:.6E} {m_val:.6E} {d_val:.6E}")
    return "\n".join(lines) + "\n"


def continuum_max_error_pct(
    tables: Dict[int, List[Tuple[float, float, float]]],
    weights: Dict[int, float],
    mix_rows: List[Tuple[float, float, float]],
    e_min_mev: float,
    e_max_mev: float,
    n_points: int = 20_000,
) -> Tuple[float, float]:
    """Scan `n_points` log-spaced energies over [e_min_mev, e_max_mev] returning (max_rel_err_pct, worst_e_mev)."""
    grid = np.geomspace(e_min_mev, e_max_mev, n_points)
    # Exclude infinitesimal 1e-6 neighborhood right on absorption-edge jumps
    max_err = 0.0
    worst_e = e_min_mev
    for e in grid:
        e_f = float(e)
        if abs(e_f - 3.2029e-3) < 1e-7:
            continue
        exact = sum(w * loglog_interp(tables[z], e_f, side="right")[1] for z, w in weights.items())
        got = loglog_interp(mix_rows, e_f, side="right")[1]
        err = abs(got - exact) / exact * 100.0
        if err > max_err:
            max_err = err
            worst_e = e_f
    return max_err, worst_e


def main() -> None:
    muen_path = DATA_DIR / "Muen.dat"
    if muen_path.exists() and muen_path.stat().st_size > 100_000:
        raw_muen = muen_path.read_text(encoding="utf-8")
    else:
        raw_muen = subprocess.run(
            ["wsl", "bash", "-lc", "cat ~/Applications/TOPAS/OpenTOPAS/examples/Brachytherapy/Muen.dat"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        muen_path.write_text(raw_muen, encoding="utf-8", newline="\n")

    tables = parse_muen(raw_muen)

    # Exact NIST/Geant4 G4_WATER weight fractions (molar masses H=1.00794, O=15.9994)
    w_h = (2.0 * 1.00794) / (2.0 * 1.00794 + 15.9994)  # 0.11189834
    w_o = 1.0 - w_h                                     # 0.88810166
    water_weights = {1: w_h, 8: w_o}
    water_text_sub1 = build_mixture_all_z(tables, water_weights, subdivisions=1)
    water_text = build_mixture_all_z(tables, water_weights, subdivisions=12)
    water_path = DATA_DIR / "Muen_water_allZ.dat"
    water_path.write_text(water_text, encoding="utf-8", newline="\n")

    # Exact AAPM TG-43U1 dry air weight fractions (Rivard et al. 2004 / CLRP AIR_TG43_Dry)
    dry_air_weights = {6: 0.000124, 7: 0.755268, 8: 0.231781, 18: 0.012827}
    dryair_text_sub1 = build_mixture_all_z(tables, dry_air_weights, subdivisions=1)
    dryair_text = build_mixture_all_z(tables, dry_air_weights, subdivisions=12)
    dryair_path = DATA_DIR / "Muen_dryair_allZ.dat"
    dryair_path.write_text(dryair_text, encoding="utf-8", newline="\n")

    wt1 = parse_muen(water_text_sub1)[26]
    wt12 = parse_muen(water_text)[26]
    at1 = parse_muen(dryair_text_sub1)[7]
    at12 = parse_muen(dryair_text)[7]

    # Full 20,000-point continuum scans (1 keV-20 MeV for water; 1 keV-20 MeV and 10 keV-20 MeV for dry air)
    w_sub1_err, w_sub1_e = continuum_max_error_pct(tables, water_weights, wt1, 0.001, 20.0, 20_000)
    w_sub12_err, w_sub12_e = continuum_max_error_pct(tables, water_weights, wt12, 0.001, 20.0, 20_000)
    a_sub1_10k_err, a_sub1_10k_e = continuum_max_error_pct(tables, dry_air_weights, at1, 0.010, 20.0, 20_000)
    a_sub12_10k_err, a_sub12_10k_e = continuum_max_error_pct(tables, dry_air_weights, at12, 0.010, 20.0, 20_000)
    a_sub12_full_err, a_sub12_full_e = continuum_max_error_pct(tables, dry_air_weights, at12, 0.001, 20.0, 20_000)

    # Verify Argon K-edge at 3.2029 keV is strictly preserved on BOTH below-edge and above-edge limits!
    ar_k_mev = 3.2029e-3
    exp_ar_lo = sum(w * loglog_interp(tables[z], ar_k_mev, side="left")[1] for z, w in dry_air_weights.items())
    exp_ar_hi = sum(w * loglog_interp(tables[z], ar_k_mev, side="right")[1] for z, w in dry_air_weights.items())
    got_ar_lo = loglog_interp(at12, ar_k_mev, side="left")[1]
    got_ar_hi = loglog_interp(at12, ar_k_mev, side="right")[1]
    ar_lo_err = abs(got_ar_lo - exp_ar_lo) / exp_ar_lo * 100.0
    ar_hi_err = abs(got_ar_hi - exp_ar_hi) / exp_ar_hi * 100.0
    assert ar_lo_err < 0.01 and ar_hi_err < 0.01, f"Argon K-edge corrupted: lo={ar_lo_err}%, hi={ar_hi_err}%"
    assert w_sub12_err < 0.01, f"Water continuum Jensen error too large: {w_sub12_err}%"
    assert a_sub12_10k_err < 0.01 and a_sub12_full_err < 0.02, f"Dry-air continuum error: {a_sub12_full_err}%"

    test_energies = (0.03504, 0.050, 0.05751, 0.06312, 0.06886, 0.070, 0.100, 0.300, 0.355, 0.400, 1.000, 1.250)
    checks = {}
    for e_mev in test_energies:
        expected_w = sum(w * loglog_interp(tables[z], e_mev)[1] for z, w in water_weights.items())
        expected_a = sum(w * loglog_interp(tables[z], e_mev)[1] for z, w in dry_air_weights.items())
        got_w = loglog_interp(wt12, e_mev)[1]
        got_a = loglog_interp(at12, e_mev)[1]
        checks[f"{e_mev}_MeV"] = {
            "water_mu_en_cm2_g": round(got_w, 6),
            "water_identity_rel_err_pct": round(abs(got_w - expected_w) / expected_w * 100.0, 8),
            "dryair_mu_en_cm2_g": round(got_a, 6),
            "dryair_identity_rel_err_pct": round(abs(got_a - expected_a) / expected_a * 100.0, 8),
        }

    manifest = {
        "source_muen": "OpenTOPAS examples/Brachytherapy/Muen.dat (NIST XCOM Z=1..92, 1 keV..20 MeV)",
        "interpolation_law": "Log-log (power-law) LinLogLogInterpolate matching OpenTOPAS TsScoreTrackLengthEstimator.cc",
        "subdivisions_per_nist_interval": 12,
        "format_precision": "%.6E",
        "continuum_scan_points": 20000,
        "max_water_continuum_err_pct_1keV_20MeV": round(w_sub12_err, 6),
        "max_water_continuum_err_energy_MeV": round(w_sub12_e, 6),
        "water_jensen_reduction_factor": round(w_sub1_err / max(w_sub12_err, 1e-12), 1),
        "max_dryair_continuum_err_pct_10keV_20MeV": round(a_sub12_10k_err, 6),
        "max_dryair_continuum_err_energy_MeV": round(a_sub12_10k_e, 6),
        "dryair_jensen_reduction_factor_ge10keV": round(a_sub1_10k_err / max(a_sub12_10k_err, 1e-12), 1),
        "max_dryair_continuum_err_pct_1keV_20MeV": round(a_sub12_full_err, 6),
        "argon_k_edge_3_2029keV_preserved": {
            "below_edge_rel_err_pct": round(ar_lo_err, 6),
            "above_edge_rel_err_pct": round(ar_hi_err, 6),
        },
        # Backward-compatible keys storing true continuum bounds
        "max_water_mid_interval_err_pct": round(w_sub12_err, 6),
        "max_dryair_mid_interval_err_pct": round(a_sub12_10k_err, 6),
        "files": {
            p.name: {
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in (muen_path, water_path, dryair_path)
        },
        "water_weights": {"H": w_h, "O": w_o},
        "dry_air_weights": dry_air_weights,
        "spot_checks": checks,
    }
    (DATA_DIR / "muen_tables_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
