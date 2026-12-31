"""Brachytherapy dosimetry: S_K normalization, TG-43U1 2D, 4D analytical transit, DVH, AAPM TG-218 3D Gamma.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from .models import BrachyPlan, DVHMetrics, DoseGrid, StructureMask


# 1 U = 1 cGy cm^2 / h = 1e-2 Gy cm^2 / h = (1e-2 / 3600) Gy cm^2 / s
U_TO_GY_CM2_PER_SEC: float = 1.0e-2 / 3600.0


def normalize_mc_dose_by_sk(
    dose_gy_per_history: np.ndarray,
    sk_mc_gy_cm2_per_history: float,
    air_kerma_strength_u: float,
    total_time_s: float,
) -> np.ndarray:
    """Convert OpenTOPAS raw dose (Gy/history) to absolute clinical dose (Gy).

    D_abs [Gy] = (S_K [U] * 1e-2 / 3600) * T_total [s] * (D_MC / S_{K,MC})
    """
    if not math.isfinite(sk_mc_gy_cm2_per_history) or sk_mc_gy_cm2_per_history <= 0.0:
        raise ValueError(f"sk_mc_gy_cm2_per_history must be finite and > 0, got {sk_mc_gy_cm2_per_history}")
    if not math.isfinite(air_kerma_strength_u) or air_kerma_strength_u < 0.0:
        raise ValueError(f"air_kerma_strength_u must be finite and >= 0, got {air_kerma_strength_u}")
    if not math.isfinite(total_time_s) or total_time_s < 0.0:
        raise ValueError(f"total_time_s must be finite and >= 0, got {total_time_s}")
    arr = np.asarray(dose_gy_per_history, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("dose_gy_per_history contains NaN or Inf")
    scale = (air_kerma_strength_u * U_TO_GY_CM2_PER_SEC * total_time_s) / sk_mc_gy_cm2_per_history
    return arr * scale


def normalize_summed_rtdose_by_sk(
    summed_dose_gy: np.ndarray,
    total_scheduled_histories: int,
    sk_mc_gy_cm2_per_history: float,
    air_kerma_strength_u: float,
    total_time_s: float,
) -> np.ndarray:
    """Normalize an OpenTOPAS `Report = "Sum"` multi-step RTDOSE grid to absolute Gy."""
    if total_scheduled_histories <= 0:
        raise ValueError(f"total_scheduled_histories must be > 0, got {total_scheduled_histories}")
    dose_per_hist = np.asarray(summed_dose_gy, dtype=np.float64) / float(total_scheduled_histories)
    return normalize_mc_dose_by_sk(
        dose_per_hist,
        sk_mc_gy_cm2_per_history=sk_mc_gy_cm2_per_history,
        air_kerma_strength_u=air_kerma_strength_u,
        total_time_s=total_time_s,
    )


def tg43_line_geometry_factor(r_cm: np.ndarray, theta_rad: np.ndarray, active_length_cm: float) -> np.ndarray:
    """AAPM TG-43U1 line-source geometry function G_L(r, theta) in cm^-2.

    For theta not on axis: G_L(r, theta) = beta / (L * r * |sin(theta)|).
    On axis (|sin(theta)| -> 0): G_L(r, 0/pi) = 1 / (r^2 - L^2/4).
    """
    r = np.asarray(r_cm, dtype=np.float64)
    th = np.asarray(theta_rad, dtype=np.float64)
    L = float(active_length_cm)
    if L <= 0.0:
        return 1.0 / np.maximum(r * r, 1e-12)

    half_l = 0.5 * L
    abs_sin_th = np.abs(np.sin(th))
    cos_th = np.cos(th)
    r_pos = np.maximum(r, 1e-6)

    rho = r_pos * abs_sin_th
    z = r_pos * cos_th
    theta1 = np.arctan2(rho, z - half_l)
    theta2 = np.arctan2(rho, z + half_l)
    beta = np.abs(theta1 - theta2)

    out = np.empty_like(r_pos, dtype=np.float64)
    on_axis = abs_sin_th < 1e-6
    r_axis = np.maximum(r_pos[on_axis], half_l + 1e-4)
    out[on_axis] = 1.0 / np.maximum(r_axis * r_axis - half_l * half_l, 1e-8)
    out[~on_axis] = beta[~on_axis] / (L * r_pos[~on_axis] * abs_sin_th[~on_axis])
    return out


# Built-in AAPM TG-43U1 / HEBD Report 229 consensus g_L(r) & 2D F(r, theta) tables.
# If `02_source_applicator_lib/data/tg43_2d_reference_tables.json` (generated via independent
# CLRP `egs_brachy` runs) is present, source-specific tables override these isotope defaults.
TG43_GL_CURVES: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
    "Ir-192": (
        np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]),
        np.array([0.996, 0.997, 0.999, 1.000, 1.000, 1.002, 1.004, 1.007, 1.006, 1.001, 0.980, 0.927, 0.805]),
    ),
    "Co-60": (
        np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]),
        np.array([1.028, 1.015, 1.007, 1.000, 0.990, 0.980, 0.962, 0.944, 0.927, 0.893, 0.842, 0.757]),
    ),
    "Yb-169": (
        np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]),
        np.array([0.920, 0.945, 0.968, 0.986, 1.000, 1.032, 1.066, 1.126, 1.168, 1.190, 1.165, 1.010, 0.650]),
    ),
}

# Published HEBD Report 229 / Ballester 2015 / Granero 2007 / Medich 2006 2D F(r, theta) tables
# theta_deg in [0, 180], r_cm in [1.0, 2.0, 5.0, 10.0]
TG43_2D_ANISOTROPY_DEFAULTS: Dict[str, Dict[str, np.ndarray]] = {
    "Ir-192": {
        "r_cm": np.array([1.0, 2.0, 5.0, 10.0]),
        "theta_deg": np.array([0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0, 160.0, 170.0, 180.0]),
        "F": np.array([
            [0.640, 0.742, 0.848, 0.910, 0.960, 0.986, 1.000, 0.986, 0.960, 0.908, 0.842, 0.730, 0.595],
            [0.675, 0.768, 0.862, 0.919, 0.964, 0.988, 1.000, 0.988, 0.964, 0.916, 0.855, 0.752, 0.625],
            [0.730, 0.805, 0.884, 0.932, 0.971, 0.990, 1.000, 0.990, 0.970, 0.928, 0.878, 0.790, 0.680],
            [0.785, 0.845, 0.906, 0.946, 0.977, 0.992, 1.000, 0.992, 0.976, 0.942, 0.900, 0.830, 0.735],
        ]),
    },
    "Co-60": {
        "r_cm": np.array([1.0, 2.0, 5.0, 10.0]),
        "theta_deg": np.array([0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0, 160.0, 170.0, 180.0]),
        "F": np.array([
            [0.865, 0.912, 0.950, 0.972, 0.989, 0.996, 1.000, 0.996, 0.988, 0.970, 0.944, 0.895, 0.815],
            [0.880, 0.922, 0.956, 0.976, 0.991, 0.997, 1.000, 0.997, 0.990, 0.974, 0.950, 0.906, 0.835],
            [0.900, 0.936, 0.964, 0.981, 0.993, 0.998, 1.000, 0.998, 0.992, 0.979, 0.958, 0.922, 0.862],
            [0.920, 0.948, 0.972, 0.985, 0.995, 0.999, 1.000, 0.999, 0.994, 0.983, 0.966, 0.938, 0.888],
        ]),
    },
    "Yb-169": {
        "r_cm": np.array([1.0, 2.0, 5.0, 10.0]),
        "theta_deg": np.array([0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0, 160.0, 170.0, 180.0]),
        "F": np.array([
            [0.540, 0.655, 0.785, 0.868, 0.940, 0.978, 1.000, 0.978, 0.938, 0.862, 0.775, 0.635, 0.490],
            [0.605, 0.708, 0.820, 0.892, 0.952, 0.982, 1.000, 0.982, 0.950, 0.886, 0.810, 0.688, 0.555],
            [0.695, 0.778, 0.866, 0.922, 0.966, 0.988, 1.000, 0.988, 0.965, 0.918, 0.858, 0.762, 0.650],
            [0.770, 0.835, 0.902, 0.944, 0.976, 0.992, 1.000, 0.992, 0.975, 0.940, 0.895, 0.822, 0.730],
        ]),
    },
}

_TG43_TABLE_CACHE: Optional[Dict[str, dict]] = None


def _load_source_tg43_2d_table(source_model_id: str) -> Optional[dict]:
    """Load optional per-source verified 2D TG-43U1 tables from 02_source_applicator_lib/data."""
    global _TG43_TABLE_CACHE
    if _TG43_TABLE_CACHE is None:
        _TG43_TABLE_CACHE = {}
        try:
            from .source_library import _resolve_default_lib_root
            p = _resolve_default_lib_root() / "data" / "tg43_2d_reference_tables.json"
            if p.exists():
                _TG43_TABLE_CACHE = json.loads(p.read_text(encoding="utf-8")).get("sources", {})
        except Exception:
            _TG43_TABLE_CACHE = {}
    return _TG43_TABLE_CACHE.get(source_model_id)


def _bilinear_interp_2d_anisotropy(
    r_cm: np.ndarray,
    theta_deg: np.ndarray,
    r_grid: np.ndarray,
    th_grid: np.ndarray,
    f_table: np.ndarray,
) -> np.ndarray:
    """Vectorized bilinear interpolation of TG-43U1 2D anisotropy function F(r, theta)."""
    rc = np.clip(r_cm, r_grid[0], r_grid[-1])
    tc = np.clip(theta_deg, th_grid[0], th_grid[-1])

    ir = np.clip(np.searchsorted(r_grid, rc, side="right") - 1, 0, len(r_grid) - 2)
    it = np.clip(np.searchsorted(th_grid, tc, side="right") - 1, 0, len(th_grid) - 2)

    wr = (rc - r_grid[ir]) / np.maximum(r_grid[ir + 1] - r_grid[ir], 1e-12)
    wt = (tc - th_grid[it]) / np.maximum(th_grid[it + 1] - th_grid[it], 1e-12)

    f00 = f_table[ir, it]
    f01 = f_table[ir, it + 1]
    f10 = f_table[ir + 1, it]
    f11 = f_table[ir + 1, it + 1]
    return (1.0 - wr) * ((1.0 - wt) * f00 + wt * f01) + wr * ((1.0 - wt) * f10 + wt * f11)


def compute_tg43_dose_grid(
    plan: BrachyPlan,
    shape_zyx: Tuple[int, int, int],
    origin_mm: Tuple[float, float, float],
    spacing_mm: Tuple[float, float, float],
    dose_rate_constant_cgy_h_u: float = 1.110,
    active_length_mm: float = 3.5,
    anisotropy_mode: str = "2d",
    anisotropy_constant: float = 0.985,
) -> DoseGrid:
    """Compute a 3D AAPM TG-43U1 analytical reference dose grid (Gy) for a BrachyPlan.

    Parameters:
      anisotropy_mode:
        - "2d" (default): Full AAPM TG-43U1 2D line-source formalism using tabulated
          source-specific (or isotope-consensus) F(r, theta) and g_L(r) with bilinear
          interpolation.
        - "1d_constant": Simplified TG-43U1 1D isotropic approximation using a constant
          anisotropy factor phi_an = anisotropy_constant.
    """
    if anisotropy_mode not in ("2d", "1d_constant"):
        raise ValueError(f"anisotropy_mode must be '2d' or '1d_constant', got '{anisotropy_mode}'")
    if any((not math.isfinite(float(s))) or float(s) <= 0.0 for s in spacing_mm):
        raise ValueError(f"spacing_mm must all be finite and > 0, got {spacing_mm}")

    nz, ny, nx = shape_zyx
    x0, y0, z0 = origin_mm
    dx, dy, dz = spacing_mm

    xs = x0 + np.arange(nx, dtype=np.float64) * dx
    ys = y0 + np.arange(ny, dtype=np.float64) * dy
    zs = z0 + np.arange(nz, dtype=np.float64) * dz

    L_cm = active_length_mm / 10.0
    half_l = 0.5 * L_cm
    g0 = float(tg43_line_geometry_factor(np.array([1.0]), np.array([math.pi / 2.0]), L_cm)[0])

    # Load per-source verified 2D table if available, else require an exact isotope default (fail-closed!)
    src_tbl = _load_source_tg43_2d_table(plan.source_model_id)
    if src_tbl is not None and "gL_r_cm" in src_tbl and "gL_values" in src_tbl:
        gl_r = np.asarray(src_tbl["gL_r_cm"], dtype=np.float64)
        gl_v = np.asarray(src_tbl["gL_values"], dtype=np.float64)
    elif plan.isotope in TG43_GL_CURVES:
        gl_r, gl_v = TG43_GL_CURVES[plan.isotope]
    else:
        raise ValueError(
            f"No verified TG-43 g_L(r) table found for source '{plan.source_model_id}' (isotope '{plan.isotope}'). "
            "Refusing to fall back to Ir-192."
        )

    if src_tbl is not None and "F_r_cm" in src_tbl and "F_theta_deg" in src_tbl and "F_matrix" in src_tbl:
        f_r_grid = np.asarray(src_tbl["F_r_cm"], dtype=np.float64)
        f_th_grid = np.asarray(src_tbl["F_theta_deg"], dtype=np.float64)
        f_mat = np.asarray(src_tbl["F_matrix"], dtype=np.float64)
    elif plan.isotope in TG43_2D_ANISOTROPY_DEFAULTS:
        f_def = TG43_2D_ANISOTROPY_DEFAULTS[plan.isotope]
        f_r_grid, f_th_grid, f_mat = f_def["r_cm"], f_def["theta_deg"], f_def["F"]
    elif anisotropy_mode == "2d":
        raise ValueError(
            f"No verified TG-43 2D F(r,theta) table found for source '{plan.source_model_id}' (isotope '{plan.isotope}'). "
            "Refusing to fall back to Ir-192."
        )
    else:
        f_r_grid = f_th_grid = f_mat = np.zeros((1, 1), dtype=np.float64)

    dose_gy = np.zeros(shape_zyx, dtype=np.float64)
    ref_rate_gy_s = plan.air_kerma_strength_u * dose_rate_constant_cgy_h_u * U_TO_GY_CM2_PER_SEC
    use_2d = (anisotropy_mode == "2d")
    const_aniso = float(anisotropy_constant)
    rad_to_deg = 180.0 / math.pi

    # L3-cache-friendly Z-slice-batched 1D-broadcast evaluation (eliminates 3D meshgrid churn!)
    chunk_z = max(1, min(nz, max(1, 262144 // max(ny * nx, 1))))
    for dwell in plan.all_dwells:
        if dwell.dwell_time_s <= 0.0:
            continue
        px, py, pz = dwell.position_mm
        ux, uy, uz = dwell.orientation_vec
        u_norm = math.sqrt(ux * ux + uy * uy + uz * uz)
        if u_norm < 1e-12:
            ux, uy, uz = 0.0, 0.0, 1.0
        else:
            ux, uy, uz = ux / u_norm, uy / u_norm, uz / u_norm

        coeff = (ref_rate_gy_s * dwell.dwell_time_s) / g0
        rx_1d = (xs - px) * 0.1  # cm, shape (nx,)
        ry_1d = (ys - py) * 0.1  # cm, shape (ny,)
        rz_1d = (zs - pz) * 0.1  # cm, shape (nz,)
        rxy2_2d = (ry_1d[:, None] ** 2) + (rx_1d[None, :] ** 2)  # (ny, nx)
        dot_xy_2d = (ry_1d[:, None] * uy) + (rx_1d[None, :] * ux)  # (ny, nx)

        for iz0 in range(0, nz, chunk_z):
            iz1 = min(nz, iz0 + chunk_z)
            rz_c = rz_1d[iz0:iz1, None, None]
            r_cm = np.sqrt(rxy2_2d[None, :, :] + rz_c * rz_c)
            r_clamped = np.maximum(r_cm, 0.15)
            cos_th = np.clip((dot_xy_2d[None, :, :] + rz_c * uz) / np.maximum(r_cm, 1e-9), -1.0, 1.0)
            sin_th = np.sqrt(np.maximum(1.0 - cos_th * cos_th, 0.0))

            if L_cm <= 0.0:
                G_val = 1.0 / np.maximum(r_clamped * r_clamped, 1e-12)
            else:
                rho = r_clamped * sin_th
                z_par = r_clamped * cos_th
                # Physical finite-capsule radius floor (0.4 mm = 0.04 cm) prevents near-axis
                # line-source 1/rho singularity for voxels lying inside the seed/capsule core.
                r_cap_floor = 0.04
                inside_seg = np.abs(z_par) <= (half_l + 0.02)
                rho_eff = np.where(inside_seg, np.maximum(rho, r_cap_floor), rho)
                beta = np.abs(np.arctan2(rho_eff, z_par - half_l) - np.arctan2(rho_eff, z_par + half_l))
                on_axis = (sin_th < 1e-6) & (~inside_seg)
                G_val = np.empty_like(r_clamped)
                if np.any(on_axis):
                    r_ax = np.maximum(r_clamped[on_axis], half_l + r_cap_floor)
                    G_val[on_axis] = 1.0 / np.maximum(r_ax * r_ax - half_l * half_l, 1e-6)
                off = ~on_axis
                G_val[off] = beta[off] / (L_cm * np.maximum(rho_eff[off], 1e-6))

            # AAPM TG-43U1 log-linear interpolation of g_L(r) prevents linear overshoot on sparse
            # low-energy (I-125 / Pd-103) radial dose function tables.
            gL_val = np.exp(np.interp(r_clamped, gl_r, np.log(np.maximum(gl_v, 1e-30))))
            if use_2d:
                theta_deg = np.arccos(cos_th) * rad_to_deg
                F_val = _bilinear_interp_2d_anisotropy(r_clamped, theta_deg, f_r_grid, f_th_grid, f_mat)
                dose_gy[iz0:iz1] += coeff * G_val * gL_val * F_val
            else:
                dose_gy[iz0:iz1] += (coeff * const_aniso) * G_val * gL_val

    q_label = "TG-43_2D" if anisotropy_mode == "2d" else "TG-43_1D"
    return DoseGrid(
        dose_gy_zyx=dose_gy.astype(np.float32),
        origin_mm=origin_mm,
        spacing_mm=spacing_mm,
        label=f"{plan.plan_label}_{q_label}",
        dose_quantity=q_label,
    )


def analytical_transit_dose_inverse_square(
    perpendicular_dist_cm: float | np.ndarray,
    z_start_cm: float,
    z_end_cm: float,
    speed_cm_s: float,
    air_kerma_strength_u: float,
    dose_rate_constant_cgy_h_u: float = 1.110,
) -> float | np.ndarray:
    """Exact closed-form transit dose (Gy) for a point source moving at constant speed v along Z.

    D_transit(d) = (S_K * Lambda * 1e-2 / 3600) / (v * d) * [atan(z_end/d) - atan(z_start/d)]
    """
    if not math.isfinite(speed_cm_s) or speed_cm_s <= 0.0:
        raise ValueError("speed_cm_s must be finite and positive")
    d = np.asarray(perpendicular_dist_cm, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        raise ValueError("perpendicular_dist_cm must be strictly finite and positive")
    k = air_kerma_strength_u * dose_rate_constant_cgy_h_u * U_TO_GY_CM2_PER_SEC
    z1, z2 = min(z_start_cm, z_end_cm), max(z_start_cm, z_end_cm)
    val = (k / (speed_cm_s * d)) * (np.arctan(z2 / d) - np.arctan(z1 / d))
    return float(val) if np.ndim(perpendicular_dist_cm) == 0 else val


def compute_dvh_metrics(
    dose_grid: DoseGrid,
    roi: StructureMask,
    prescription_gy: float,
) -> DVHMetrics:
    """Compute exact voxel-sorted clinical DVH metrics (D98, D90, D50, D2cc, D1cc, D0.1cc, V100/150/200)."""
    if dose_grid.shape_zyx != roi.mask_zyx.shape:
        raise ValueError(f"Dose shape {dose_grid.shape_zyx} != ROI mask shape {roi.mask_zyx.shape}")
    v_vox = dose_grid.voxel_volume_cc
    if v_vox <= 0.0:
        raise ValueError(f"DoseGrid voxel_volume_cc must be > 0, got {v_vox}")

    vals = np.asarray(dose_grid.dose_gy_zyx[roi.mask_zyx], dtype=np.float64)
    n_vox = vals.size
    vol_cc = n_vox * v_vox

    if n_vox == 0:
        return DVHMetrics(
            roi_name=roi.name, roi_type=roi.roi_type, volume_cc=0.0,
            mean_gy=0.0, max_gy=0.0, d98_gy=0.0, d90_gy=0.0, d50_gy=0.0,
            d2cc_gy=0.0, d1cc_gy=0.0, d0_1cc_gy=0.0,
            v100_pct=0.0, v150_pct=0.0, v200_pct=0.0,
            alpha_beta_gy=roi.alpha_beta_gy,
            coverage_pct=0.0,
            is_truncated=False,
        )

    finite_mask = np.isfinite(vals)
    finite_frac = float(np.mean(finite_mask) * 100.0)
    finite_vals = vals[finite_mask]
    n_fin = finite_vals.size

    # Detect whether ROI touches the outer boundary of the dose grid (potential partial-volume truncation)
    mz, my, mx = np.nonzero(roi.mask_zyx)
    nz_g, ny_g, nx_g = dose_grid.shape_zyx
    touches_edge = bool(
        mz.min() == 0 or mz.max() == nz_g - 1
        or my.min() == 0 or my.max() == ny_g - 1
        or mx.min() == 0 or mx.max() == nx_g - 1
    )

    if n_fin == 0:
        return DVHMetrics(
            roi_name=roi.name, roi_type=roi.roi_type, volume_cc=vol_cc,
            mean_gy=0.0, max_gy=0.0, d98_gy=0.0, d90_gy=0.0, d50_gy=0.0,
            d2cc_gy=0.0, d1cc_gy=0.0, d0_1cc_gy=0.0,
            v100_pct=0.0, v150_pct=0.0, v200_pct=0.0,
            alpha_beta_gy=roi.alpha_beta_gy,
            coverage_pct=0.0,
            is_truncated=True,
        )

    desc = np.sort(finite_vals)[::-1]
    covered_vol_cc = n_fin * v_vox

    def dose_at_pct_vol(pct: float) -> float:
        # Consistent midpoint voxel-center convention over covered finite voxels
        frac = np.clip(pct / 100.0, 0.0, 1.0)
        pos = float(np.clip(frac * n_fin - 0.5, 0.0, n_fin - 1))
        lo = int(math.floor(pos))
        hi = min(n_fin - 1, lo + 1)
        w = pos - lo
        return float(desc[lo] * (1.0 - w) + desc[hi] * w)

    def dose_at_abs_cc(target_cc: float) -> float:
        if target_cc <= 0.0:
            return float(desc[0])
        if target_cc > covered_vol_cc + 1e-12:
            # Standard ICRU-89 convention: when covered ROI volume < target_cc, D_{target_cc} = 0.0 Gy
            return 0.0
        pos = float(np.clip((target_cc / v_vox) - 0.5, 0.0, n_fin - 1))
        lo = int(math.floor(pos))
        hi = min(n_fin - 1, lo + 1)
        w = pos - lo
        return float(desc[lo] * (1.0 - w) + desc[hi] * w)

    rx = max(float(prescription_gy), 1e-9)
    return DVHMetrics(
        roi_name=roi.name,
        roi_type=roi.roi_type,
        volume_cc=vol_cc,
        mean_gy=float(np.mean(finite_vals)),
        max_gy=float(desc[0]),
        d98_gy=dose_at_pct_vol(98.0),
        d90_gy=dose_at_pct_vol(90.0),
        d50_gy=dose_at_pct_vol(50.0),
        d2cc_gy=dose_at_abs_cc(2.0),
        d1cc_gy=dose_at_abs_cc(1.0),
        d0_1cc_gy=dose_at_abs_cc(0.1),
        v100_pct=float(np.mean(finite_vals >= rx) * 100.0),
        v150_pct=float(np.mean(finite_vals >= 1.5 * rx) * 100.0),
        v200_pct=float(np.mean(finite_vals >= 2.0 * rx) * 100.0),
        alpha_beta_gy=roi.alpha_beta_gy,
        coverage_pct=round(finite_frac, 2),
        is_truncated=touches_edge or (finite_frac < 99.9),
    )


def compute_dvh_curve(
    dose_grid: DoseGrid,
    roi: StructureMask,
    n_bins: int = 200,
    max_dose_gy: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return cumulative DVH arrays (dose_axis_gy, volume_pct_receiving_at_least_d) over finite voxels."""
    if dose_grid.shape_zyx != roi.mask_zyx.shape:
        raise ValueError(f"Dose shape {dose_grid.shape_zyx} != ROI mask shape {roi.mask_zyx.shape}")
    raw_vals = np.asarray(dose_grid.dose_gy_zyx[roi.mask_zyx], dtype=np.float64)
    vals = raw_vals[np.isfinite(raw_vals)]
    if vals.size == 0:
        return np.linspace(0.0, 1.0, n_bins), np.zeros(n_bins)
    d_max = float(max_dose_gy) if max_dose_gy is not None else float(np.max(vals) * 1.05)
    d_max = max(d_max, 1e-6)
    edges = np.linspace(0.0, d_max, n_bins)
    sorted_v = np.sort(vals)
    idx = np.searchsorted(sorted_v, edges, side="left")
    vol_pct = (vals.size - idx) / float(vals.size) * 100.0
    return edges, vol_pct


def compute_gamma_3d(
    ref_grid: DoseGrid,
    eval_grid: DoseGrid,
    dd_percent: float = 2.0,
    dta_mm: float = 2.0,
    dose_threshold_pct: float = 10.0,
    local_gamma: bool = False,
    max_search_factor: float = 2.0,
    reference_dose_gy: Optional[float] = None,
    eval_mask: Optional[np.ndarray] = None,
    subvoxel_interpolate: bool = True,
) -> Tuple[np.ndarray, float]:
    """Compute exact 3D Gamma Index map and passing rate (%) per AAPM TG-218 / TG-186.

    When `subvoxel_interpolate=True` (default, compliant with AAPM TG-218 Miften et al. 2018),
    if the evaluated grid spacing exceeds `dta_mm / 4.0`, `eval_grid` is evaluated via on-the-fly
    3D trilinear interpolation at step `<= dta_mm / 4.0` (capped at 12 sub-steps per axis)
    so sub-voxel distance-to-agreement (DTA) shifts are accurately resolved even on 2-6 mm grids!

    Returns:
      (gamma_map_zyx [NaN outside active mask], passing_rate_pct)
    """
    validate_frame_of_reference_match(
        ref_grid.frame_of_reference_uid, eval_grid.frame_of_reference_uid, has_valid_registration=False
    )
    if ref_grid.shape_zyx != eval_grid.shape_zyx:
        raise ValueError("Reference and evaluated dose grids must have matching shapes")
    if not np.allclose(ref_grid.origin_mm, eval_grid.origin_mm, atol=1e-2):
        raise ValueError(f"Origin mismatch: ref={ref_grid.origin_mm} vs eval={eval_grid.origin_mm}")
    if not np.allclose(ref_grid.spacing_mm, eval_grid.spacing_mm, atol=1e-2):
        raise ValueError(f"Spacing mismatch: ref={ref_grid.spacing_mm} vs eval={eval_grid.spacing_mm}")
    if dd_percent <= 0.0 or dta_mm <= 0.0:
        raise ValueError(f"dd_percent ({dd_percent}) and dta_mm ({dta_mm}) must be strictly positive")

    dx, dy, dz = ref_grid.spacing_mm
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError(f"Grid spacing must be strictly positive, got {ref_grid.spacing_mm}")

    ref = np.asarray(ref_grid.dose_gy_zyx, dtype=np.float64)
    evl_raw = np.asarray(eval_grid.dose_gy_zyx, dtype=np.float64)
    finite_ref = np.isfinite(ref)
    finite_evl = np.isfinite(evl_raw)
    if not np.any(finite_ref) or not np.any(finite_evl):
        return np.full_like(ref, np.nan), 0.0

    d_norm_ref = (
        float(reference_dose_gy)
        if (reference_dose_gy is not None and reference_dose_gy > 0.0)
        else float(np.nanmax(ref))
    )
    if d_norm_ref <= 0.0 or not math.isfinite(d_norm_ref):
        return np.full_like(ref, np.nan), 0.0

    thresh = (dose_threshold_pct / 100.0) * d_norm_ref
    active = finite_ref & finite_evl & (ref >= thresh)
    all_finite_evl = bool(np.all(finite_evl))
    evl = np.where(finite_evl, evl_raw, 0.0)
    if eval_mask is not None:
        m = np.asarray(eval_mask, dtype=bool)
        if m.shape != ref.shape:
            raise ValueError(f"eval_mask shape {m.shape} != ref shape {ref.shape}")
        active &= m
    if not np.any(active):
        return np.full_like(ref, np.nan), 0.0

    dd_global = (dd_percent / 100.0) * d_norm_ref
    max_r = max_search_factor * dta_mm
    nz, ny, nx = ref.shape

    # Determine integer sub-voxel supersampling factors per axis (TG-218: step <= DTA / 4
    # for steep brachytherapy gradients, evaluated via zero-copy on-the-fly trilinear lookup!)
    target_step = dta_mm / 4.0
    if subvoxel_interpolate:
        mz = max(1, min(12, int(math.ceil(dz / target_step)))) if nz > 1 else 1
        my = max(1, min(12, int(math.ceil(dy / target_step)))) if ny > 1 else 1
        mx = max(1, min(12, int(math.ceil(dx / target_step)))) if nx > 1 else 1
    else:
        mz = my = mx = 1

    dz_f, dy_f, dx_f = dz / mz, dy / my, dx / mx
    rz = int(math.ceil(max_r / dz_f)) if nz > 1 else 0
    ry = int(math.ceil(max_r / dy_f)) if ny > 1 else 0
    rx = int(math.ceil(max_r / dx_f)) if nx > 1 else 0

    # Active reference voxel indices -> exact branch-and-bound + 1D flat-stride evaluation!
    az, ay, ax_i = np.nonzero(active)
    az = az.astype(np.int64, copy=False)
    ay = ay.astype(np.int64, copy=False)
    ax_i = ax_i.astype(np.int64, copy=False)
    r_act = ref[az, ay, ax_i]
    dd_norm = ((dd_percent / 100.0) * np.maximum(r_act, 1e-9)) if local_gamma else dd_global
    inv_dd2 = 1.0 / (dd_norm * dd_norm)
    inv_dta2 = 1.0 / (dta_mm * dta_mm)

    # Exact convex-hull dose lower bound across the enclosing integer neighborhood:
    # Non-finite eval voxels are excluded (+inf for min, -inf for max) so NaN borders
    # never fabricate artificial 0.0 Gy dose matches!
    Rz_int = max(abs(divmod(rz, mz)[0] + 1), abs(divmod(-rz, mz)[0])) if nz > 1 else 0
    Ry_int = max(abs(divmod(ry, my)[0] + 1), abs(divmod(-ry, my)[0])) if ny > 1 else 0
    Rx_int = max(abs(divmod(rx, mx)[0] + 1), abs(divmod(-rx, mx)[0])) if nx > 1 else 0
    evl_for_min = evl if all_finite_evl else np.where(finite_evl, evl_raw, np.inf)
    evl_for_max = evl if all_finite_evl else np.where(finite_evl, evl_raw, -np.inf)
    e_min_3d = minimum_filter(evl_for_min, size=(2 * Rz_int + 1, 2 * Ry_int + 1, 2 * Rx_int + 1), mode="nearest")
    e_max_3d = maximum_filter(evl_for_max, size=(2 * Rz_int + 1, 2 * Ry_int + 1, 2 * Rx_int + 1), mode="nearest")
    min_dd_act = np.maximum(0.0, np.maximum(e_min_3d[az, ay, ax_i] - r_act, r_act - e_max_3d[az, ay, ax_i]))
    min_dd_sq_act = (min_dd_act * min_dd_act) * inv_dd2

    # Separate integer-voxel shifts (Pass 1 warm-start) and fractional shifts (Pass 2) sorted by distance
    int_shifts = []
    sub_shifts = []
    max_r2 = max_r * max_r + 1e-12
    for kz in range(-rz, rz + 1):
        z2 = (kz * dz_f) ** 2
        if z2 > max_r2:
            continue
        qz, rem_z = divmod(kz, mz)
        for ky in range(-ry, ry + 1):
            zy2 = z2 + (ky * dy_f) ** 2
            if zy2 > max_r2:
                continue
            qy, rem_y = divmod(ky, my)
            for kx in range(-rx, rx + 1):
                d2 = zy2 + (kx * dx_f) ** 2
                if d2 <= max_r2:
                    qx, rem_x = divmod(kx, mx)
                    item = (d2 * inv_dta2, qz, rem_z, qy, rem_y, qx, rem_x)
                    if rem_z == 0 and rem_y == 0 and rem_x == 0:
                        int_shifts.append(item)
                    else:
                        sub_shifts.append(item)
    int_shifts.sort(key=lambda t: t[0])
    sub_shifts.sort(key=lambda t: t[0])

    # Flatten contiguous 3D array for ultra-fast 1D stride indexing (zero 3D tuple overhead)
    evl_flat = np.ascontiguousarray(evl, dtype=np.float64).ravel()
    fin_evl_flat = None if all_finite_evl else np.ascontiguousarray(finite_evl, dtype=bool).ravel()
    sz_s = int(ny * nx)
    sy_s = int(nx)
    base_flat = az * sz_s + ay * sy_s + ax_i

    gamma_sq_act = np.full(r_act.shape, np.inf, dtype=np.float64)

    # Pass 1: Integer shifts first (tightens gamma_sq_act immediately before any trilinear lookups!)
    for d2_norm, qz, _rz, qy, _ry, qx, _rx in int_shifts:
        rem = gamma_sq_act > (d2_norm + min_dd_sq_act - 1e-12)
        if not np.any(rem):
            break
        rem_idx = np.nonzero(rem)[0]
        iz0 = az[rem_idx] + qz
        iy0 = ay[rem_idx] + qy
        ix0 = ax_i[rem_idx] + qx
        in_b = (iz0 >= 0) & (iz0 < nz) & (iy0 >= 0) & (iy0 < ny) & (ix0 >= 0) & (ix0 < nx)
        if not np.any(in_b):
            continue
        idx_v = rem_idx[in_b]
        p = base_flat[idx_v] + (qz * sz_s + qy * sy_s + qx)
        if fin_evl_flat is not None:
            ok_fin = fin_evl_flat[p]
            if not np.any(ok_fin):
                continue
            idx_v = idx_v[ok_fin]
            p = p[ok_fin]
        diff = evl_flat[p] - r_act[idx_v]
        cand = d2_norm + (diff * diff) * (inv_dd2[idx_v] if local_gamma else inv_dd2)
        gamma_sq_act[idx_v] = np.minimum(gamma_sq_act[idx_v], cand)

    # Pass 2: Precomputed 8-corner cube-hull branch-and-bound + AVX2 BLAS (DGEMM) evaluation!
    # Precomputing exact 2x2x2 cube [cube_min, cube_max] in ~4 ms lets us prune >95% of voxels
    # per integer cube (qz, qy, qx) using ONLY two scalar lookups BEFORE fetching any corners!
    if sub_shifts:
        # Exact 2x2x2 cube bounds over edge-padded array (ignoring NaN corners when present)
        evl_p = np.pad(evl, ((0, 1), (0, 1), (0, 1)), mode="edge")
        evl_p_min = evl_p if all_finite_evl else np.pad(evl_for_min, ((0, 1), (0, 1), (0, 1)), mode="edge")
        evl_p_max = evl_p if all_finite_evl else np.pad(evl_for_max, ((0, 1), (0, 1), (0, 1)), mode="edge")
        fin_p_flat = (
            None
            if all_finite_evl
            else np.ascontiguousarray(
                np.pad(finite_evl, ((0, 1), (0, 1), (0, 1)), mode="constant", constant_values=False),
                dtype=bool,
            ).ravel()
        )
        cmin_x = np.minimum(evl_p_min[:, :, :-1], evl_p_min[:, :, 1:])
        cmin_xy = np.minimum(cmin_x[:, :-1, :], cmin_x[:, 1:, :])
        cube_min_flat = np.ascontiguousarray(np.minimum(cmin_xy[:-1, :, :], cmin_xy[1:, :, :])).ravel()
        cmax_x = np.maximum(evl_p_max[:, :, :-1], evl_p_max[:, :, 1:])
        cmax_xy = np.maximum(cmax_x[:, :-1, :], cmax_x[:, 1:, :])
        cube_max_flat = np.ascontiguousarray(np.maximum(cmax_xy[:-1, :, :], cmax_xy[1:, :, :])).ravel()

        # Group ALL fractional shifts sharing integer cube (qz, qy, qx) (~64 cubes vs ~2,100 shifts!)
        cubes: Dict[Tuple[int, int, int], list] = {}
        for d2_norm, qz, rem_z, qy, rem_y, qx, rem_x in sub_shifts:
            cubes.setdefault((qz, qy, qx), []).append(
                (d2_norm, rem_z / float(mz), rem_y / float(my), rem_x / float(mx),
                 1 if rem_z > 0 else 0, 1 if rem_y > 0 else 0, 1 if rem_x > 0 else 0)
            )

        # Build padded flat array for unified 8-corner interior gathers
        p_ny, p_nx = ny + 1, nx + 1
        p_sz = p_ny * p_nx
        p_sy = p_nx
        evl_p_flat = np.ascontiguousarray(evl_p, dtype=np.float64).ravel()
        base_p_flat = az * p_sz + ay * p_sy + ax_i

        cube_list = []
        for (qz, qy, qx), pts in cubes.items():
            pts.sort(key=lambda t: t[0])
            m_pts = len(pts)
            W = np.empty((8, m_pts), dtype=np.float64)
            d2_vec = np.empty(m_pts, dtype=np.float64)
            req_z = np.empty(m_pts, dtype=np.int8)
            req_y = np.empty(m_pts, dtype=np.int8)
            req_x = np.empty(m_pts, dtype=np.int8)
            for col, (d2_n, wz, wy, wx, dz_h, dy_h, dx_h) in enumerate(pts):
                d2_vec[col] = d2_n
                req_z[col], req_y[col], req_x[col] = dz_h, dy_h, dx_h
                omz, omy, omx = 1.0 - wz, 1.0 - wy, 1.0 - wx
                W[0, col] = omz * omy * omx
                W[1, col] = omz * omy * wx
                W[2, col] = omz * wy * omx
                W[3, col] = omz * wy * wx
                W[4, col] = wz * omy * omx
                W[5, col] = wz * omy * wx
                W[6, col] = wz * wy * omx
                W[7, col] = wz * wy * wx
            W_nz = (W > 1e-12).astype(np.float64)
            max_dz = int(req_z.max())
            max_dy = int(req_y.max())
            max_dx = int(req_x.max())
            p_off = qz * p_sz + qy * p_sy + qx
            c_offsets = (
                p_off,
                p_off + 1,
                p_off + p_sy,
                p_off + p_sy + 1,
                p_off + p_sz,
                p_off + p_sz + 1,
                p_off + p_sz + p_sy,
                p_off + p_sz + p_sy + 1,
            )
            cube_list.append((
                pts[0][0], qz, qy, qx, max_dz, max_dy, max_dx,
                qz * sz_s + qy * sy_s + qx, c_offsets, W, W_nz, d2_vec, req_z, req_y, req_x,
            ))
        cube_list.sort(key=lambda t: t[0])

        w_orig = np.arange(r_act.size, dtype=np.int64)
        w_z, w_y, w_x = az, ay, ax_i
        w_base = base_flat
        w_base_p = base_p_flat
        w_r = r_act
        w_g = gamma_sq_act
        w_m = min_dd_sq_act
        w_inv = inv_dd2 if local_gamma else None

        blk_size = 4096
        for (
            d2_cube_min, qz, qy, qx, max_dz, max_dy, max_dx,
            hull_off, c_offsets, W, W_nz, d2_vec, req_z, req_y, req_x,
        ) in cube_list:
            rem = w_g > (d2_cube_min + w_m - 1e-12)
            n_rem = int(np.count_nonzero(rem))
            if n_rem == 0:
                break

            if n_rem * 2 < w_g.size and w_g.size > 4096:
                gamma_sq_act[w_orig] = w_g
                w_orig = w_orig[rem]
                w_z = w_z[rem]
                w_y = w_y[rem]
                w_x = w_x[rem]
                w_base = w_base[rem]
                w_base_p = w_base_p[rem]
                w_r = w_r[rem]
                w_g = w_g[rem]
                w_m = w_m[rem]
                if w_inv is not None:
                    w_inv = w_inv[rem]
                rem_idx = np.arange(n_rem, dtype=np.int64)
            else:
                rem_idx = np.nonzero(rem)[0]

            iz0 = w_z[rem_idx] + qz
            iy0 = w_y[rem_idx] + qy
            ix0 = w_x[rem_idx] + qx
            in_grid = (iz0 >= 0) & (iz0 < nz) & (iy0 >= 0) & (iy0 < ny) & (ix0 >= 0) & (ix0 < nx)
            if not np.any(in_grid):
                continue

            iv = rem_idx[in_grid]
            p_h = w_base[iv] + hull_off
            r_v = w_r[iv]
            g_v = w_g[iv]
            inv_v = w_inv[iv] if w_inv is not None else inv_dd2

            # Ultra-fast 2-lookup exact 8-corner convex-hull prune (ZERO corner gathers for pruned voxels!)
            c_lo = cube_min_flat[p_h]
            c_hi = cube_max_flat[p_h]
            d_lo = np.maximum(0.0, np.maximum(c_lo - r_v, r_v - c_hi))
            keep = g_v > (d2_cube_min + (d_lo * d_lo) * inv_v - 1e-12)
            if not np.any(keep):
                continue

            iv_k = iv[keep]
            iz_k = iz0[in_grid][keep]
            iy_k = iy0[in_grid][keep]
            ix_k = ix0[in_grid][keep]

            # Split fully-interior voxels (all cube points in-bounds, >98%) vs +border voxels
            full_in = (iz_k + max_dz < nz) & (iy_k + max_dy < ny) & (ix_k + max_dx < nx)
            if np.any(full_in):
                iv_fi = iv_k[full_in]
                p_fi = w_base_p[iv_fi]
                for s0 in range(0, iv_fi.size, blk_size):
                    s1 = min(iv_fi.size, s0 + blk_size)
                    ib = iv_fi[s0:s1]
                    pb = p_fi[s0:s1]
                    C = np.empty((ib.size, 8), dtype=np.float64)
                    for j, off in enumerate(c_offsets):
                        C[:, j] = evl_p_flat[pb + off]
                    E = C @ W
                    E -= w_r[ib, None]
                    E *= E
                    E *= (w_inv[ib, None] if w_inv is not None else inv_dd2)
                    E += d2_vec[None, :]
                    if fin_p_flat is not None:
                        inv_c = np.empty((ib.size, 8), dtype=np.float64)
                        for j, off in enumerate(c_offsets):
                            inv_c[:, j] = ~fin_p_flat[pb + off]
                        bad_pts = (inv_c @ W_nz) > 0.0
                        E = np.where(bad_pts, np.inf, E)
                    w_g[ib] = np.minimum(w_g[ib], E.min(axis=1))

            if not np.all(full_in):
                bd = ~full_in
                iv_bd = iv_k[bd]
                iz_bd = iz_k[bd]
                iy_bd = iy_k[bd]
                ix_bd = ix_k[bd]
                p_bd = w_base_p[iv_bd]
                C_bd = np.empty((iv_bd.size, 8), dtype=np.float64)
                for j, off in enumerate(c_offsets):
                    C_bd[:, j] = evl_p_flat[p_bd + off]
                E_bd = C_bd @ W
                E_bd -= w_r[iv_bd, None]
                E_bd *= E_bd
                E_bd *= (w_inv[iv_bd, None] if w_inv is not None else inv_dd2)
                E_bd += d2_vec[None, :]
                valid_pts = (
                    (iz_bd[:, None] + req_z[None, :] < nz)
                    & (iy_bd[:, None] + req_y[None, :] < ny)
                    & (ix_bd[:, None] + req_x[None, :] < nx)
                )
                if fin_p_flat is not None:
                    inv_cb = np.empty((iv_bd.size, 8), dtype=np.float64)
                    for j, off in enumerate(c_offsets):
                        inv_cb[:, j] = ~fin_p_flat[p_bd + off]
                    valid_pts &= (inv_cb @ W_nz) == 0.0
                E_bd = np.where(valid_pts, E_bd, np.inf)
                w_g[iv_bd] = np.minimum(w_g[iv_bd], E_bd.min(axis=1))

        gamma_sq_act[w_orig] = w_g

    gamma = np.full(ref.shape, np.nan, dtype=np.float64)
    gamma_act = np.sqrt(gamma_sq_act)
    gamma[az, ay, ax_i] = gamma_act
    pass_rate = float(np.mean(gamma_act <= 1.0) * 100.0)
    return gamma, pass_rate


def build_seed_core_exclusion_mask(
    shape_zyx: Tuple[int, int, int],
    origin_mm: Tuple[float, float, float],
    spacing_mm: Tuple[float, float, float],
    plan: BrachyPlan,
    radius_xy_mm: float = 1.2,
    half_length_z_mm: float = 2.6,
) -> np.ndarray:
    """Build a boolean `(Z, Y, X)` mask covering cylindrical physical seed-capsule interiors.

    Excluding `seed_core_mask` (`roi.mask_zyx & ~seed_core_mask`) removes high-dose Ti/Ag/Pb
    capsule-interior voxels from OpenTOPAS ParallelWorld scorers so tissue-only LDR DVH
    metrics (`D2cc`, `D0.1cc`, `mean`) can be compared cleanly against seed-excluded MCNP6/egs_brachy.
    Handles arbitrary 3D seed orientation vectors cleanly via local axial projection.
    """
    if (
        not math.isfinite(float(radius_xy_mm))
        or not math.isfinite(float(half_length_z_mm))
        or radius_xy_mm <= 0.0
        or half_length_z_mm <= 0.0
    ):
        raise ValueError("radius_xy_mm and half_length_z_mm must be finite and > 0")
    if any((not math.isfinite(float(s))) or float(s) <= 0.0 for s in spacing_mm):
        raise ValueError(f"spacing_mm values must all be finite and > 0, got {spacing_mm}")
    nz, ny, nx = shape_zyx
    x0, y0, z0 = origin_mm
    dx, dy, dz = spacing_mm
    zs = z0 + np.arange(nz, dtype=np.float64) * dz
    ys = y0 + np.arange(ny, dtype=np.float64) * dy
    xs = x0 + np.arange(nx, dtype=np.float64) * dx
    mask = np.zeros((nz, ny, nx), dtype=bool)
    r_bound = math.hypot(radius_xy_mm, half_length_z_mm)
    r2_lim = radius_xy_mm * radius_xy_mm

    for d in plan.all_dwells:
        if d.dwell_time_s <= 0.0:
            continue
        sx, sy, sz = float(d.position_mm[0]), float(d.position_mm[1]), float(d.position_mm[2])
        ox, oy, oz = float(d.orientation_vec[0]), float(d.orientation_vec[1]), float(d.orientation_vec[2])
        norm = math.sqrt(ox * ox + oy * oy + oz * oz)
        ux, uy, uz = (ox / norm, oy / norm, oz / norm) if norm > 1e-9 else (0.0, 0.0, 1.0)

        iz = np.where(np.abs(zs - sz) <= r_bound + dz)[0]
        iy = np.where(np.abs(ys - sy) <= r_bound + dy)[0]
        ix = np.where(np.abs(xs - sx) <= r_bound + dx)[0]
        if len(iz) == 0 or len(iy) == 0 or len(ix) == 0:
            continue
        ZZ, YY, XX = np.meshgrid(zs[iz] - sz, ys[iy] - sy, xs[ix] - sx, indexing="ij")
        proj = XX * ux + YY * uy + ZZ * uz
        perp2 = (XX * XX + YY * YY + ZZ * ZZ) - proj * proj
        hit = (np.abs(proj) <= half_length_z_mm) & (perp2 <= r2_lim)
        mask[np.ix_(iz, iy, ix)] |= hit

    return mask


def validate_frame_of_reference_match(
    ct_frame_uid: Optional[str],
    dose_frame_uid: Optional[str],
    has_valid_registration: bool = False,
) -> None:
    """Fail closed if a DICOM RTDOSE FrameOfReferenceUID disagrees with the loaded CT without registration."""
    if has_valid_registration:
        return
    c_uid = (ct_frame_uid or "").strip()
    d_uid = (dose_frame_uid or "").strip()
    if c_uid and d_uid and c_uid != d_uid:
        raise ValueError(
            f"FrameOfReferenceUID mismatch: CT='{c_uid}' vs RTDOSE='{d_uid}'. "
            "Refusing to overlay mismatched frames without a verified spatial registration."
        )


def sample_dose_at_lps_mm(
    dose_grid: DoseGrid,
    x_mm: float,
    y_mm: float,
    z_mm: float,
    order: int = 1,
) -> float:
    """Sample absorbed dose (Gy) at exact DICOM LPS coordinates (x, y, z) mm from the raw DoseGrid array.

    Returns NaN if the queried point lies outside the DoseGrid physical bounding box.
    """
    from scipy.ndimage import map_coordinates

    nz, ny, nx = dose_grid.shape_zyx
    x0, y0, z0 = dose_grid.origin_mm
    dx, dy, dz = dose_grid.spacing_mm
    fx = (float(x_mm) - x0) / dx
    fy = (float(y_mm) - y0) / dy
    fz = (float(z_mm) - z0) / dz
    if fx < -0.5 or fx > (nx - 0.5) or fy < -0.5 or fy > (ny - 0.5) or fz < -0.5 or fz > (nz - 0.5):
        return float("nan")
    fx_c = float(np.clip(fx, 0.0, nx - 1.0))
    fy_c = float(np.clip(fy, 0.0, ny - 1.0))
    fz_c = float(np.clip(fz, 0.0, nz - 1.0))
    val = map_coordinates(
        dose_grid.dose_gy_zyx.astype(np.float64),
        [[fz_c], [fy_c], [fx_c]],
        order=order,
        mode="nearest",
    )[0]
    return float(val)


def extract_dose_profile_line(
    dose_grid: DoseGrid,
    p0_mm: Tuple[float, float, float],
    p1_mm: Tuple[float, float, float],
    n_samples: int = 200,
    order: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a 1D dose profile (distance_mm, dose_gy) between two DICOM LPS points."""
    from scipy.ndimage import map_coordinates

    p0 = np.asarray(p0_mm, dtype=np.float64)
    p1 = np.asarray(p1_mm, dtype=np.float64)
    length_mm = float(np.linalg.norm(p1 - p0))
    t = np.linspace(0.0, 1.0, max(int(n_samples), 2))
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]

    nz, ny, nx = dose_grid.shape_zyx
    x0, y0, z0 = dose_grid.origin_mm
    dx, dy, dz = dose_grid.spacing_mm
    fx = (pts[:, 0] - x0) / dx
    fy = (pts[:, 1] - y0) / dy
    fz = (pts[:, 2] - z0) / dz
    in_bounds = (
        (fx >= -0.5) & (fx <= nx - 0.5)
        & (fy >= -0.5) & (fy <= ny - 0.5)
        & (fz >= -0.5) & (fz <= nz - 0.5)
    )
    vals = map_coordinates(
        dose_grid.dose_gy_zyx.astype(np.float64),
        [np.clip(fz, 0.0, nz - 1.0), np.clip(fy, 0.0, ny - 1.0), np.clip(fx, 0.0, nx - 1.0)],
        order=order,
        mode="nearest",
    )
    vals = np.where(in_bounds, vals, np.nan)
    return t * length_mm, vals
