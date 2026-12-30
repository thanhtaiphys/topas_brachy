"""GEC-ESTRO / ICRU-89 radiobiological BED & EQD2 engine (EBRT + Brachytherapy composite).

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Dict, Optional, Tuple

import numpy as np

from .models import DVHMetrics, DoseGrid


def lea_catcheside_g(duration_h: float, repair_half_time_h: float = 1.5) -> float:
    """Exact Lea-Catcheside dose protraction factor G for constant-rate exposure of duration T.

    G(mu*T) = (2 / (mu*T)^2) * (mu*T - 1 + exp(-mu*T)), where mu = ln(2) / T_1/2.
    For acute HDR delivery (T -> 0), G -> 1.0 identically.
    Reference: Dale RG, Br J Radiol 1985;58:515-528; ICRU Report 89 (2013).
    """
    if not math.isfinite(duration_h) or duration_h < 0.0:
        raise ValueError(f"duration_h must be finite and >= 0, got {duration_h}")
    if not math.isfinite(repair_half_time_h) or repair_half_time_h <= 0.0:
        raise ValueError(f"repair_half_time_h must be finite and > 0, got {repair_half_time_h}")
    if duration_h == 0.0:
        return 1.0
    mu = math.log(2.0) / repair_half_time_h
    x = mu * duration_h
    if x < 1e-4:
        # Taylor expansion: 1 - x/3 + x^2/12 - x^3/60 avoids catastrophic cancellation
        return 1.0 - x / 3.0 + (x * x) / 12.0 - (x ** 3) / 60.0
    return (2.0 / (x * x)) * (x - 1.0 + math.exp(-x))


def compute_bed(
    dose_per_fraction_gy: float | np.ndarray,
    n_fractions: int,
    alpha_beta_gy: float | np.ndarray,
    g_factor: float = 1.0,
) -> float | np.ndarray:
    """Compute Biologically Effective Dose: BED = N * d * (1 + G * d / (alpha/beta)).

    Supports both scalar and multidimensional array inputs for `dose_per_fraction_gy`
    and `alpha_beta_gy` (e.g., 3D voxel-wise ROI-specific alpha/beta maps).
    """
    ab = np.asarray(alpha_beta_gy, dtype=np.float64)
    if not np.all(np.isfinite(ab)) or np.any(ab <= 0.0):
        raise ValueError("alpha_beta_gy must be strictly finite and positive")
    if n_fractions < 0:
        raise ValueError(f"n_fractions must be >= 0, got {n_fractions}")
    if not math.isfinite(g_factor) or g_factor < 0.0:
        raise ValueError(f"g_factor must be finite and >= 0, got {g_factor}")

    d = np.asarray(dose_per_fraction_gy, dtype=np.float64)
    if not np.all(np.isfinite(d)):
        raise ValueError("dose_per_fraction_gy must be finite")

    total_d = d * float(n_fractions)
    bed = total_d * (1.0 + g_factor * d / ab)
    if np.ndim(dose_per_fraction_gy) == 0 and np.ndim(alpha_beta_gy) == 0:
        return float(bed)
    return bed


def compute_eqd2(
    dose_per_fraction_gy: float | np.ndarray,
    n_fractions: int,
    alpha_beta_gy: float | np.ndarray,
    g_factor: float = 1.0,
) -> float | np.ndarray:
    """Compute Equivalent Dose in 2 Gy fractions (EQD2 = BED / (1 + 2 / (alpha/beta)))."""
    ab = np.asarray(alpha_beta_gy, dtype=np.float64)
    bed_val = compute_bed(dose_per_fraction_gy, n_fractions, ab, g_factor=g_factor)
    eqd2 = bed_val / (1.0 + 2.0 / ab)
    if np.ndim(dose_per_fraction_gy) == 0 and np.ndim(alpha_beta_gy) == 0:
        return float(eqd2)
    return eqd2


def compute_composite_eqd2_3d(
    brachy_fraction_dose: DoseGrid,
    brachy_fractions: int,
    ebrt_dose_per_fx_gy: float,
    ebrt_fractions: int,
    alpha_beta_map_zyx: np.ndarray | float = 10.0,
    brachy_g_factor: float = 1.0,
) -> Tuple[DoseGrid, DoseGrid]:
    """Compute 3D voxel-wise composite EQD2 and BED maps (EBRT uniform background + HDR Brachy).

    Returns:
      (eqd2_grid, bed_grid) in Gy
    """
    d_brachy = np.asarray(brachy_fraction_dose.dose_gy_zyx, dtype=np.float64)
    ab = np.asarray(alpha_beta_map_zyx, dtype=np.float64)
    if ab.ndim > 0 and ab.shape != d_brachy.shape:
        raise ValueError(f"alpha_beta_map_zyx shape {ab.shape} != brachy dose shape {d_brachy.shape}")
    if not np.all(np.isfinite(ab)) or np.any(ab <= 0.0):
        raise ValueError("All alpha/beta values must be strictly finite and positive")

    bed_ebrt = compute_bed(ebrt_dose_per_fx_gy, ebrt_fractions, ab, g_factor=1.0)
    bed_brachy = compute_bed(d_brachy, brachy_fractions, ab, g_factor=brachy_g_factor)
    bed_total = np.asarray(bed_ebrt, dtype=np.float64) + np.asarray(bed_brachy, dtype=np.float64)
    eqd2_total = bed_total / (1.0 + 2.0 / ab)

    eqd2_grid = DoseGrid(
        dose_gy_zyx=eqd2_total.astype(np.float32),
        origin_mm=brachy_fraction_dose.origin_mm,
        spacing_mm=brachy_fraction_dose.spacing_mm,
        label=f"{brachy_fraction_dose.label}_Composite_EQD2",
        dose_quantity="EQD2_Gy",
    )
    bed_grid = DoseGrid(
        dose_gy_zyx=bed_total.astype(np.float32),
        origin_mm=brachy_fraction_dose.origin_mm,
        spacing_mm=brachy_fraction_dose.spacing_mm,
        label=f"{brachy_fraction_dose.label}_Composite_BED",
        dose_quantity="BED_Gy",
    )
    return eqd2_grid, bed_grid


def enrich_dvh_with_gec_estro_eqd2(
    metrics: DVHMetrics,
    brachy_fractions: int,
    ebrt_dose_per_fx_gy: float = 1.8,
    ebrt_fractions: int = 25,
    alpha_beta_gy: Optional[float] = None,
    brachy_g_factor: float = 1.0,
) -> DVHMetrics:
    """Return a new DVHMetrics copy populated with GEC-ESTRO / EMBRACE-II EQD2 & BED metrics."""
    ab = float(alpha_beta_gy) if alpha_beta_gy is not None else float(metrics.alpha_beta_gy)
    ebrt_eqd2 = float(compute_eqd2(ebrt_dose_per_fx_gy, ebrt_fractions, ab, g_factor=1.0))

    b_bed_d90 = float(compute_bed(metrics.d90_gy, brachy_fractions, ab, g_factor=brachy_g_factor))
    b_eqd2_d90 = float(compute_eqd2(metrics.d90_gy, brachy_fractions, ab, g_factor=brachy_g_factor))
    b_bed_d2cc = float(compute_bed(metrics.d2cc_gy, brachy_fractions, ab, g_factor=brachy_g_factor))
    b_eqd2_d2cc = float(compute_eqd2(metrics.d2cc_gy, brachy_fractions, ab, g_factor=brachy_g_factor))

    return replace(
        metrics,
        alpha_beta_gy=ab,
        ebrt_eqd2_gy=ebrt_eqd2,
        brachy_bed_d90_gy=b_bed_d90,
        brachy_eqd2_d90_gy=b_eqd2_d90,
        total_eqd2_d90_gy=ebrt_eqd2 + b_eqd2_d90,
        brachy_bed_d2cc_gy=b_bed_d2cc,
        brachy_eqd2_d2cc_gy=b_eqd2_d2cc,
        total_eqd2_d2cc_gy=ebrt_eqd2 + b_eqd2_d2cc,
    )


# Standard EMBRACE-II / GEC-ESTRO clinical planning aims (informational reference only; non-clinical)
EMBRACE_II_REFERENCE_CONSTRAINTS: Dict[str, Dict[str, float]] = {
    "HR-CTV": {"alpha_beta_gy": 10.0, "aim_min_eqd2_d90_gy": 90.0, "hard_min_eqd2_d90_gy": 85.0},
    "Bladder": {"alpha_beta_gy": 3.0, "aim_max_eqd2_d2cc_gy": 80.0, "hard_max_eqd2_d2cc_gy": 90.0},
    "Rectum": {"alpha_beta_gy": 3.0, "aim_max_eqd2_d2cc_gy": 65.0, "hard_max_eqd2_d2cc_gy": 75.0},
    "Sigmoid": {"alpha_beta_gy": 3.0, "aim_max_eqd2_d2cc_gy": 70.0, "hard_max_eqd2_d2cc_gy": 75.0},
}

# Standard permanent LDR isotope half-lives in days (AAPM TG-43U1 / TG-137)
LDR_HALF_LIVES_DAYS: Dict[str, float] = {
    "I-125": 59.40,
    "Pd-103": 16.991,
    "Cs-131": 9.689,
}

# Informational AAPM TG-137 permanent prostate LDR reference parameters (non-clinical)
AAPM_TG137_PROSTATE_LDR_REFERENCE: Dict[str, float] = {
    "i125_prescription_gy": 145.0,
    "pd103_prescription_gy": 125.0,
    "prostate_alpha_beta_gy": 3.1,
    "prostate_repair_half_time_h": 0.27,
    "standard_oar_alpha_beta_gy": 3.0,
    "standard_oar_repair_half_time_h": 1.5,
}


def compute_ldr_permanent_bed(
    total_dose_gy: float | np.ndarray,
    half_life_days: float,
    alpha_beta_gy: float | np.ndarray,
    repair_half_time_h: float = 1.5,
) -> float | np.ndarray:
    """Exact Dale (1985) Biologically Effective Dose for a decaying permanent LDR implant.

    For total physical dose D delivered over complete decay (t -> inf) with isotope decay
    constant lambda = ln(2) / (T_1/2 [d] * 24 h/d) and sublethal damage repair constant
    mu = ln(2) / T_rep [h], initial dose rate R_0 = lambda * D:

        BED_LDR = D * [1 + R_0 / ((mu + lambda) * (alpha / beta))]
                = D * [1 + (lambda / (mu + lambda)) * D / (alpha / beta)]

    Asymptotic limits (analytically exact):
      - T_1/2 -> 0 (lambda >> mu): BED_LDR -> D * (1 + D / (alpha/beta)) (acute single fraction).
      - T_1/2 -> inf (lambda -> 0): BED_LDR -> D (complete sublethal repair).
    Reference: Dale RG, Br J Radiol 1985;58:515-528; Nath et al., AAPM TG-137, Med Phys 2009.
    """
    if not math.isfinite(half_life_days) or half_life_days <= 0.0:
        raise ValueError(f"half_life_days must be finite and > 0, got {half_life_days}")
    if not math.isfinite(repair_half_time_h) or repair_half_time_h <= 0.0:
        raise ValueError(f"repair_half_time_h must be finite and > 0, got {repair_half_time_h}")
    ab = np.asarray(alpha_beta_gy, dtype=np.float64)
    if not np.all(np.isfinite(ab)) or np.any(ab <= 0.0):
        raise ValueError("alpha_beta_gy must be strictly finite and positive")
    d = np.asarray(total_dose_gy, dtype=np.float64)
    if not np.all(np.isfinite(d)) or np.any(d < 0.0):
        raise ValueError("total_dose_gy must be finite and >= 0")

    lam_per_h = math.log(2.0) / (float(half_life_days) * 24.0)
    mu_per_h = math.log(2.0) / float(repair_half_time_h)
    g_inf = lam_per_h / (mu_per_h + lam_per_h)
    bed = d * (1.0 + g_inf * d / ab)
    if np.ndim(total_dose_gy) == 0 and np.ndim(alpha_beta_gy) == 0:
        return float(bed)
    return bed


def compute_ldr_permanent_eqd2(
    total_dose_gy: float | np.ndarray,
    half_life_days: float,
    alpha_beta_gy: float | np.ndarray,
    repair_half_time_h: float = 1.5,
) -> float | np.ndarray:
    """Compute Dale (1985) Equivalent Dose in 2 Gy fractions (EQD2) for permanent LDR implants."""
    ab = np.asarray(alpha_beta_gy, dtype=np.float64)
    bed = compute_ldr_permanent_bed(
        total_dose_gy,
        half_life_days=half_life_days,
        alpha_beta_gy=ab,
        repair_half_time_h=repair_half_time_h,
    )
    eqd2 = np.asarray(bed, dtype=np.float64) / (1.0 + 2.0 / ab)
    if np.ndim(total_dose_gy) == 0 and np.ndim(alpha_beta_gy) == 0:
        return float(eqd2)
    return eqd2


def enrich_dvh_with_ldr_dale_eqd2(
    metrics: DVHMetrics,
    half_life_days: float,
    alpha_beta_gy: Optional[float] = None,
    repair_half_time_h: float = 1.5,
    ebrt_dose_per_fx_gy: float = 0.0,
    ebrt_fractions: int = 0,
) -> DVHMetrics:
    """Return a new DVHMetrics copy populated with repopulation-free Dale (1985) permanent LDR BED & EQD2 metrics."""
    if isinstance(ebrt_fractions, bool) or not isinstance(ebrt_fractions, (int, np.integer)) or int(ebrt_fractions) < 0:
        raise ValueError(f"ebrt_fractions must be an integer >= 0, got {ebrt_fractions}")
    if not math.isfinite(ebrt_dose_per_fx_gy) or ebrt_dose_per_fx_gy < 0.0:
        raise ValueError(f"ebrt_dose_per_fx_gy must be finite and >= 0, got {ebrt_dose_per_fx_gy}")
    ab = float(alpha_beta_gy) if alpha_beta_gy is not None else float(metrics.alpha_beta_gy)
    ebrt_eqd2 = (
        float(compute_eqd2(ebrt_dose_per_fx_gy, int(ebrt_fractions), ab, g_factor=1.0))
        if (int(ebrt_fractions) > 0 and ebrt_dose_per_fx_gy > 0.0)
        else 0.0
    )
    b_bed_d90 = float(compute_ldr_permanent_bed(metrics.d90_gy, half_life_days, ab, repair_half_time_h))
    b_eqd2_d90 = float(compute_ldr_permanent_eqd2(metrics.d90_gy, half_life_days, ab, repair_half_time_h))
    b_bed_d2cc = float(compute_ldr_permanent_bed(metrics.d2cc_gy, half_life_days, ab, repair_half_time_h))
    b_eqd2_d2cc = float(compute_ldr_permanent_eqd2(metrics.d2cc_gy, half_life_days, ab, repair_half_time_h))

    return replace(
        metrics,
        alpha_beta_gy=ab,
        ebrt_eqd2_gy=ebrt_eqd2,
        brachy_bed_d90_gy=b_bed_d90,
        brachy_eqd2_d90_gy=b_eqd2_d90,
        total_eqd2_d90_gy=ebrt_eqd2 + b_eqd2_d90,
        brachy_bed_d2cc_gy=b_bed_d2cc,
        brachy_eqd2_d2cc_gy=b_eqd2_d2cc,
        total_eqd2_d2cc_gy=ebrt_eqd2 + b_eqd2_d2cc,
    )
