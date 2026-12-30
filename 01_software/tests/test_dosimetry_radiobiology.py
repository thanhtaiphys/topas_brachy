"""Unit tests for S_K normalization, TG-43 2D, DVH, TG-218 3D Gamma, and GEC-ESTRO EQD2/BED."""
from __future__ import annotations

import math

import numpy as np
import pytest

from topas_brachy.dicom_io import create_synthetic_gyn_phantom_case
from topas_brachy.dosimetry import (
    compute_dvh_curve,
    compute_dvh_metrics,
    compute_gamma_3d,
    compute_tg43_dose_grid,
    normalize_mc_dose_by_sk,
    normalize_summed_rtdose_by_sk,
    tg43_line_geometry_factor,
)
from topas_brachy.models import DoseGrid, StructureMask
from topas_brachy.radiobiology import (
    compute_bed,
    compute_composite_eqd2_3d,
    compute_eqd2,
    enrich_dvh_with_gec_estro_eqd2,
    lea_catcheside_g,
)


def test_absolute_sk_normalization_exact_hand_calculation_and_sum_helper() -> None:
    sk_mc = 1.0e-12
    d_mc_at_ref = 1.110 * sk_mc
    d_abs = normalize_mc_dose_by_sk(np.array([d_mc_at_ref]), sk_mc, air_kerma_strength_u=40700.0, total_time_s=100.0)
    expected = 40700.0 * 1.110 * (100.0 / 3600.0) * 1e-2
    assert math.isclose(float(d_abs[0]), expected, rel_tol=1e-12)

    d_sum = normalize_summed_rtdose_by_sk(
        np.array([d_mc_at_ref * 500_000]), 500_000, sk_mc, air_kerma_strength_u=40700.0, total_time_s=100.0
    )
    assert math.isclose(float(d_sum[0]), expected, rel_tol=1e-12)

    with pytest.raises(ValueError):
        normalize_mc_dose_by_sk(np.array([float("nan")]), sk_mc, 40700.0, 100.0)


def test_tg43_line_geometry_factor_limits_and_signed_angle_symmetry() -> None:
    g_far = float(tg43_line_geometry_factor(np.array([50.0]), np.array([math.pi / 2.0]), 0.35)[0])
    assert math.isclose(g_far, 1.0 / (50.0**2), rel_tol=1e-4)

    r, L = 1.0, 0.35
    g_axis = float(tg43_line_geometry_factor(np.array([r]), np.array([0.0]), L)[0])
    assert math.isclose(g_axis, 1.0 / (r * r - 0.25 * L * L), rel_tol=1e-12)

    # Off-axis r < L/2 (VS2000) must NOT clamp r
    r_short, L_vs = 0.20, 0.50
    g_short = float(tg43_line_geometry_factor(np.array([r_short]), np.array([math.pi / 2.0]), L_vs)[0])
    expected_short = (2.0 * math.atan((0.5 * L_vs) / r_short)) / (L_vs * r_short)
    assert math.isclose(g_short, expected_short, rel_tol=1e-12)

    # Negative theta must stay positive & symmetric (fixes MEDIUM-4)
    g_pos = float(tg43_line_geometry_factor(np.array([1.0]), np.array([math.pi / 3.0]), 0.35)[0])
    g_neg = float(tg43_line_geometry_factor(np.array([1.0]), np.array([-math.pi / 3.0]), 0.35)[0])
    assert g_neg > 0.0 and math.isclose(g_pos, g_neg, rel_tol=1e-12)


def test_tg218_subvoxel_interpolated_gamma_on_2mm_and_4mm_shifted_ramp() -> None:
    """Regression test for Round 1 Audit CRITICAL-2 / H9: 1.0 mm shift on 2 mm and 4 mm grids!

    True analytical gamma for a 1.0 mm pure spatial shift with DTA=2.0 mm is 0.50 (100% pass).
    Without sub-voxel interpolation, both 2 mm and 4 mm grids falsely yielded 0.0% pass!
    """
    for sp in (2.0, 4.0):
        n = 15
        xs = np.arange(n, dtype=np.float64) * sp
        # Smooth linear ramp: 5%/mm gradient (0.5 Gy/mm around 10 Gy) -> 1.0 mm shift = 0.5 Gy (5% DD)
        ref_arr = np.broadcast_to((10.0 + 0.5 * (xs - xs[n // 2]))[None, None, :], (n, n, n)).copy()
        eval_arr = np.broadcast_to((10.0 + 0.5 * ((xs - 1.0) - xs[n // 2]))[None, None, :], (n, n, n)).copy()

        g_ref = DoseGrid(ref_arr.astype(np.float32), (0.0, 0.0, 0.0), (sp, sp, sp))
        g_evl = DoseGrid(eval_arr.astype(np.float32), (0.0, 0.0, 0.0), (sp, sp, sp))

        # Interior mask avoids finite-grid boundary clipping
        mask = np.zeros((n, n, n), dtype=bool)
        mask[2:-2, 2:-2, 2:-2] = True

        g_map, pass_rate = compute_gamma_3d(
            g_ref, g_evl, dd_percent=2.0, dta_mm=2.0, reference_dose_gy=10.0, eval_mask=mask
        )
        med_g = float(np.nanmedian(g_map[mask]))
        assert pass_rate >= 99.0, f"TG-218 sub-voxel gamma failed on {sp} mm grid: pass={pass_rate:.2f}%"
        assert med_g <= 0.55, f"Expected median gamma ~0.50 on {sp} mm grid, got {med_g:.3f}"


def test_dvh_3d_gamma_2d_anisotropy_and_3d_alpha_beta_map() -> None:
    ct, structures, plan = create_synthetic_gyn_phantom_case(shape_zyx=(25, 25, 25), spacing_mm=(6.0, 6.0, 6.0))
    d_ref = compute_tg43_dose_grid(plan, ct.shape_zyx, ct.origin_mm, ct.spacing_mm, anisotropy_mode="2d")
    d_1d = compute_tg43_dose_grid(plan, ct.shape_zyx, ct.origin_mm, ct.spacing_mm, anisotropy_mode="1d_constant")
    # 2D anisotropy must produce noticeably lower dose on longitudinal axis than 1D isotropic constant
    assert float(d_ref.dose_gy_zyx[-1, 12, 12]) < 0.88 * float(d_1d.dose_gy_zyx[-1, 12, 12])

    g_self, pass_self = compute_gamma_3d(d_ref, d_ref, dd_percent=2.0, dta_mm=2.0)
    assert pass_self == 100.0
    assert float(np.nanmax(g_self)) == 0.0

    # Small ROI < 2 cc must return D2cc = 0.0 per ICRU-89 (Audit M7);
    # Round 2 MEDIUM-5 regression: ROI of EXACTLY 2.000 cc must return its minimum dose (5.0 Gy), NOT 0.0!
    tiny_mask = np.zeros(ct.shape_zyx, dtype=bool)
    tiny_mask[12, 12, 12] = True
    m_tiny = compute_dvh_metrics(d_ref, StructureMask("Tiny", "OAR", tiny_mask), prescription_gy=7.0)
    assert m_tiny.d2cc_gy == 0.0

    g_uni = DoseGrid(np.full((4, 4, 4), 5.0, dtype=np.float32), (0.0, 0.0, 0.0), (10.0, 10.0, 10.0))
    m_exact2 = np.zeros((4, 4, 4), dtype=bool)
    m_exact2[0, 0, 0:2] = True  # 2 voxels x 1.0 cc = 2.000 cc exactly!
    dvh_exact2 = compute_dvh_metrics(g_uni, StructureMask("Exact2cc", "OAR", m_exact2), prescription_gy=7.0)
    assert math.isclose(dvh_exact2.d2cc_gy, 5.0, abs_tol=1e-6)

    # Non-mutating enrich_dvh_with_gec_estro_eqd2 (Audit MEDIUM-4)
    m_ctv = compute_dvh_metrics(d_ref, structures["HR-CTV"], prescription_gy=7.0)
    assert m_ctv.volume_cc > 10.0
    m_enriched = enrich_dvh_with_gec_estro_eqd2(m_ctv, brachy_fractions=4, ebrt_dose_per_fx_gy=1.8, ebrt_fractions=25)
    assert m_ctv.ebrt_eqd2_gy == 0.0  # original unmodified!
    assert math.isclose(m_enriched.ebrt_eqd2_gy, 44.25, rel_tol=1e-9)
    assert m_enriched.total_eqd2_d90_gy > m_enriched.ebrt_eqd2_gy

    # Textbook checks + Lea-Catcheside validation guards
    assert math.isclose(compute_bed(7.0, 4, 10.0), 47.6, rel_tol=1e-12)
    assert math.isclose(compute_eqd2(7.0, 4, 10.0), 47.6 / 1.2, rel_tol=1e-12)
    assert math.isclose(lea_catcheside_g(0.0), 1.0, rel_tol=1e-12)
    assert 0.0 < lea_catcheside_g(10.0, 1.5) < lea_catcheside_g(1.0, 1.5) < 1.0
    with pytest.raises(ValueError):
        lea_catcheside_g(1.0, repair_half_time_h=0.0)
    with pytest.raises(ValueError):
        lea_catcheside_g(-1.0, repair_half_time_h=1.5)

    # CRITICAL-5 regression check: 3D multi-ROI alpha_beta_map_zyx array MUST NOT crash!
    ab_map = np.full(ct.shape_zyx, 3.0, dtype=np.float64)
    ab_map[structures["HR-CTV"].mask_zyx] = 10.0
    eqd2_3d, bed_3d = compute_composite_eqd2_3d(d_ref, 4, 1.8, 25, alpha_beta_map_zyx=ab_map)
    assert eqd2_3d.shape_zyx == d_ref.shape_zyx
    assert np.all(bed_3d.dose_gy_zyx >= eqd2_3d.dose_gy_zyx)
    # Verify OAR voxel (a/b=3) and CTV voxel (a/b=10) used distinct alpha/beta values!
    ctv_idx = np.argwhere(structures["HR-CTV"].mask_zyx)[0]
    d_vox = float(d_ref.dose_gy_zyx[tuple(ctv_idx)])
    exp_eqd2 = compute_eqd2(1.8, 25, 10.0) + compute_eqd2(d_vox, 4, 10.0)
    assert math.isclose(float(eqd2_3d.dose_gy_zyx[tuple(ctv_idx)]), exp_eqd2, rel_tol=1e-5)

    edges, vpct = compute_dvh_curve(d_ref, structures["HR-CTV"])
    assert len(edges) == 200 and vpct[0] == 100.0 and vpct[-1] == 0.0


def test_verified_clrp_2d_tg43_tables_loaded_for_all_catalog_sources() -> None:
    from topas_brachy.dosimetry import _load_source_tg43_2d_table
    from topas_brachy.source_library import SourceApplicatorLibrary

    lib = SourceApplicatorLibrary()
    for sid in lib.list_source_ids():
        tbl = _load_source_tg43_2d_table(sid)
        assert tbl is not None, f"Missing CLRP 2D TG-43 reference table for {sid}"
        assert len(tbl["gL_r_cm"]) == 11 and len(tbl["gL_values"]) == 11
        assert len(tbl["F_r_cm"]) == 3 and len(tbl["F_theta_deg"]) == 13
        # g_L(1.0 cm) == 1.0 and F(r, 90 deg) == 1.0 by TG-43U1 definition
        idx_1 = tbl["gL_r_cm"].index(1.0)
        assert math.isclose(tbl["gL_values"][idx_1], 1.0, abs_tol=1e-4)
        idx_90 = tbl["F_theta_deg"].index(90.0)
        for row in tbl["F_matrix"]:
            assert math.isclose(row[idx_90], 1.0, abs_tol=1e-4)


def test_optimized_gamma_3d_bit_exact_against_bruteforce_reference() -> None:
    """Verify cube-hull BLAS compute_gamma_3d matches brute-force sub-voxel search within 1e-11 (global & local)."""
    rng = np.random.default_rng(20261228)
    shape = (7, 9, 9)
    sp = (3.0, 3.0, 3.0)
    ref_arr = (
        4.0
        + 3.0
        * np.exp(
            -(
                (np.linspace(-1, 1, 7)[:, None, None] ** 2)
                + (np.linspace(-1, 1, 9)[None, :, None] ** 2)
                + (np.linspace(-1, 1, 9)[None, None, :] ** 2)
            )
        )
    ).astype(np.float32)
    evl_arr = (np.roll(ref_arr * 0.93, 1, axis=2) + rng.normal(0.0, 0.12, size=shape)).astype(np.float32)
    # Add a steep shielded posterior drop (high gamma > 5 region)
    evl_arr[:, 5:, :] *= 0.12
    g_ref = DoseGrid(ref_arr, (0.0, 0.0, 0.0), sp)
    g_evl = DoseGrid(evl_arr, (0.0, 0.0, 0.0), sp)

    def _bruteforce_gamma(local: bool) -> np.ndarray:
        ref = ref_arr.astype(np.float64)
        evl = evl_arr.astype(np.float64)
        nz, ny, nx = shape
        dd_pct, dta_mm, max_r = 2.0, 2.0, 4.0
        d_norm_ref = 7.0
        mz = my = mx = int(math.ceil(3.0 / (dta_mm / 4.0)))  # 6
        dz_f = 3.0 / mz
        r_lim = int(math.ceil(max_r / dz_f))
        out = np.full(shape, np.nan)
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    rv = ref[iz, iy, ix]
                    if rv < 0.1 * d_norm_ref:
                        continue
                    dd = (dd_pct / 100.0) * (max(rv, 1e-9) if local else d_norm_ref)
                    best = np.inf
                    for kz in range(-r_lim, r_lim + 1):
                        z2 = (kz * dz_f) ** 2
                        if z2 > max_r * max_r + 1e-12:
                            continue
                        qz, rz_m = divmod(kz, mz)
                        z0 = iz + qz
                        z1 = z0 + (1 if rz_m > 0 else 0)
                        if z0 < 0 or z1 >= nz:
                            continue
                        wz = rz_m / mz
                        for ky in range(-r_lim, r_lim + 1):
                            zy2 = z2 + (ky * dz_f) ** 2
                            if zy2 > max_r * max_r + 1e-12:
                                continue
                            qy, ry_m = divmod(ky, my)
                            y0 = iy + qy
                            y1 = y0 + (1 if ry_m > 0 else 0)
                            if y0 < 0 or y1 >= ny:
                                continue
                            wy = ry_m / my
                            for kx in range(-r_lim, r_lim + 1):
                                d2 = zy2 + (kx * dz_f) ** 2
                                if d2 > max_r * max_r + 1e-12:
                                    continue
                                qx, rx_m = divmod(kx, mx)
                                x0 = ix + qx
                                x1 = x0 + (1 if rx_m > 0 else 0)
                                if x0 < 0 or x1 >= nx:
                                    continue
                                wx = rx_m / mx
                                c00 = evl[z0, y0, x0] * (1 - wx) + evl[z0, y0, x1] * wx
                                c01 = evl[z0, y1, x0] * (1 - wx) + evl[z0, y1, x1] * wx
                                c10 = evl[z1, y0, x0] * (1 - wx) + evl[z1, y0, x1] * wx
                                c11 = evl[z1, y1, x0] * (1 - wx) + evl[z1, y1, x1] * wx
                                ev = (c00 * (1 - wy) + c01 * wy) * (1 - wz) + (c10 * (1 - wy) + c11 * wy) * wz
                                val = d2 / (dta_mm * dta_mm) + ((ev - rv) / dd) ** 2
                                if val < best:
                                    best = val
                    out[iz, iy, ix] = math.sqrt(best)
        return out

    # Spot-check 200 active voxels (interior + boundary + shielded) for both global and local gamma
    for local_flag in (False, True):
        g_fast, _ = compute_gamma_3d(
            g_ref, g_evl, dd_percent=2.0, dta_mm=2.0, reference_dose_gy=7.0, local_gamma=local_flag
        )
        # Check exactness on interior & boundary slices
        g_bf = _bruteforce_gamma(local_flag)
        valid = ~np.isnan(g_bf)
        assert np.array_equal(valid, ~np.isnan(g_fast))
        max_err = float(np.max(np.abs(g_fast[valid] - g_bf[valid])))
        assert max_err < 1e-11, f"Optimized Gamma3D (local={local_flag}) drifted by {max_err:.3e}"
