"""OpenTOPAS Parameter Control File (PCF) generator for MBDCA (Dual-TLE & Analog), DICOM CT & 4D Transit.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import re
from typing import Dict, List, Optional, Tuple

from .ct_materials import DEFAULT_TG186_HU_TABLE, TissueBin, generate_topas_hu_material_block
from .geometry_transform import topas_local_to_parent_matrix, unit_vector_to_topas_euler_deg
from .models import BrachyPlan, CTVolume, SimulationConfig
from .source_library import SourceApplicatorLibrary

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimelineSegment:
    """One deterministic time segment in a 4D OpenTOPAS Sequential TimeFeature delivery."""

    kind: str  # "TRANSIT_IN", "DWELL", "TRANSIT_STEP", "TRANSIT_OUT"
    channel_number: int
    t_start_s: float
    t_end_s: float
    pos_start_mm: Tuple[float, float, float]
    pos_end_mm: Tuple[float, float, float]
    euler_deg: Tuple[float, float, float]

    @property
    def duration_s(self) -> float:
        return self.t_end_s - self.t_start_s


@dataclass(frozen=True)
class GeneratedPCFMetadata:
    """Exact normalization metadata accompanying a generated multi-step OpenTOPAS PCF."""

    pcf_text: str
    total_scheduled_histories: int
    total_time_s: float
    n_steps: int
    step_histories: Tuple[int, ...]
    scoring_mode: str
    phantom_mode: str
    effective_physics_list: str = "g4em-penelope"
    grid_center_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    interseed_attenuation: bool = False
    safeguard_warnings: Tuple[str, ...] = ()
    entry_offset_mm: float = 100.0


def _segment_segment_distance_mm(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    q0: Tuple[float, float, float],
    q1: Tuple[float, float, float],
) -> float:
    """Exact analytical 3D closest Euclidean distance between finite line segments [p0, p1] and [q0, q1]."""
    ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    vx, vy, vz = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
    wx, wy, wz = p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2]

    a = ux * ux + uy * uy + uz * uz
    b = ux * vx + uy * vy + uz * vz
    c = vx * vx + vy * vy + vz * vz
    d = ux * wx + uy * wy + uz * wz
    e = vx * wx + vy * wy + vz * wz
    zero_tol = 1e-30

    if a <= zero_tol and c <= zero_tol:
        return math.sqrt(wx * wx + wy * wy + wz * wz)
    if a <= zero_tol:
        tc = max(0.0, min(1.0, e / c))
        dx, dy, dz = wx - tc * vx, wy - tc * vy, wz - tc * vz
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    if c <= zero_tol:
        sc = max(0.0, min(1.0, -d / a))
        dx, dy, dz = wx + sc * ux, wy + sc * uy, wz + sc * uz
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    # Exact cross-product squared norm ||u x v||^2 avoids catastrophic cancellation of a*c - b^2
    crx = uy * vz - uz * vy
    cry = uz * vx - ux * vz
    crz = ux * vy - uy * vx
    denom = crx * crx + cry * cry + crz * crz

    s_n, s_d = 0.0, denom
    t_n, t_d = 0.0, denom

    if denom <= 1e-24 * a * c:
        s_n, s_d = 0.0, 1.0
        t_n, t_d = e, c
    else:
        s_n = b * e - c * d
        t_n = a * e - b * d
        if s_n < 0.0:
            s_n = 0.0
            t_n = e
            t_d = c
        elif s_n > s_d:
            s_n = s_d
            t_n = e + b
            t_d = c

    if t_n < 0.0:
        t_n = 0.0
        if -d < 0.0:
            s_n = 0.0
        elif -d > a:
            s_n = s_d
        else:
            s_n = -d
            s_d = a
    elif t_n > t_d:
        t_n = t_d
        if (-d + b) < 0.0:
            s_n = 0.0
        elif (-d + b) > a:
            s_n = s_d
        else:
            s_n = -d + b
            s_d = a

    sc = 0.0 if s_d <= 0.0 else max(0.0, min(1.0, s_n / s_d))
    tc = 0.0 if t_d <= 0.0 else max(0.0, min(1.0, t_n / t_d))
    dx = wx + sc * ux - tc * vx
    dy = wy + sc * uy - tc * vy
    dz = wz + sc * uz - tc * vz
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _project_point_onto_finite_cylinder(
    p: Tuple[float, float, float],
    c: Tuple[float, float, float],
    u: Tuple[float, float, float],
    half_length_mm: float,
    radius_mm: float,
) -> Tuple[float, float, float]:
    """Exact orthogonal Euclidean projection of point `p` onto a closed finite right circular cylinder."""
    dx, dy, dz = p[0] - c[0], p[1] - c[1], p[2] - c[2]
    proj_u = dx * u[0] + dy * u[1] + dz * u[2]
    t = max(-half_length_mm, min(half_length_mm, proj_u))
    rx = dx - proj_u * u[0]
    ry = dy - proj_u * u[1]
    rz = dz - proj_u * u[2]
    r_norm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if r_norm > radius_mm and r_norm > 0.0:
        scale = radius_mm / r_norm
        rx *= scale
        ry *= scale
        rz *= scale
    return (c[0] + t * u[0] + rx, c[1] + t * u[1] + ry, c[2] + t * u[2] + rz)


def _cylinder_support_point(
    direction: Tuple[float, float, float],
    c: Tuple[float, float, float],
    u: Tuple[float, float, float],
    half_length_mm: float,
    radius_mm: float,
) -> Tuple[float, float, float]:
    """Exact support point argmax_{x in C} dot(direction, x) of a closed finite cylinder."""
    d_norm = math.sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
    du = direction[0] * u[0] + direction[1] * u[1] + direction[2] * u[2]
    t = half_length_mm if du >= 0.0 else -half_length_mm
    rx = direction[0] - du * u[0]
    ry = direction[1] - du * u[1]
    rz = direction[2] - du * u[2]
    # Re-orthogonalize against u so parallel float64 noise cannot be amplified by radius_mm / r_norm
    ru = rx * u[0] + ry * u[1] + rz * u[2]
    rx -= ru * u[0]
    ry -= ru * u[1]
    rz -= ru * u[2]
    r_norm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if r_norm > 1e-12 * max(1.0, d_norm):
        scale = radius_mm / r_norm
        rx *= scale
        ry *= scale
        rz *= scale
    else:
        rx = ry = rz = 0.0
    return (c[0] + t * u[0] + rx, c[1] + t * u[1] + ry, c[2] + t * u[2] + rz)


def _capsule_surface_gap_mm(
    c1: Tuple[float, float, float],
    u1: Tuple[float, float, float],
    c2: Tuple[float, float, float],
    u2: Tuple[float, float, float],
    outer_diameter_mm: float,
    capsule_half_length_mm: float,
    endcap_shape: str = "hemispherical",
) -> Tuple[float, float]:
    """Exact 3D surface-to-surface gap (mm) between two cylindrical or hemispherical-endcap seed capsules.

    Returns `(surface_gap_mm, centerline_segment_dist_mm)`:
      - `endcap_shape == "hemispherical"` (e.g., I-125 OncoSeed 6711): exact spherocylinder
        with hemisphere centers at `±(HL - R)`, so total length = `2*HL` and
        `surface_gap_mm = seg_dist(HL - R) - 2*R`.
      - `endcap_shape == "flat"` (e.g., Pd-103 TheraSeed 200): exact convex finite-cylinder
        Euclidean distance via analytical parallel shortcut + adaptive-restart FISTA with
        exact dual optimality certificate (catches oblique flat-rim touches and exact coaxial tips).
    """
    r_cap = 0.5 * float(outer_diameter_mm)
    hl = float(capsule_half_length_mm)
    shape = endcap_shape.lower().strip()

    if shape == "hemispherical":
        hl_axis = max(0.0, hl - r_cap)
        p0 = (c1[0] - hl_axis * u1[0], c1[1] - hl_axis * u1[1], c1[2] - hl_axis * u1[2])
        p1 = (c1[0] + hl_axis * u1[0], c1[1] + hl_axis * u1[1], c1[2] + hl_axis * u1[2])
        q0 = (c2[0] - hl_axis * u2[0], c2[1] - hl_axis * u2[1], c2[2] - hl_axis * u2[2])
        q1 = (c2[0] + hl_axis * u2[0], c2[1] + hl_axis * u2[1], c2[2] + hl_axis * u2[2])
        seg_dist = _segment_segment_distance_mm(p0, p1, q0, q1)
        return seg_dist - float(outer_diameter_mm), seg_dist

    if shape != "flat":
        raise ValueError(f"Unsupported endcap_shape '{endcap_shape}'; expected 'hemispherical' or 'flat'")

    # Reference centerline segment distance over full cylinder axis [-HL, +HL]
    p0 = (c1[0] - hl * u1[0], c1[1] - hl * u1[1], c1[2] - hl * u1[2])
    p1 = (c1[0] + hl * u1[0], c1[1] + hl * u1[1], c1[2] + hl * u1[2])
    q0 = (c2[0] - hl * u2[0], c2[1] - hl * u2[1], c2[2] - hl * u2[2])
    q1 = (c2[0] + hl * u2[0], c2[1] + hl * u2[1], c2[2] + hl * u2[2])
    seg_dist = _segment_segment_distance_mm(p0, p1, q0, q1)

    # Exact closed-form for parallel/coaxial flat cylinders
    crx = u1[1] * u2[2] - u1[2] * u2[1]
    cry = u1[2] * u2[0] - u1[0] * u2[2]
    crz = u1[0] * u2[1] - u1[1] * u2[0]
    if crx * crx + cry * cry + crz * crz <= 1e-20:
        dx, dy, dz = c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]
        axial = abs(dx * u1[0] + dy * u1[1] + dz * u1[2])
        radial_sq = max(0.0, dx * dx + dy * dy + dz * dz - axial * axial)
        radial = math.sqrt(radial_sq)
        ax_gap = axial - 2.0 * hl
        rad_gap = radial - 2.0 * r_cap
        if ax_gap <= 0.0 and rad_gap <= 0.0:
            # Signed penetration depth (negative when overlapping)
            return max(ax_gap, rad_gap), seg_dist
        return math.hypot(max(0.0, ax_gap), max(0.0, rad_gap)), seg_dist

    # Exact convex Euclidean distance between two non-parallel closed finite cylinders via
    # adaptive-restart FISTA on g(p) = 0.5 * ||p - Pi_C2(p)||^2 over C1 + exact division-free dual certificate.
    # Warm-start from closest projection among {c2, q0, q1} so near-parallel cylinders converge in <20 iters.
    p = _project_point_onto_finite_cylinder(c2, c1, u1, hl, r_cap)
    best_init_d2 = float("inf")
    for cand in (c2, q0, q1):
        p_c = _project_point_onto_finite_cylinder(cand, c1, u1, hl, r_cap)
        q_c = _project_point_onto_finite_cylinder(p_c, c2, u2, hl, r_cap)
        d2 = (p_c[0] - q_c[0]) ** 2 + (p_c[1] - q_c[1]) ** 2 + (p_c[2] - q_c[2]) ** 2
        if d2 < best_init_d2:
            best_init_d2 = d2
            p = p_c
    y = p
    t_fista = 1.0
    best_dist = float("inf")
    for _ in range(250):
        q = _project_point_onto_finite_cylinder(y, c2, u2, hl, r_cap)
        p_next = _project_point_onto_finite_cylinder(q, c1, u1, hl, r_cap)
        q_eval = _project_point_onto_finite_cylinder(p_next, c2, u2, hl, r_cap)
        vx, vy, vz = p_next[0] - q_eval[0], p_next[1] - q_eval[1], p_next[2] - q_eval[2]
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist < best_dist:
            best_dist = dist
        if dist <= 1e-9:
            return 0.0, seg_dist
        # Exact division-free separating-plane dual lower bound using h_C(d) = d.c + H|d.u| + R||d x u||:
        # dist >= min_{x in C1} n.x - max_{y in C2} n.y = -h_C1(-n) - h_C2(n)
        inv_d = 1.0 / dist
        nx, ny, nz = vx * inv_d, vy * inv_d, vz * inv_d
        du1 = abs(nx * u1[0] + ny * u1[1] + nz * u1[2])
        du2 = abs(nx * u2[0] + ny * u2[1] + nz * u2[2])
        c1x = ny * u1[2] - nz * u1[1]
        c1y = nz * u1[0] - nx * u1[2]
        c1z = nx * u1[1] - ny * u1[0]
        c2x = ny * u2[2] - nz * u2[1]
        c2y = nz * u2[0] - nx * u2[2]
        c2z = nx * u2[1] - ny * u2[0]
        dual_lb = (
            nx * (c1[0] - c2[0]) + ny * (c1[1] - c2[1]) + nz * (c1[2] - c2[2])
            - hl * (du1 + du2)
            - r_cap * (
                math.sqrt(c1x * c1x + c1y * c1y + c1z * c1z)
                + math.sqrt(c2x * c2x + c2y * c2y + c2z * c2z)
            )
        )
        if dist - dual_lb <= 1e-7:
            return dist, seg_dist

        # Adaptive restart (O'Donoghue & Candes 2015) whenever momentum opposes gradient
        mom_dot = (
            (y[0] - p_next[0]) * (p_next[0] - p[0])
            + (y[1] - p_next[1]) * (p_next[1] - p[1])
            + (y[2] - p_next[2]) * (p_next[2] - p[2])
        )
        if mom_dot > 0.0:
            t_fista = 1.0
            y = p_next
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
            beta = (t_fista - 1.0) / t_next
            y = (
                p_next[0] + beta * (p_next[0] - p[0]),
                p_next[1] + beta * (p_next[1] - p[1]),
                p_next[2] + beta * (p_next[2] - p[2]),
            )
            t_fista = t_next
        p = p_next

    return best_dist, seg_dist


def compute_min_interseed_clearance_mm(
    plan: BrachyPlan,
    outer_diameter_mm: float = 0.80,
    capsule_half_length_mm: float = 2.275,
    endcap_shape: str = "hemispherical",
) -> Dict[str, object]:
    """Compute exact minimum 3D center-to-center, segment-to-segment, and capsule surface gap (mm) across all seeds.

    Returns a dictionary with `n_seeds`, `min_center_dist_mm`, `min_segment_dist_mm`,
    `min_surface_gap_mm`, `endcap_shape`, and `has_collision` (bool). For `n_seeds < 2`,
    distance fields are `None` (valid RFC 8259 JSON `null`).
    """
    dwells = [d for d in plan.all_dwells if d.dwell_time_s > 0.0]
    n = len(dwells)
    if n < 2:
        return {
            "n_seeds": n,
            "min_center_dist_mm": None,
            "min_segment_dist_mm": None,
            "min_surface_gap_mm": None,
            "endcap_shape": endcap_shape,
            "has_collision": False,
        }

    centers: List[Tuple[float, float, float]] = []
    axes: List[Tuple[float, float, float]] = []
    for d in dwells:
        cx, cy, cz = float(d.position_mm[0]), float(d.position_mm[1]), float(d.position_mm[2])
        centers.append((cx, cy, cz))
        ox, oy, oz = d.orientation_vec
        norm = math.sqrt(ox * ox + oy * oy + oz * oz)
        if norm > 1e-9:
            axes.append((ox / norm, oy / norm, oz / norm))
        else:
            axes.append((0.0, 0.0, 1.0))

    min_c = float("inf")
    min_s = float("inf")
    min_gap = float("inf")
    for i in range(n):
        cxi, cyi, czi = centers[i]
        for j in range(i + 1, n):
            cxj, cyj, czj = centers[j]
            dc = math.sqrt((cxi - cxj) ** 2 + (cyi - cyj) ** 2 + (czi - czj) ** 2)
            if dc < min_c:
                min_c = dc
            gap, ds = _capsule_surface_gap_mm(
                centers[i],
                axes[i],
                centers[j],
                axes[j],
                outer_diameter_mm=outer_diameter_mm,
                capsule_half_length_mm=capsule_half_length_mm,
                endcap_shape=endcap_shape,
            )
            if ds < min_s:
                min_s = ds
            if gap < min_gap:
                min_gap = gap

    return {
        "n_seeds": n,
        "min_center_dist_mm": round(min_c, 4),
        "min_segment_dist_mm": round(min_s, 4),
        "min_surface_gap_mm": round(min_gap, 4),
        "endcap_shape": endcap_shape,
        "has_collision": bool(min_gap < 0.02),
    }


def _build_multiseed_ldr_isa_blocks(
    src_pcf_text: str,
    src_components: List[str],
    step_x: List[float],
    step_y: List[float],
    step_z: List[float],
    step_rx: List[float],
    step_ry: List[float],
    step_hists: List[int],
    use_layered: bool,
    outer_diameter_mm: float = 0.826,
    capsule_half_length_mm: float = 2.275,
    endcap_shape: str = "hemispherical",
) -> Tuple[str, str]:
    """Stamp N simultaneous physical LDR seed capsules + N Volumetric emitters for full interseed attenuation.

    Returns `(shared_materials_block, multiseed_geometry_and_sources_block)`.
    All N physical capsules coexist simultaneously in `SourceWorld` (when `use_layered=True`) or `World`
    (homogeneous water), so photons emitted from Seed k physically traverse and attenuate in the Ti/Ag/Pb
    structures of all neighboring seeds j != k without TimeFeature geometry rebuild overhead.
    """
    comp_set = set(src_components)
    mat_lines: List[str] = []
    geom_tpl: List[str] = []
    src_tpl: List[str] = []

    for raw in src_pcf_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if re.match(r"^[a-z]+:Ma/", s):
            mat_lines.append(s)
        elif re.match(r"^[a-z]+:So/Source/", s):
            if "NumberOfHistoriesInRun" not in s:
                src_tpl.append(s)
        elif re.match(r"^[a-z]+:Ge/[A-Za-z0-9_]+/", s):
            if "/Color" in s or "/DrawingStyle" in s:
                continue
            if re.match(r"^[a-z]+:Ge/World/", s):
                continue
            if re.match(r"^[a-z]+:Ge/SourceCapsule/(Trans[XYZ]|Rot[XYZ])\b", s):
                continue
            geom_tpl.append(s)

    if not geom_tpl or not src_tpl:
        raise ValueError("LDR source template must define both Ge/ components and So/Source/ parameters")

    # Exact 3D capsule surface-gap pre-check (catches transverse, coaxial, and oblique flat-rim collisions)
    n_seeds = len(step_hists)
    centers: List[Tuple[float, float, float]] = []
    axes: List[Tuple[float, float, float]] = []
    for i in range(n_seeds):
        rot_m = topas_local_to_parent_matrix(step_rx[i], step_ry[i], 0.0)
        centers.append((float(step_x[i]), float(step_y[i]), float(step_z[i])))
        axes.append((float(rot_m[0, 2]), float(rot_m[1, 2]), float(rot_m[2, 2])))

    r_bound_mm = math.hypot(float(capsule_half_length_mm), 0.5 * float(outer_diameter_mm))
    broad_phase_mm = 2.0 * r_bound_mm + 0.05
    min_gap_tol_mm = 0.02
    for i in range(n_seeds):
        cxi, cyi, czi = centers[i]
        for j in range(i + 1, n_seeds):
            cxj, cyj, czj = centers[j]
            center_dist = math.sqrt((cxi - cxj) ** 2 + (cyi - cyj) ** 2 + (czi - czj) ** 2)
            if center_dist > broad_phase_mm:
                continue
            gap_mm, seg_dist = _capsule_surface_gap_mm(
                centers[i],
                axes[i],
                centers[j],
                axes[j],
                outer_diameter_mm=outer_diameter_mm,
                capsule_half_length_mm=capsule_half_length_mm,
                endcap_shape=endcap_shape,
            )
            if gap_mm < min_gap_tol_mm:
                raise ValueError(
                    f"Overlapping LDR seed capsules detected for interseed_attenuation=True ({endcap_shape}): "
                    f"seed {i} and seed {j} have surface gap {gap_mm:.3f} mm "
                    f"(< {min_gap_tol_mm:.3f} mm tolerance; centerline={seg_dist:.3f} mm, "
                    f"center-to-center={center_dist:.3f} mm)"
                )

    out_lines: List[str] = [
        f"# Simultaneous Multi-Seed Physical Interseed Attenuation ({n_seeds} physical capsules + {n_seeds} emitters)"
    ]
    for k in range(n_seeds):
        pfx = f"Seed_{k:03d}_"
        out_lines.append(f"\n# --- Seed {k:03d} ({step_hists[k]} histories) ---")
        for gl in geom_tpl:
            # Rewrite Ge/<Comp>/ -> Ge/Seed_kkk_<Comp>/
            gl_k = re.sub(r"^([a-z]+:Ge/)([A-Za-z0-9_]+)(/)", lambda m: f"{m.group(1)}{pfx}{m.group(2)}{m.group(3)}", gl)
            # Rewrite Parent = "<InnerComp>" -> Parent = "Seed_kkk_<InnerComp>" (handles sc: & trailing comments!)
            m_par = re.match(r'^([a-z]+:Ge/[A-Za-z0-9_]+/Parent\s*=\s*")([A-Za-z0-9_]+)(".*)$', gl_k)
            if m_par and m_par.group(2) in comp_set:
                gl_k = f"{m_par.group(1)}{pfx}{m_par.group(2)}{m_par.group(3)}"
            out_lines.append(gl_k)
        out_lines.append(f"d:Ge/{pfx}SourceCapsule/TransX = {step_x[k]:.4f} mm")
        out_lines.append(f"d:Ge/{pfx}SourceCapsule/TransY = {step_y[k]:.4f} mm")
        out_lines.append(f"d:Ge/{pfx}SourceCapsule/TransZ = {step_z[k]:.4f} mm")
        out_lines.append(f"d:Ge/{pfx}SourceCapsule/RotX   = {step_rx[k]:.4f} deg")
        out_lines.append(f"d:Ge/{pfx}SourceCapsule/RotY   = {step_ry[k]:.4f} deg")
        if use_layered:
            for comp in src_components:
                out_lines.append(f'b:Ge/{pfx}{comp}/IsParallel = "True"')
                out_lines.append(f's:Ge/{pfx}{comp}/ParallelWorldName = "SourceWorld"')

        for sl in src_tpl:
            sl_k = sl.replace("So/Source/", f"So/Source_{k:03d}/")
            sl_k = sl_k.replace('= "SourceCapsule"', f'= "{pfx}SourceCapsule"')
            out_lines.append(sl_k)
        out_lines.append(f"i:So/Source_{k:03d}/NumberOfHistoriesInRun = {step_hists[k]}")

    return "\n".join(mat_lines), "\n".join(out_lines)


def _extract_ge_component_names(pcf_text: str) -> List[str]:
    """Parse all `s:Ge/<Name>/Type = ...` component names from a library PCF file."""
    names: List[str] = []
    for line in pcf_text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            continue
        m = re.match(r"s:Ge/([A-Za-z0-9_]+)/Type\s*=", s)
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return names


def _largest_remainder_allocate(total_histories: int, weights: List[float]) -> List[int]:
    """Apportion `total_histories` proportionally to `weights` with exact sum conservation.

    Ensures every positive-weight step receives >= 1 history when `total_histories >= len(weights)`
    without inflating small transit sub-steps systematically!
    """
    n = len(weights)
    if n == 0:
        return []
    if total_histories < 1:
        raise ValueError(f"total_histories must be >= 1, got {total_histories}")
    w_sum = sum(weights)
    if w_sum <= 0.0:
        raise ValueError("Step weights must sum to > 0")
    exact = [total_histories * (w / w_sum) for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    rem = total_histories - sum(floors)
    order = sorted(range(n), key=lambda i: exact[i] - floors[i], reverse=True)
    for idx in order[:rem]:
        floors[idx] += 1
    # Ensure every step gets at least 1 history (borrowing from largest steps so sum stays exact!)
    if total_histories >= n:
        for i in range(n):
            if floors[i] == 0:
                donor = max(range(n), key=lambda j: floors[j])
                if floors[donor] > 1:
                    floors[donor] -= 1
                    floors[i] = 1
    return floors


def compute_safe_entry_offset_mm(
    plan: BrachyPlan,
    lib: Optional[SourceApplicatorLibrary] = None,
    applicator_id: Optional[str] = None,
    source_model_id: Optional[str] = None,
    applicator_trans_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    default_offset_mm: float = 100.0,
) -> float:
    """Compute safe proximal entry offset clamped inside applicator lumen minus proximal source cable."""
    dwells = [d for d in plan.all_dwells if d.dwell_time_s > 0.0]
    app_id = applicator_id if applicator_id is not None else plan.applicator_id
    if not app_id or not dwells:
        return float(default_offset_mm)
    eff_lib = lib if lib is not None else SourceApplicatorLibrary()
    src_id = source_model_id or plan.source_model_id
    try:
        app_info = eff_lib.get_applicator_info(app_id)
        src_info = eff_lib.get_source_info(src_id)
    except Exception:
        return float(default_offset_mm)
    lumen_z_min = float(app_info.get("lumen_z_min_mm", -50.0)) + float(applicator_trans_mm[2])
    cable_len = abs(float(src_info.get("proximal_cable_end_mm", -10.0)))
    min_dwell_z = min(d.position_mm[2] for d in dwells)
    max_safe_offset = max(2.0, min_dwell_z - (lumen_z_min + cable_len + 1.0))
    return float(min(45.0, max_safe_offset))


def build_4d_delivery_timeline(
    plan: BrachyPlan,
    entry_offset_mm: float = 100.0,
    transit_speed_cm_s_override: Optional[float] = None,
    inter_dwell_speed_cm_s_override: Optional[float] = None,
) -> Tuple[List[TimelineSegment], Dict[str, float]]:
    """Construct exact chronological 4D source trajectory (dwells + inter-dwell + entry/exit transit).

    Supports both distal-to-proximal stepping (standard HDR retraction: dwells[-1] proximal)
    and proximal-to-distal stepping (explicitly increasing DICOM ControlPointRelativePosition:
    dwells[0] proximal), routing TRANSIT_IN and TRANSIT_OUT along the catheter dwell polyline
    without tissue shortcuts. Maintains strict physical time conservation:
      total_time_s == total_dwell_time_s + total_transit_time_s.
    """
    segments: List[TimelineSegment] = []
    t_cur = 0.0
    dwell_sum = 0.0
    transit_sum = 0.0

    for ch in plan.channels:
        dwells = [d for d in ch.dwells if d.dwell_time_s > 0.0]
        if not dwells:
            continue
        v_io_cm_s = transit_speed_cm_s_override if transit_speed_cm_s_override is not None else ch.transit_speed_cm_s
        v_st_cm_s = inter_dwell_speed_cm_s_override if inter_dwell_speed_cm_s_override is not None else ch.inter_dwell_speed_cm_s
        v_io_mm_s = max(float(v_io_cm_s) * 10.0, 1.0)
        v_step_mm_s = max(float(v_st_cm_s) * 10.0, 1.0)

        # Detect proximal-to-distal stepping when DICOM ControlPointRelativePosition is strictly
        # increasing (e.g., 10 -> 20 -> 30 mm) and points along +orientation_vec; otherwise assume
        # standard clinical distal-to-proximal stepping where dwells[-1] is proximal.
        rel_pos = [float(d.relative_position_mm) for d in dwells]
        prox_to_dist = False
        if len(dwells) >= 2 and all(rel_pos[i + 1] > rel_pos[i] + 1e-6 for i in range(len(dwells) - 1)):
            u0 = dwells[0].orientation_vec
            step_vec = (
                dwells[-1].position_mm[0] - dwells[0].position_mm[0],
                dwells[-1].position_mm[1] - dwells[0].position_mm[1],
                dwells[-1].position_mm[2] - dwells[0].position_mm[2],
            )
            if (step_vec[0] * u0[0] + step_vec[1] * u0[1] + step_vec[2] * u0[2]) > 0.0:
                prox_to_dist = True

        prox_d = dwells[0] if prox_to_dist else dwells[-1]
        ux, uy, uz = prox_d.orientation_vec
        un = math.sqrt(ux * ux + uy * uy + uz * uz) or 1.0
        ux, uy, uz = ux / un, uy / un, uz / un
        eff_offset = max(0.0, float(entry_offset_mm))
        entry_pos = (
            prox_d.position_mm[0] - ux * eff_offset,
            prox_d.position_mm[1] - uy * eff_offset,
            prox_d.position_mm[2] - uz * eff_offset,
        )

        # 1. Transit IN along catheter polyline from entry_pos to first active dwell
        if prox_to_dist:
            in_waypoints = [entry_pos, dwells[0].position_mm]
            in_orients = [prox_d.orientation_vec, dwells[0].orientation_vec]
        else:
            in_waypoints = [entry_pos] + [d.position_mm for d in reversed(dwells)]
            in_orients = [prox_d.orientation_vec] + [d.orientation_vec for d in reversed(dwells)]
        for wp_i in range(len(in_waypoints) - 1):
            p0, p1 = in_waypoints[wp_i], in_waypoints[wp_i + 1]
            dist = math.dist(p0, p1)
            if dist > 1e-9:
                dt = dist / v_io_mm_s
                euler_wp = unit_vector_to_topas_euler_deg(in_orients[wp_i + 1])
                segments.append(TimelineSegment("TRANSIT_IN", ch.channel_number, t_cur, t_cur + dt, p0, p1, euler_wp))
                t_cur += dt
                transit_sum += dt

        # 2. Dwell i + inter-dwell step i -> i+1
        for i, d in enumerate(dwells):
            euler_d = unit_vector_to_topas_euler_deg(d.orientation_vec)
            segments.append(TimelineSegment("DWELL", ch.channel_number, t_cur, t_cur + d.dwell_time_s, d.position_mm, d.position_mm, euler_d))
            t_cur += d.dwell_time_s
            dwell_sum += d.dwell_time_s

            if i + 1 < len(dwells):
                nxt = dwells[i + 1]
                dist_step = math.dist(d.position_mm, nxt.position_mm)
                if dist_step > 1e-9:
                    dt_step = dist_step / v_step_mm_s
                    segments.append(TimelineSegment("TRANSIT_STEP", ch.channel_number, t_cur, t_cur + dt_step, d.position_mm, nxt.position_mm, euler_d))
                    t_cur += dt_step
                    transit_sum += dt_step

        # 3. Transit OUT along catheter polyline from last dwell back to entry_pos
        if prox_to_dist:
            out_waypoints = [d.position_mm for d in reversed(dwells)] + [entry_pos]
            out_orients = [d.orientation_vec for d in reversed(dwells)] + [prox_d.orientation_vec]
        else:
            out_waypoints = [prox_d.position_mm, entry_pos]
            out_orients = [prox_d.orientation_vec, prox_d.orientation_vec]
        for wp_i in range(len(out_waypoints) - 1):
            p0, p1 = out_waypoints[wp_i], out_waypoints[wp_i + 1]
            dist_out = math.dist(p0, p1)
            if dist_out > 1e-9:
                dt_out = dist_out / v_io_mm_s
                euler_out = unit_vector_to_topas_euler_deg(out_orients[wp_i])
                segments.append(TimelineSegment("TRANSIT_OUT", ch.channel_number, t_cur, t_cur + dt_out, p0, p1, euler_out))
                t_cur += dt_out
                transit_sum += dt_out

    summary = {
        "total_dwell_time_s": dwell_sum,
        "total_transit_time_s": transit_sum,
        "total_time_s": t_cur,
        "transit_time_fraction_pct": (100.0 * transit_sum / t_cur) if t_cur > 0 else 0.0,
        "n_segments": len(segments),
    }
    return segments, summary


def generate_sk_calibration_pcf(
    source_model_id: str,
    lib: SourceApplicatorLibrary,
    histories: int = 2_000_000,
    threads: int = 8,
    seed: int = 20261227,
    physics_list: str = "g4em-penelope",
    scoring_radius_cm: float = 100.0,
    ring_half_thickness_cm: float = 0.5,
    ring_half_height_cm: float = 0.5,
) -> str:
    """Generate self-consistent in-vacuum dry-air kerma strength S_{K,MC} OpenTOPAS PCF."""
    if not (0.0 < ring_half_thickness_cm < scoring_radius_cm < 125.0 - ring_half_thickness_cm):
        raise ValueError(
            f"Invalid S_K ring geometry: radius={scoring_radius_cm} cm, half_thick={ring_half_thickness_cm} cm"
        )
    if ring_half_height_cm <= 0.0 or ring_half_height_cm >= 125.0:
        raise ValueError(f"Invalid ring_half_height_cm={ring_half_height_cm}")

    src_info = lib.get_source_info(source_model_id)
    src_rel = src_info["pcf_file"]
    iso = str(src_info.get("isotope", "Ir-192"))
    is_ldr = iso in ("I-125", "Pd-103", "Cs-131")
    cutoff_kev = 5.0 if is_ldr else 10.0
    cut_gamma_mm = 0.005 if is_ldr else 0.01
    r_min = scoring_radius_cm - ring_half_thickness_cm
    r_max = scoring_radius_cm + ring_half_thickness_cm

    if is_ldr:
        # AAPM TG-43U1 / NIST WAFAC +/-7.6 deg polar aperture (Rivard et al., Med. Phys. 31, 2004):
        # prevents edge-on flat end-coating self-absorption bias (e.g., ~8.4% on Pd-103 TheraSeed 200 Heavy)
        scoring_desc = f"NIST WAFAC +/-7.6 deg spherical band at d = {scoring_radius_cm:.1f} cm in VacuumDryAir"
        sk_geom_block = f"""# NIST WAFAC +/-7.6 deg spherical dry-air kerma scoring band at d = {scoring_radius_cm:.1f} cm (mass-world)
s:Ge/SKRing/Type       = "TsSphere"
s:Ge/SKRing/Parent     = "World"
s:Ge/SKRing/Material   = "VacuumDryAir"
d:Ge/SKRing/RMin       = {r_min:.4f} cm
d:Ge/SKRing/RMax       = {r_max:.4f} cm
d:Ge/SKRing/SPhi       = 0. deg
d:Ge/SKRing/DPhi       = 360. deg
d:Ge/SKRing/STheta     = 82.4 deg
d:Ge/SKRing/DTheta     = 15.2 deg
b:Ge/SKRing/IsParallel = "F"
"""
    else:
        scoring_desc = f"2*pi dry-air kerma ring at d = {scoring_radius_cm:.1f} cm in VacuumDryAir"
        sk_geom_block = f"""# Azimuthally symmetric dry-air kerma scoring ring at d = {scoring_radius_cm:.1f} cm (mass-world)
s:Ge/SKRing/Type       = "TsCylinder"
s:Ge/SKRing/Parent     = "World"
s:Ge/SKRing/Material   = "VacuumDryAir"
d:Ge/SKRing/RMin       = {r_min:.4f} cm
d:Ge/SKRing/RMax       = {r_max:.4f} cm
d:Ge/SKRing/HL         = {ring_half_height_cm:.4f} cm
d:Ge/SKRing/SPhi       = 0. deg
d:Ge/SKRing/DPhi       = 360. deg
b:Ge/SKRing/IsParallel = "F"
"""

    return f"""# ==============================================================================
# SPDX-License-Identifier: MIT
# NON-CLINICAL RESEARCH & EDUCATIONAL SIMULATION ONLY (ZERO-PHI)
#
# topas_brachy — Self-Consistent In-Vacuum Air-Kerma Strength S_K Calibration
# Source: {src_info["display_name"]} ({source_model_id})
# Scoring: {scoring_desc}
#          delta = {cutoff_kev:.1f} keV photon cutoff (AAPM TG-43U1 / HEBD Report 229)
# ==============================================================================

includeFile = materials/TG186_Materials.txt
includeFile = {src_rel}

# Vacuum world box (2.5 m side -> contains 100 cm ring comfortably)
d:Ge/World/HLX = 125. cm
d:Ge/World/HLY = 125. cm
d:Ge/World/HLZ = 125. cm
s:Ge/World/Material = "VacuumDryAir"

# Physics: accurate low-energy EM, local electron deposition for kerma scoring
sv:Ph/Default/Modules = 1 "{physics_list}"
d:Ph/Default/CutForElectron = 100. cm
d:Ph/Default/CutForGamma = {cut_gamma_mm:.4f} mm

{sk_geom_block}
# Scorer: Dry-air collisional kerma (Gy/history -> multiply by d^2 [cm^2] for S_{{K,MC}})
s:Sc/AirKermaRing/Quantity                   = "TrackLengthEstimator"
sv:Sc/AirKermaRing/Report                    = 2 "Mean" "Standard_Deviation"
s:Sc/AirKermaRing/InputFile                  = "data/Muen_dryair_allZ.dat"
s:Sc/AirKermaRing/Component                  = "SKRing"
s:Sc/AirKermaRing/OutputType                 = "csv"
s:Sc/AirKermaRing/OutputFile                 = "SK_AirKerma_{source_model_id}"
s:Sc/AirKermaRing/IfOutputFileAlreadyExists  = "Overwrite"
b:Sc/AirKermaRing/OutputToConsole            = "F"
sv:Sc/AirKermaRing/OnlyIncludeParticlesNamed = 1 "gamma"
d:Sc/AirKermaRing/OnlyIncludeIfIncidentParticleKEAbove = {cutoff_kev:.1f} keV

i:Ts/NumberOfThreads = {threads}
i:Ts/Seed = {seed}
i:Ts/ShowHistoryCountAtInterval = 0
b:Gr/Enable = "F"
b:Ts/PauseBeforeQuit = "F"
i:So/Source/NumberOfHistoriesInRun = {histories}
"""


def generate_plan_mbdca_pcf_with_metadata(
    plan: BrachyPlan,
    config: SimulationConfig,
    lib: SourceApplicatorLibrary,
    phantom_mode: str = "water_cube",
    phantom_hl_cm: float = 25.0,
    transit_only: bool = False,
    dicom_ct_dir_rel: Optional[str] = None,
    ct_volume: Optional[CTVolume] = None,
    hu_bins: Optional[List[TissueBin]] = None,
    applicator_trans_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    applicator_rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    grid_center_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> GeneratedPCFMetadata:
    """Generate complete OpenTOPAS MBDCA PCF + exact normalization metadata.

    Supported `phantom_mode` values:
      - `"water_cube"`: Homogeneous `WaterTG43` phantom cube (side `2 * phantom_hl_cm`).
      - `"dicom_ct"`: Real voxelized `TsDicomPatient` (pre-tagged MAR-cleaned TG-186 DICOM CT
        directory in `dicom_ct_dir_rel`) with OpenTOPAS `LayeredMassGeometryWorlds` placing
        `ApplicatorWorld` and `SourceWorld` cleanly over the patient CT in exact DICOM World LPS
        coordinates — ZERO mother-lumen coordinate offsets and ZERO multi-channel overlaps!

    Supported `config.scoring_mode` values:
      - `"dual_tle"`: Simultaneous correlated Dm,m (`Muen.dat`) + Dw,m (`Muen_water_allZ.dat`).
      - `"tle_dmm"`: Local-medium TLE collisional kerma only.
      - `"analog"`: Full secondary-electron transport (`DoseToMedium` + `DoseToWater`, no particle filter).
    """
    if config.scoring_mode not in ("dual_tle", "tle_dmm", "analog"):
        raise ValueError(
            f"Unsupported scoring_mode '{config.scoring_mode}'. Choose from 'dual_tle', 'tle_dmm', 'analog'."
        )
    if phantom_mode not in ("water_cube", "dicom_ct"):
        raise ValueError(
            f"Unsupported phantom_mode '{phantom_mode}'. Choose from 'water_cube', 'dicom_ct'."
        )
    if phantom_mode == "dicom_ct" and not dicom_ct_dir_rel:
        raise ValueError("phantom_mode='dicom_ct' requires `dicom_ct_dir_rel` (e.g., 'patient_ct_tags')")

    src_info = lib.get_source_info(config.source_model_id)
    src_isotope = str(src_info.get("isotope", ""))
    src_rel = src_info["pcf_file"]
    src_pcf_text = lib.get_source_pcf_path(config.source_model_id).read_text(encoding="utf-8")
    src_components = _extract_ge_component_names(src_pcf_text)

    if config.interseed_attenuation:
        if config.enable_4d_transit or transit_only:
            raise ValueError("interseed_attenuation=True is mutually exclusive with enable_4d_transit / transit_only")
        if src_isotope not in ("I-125", "Pd-103", "Cs-131"):
            raise ValueError(
                f"interseed_attenuation=True is intended for permanent multi-seed LDR isotopes (I-125/Pd-103/Cs-131), "
                f"got '{src_isotope}' ({config.source_model_id})"
            )
        if config.applicator_id is not None:
            raise ValueError(
                f"interseed_attenuation=True is for bare permanent LDR seed implants and is incompatible with "
                f"HDR applicator '{config.applicator_id}'; pass applicator_id=None explicitly."
            )

    use_tle = config.scoring_mode in ("dual_tle", "tle_dmm")
    cut_e_str = "10. cm" if use_tle else f"{config.cut_electron_analog_mm:.4f} mm"
    eff_cut_gamma_mm = (
        min(float(config.cut_gamma_mm), 0.005)
        if src_isotope in ("I-125", "Pd-103", "Cs-131")
        else float(config.cut_gamma_mm)
    )
    # Safeguard #3 (Geant4 11.1.3 MT em0100): TsScoreDoseToWater on multi-threaded workers triggers
    # G4Exception em0100 under g4em-penelope even with G4WaterPreinit; g4em-livermore + G4WaterPreinit
    # is verified 0-exception across 8 MT threads with <0.1% agreement.
    effective_physics_list = config.physics_list
    physics_note = ""
    safeguard_warnings: List[str] = []
    if (
        config.scoring_mode == "analog"
        and config.threads != 1
        and config.physics_list == "g4em-penelope"
    ):
        effective_physics_list = "g4em-livermore"
        msg = (
            "Safeguard #3 auto-switch: g4em-penelope -> g4em-livermore for multi-threaded "
            "Analog DoseToWater (prevents Geant4 11.1.3 MT G4Exception em0100; use threads=1 "
            "to keep g4em-penelope explicitly)."
        )
        safeguard_warnings.append(msg)
        _LOG.warning(msg)
        physics_note = (
            "# Safeguard #3 auto-switch: g4em-penelope -> g4em-livermore for MT Analog DoseToWater\n"
            "# (prevents Geant4 11.1.3 MT G4Exception em0100 in G4EmCalculator::ComputeTotalDEDX)\n"
        )

    hx, hy, hz = config.grid_hl_mm
    bx, by, bz = config.grid_bins
    gcx, gcy, gcz = grid_center_mm

    dwells = [d for d in plan.all_dwells if d.dwell_time_s > 0.0]
    if not dwells:
        raise ValueError("BrachyPlan contains zero positive dwell times")

    # Compute safe proximal entry offset clamped to applicator lumen minus proximal source cable length
    entry_offset = compute_safe_entry_offset_mm(
        plan=plan,
        lib=lib,
        applicator_id=config.applicator_id,
        source_model_id=config.source_model_id,
        applicator_trans_mm=applicator_trans_mm,
        default_offset_mm=100.0,
    )

    if config.enable_4d_transit or transit_only:
        segments, timing = build_4d_delivery_timeline(
            plan,
            entry_offset_mm=entry_offset,
            transit_speed_cm_s_override=config.transit_speed_cm_s,
            inter_dwell_speed_cm_s_override=config.inter_dwell_speed_cm_s,
        )
        if transit_only:
            segments = [s for s in segments if s.kind != "DWELL"]
            total_t = timing["total_transit_time_s"]
            if total_t <= 0.0 or not segments:
                raise ValueError("transit_only=True requested, but plan has zero transit duration")
        else:
            total_t = timing["total_time_s"]

        step_weights: List[float] = []
        step_x: List[float] = []
        step_y: List[float] = []
        step_z: List[float] = []
        step_rx: List[float] = []
        step_ry: List[float] = []

        for seg in segments:
            n_sub = 1 if seg.kind == "DWELL" else max(2, min(15, int(math.ceil(math.dist(seg.pos_start_mm, seg.pos_end_mm) / 4.0))))
            dt_sub = seg.duration_s / n_sub
            for s_idx in range(n_sub):
                frac = (s_idx + 0.5) / n_sub
                px = seg.pos_start_mm[0] + frac * (seg.pos_end_mm[0] - seg.pos_start_mm[0])
                py = seg.pos_start_mm[1] + frac * (seg.pos_end_mm[1] - seg.pos_start_mm[1])
                pz = seg.pos_start_mm[2] + frac * (seg.pos_end_mm[2] - seg.pos_start_mm[2])
                step_weights.append(dt_sub)
                step_x.append(px)
                step_y.append(py)
                step_z.append(pz)
                step_rx.append(seg.euler_deg[0])
                step_ry.append(seg.euler_deg[1])
        step_hists = _largest_remainder_allocate(config.histories_total, step_weights)
    else:
        total_t = float(sum(d.dwell_time_s for d in dwells))
        step_weights = []
        step_x, step_y, step_z, step_rx, step_ry = [], [], [], [], []
        for d in dwells:
            rx, ry, _rz = unit_vector_to_topas_euler_deg(d.orientation_vec)
            step_weights.append(d.dwell_time_s)
            step_x.append(d.position_mm[0])
            step_y.append(d.position_mm[1])
            step_z.append(d.position_mm[2])
            step_rx.append(rx)
            step_ry.append(ry)
        if config.interseed_attenuation and config.histories_total < len(step_weights):
            raise ValueError(
                f"histories_total ({config.histories_total}) must be >= number of seeds ({len(step_weights)}) "
                f"when interseed_attenuation=True"
            )
        step_hists = _largest_remainder_allocate(config.histories_total, step_weights)

    n_steps = len(step_hists)
    total_scheduled = sum(step_hists)
    t_idx_str = " ".join(f"{float(i + 1):.1f}" for i in range(n_steps))
    tx_str = " ".join(f"{v:.4f}" for v in step_x)
    ty_str = " ".join(f"{v:.4f}" for v in step_y)
    tz_str = " ".join(f"{v:.4f}" for v in step_z)
    rx_str = " ".join(f"{v:.4f}" for v in step_rx)
    ry_str = " ".join(f"{v:.4f}" for v in step_ry)
    hist_str = " ".join(str(v) for v in step_hists)

    # LayeredMassGeometry guarantees exact World LPS placement for multi-channel applicators & CT!
    app_include = ""
    layered_worlds: List[str] = []
    layered_lines: List[str] = []
    use_layered = (phantom_mode == "dicom_ct") or (config.applicator_id is not None)

    if config.applicator_id:
        app_info = lib.get_applicator_info(config.applicator_id)
        app_include = f"includeFile = {app_info['pcf_file']}\n"
        app_pcf_text = lib.get_applicator_pcf_path(config.applicator_id).read_text(encoding="utf-8")
        app_components = _extract_ge_component_names(app_pcf_text)
        atx, aty, atz = applicator_trans_mm
        arx, ary, arz = applicator_rot_deg
        layered_lines.append("# Applicator 6-DOF registration in DICOM World LPS")
        layered_lines.append(f"d:Ge/ApplicatorGroup/TransX = {atx:.4f} mm")
        layered_lines.append(f"d:Ge/ApplicatorGroup/TransY = {aty:.4f} mm")
        layered_lines.append(f"d:Ge/ApplicatorGroup/TransZ = {atz:.4f} mm")
        layered_lines.append(f"d:Ge/ApplicatorGroup/RotX   = {arx:.4f} deg")
        layered_lines.append(f"d:Ge/ApplicatorGroup/RotY   = {ary:.4f} deg")
        layered_lines.append(f"d:Ge/ApplicatorGroup/RotZ   = {arz:.4f} deg")
        if use_layered:
            layered_worlds.append("ApplicatorWorld")
            for comp in app_components:
                layered_lines.append(f'b:Ge/{comp}/IsParallel = "True"')
                layered_lines.append(f's:Ge/{comp}/ParallelWorldName = "ApplicatorWorld"')

    if use_layered:
        layered_worlds.append("SourceWorld")
        if not config.interseed_attenuation:
            layered_lines.append("# SourceCapsule placed in highest-priority LayeredMassGeometry World (exact World LPS)")
            layered_lines.append('s:Ge/SourceCapsule/Parent = "World"')
            for comp in src_components:
                layered_lines.append(f'b:Ge/{comp}/IsParallel = "True"')
                layered_lines.append(f's:Ge/{comp}/ParallelWorldName = "SourceWorld"')
        worlds_str = " ".join(f'"{w}"' for w in layered_worlds)
        layered_lines.append(f"sv:Ph/Default/LayeredMassGeometryWorlds = {len(layered_worlds)} {worlds_str}")
    elif not config.interseed_attenuation:
        layered_lines.append('s:Ge/SourceCapsule/Parent = "World"')

    if config.interseed_attenuation:
        src_include_line = ""
        isa_mats_block, isa_multiseed_block = _build_multiseed_ldr_isa_blocks(
            src_pcf_text=src_pcf_text,
            src_components=src_components,
            step_x=step_x,
            step_y=step_y,
            step_z=step_z,
            step_rx=step_rx,
            step_ry=step_ry,
            step_hists=step_hists,
            use_layered=use_layered,
            outer_diameter_mm=float(src_info.get("outer_diameter_mm", 0.826)),
            capsule_half_length_mm=abs(float(src_info.get("proximal_cable_end_mm", -2.275))),
            endcap_shape=str(src_info.get("endcap_shape", "hemispherical")),
        )
    else:
        src_include_line = f"includeFile = {src_rel}\n"
        isa_mats_block = ""
        isa_multiseed_block = ""

    layered_block = "\n".join(layered_lines)

    # Seed coordinate extent applies to BOTH dicom_ct and water_cube so seeds never clip World bounds
    max_seed_ext_mm = max(
        max(abs(px), abs(py), abs(pz)) + 15.0
        for px, py, pz in zip(step_x, step_y, step_z)
    )

    # Phantom World block: water_cube vs real voxelized MAR-cleaned DICOM CT (TsDicomPatient)
    if phantom_mode == "dicom_ct":
        if ct_volume is not None:
            nz, ny, nx = ct_volume.shape_zyx
            dx, dy, dz = ct_volume.spacing_mm
            x0, y0, z0 = ct_volume.origin_mm
            cx = x0 + 0.5 * (nx - 1) * dx
            cy = y0 + 0.5 * (ny - 1) * dy
            cz = z0 + 0.5 * (nz - 1) * dz
            max_ext_mm = max(
                abs(cx) + 0.5 * nx * dx,
                abs(cy) + 0.5 * ny * dy,
                abs(cz) + 0.5 * nz * dz,
                abs(gcx) + hx,
                abs(gcy) + hy,
                abs(gcz) + hz,
                max_seed_ext_mm,
            )
            world_hl = max(phantom_hl_cm, max_ext_mm / 10.0 + 5.0)
        else:
            cx = cy = cz = 0.0
            max_ext_mm = max(abs(gcx) + hx, abs(gcy) + hy, abs(gcz) + hz, max_seed_ext_mm)
            world_hl = max(phantom_hl_cm, max_ext_mm / 10.0 + 5.0)
        hu_block = generate_topas_hu_material_block(hu_bins or DEFAULT_TG186_HU_TABLE, component_name="PatientCT")
        phantom_block = f"""# Voxelized MAR-Cleaned TG-186 Patient CT (TsDicomPatient in exact DICOM World LPS)
d:Ge/World/HLX = {world_hl:.2f} cm
d:Ge/World/HLY = {world_hl:.2f} cm
d:Ge/World/HLZ = {world_hl:.2f} cm
s:Ge/World/Material = "AirTG43"

s:Ge/PatientCT/Type           = "TsDicomPatient"
s:Ge/PatientCT/Parent         = "World"
s:Ge/PatientCT/DicomDirectory = "{dicom_ct_dir_rel}"
d:Ge/PatientCT/TransX         = {cx:.4f} mm
d:Ge/PatientCT/TransY         = {cy:.4f} mm
d:Ge/PatientCT/TransZ         = {cz:.4f} mm
{hu_block}"""
    else:
        max_ext_mm = max(abs(gcx) + hx, abs(gcy) + hy, abs(gcz) + hz, max_seed_ext_mm)
        if ct_volume is not None:
            nz_c, ny_c, nx_c = ct_volume.shape_zyx
            dx_c, dy_c, dz_c = ct_volume.spacing_mm
            x0_c, y0_c, z0_c = ct_volume.origin_mm
            cx_c = x0_c + 0.5 * (nx_c - 1) * dx_c
            cy_c = y0_c + 0.5 * (ny_c - 1) * dy_c
            cz_c = z0_c + 0.5 * (nz_c - 1) * dz_c
            max_ext_mm = max(
                max_ext_mm,
                abs(cx_c) + 0.5 * nx_c * dx_c,
                abs(cy_c) + 0.5 * ny_c * dy_c,
                abs(cz_c) + 0.5 * nz_c * dz_c,
            )
        req_cm = max_ext_mm / 10.0
        world_hl = phantom_hl_cm if req_cm <= phantom_hl_cm + 1e-6 else (req_cm + 5.0)
        phantom_block = f"""# Homogeneous Water Phantom World (water_cube)
d:Ge/World/HLX = {world_hl:.2f} cm
d:Ge/World/HLY = {world_hl:.2f} cm
d:Ge/World/HLZ = {world_hl:.2f} cm
s:Ge/World/Material = "WaterTG43"
"""

    # Scorer block (bind ReferencedDicomPatient in dicom_ct mode so RTDOSE inherits CT IPP & FrameOfReferenceUID)
    ref_ct_dmm = 's:Sc/DoseDmm/ReferencedDicomPatient     = "PatientCT"\n' if phantom_mode == "dicom_ct" else ""
    ref_ct_dwm = 's:Sc/DoseDwm/ReferencedDicomPatient     = "PatientCT"\n' if phantom_mode == "dicom_ct" else ""
    preinit_pos_cm = max(1.0, world_hl - 0.5)
    if config.scoring_mode == "dual_tle":
        scorer_block = f"""# Simultaneous Correlated Dual-TLE Scoring: Dm,m (Muen.dat) + Dw,m (Muen_water_allZ.dat)
s:Sc/DoseDmm/Quantity                   = "TrackLengthEstimator"
sv:Sc/DoseDmm/Report                    = 1 "Sum"
s:Sc/DoseDmm/InputFile                  = "data/Muen.dat"
s:Sc/DoseDmm/Component                  = "DoseGrid"
{ref_ct_dmm}s:Sc/DoseDmm/OutputType                 = "DICOM"
b:Sc/DoseDmm/DICOMOutput32BitsPerPixel  = "True"
s:Sc/DoseDmm/OutputFile                 = "Dose_Dmm"
s:Sc/DoseDmm/IfOutputFileAlreadyExists  = "Overwrite"
b:Sc/DoseDmm/OutputToConsole            = "F"
sv:Sc/DoseDmm/OnlyIncludeParticlesNamed = 1 "gamma"

s:Sc/DoseDwm/Quantity                   = "TrackLengthEstimator"
sv:Sc/DoseDwm/Report                    = 1 "Sum"
s:Sc/DoseDwm/InputFile                  = "data/Muen_water_allZ.dat"
s:Sc/DoseDwm/Component                  = "DoseGrid"
{ref_ct_dwm}s:Sc/DoseDwm/OutputType                 = "DICOM"
b:Sc/DoseDwm/DICOMOutput32BitsPerPixel  = "True"
s:Sc/DoseDwm/OutputFile                 = "Dose_Dwm"
s:Sc/DoseDwm/IfOutputFileAlreadyExists  = "Overwrite"
b:Sc/DoseDwm/OutputToConsole            = "F"
sv:Sc/DoseDwm/OnlyIncludeParticlesNamed = 1 "gamma"
"""
    elif config.scoring_mode == "tle_dmm":
        scorer_block = f"""s:Sc/DoseDmm/Quantity                   = "TrackLengthEstimator"
sv:Sc/DoseDmm/Report                    = 1 "Sum"
s:Sc/DoseDmm/InputFile                  = "data/Muen.dat"
s:Sc/DoseDmm/Component                  = "DoseGrid"
{ref_ct_dmm}s:Sc/DoseDmm/OutputType                 = "DICOM"
b:Sc/DoseDmm/DICOMOutput32BitsPerPixel  = "True"
s:Sc/DoseDmm/OutputFile                 = "Dose_Dmm"
s:Sc/DoseDmm/IfOutputFileAlreadyExists  = "Overwrite"
b:Sc/DoseDmm/OutputToConsole            = "F"
sv:Sc/DoseDmm/OnlyIncludeParticlesNamed = 1 "gamma"
"""
    else:
        scorer_block = f"""# Safeguard: pre-instantiate G4_WATER on master thread inside World bounds (prevents Geant4 em0100)
s:Ge/G4WaterPreinit/Type     = "TsBox"
s:Ge/G4WaterPreinit/Parent   = "World"
s:Ge/G4WaterPreinit/Material = "G4_WATER"
d:Ge/G4WaterPreinit/HLX      = 0.01 mm
d:Ge/G4WaterPreinit/HLY      = 0.01 mm
d:Ge/G4WaterPreinit/HLZ      = 0.01 mm
d:Ge/G4WaterPreinit/TransX   = -{preinit_pos_cm:.2f} cm
d:Ge/G4WaterPreinit/TransY   = -{preinit_pos_cm:.2f} cm
d:Ge/G4WaterPreinit/TransZ   = -{preinit_pos_cm:.2f} cm

# Full Secondary-Electron Analog Scoring (DoseToMedium & DoseToWater, zero particle filter!)
s:Sc/DoseDmm/Quantity                   = "DoseToMedium"
sv:Sc/DoseDmm/Report                    = 1 "Sum"
s:Sc/DoseDmm/Component                  = "DoseGrid"
{ref_ct_dmm}s:Sc/DoseDmm/OutputType                 = "DICOM"
b:Sc/DoseDmm/DICOMOutput32BitsPerPixel  = "True"
s:Sc/DoseDmm/OutputFile                 = "Dose_Dmm"
s:Sc/DoseDmm/IfOutputFileAlreadyExists  = "Overwrite"
b:Sc/DoseDmm/OutputToConsole            = "F"

s:Sc/DoseDwm/Quantity                   = "DoseToWater"
sv:Sc/DoseDwm/Report                    = 1 "Sum"
s:Sc/DoseDwm/Component                  = "DoseGrid"
{ref_ct_dwm}s:Sc/DoseDwm/OutputType                 = "DICOM"
b:Sc/DoseDwm/DICOMOutput32BitsPerPixel  = "True"
s:Sc/DoseDwm/OutputFile                 = "Dose_Dwm"
s:Sc/DoseDwm/IfOutputFileAlreadyExists  = "Overwrite"
b:Sc/DoseDwm/OutputToConsole            = "F"
"""

    if config.interseed_attenuation:
        delivery_block = f"{isa_mats_block}\n{isa_multiseed_block}"
        mode_header = f"Simultaneous Multi-Seed Interseed Attenuation ({n_steps} physical seeds, static run)"
    else:
        delivery_block = f"""# OpenTOPAS 4D Sequential TimeFeature Timeline (Multi-Dwell + Optional Transit)
d:Tf/TimelineStart = 0.0 s
d:Tf/TimelineEnd   = {float(n_steps):.1f} s
i:Tf/NumberOfSequentialTimes = {n_steps}

s:Tf/DwellX/Function = "Step"
dv:Tf/DwellX/Times   = {n_steps} {t_idx_str} s
dv:Tf/DwellX/Values  = {n_steps} {tx_str} mm

s:Tf/DwellY/Function = "Step"
dv:Tf/DwellY/Times   = {n_steps} {t_idx_str} s
dv:Tf/DwellY/Values  = {n_steps} {ty_str} mm

s:Tf/DwellZ/Function = "Step"
dv:Tf/DwellZ/Times   = {n_steps} {t_idx_str} s
dv:Tf/DwellZ/Values  = {n_steps} {tz_str} mm

s:Tf/DwellRotX/Function = "Step"
dv:Tf/DwellRotX/Times   = {n_steps} {t_idx_str} s
dv:Tf/DwellRotX/Values  = {n_steps} {rx_str} deg

s:Tf/DwellRotY/Function = "Step"
dv:Tf/DwellRotY/Times   = {n_steps} {t_idx_str} s
dv:Tf/DwellRotY/Values  = {n_steps} {ry_str} deg

s:Tf/StepHistories/Function = "Step"
dv:Tf/StepHistories/Times   = {n_steps} {t_idx_str} s
iv:Tf/StepHistories/Values  = {n_steps} {hist_str}

d:Ge/SourceCapsule/TransX = Tf/DwellX/Value mm
d:Ge/SourceCapsule/TransY = Tf/DwellY/Value mm
d:Ge/SourceCapsule/TransZ = Tf/DwellZ/Value mm
d:Ge/SourceCapsule/RotX   = Tf/DwellRotX/Value deg
d:Ge/SourceCapsule/RotY   = Tf/DwellRotY/Value deg
i:So/Source/NumberOfHistoriesInRun = Tf/StepHistories/Value"""
        mode_header = f"{n_steps} TimeFeature steps (4D Transit={config.enable_4d_transit}, ISA=False)"

    overlap_block = (
        'b:Ge/CheckForOverlaps = "T"\ni:Ge/CheckForOverlapsResolution = 1000\n'
        if config.check_for_overlaps
        else ""
    )

    pcf_text = f"""# ==============================================================================
# SPDX-License-Identifier: MIT
# NON-CLINICAL RESEARCH & EDUCATIONAL SIMULATION ONLY (ZERO-PHI)
#
# topas_brachy — Generated OpenTOPAS MBDCA Parameter Control File
# Plan: {plan.plan_label} | Source: {config.source_model_id} | Mode: {config.scoring_mode}
# Phantom Mode: {phantom_mode} | Delivery: {mode_header} | Total Time: {total_t:.3f} s
# Total Scheduled Histories: {total_scheduled}
# Normalization Note: Scorer Report="Sum" outputs total Gy summed over {total_scheduled} histories;
#   divide by {total_scheduled} before calling normalize_mc_dose_by_sk() (or use normalize_summed_rtdose_by_sk).
# ==============================================================================

includeFile = materials/TG186_Materials.txt
{app_include}{src_include_line}
{phantom_block}
{overlap_block}{layered_block}

# Electromagnetic Physics
{physics_note}sv:Ph/Default/Modules = 1 "{effective_physics_list}"
d:Ph/Default/CutForElectron = {cut_e_str}
d:Ph/Default/CutForGamma = {eff_cut_gamma_mm:.4f} mm

{delivery_block}

# Parallel Scoring Grid (aligned in DICOM World LPS)
s:Ge/DoseGrid/Type       = "TsBox"
s:Ge/DoseGrid/Parent     = "World"
d:Ge/DoseGrid/HLX        = {hx:.4f} mm
d:Ge/DoseGrid/HLY        = {hy:.4f} mm
d:Ge/DoseGrid/HLZ        = {hz:.4f} mm
d:Ge/DoseGrid/TransX     = {gcx:.4f} mm
d:Ge/DoseGrid/TransY     = {gcy:.4f} mm
d:Ge/DoseGrid/TransZ     = {gcz:.4f} mm
b:Ge/DoseGrid/IsParallel = "T"
i:Ge/DoseGrid/XBins      = {bx}
i:Ge/DoseGrid/YBins      = {by}
i:Ge/DoseGrid/ZBins      = {bz}

{scorer_block}
i:Ts/NumberOfThreads = {config.threads}
i:Ts/Seed = {config.seed}
i:Ts/ShowHistoryCountAtInterval = 0
b:Gr/Enable = "F"
b:Ts/PauseBeforeQuit = "F"
"""
    return GeneratedPCFMetadata(
        pcf_text=pcf_text,
        total_scheduled_histories=total_scheduled,
        total_time_s=total_t,
        n_steps=n_steps,
        step_histories=tuple(step_hists),
        scoring_mode=config.scoring_mode,
        phantom_mode=phantom_mode,
        effective_physics_list=effective_physics_list,
        grid_center_mm=(float(gcx), float(gcy), float(gcz)),
        interseed_attenuation=bool(config.interseed_attenuation),
        safeguard_warnings=tuple(safeguard_warnings),
        entry_offset_mm=float(entry_offset),
    )


def generate_plan_mbdca_pcf(
    plan: BrachyPlan,
    config: SimulationConfig,
    lib: SourceApplicatorLibrary,
    phantom_mode: str = "water_cube",
    phantom_hl_cm: float = 25.0,
    transit_only: bool = False,
    dicom_ct_dir_rel: Optional[str] = None,
    ct_volume: Optional[CTVolume] = None,
    hu_bins: Optional[List[TissueBin]] = None,
    applicator_trans_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    applicator_rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    grid_center_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    """Backward-compatible wrapper returning the generated OpenTOPAS PCF text string."""
    return generate_plan_mbdca_pcf_with_metadata(
        plan=plan,
        config=config,
        lib=lib,
        phantom_mode=phantom_mode,
        phantom_hl_cm=phantom_hl_cm,
        transit_only=transit_only,
        dicom_ct_dir_rel=dicom_ct_dir_rel,
        ct_volume=ct_volume,
        hu_bins=hu_bins,
        applicator_trans_mm=applicator_trans_mm,
        applicator_rot_deg=applicator_rot_deg,
        grid_center_mm=grid_center_mm,
    ).pcf_text
