"""Exact DICOM LPS <-> OpenTOPAS 6-DOF geometry transforms.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.

Verified directly against OpenTOPAS C++ source (geometry/TsVGeometryComponent.cc):
  - GetRotRelToParentComponent() constructs:
        M = R_z(RotZ) * R_y(RotY) * R_x(RotX)
  - Geant4 G4PVPlacement / CalculatePlacement() maps a daughter local vector v_local
    into the parent (World / DICOM LPS) frame via the inverse (transpose) matrix:
        v_parent = M^T * v_local = R_x(-RotX) * R_y(-RotY) * R_z(-RotZ) * v_local
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np


def _rx(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def topas_local_to_parent_matrix(rot_x_deg: float, rot_y_deg: float, rot_z_deg: float) -> np.ndarray:
    """Return 3x3 matrix mapping daughter local coordinates -> parent coordinates in OpenTOPAS."""
    ax = math.radians(rot_x_deg)
    ay = math.radians(rot_y_deg)
    az = math.radians(rot_z_deg)
    m = _rz(az) @ _ry(ay) @ _rx(ax)
    return m.T


def unit_vector_to_topas_euler_deg(direction: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Compute OpenTOPAS (RotX, RotY, RotZ) in degrees that aligns local +Z with `direction`.

    Since M^T @ (0, 0, 1)^T = (-sin(RotY), sin(RotX)*cos(RotY), cos(RotX)*cos(RotY))^T
    when RotZ = 0:
      RotY = arcsin(clip(-u_x, -1, 1))
      RotX = atan2(u_y, u_z)   (or 0 at gimbal pole |u_x| == 1)
      RotZ = 0
    """
    v = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError("Direction vector cannot be zero")
    ux, uy, uz = (v / norm).tolist()

    rot_y = math.asin(max(-1.0, min(1.0, -ux)))
    if math.hypot(uy, uz) < 1e-12:
        rot_x = 0.0
    else:
        rot_x = math.atan2(uy, uz)
    return (math.degrees(rot_x), math.degrees(rot_y), 0.0)


def catheter_tangents_from_positions(
    positions_mm: Sequence[Tuple[float, float, float]],
    relative_positions_mm: Optional[Sequence[float]] = None,
) -> list[Tuple[float, float, float]]:
    """Estimate unit distal-tip orientation vectors along an ordered catheter dwell sequence.

    By default assumes dwell index 0 is the most distal dwell position (tip -> base,
    where `ControlPointRelativePosition` increases monotonically from 0 at the tip).
    If `relative_positions_mm` is provided and strictly decreases (proximal -> distal
    TPS export order), the tangent sign is automatically flipped so every orientation
    vector still points toward the distal catheter tip!
    """
    n = len(positions_mm)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0, 1.0)]

    sign = 1.0
    if relative_positions_mm is not None and len(relative_positions_mm) == n:
        rel_delta = float(relative_positions_mm[-1]) - float(relative_positions_mm[0])
        if rel_delta < -1e-6:
            # Positions were exported proximal-to-distal: index n-1 is the distal tip
            sign = -1.0

    pts = np.asarray(positions_mm, dtype=np.float64)
    tangents: list[Tuple[float, float, float]] = []
    for i in range(n):
        if i == 0:
            vec = sign * (pts[0] - pts[1])
        elif i == n - 1:
            vec = sign * (pts[n - 2] - pts[n - 1])
        else:
            vec = sign * (pts[i - 1] - pts[i + 1])
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            tangents.append((0.0, 0.0, 1.0))
        else:
            u = vec / norm
            tangents.append((float(u[0]), float(u[1]), float(u[2])))
    return tangents
