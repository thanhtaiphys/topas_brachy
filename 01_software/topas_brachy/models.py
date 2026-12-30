"""Core typed data models for topas_brachy (Zero-PHI research & educational)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CTVolume:
    """3D CT volume in DICOM LPS coordinates (array shape: Z, Y, X)."""

    hu_zyx: np.ndarray
    origin_mm: Tuple[float, float, float]  # (x0, y0, z0) center of voxel [0, 0, 0] in LPS mm
    spacing_mm: Tuple[float, float, float]  # (dx, dy, dz) in mm
    frame_of_reference_uid: str = "1.2.826.0.1.3680043.10.511.1.0"
    study_instance_uid: str = "1.2.826.0.1.3680043.10.511.2.0"
    series_instance_uid: str = "1.2.826.0.1.3680043.10.511.3.0"
    patient_id: str = "SYNTHETIC_PHANTOM"
    mar_applied: bool = False
    mar_affected_voxels: int = 0

    @property
    def shape_zyx(self) -> Tuple[int, int, int]:
        return tuple(int(s) for s in self.hu_zyx.shape)

    @property
    def voxel_volume_cc(self) -> float:
        dx, dy, dz = self.spacing_mm
        return (dx * dy * dz) / 1000.0


@dataclass
class StructureMask:
    """Binary 3D ROI mask aligned to a CTVolume or DoseGrid."""

    name: str
    roi_type: str  # "CTV", "OAR", "APPLICATOR", "EXTERNAL"
    mask_zyx: np.ndarray  # bool array (Z, Y, X)
    material_override: Optional[str] = None
    alpha_beta_gy: float = 3.0
    source_origin: str = "rtstruct"  # "rtstruct" (supplied contour) or "segmented" (CT threshold/MAR)

    @property
    def volume_voxels(self) -> int:
        return int(np.count_nonzero(self.mask_zyx))


@dataclass
class DwellPosition:
    """Single HDR/PDR dwell position in DICOM LPS mm."""

    channel_number: int
    index: int
    position_mm: Tuple[float, float, float]  # (x, y, z)
    orientation_vec: Tuple[float, float, float]  # unit vector pointing toward distal tip (+Z of source)
    dwell_time_s: float
    relative_position_mm: float = 0.0
    is_orientation_known: bool = True


@dataclass
class CatheterChannel:
    """Single HDR applicator channel containing ordered dwell positions."""

    channel_number: int
    channel_length_mm: float
    transfer_tube_length_mm: float
    dwells: List[DwellPosition] = field(default_factory=list)
    transit_speed_cm_s: float = 40.0  # Stepping afterloader transit velocity (cm/s)
    inter_dwell_speed_cm_s: float = 30.0

    @property
    def total_dwell_time_s(self) -> float:
        return float(sum(d.dwell_time_s for d in self.dwells))


@dataclass
class BrachyPlan:
    """HDR or LDR brachytherapy treatment plan extracted from DICOM RTPLAN."""

    plan_label: str
    modality: str  # "HDR" or "LDR"
    source_model_id: str
    isotope: str
    air_kerma_strength_u: float  # U = cGy cm^2 / h = uGy m^2 / h
    prescription_dose_gy: float
    number_of_fractions: int = 4
    channels: List[CatheterChannel] = field(default_factory=list)
    applicator_id: Optional[str] = None
    frame_of_reference_uid: Optional[str] = None

    @property
    def all_dwells(self) -> List[DwellPosition]:
        return [d for ch in self.channels for d in ch.dwells]

    @property
    def total_dwell_time_s(self) -> float:
        return float(sum(ch.total_dwell_time_s for ch in self.channels))


@dataclass
class DoseGrid:
    """3D absorbed dose grid in Gy aligned in DICOM LPS coordinates (Z, Y, X)."""

    dose_gy_zyx: np.ndarray
    origin_mm: Tuple[float, float, float]
    spacing_mm: Tuple[float, float, float]
    label: str = "Dose"
    dose_quantity: str = "Dm,m"  # "Dm,m", "Dw,m", "TG-43", "Transit_4D"
    uncertainty_rel_zyx: Optional[np.ndarray] = None
    frame_of_reference_uid: Optional[str] = None

    @property
    def shape_zyx(self) -> Tuple[int, int, int]:
        return tuple(int(s) for s in self.dose_gy_zyx.shape)

    @property
    def voxel_volume_cc(self) -> float:
        dx, dy, dz = self.spacing_mm
        return (dx * dy * dz) / 1000.0


@dataclass
class SimulationConfig:
    """Configuration for OpenTOPAS PCF generation and execution."""

    source_model_id: str = "Ir192_TG186"
    applicator_id: Optional[str] = "TG186_ShieldedCylinder"
    scoring_mode: str = "dual_tle"  # "dual_tle", "tle_dmm", "analog"
    physics_list: str = "g4em-penelope"
    histories_total: int = 1_000_000
    threads: int = 8
    seed: int = 20261227
    enable_4d_transit: bool = False
    transit_speed_cm_s: float = 40.0
    inter_dwell_speed_cm_s: float = 30.0
    grid_hl_mm: Tuple[float, float, float] = (100.0, 100.0, 100.0)
    grid_bins: Tuple[int, int, int] = (51, 51, 51)
    cut_electron_analog_mm: float = 0.05
    cut_gamma_mm: float = 0.01
    interseed_attenuation: bool = False  # Simultaneous multi-seed physical capsules for permanent LDR implants
    check_for_overlaps: bool = False
    output_dir: Optional[Path] = None


@dataclass
class DVHMetrics:
    """Clinical GEC-ESTRO / ICRU-89 DVH and radiobiological metrics."""

    roi_name: str
    roi_type: str
    volume_cc: float
    mean_gy: float
    max_gy: float
    d98_gy: float
    d90_gy: float
    d50_gy: float
    d2cc_gy: float
    d1cc_gy: float
    d0_1cc_gy: float
    v100_pct: float
    v150_pct: float
    v200_pct: float
    alpha_beta_gy: float = 3.0
    ebrt_eqd2_gy: float = 0.0
    brachy_eqd2_d90_gy: float = 0.0
    total_eqd2_d90_gy: float = 0.0
    brachy_eqd2_d2cc_gy: float = 0.0
    total_eqd2_d2cc_gy: float = 0.0
    brachy_bed_d90_gy: float = 0.0
    brachy_bed_d2cc_gy: float = 0.0
    coverage_pct: float = 100.0
    is_truncated: bool = False
