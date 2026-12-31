"""CT HU-to-material/density mapping (Schneider 2000 & AAPM TG-186) and Metallic Artifact Reduction (MAR).

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from scipy import ndimage

from .models import CTVolume, StructureMask


@dataclass(frozen=True)
class TissueBin:
    """Single TG-186 / Schneider CT HU calibration bin."""

    name: str
    hu_min: float
    hu_max: float
    density_g_cm3: float
    topas_material: str


# AAPM TG-186 / ICRU-44 & Schneider (2000) strictly monotonic piecewise HU-to-material table
# Pure water (0 HU, rho=0.998 g/cm^3) and bladder urine (~5 HU) map to WaterTG43;
# soft tissue (+15..+45 HU, rho=1.020 g/cm^3) and muscle (+45..+120 HU, rho=1.050 g/cm^3)
# increase monotonically in both HU and mass density.
DEFAULT_TG186_HU_TABLE: List[TissueBin] = [
    TissueBin("Air", -1024.0, -950.0, 0.00120, "TG186_RectalAir"),
    TissueBin("Lung", -950.0, -200.0, 0.260, "TG186_InflatedLung"),
    TissueBin("Adipose", -200.0, -30.0, 0.950, "TG186_Adipose"),
    TissueBin("Water", -30.0, 15.0, 0.998, "WaterTG43"),
    TissueBin("SoftTissue", 15.0, 45.0, 1.020, "TG186_SoftTissue"),
    TissueBin("Muscle", 45.0, 120.0, 1.050, "TG186_Muscle"),
    TissueBin("Spongiosa", 120.0, 450.0, 1.400, "TG186_SkeletalBone"),
    TissueBin("CorticalBone", 450.0, 2500.0, 1.920, "TG186_CorticalBone"),
    TissueBin("MetalApplicator", 2500.0, 32767.0, 8.000, "SS316L_800"),
]


def schneider_hu_to_density(hu: np.ndarray) -> np.ndarray:
    """Piecewise linear Schneider et al. (PMB 2000) CT HU -> mass density (g/cm^3).

    Reference: Schneider W, Bortfeld T, Schlegel W. Correlation between CT numbers and
    tissue parameters needed for Monte Carlo simulations of clinical dose distributions.
    Phys Med Biol. 2000;45(2):459-478. DOI:10.1088/0031-9155/45/2/314.
    """
    hu_f = np.asarray(hu, dtype=np.float64)
    xp = np.array([-1000.0, -950.0, -120.0, -20.0, 0.0, 50.0, 120.0, 1000.0, 2000.0, 3000.0])
    fp = np.array([0.0012, 0.050, 0.930, 0.985, 1.000, 1.050, 1.090, 1.650, 2.250, 2.850])
    return np.interp(hu_f, xp, fp)


def build_structure_aware_hu_table(
    structures: Optional[Dict[str, StructureMask]] = None,
    bins: List[TissueBin] | None = None,
) -> List[TissueBin]:
    """Return a TG-186 TissueBin table extended with any extra ROI `material_override` entries.

    Extra override-only bins use `hu_min = hu_max = 0.0` so HU thresholding never selects them
    unintentionally; only explicit structure masks assign their unique integer tag IDs.
    """
    table = list(bins) if bins is not None else list(DEFAULT_TG186_HU_TABLE)
    if not structures:
        return table
    existing = {tb.topas_material for tb in table}
    for st in structures.values():
        if st.roi_type.upper() in ("APPLICATOR", "BRACHY_SRC_APP"):
            continue
        ov = (st.material_override or "").strip()
        if ov and ov not in existing:
            table.append(TissueBin(name=ov, hu_min=0.0, hu_max=0.0, density_g_cm3=1.0, topas_material=ov))
            existing.add(ov)
    return table


def map_hu_to_tg186_material_ids(
    hu: np.ndarray,
    bins: List[TissueBin] | None = None,
    structures: Optional[Dict[str, StructureMask]] = None,
    applicator_replace_material: Optional[str] = "WaterTG43",
) -> Tuple[np.ndarray, List[TissueBin]]:
    """Map 3D CT HU volume to discrete TG-186 material tag indices (0..N-1).

    If `structures` is provided and an ROI has `material_override`, any valid material not
    already present in `bins` (e.g., `TG186_Calcification_ICRU46`, `TG186_Prostate_WW86`,
    `TG186_Rectum_ICRP23`, `TG186_Bladder_ICRU46`) is dynamically appended as an override-only
    tag bin and applied deterministically to the ROI mask.
    """
    base_bins = list(bins) if bins is not None else list(DEFAULT_TG186_HU_TABLE)
    table = build_structure_aware_hu_table(structures=structures, bins=base_bins)
    hu_f = np.asarray(hu, dtype=np.float64)
    mat_ids = np.zeros(hu_f.shape, dtype=np.int16)
    for idx, tb in enumerate(base_bins):
        if tb.hu_max <= tb.hu_min:
            continue
        mask = (hu_f >= tb.hu_min) & (hu_f < tb.hu_max)
        mat_ids[mask] = idx
    # Clamp voxels >= highest HU-ranged bin max to that highest HU bin
    last_hu_idx = max(
        (i for i, tb in enumerate(base_bins) if tb.hu_max > tb.hu_min),
        default=len(base_bins) - 1,
    )
    mat_ids[hu_f >= base_bins[last_hu_idx].hu_max] = last_hu_idx

    if structures:
        mat_to_idx = {tb.topas_material: i for i, tb in enumerate(table)}

        def _override_priority(st: StructureMask) -> Tuple[int, str]:
            """Deterministic priority: body/target/OAR first, high-Z bone/calcification/applicator last."""
            rt = st.roi_type.upper()
            nm = st.name.lower()
            ov = (st.material_override or "").lower()
            if rt in ("APPLICATOR", "BRACHY_SRC_APP"):
                return (5, nm)
            if "calc" in nm or "calc" in ov or "metal" in ov or "densimet" in ov or "tungsten" in ov:
                return (4, nm)
            if "bone" in nm or "bone" in ov or "femur" in nm or "pelv" in nm or "skeletal" in ov:
                return (3, nm)
            if rt in ("OAR", "ORGAN"):
                return (2, nm)
            if rt in ("CTV", "PTV", "GTV", "TARGET"):
                return (1, nm)
            return (0, nm)

        for st in sorted(structures.values(), key=_override_priority):
            if st.mask_zyx.shape != hu_f.shape:
                continue
            if st.roi_type.upper() in ("APPLICATOR", "BRACHY_SRC_APP") and applicator_replace_material:
                if applicator_replace_material in mat_to_idx:
                    mat_ids[st.mask_zyx] = mat_to_idx[applicator_replace_material]
            elif st.material_override and st.material_override in mat_to_idx:
                nm_low = st.name.lower()
                # Preserve rectal/bowel gas pockets explicitly as TG186_RectalAir (never InflatedLung!)
                if any(tok in nm_low for tok in ("rectum", "bowel", "sigmoid")):
                    gas = st.mask_zyx & (hu_f <= -500.0)
                    non_gas = st.mask_zyx & (hu_f > -500.0)
                    if "TG186_RectalAir" in mat_to_idx:
                        mat_ids[gas] = mat_to_idx["TG186_RectalAir"]
                    mat_ids[non_gas] = mat_to_idx[st.material_override]
                else:
                    mat_ids[st.mask_zyx] = mat_to_idx[st.material_override]
            elif any(tok in st.name.lower() for tok in ("rectum", "bowel", "sigmoid")):
                # Even without an explicit tissue override, remap pelvic gas pockets (-950..-500 HU) from Lung to RectalAir
                if "TG186_RectalAir" in mat_to_idx:
                    gas = st.mask_zyx & (hu_f <= -500.0)
                    mat_ids[gas] = mat_to_idx["TG186_RectalAir"]

    return mat_ids, table


def write_material_tag_dicom(
    ct: CTVolume,
    out_dir: Path,
    bins: List[TissueBin] | None = None,
    structures: Optional[Dict[str, StructureMask]] = None,
    applicator_replace_material: Optional[str] = "WaterTG43",
) -> Tuple[List[Path], List[TissueBin]]:
    """Write a pre-tagged integer DICOM CT series for OpenTOPAS TsDicomPatient MaterialTagNumber.

    Each voxel pixel value stores the exact integer TG-186 material tag ID (0..N-1) with
    RescaleIntercept=0 and RescaleSlope=1, verified directly against OpenTOPAS C++
    `geometry/TsImagingToMaterialByTagNumber.cc`.
    """
    mat_ids, table = map_hu_to_tg186_material_ids(
        ct.hu_zyx,
        bins=bins,
        structures=structures,
        applicator_replace_material=applicator_replace_material,
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale CT_TAG_*.dcm slices if reusing an existing output directory
    for old_dcm in out_dir.glob("CT_TAG_*.dcm"):
        old_dcm.unlink(missing_ok=True)

    nz, ny, nx = ct.shape_zyx
    dx, dy, dz = ct.spacing_mm
    x0, y0, z0 = ct.origin_mm
    written: List[Path] = []
    series_uid = generate_uid()

    for k in range(nz):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(str(out_dir / f"CT_TAG_{k:04d}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = ct.study_instance_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = ct.frame_of_reference_uid
        ds.PatientName = "SYNTHETIC^PHANTOM"
        ds.PatientID = ct.patient_id
        ds.StudyDescription = "NON-CLINICAL RESEARCH ONLY (ZERO-PHI)"
        ds.SeriesDescription = "TG186_MATERIAL_TAG_VOLUME"
        ds.Modality = "CT"
        ds.SeriesNumber = 2
        ds.InstanceNumber = k + 1
        ds.ImagePositionPatient = [f"{x0:.4f}", f"{y0:.4f}", f"{z0 + k * dz:.4f}"]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing = [f"{dy:.4f}", f"{dx:.4f}"]
        ds.SliceThickness = f"{dz:.4f}"
        ds.SliceLocation = f"{z0 + k * dz:.4f}"
        ds.Rows = ny
        ds.Columns = nx
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.RescaleIntercept = "0.0"
        ds.RescaleSlope = "1.0"
        ds.PixelData = mat_ids[k].astype(np.uint16).tobytes()

        out_path = out_dir / f"CT_TAG_{k:04d}.dcm"
        ds.save_as(str(out_path), enforce_file_format=True)
        written.append(out_path)
    return written, table


def apply_brachy_mar(
    ct: CTVolume,
    metal_hu_threshold: float = 2500.0,
    streak_radius_mm: float = 28.0,
    dark_streak_hu: float = -250.0,
    bright_streak_hu: float = 450.0,
    air_cavity_hu: float = -650.0,
    preserve_bone_mask: np.ndarray | None = None,
    inpaint_iterations: int = 40,
    use_3d_proximity: bool = True,
) -> Tuple[CTVolume, np.ndarray]:
    """Adaptive 3D Metallic Artifact Reduction (MAR) around high-Z brachytherapy catheters/shields.

    Algorithm:
      1. Validate voxel spacing (dx, dy, dz > 0) and optional `preserve_bone_mask` shape.
      2. Detect metal cores where HU >= metal_hu_threshold.
      3. Construct a physical neighborhood halo around metal cores (default 3D Euclidean
         distance transform <= 28 mm, capturing cone-beam/oblique streaks around narrow
         tandems and superior/inferior to shielded ovoids; set `use_3d_proximity=False` for
         legacy 2D slice-by-slice dilation).
      4. Within the halo (outside true metal cores, true anatomical air cavities HU < air_cavity_hu,
         and optional true-bone exclusion mask), flag photon-starvation dark streaks
         (air_cavity_hu <= HU < dark_streak_hu) and beam-hardening bright streaks (HU > bright_streak_hu).
      5. Compute clean surrounding soft-tissue baseline excluding air (HU < -300), metal,
         and protected bone, then solve 2D harmonic Laplace relaxation per affected slice
         with adaptive iteration scaling so clinical sub-mm CT grids converge cleanly.

    Returns:
      (cleaned_ct, artifact_mask_zyx)
    """
    hu_orig = ct.hu_zyx.astype(np.float64, copy=True)
    hu_clean = hu_orig.copy()
    dx, dy, dz = ct.spacing_mm
    if not (np.isfinite(dx) and np.isfinite(dy) and np.isfinite(dz)) or dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError(f"CT spacing dx, dy, dz must be finite and > 0, got {ct.spacing_mm}")
    if not np.isfinite(streak_radius_mm) or streak_radius_mm <= 0.0:
        raise ValueError(f"streak_radius_mm must be finite and > 0, got {streak_radius_mm}")
    if preserve_bone_mask is not None:
        preserve_bone_mask = np.asarray(preserve_bone_mask, dtype=bool)
        if preserve_bone_mask.shape != ct.shape_zyx:
            raise ValueError(
                f"preserve_bone_mask shape {preserve_bone_mask.shape} != CT shape {ct.shape_zyx}"
            )

    metal_mask = hu_orig >= metal_hu_threshold
    if not np.any(metal_mask):
        out = CTVolume(
            hu_zyx=hu_clean.astype(np.float32),
            origin_mm=ct.origin_mm,
            spacing_mm=ct.spacing_mm,
            frame_of_reference_uid=ct.frame_of_reference_uid,
            study_instance_uid=ct.study_instance_uid,
            series_instance_uid=ct.series_instance_uid,
            patient_id=ct.patient_id,
            mar_applied=True,
            mar_affected_voxels=0,
        )
        return out, np.zeros_like(metal_mask, dtype=bool)

    rad_y = max(1, int(round(streak_radius_mm / dy)))
    rad_x = max(1, int(round(streak_radius_mm / dx)))
    if use_3d_proximity:
        halo_3d = ndimage.distance_transform_edt(~metal_mask, sampling=(dz, dy, dx)) <= float(streak_radius_mm)
        disk = None
    else:
        yy, xx = np.ogrid[-rad_y : rad_y + 1, -rad_x : rad_x + 1]
        disk = ((yy * dy) ** 2 + (xx * dx) ** 2) <= (streak_radius_mm ** 2)
        halo_3d = None

    # Scale Laplace relaxation iterations with pixel halo radius (capped for speed)
    n_iter = min(300, max(int(inpaint_iterations), int(2.5 * (max(rad_x, rad_y) ** 2))))
    artifact_mask = np.zeros_like(metal_mask, dtype=bool)

    for z in range(hu_orig.shape[0]):
        m_slice = metal_mask[z]
        if halo_3d is not None:
            halo = halo_3d[z]
            if not np.any(halo):
                continue
        else:
            if not np.any(m_slice):
                continue
            halo = ndimage.binary_dilation(m_slice, structure=disk)
        is_dark_streak = (hu_orig[z] < dark_streak_hu) & (hu_orig[z] >= air_cavity_hu)
        is_bright_streak = hu_orig[z] > bright_streak_hu
        streaks = halo & (~m_slice) & (is_dark_streak | is_bright_streak)
        if preserve_bone_mask is not None:
            streaks &= ~preserve_bone_mask[z]
        if not np.any(streaks):
            continue

        artifact_mask[z] = streaks
        # Initial fill from median of clean surrounding non-air tissue ring
        clean_ring = (
            ndimage.binary_dilation(halo, iterations=2)
            & (~halo)
            & (~metal_mask[z])
            & (hu_orig[z] >= -300.0)
        )
        if preserve_bone_mask is not None:
            clean_ring &= ~preserve_bone_mask[z]
        ref_vals = hu_orig[z][clean_ring]
        init_val = float(np.median(ref_vals)) if ref_vals.size > 0 else 20.0

        sl = hu_clean[z].copy()
        solve_mask = streaks | m_slice
        sl[solve_mask] = init_val

        kernel = np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float64)
        for _ in range(n_iter):
            smoothed = ndimage.convolve(sl, kernel, mode="nearest")
            sl[solve_mask] = smoothed[solve_mask]

        hu_clean[z][streaks] = sl[streaks]

    cleaned_ct = CTVolume(
        hu_zyx=hu_clean.astype(np.float32),
        origin_mm=ct.origin_mm,
        spacing_mm=ct.spacing_mm,
        frame_of_reference_uid=ct.frame_of_reference_uid,
        study_instance_uid=ct.study_instance_uid,
        series_instance_uid=ct.series_instance_uid,
        patient_id=ct.patient_id,
        mar_applied=True,
        mar_affected_voxels=int(np.count_nonzero(artifact_mask)),
    )
    return cleaned_ct, artifact_mask


def generate_topas_hu_material_block(
    bins: List[TissueBin] | None = None,
    component_name: str = "PatientCT",
) -> str:
    """Generate C++-verified OpenTOPAS ImagingToMaterialConverter parameter block.

    Matches OpenTOPAS `geometry/TsImagingToMaterialByTagNumber.cc` exact parameter names:
      - `s:Ge/<comp>/ImagingToMaterialConverter = "MaterialTagNumber"`
      - `iv:Ge/<comp>/MaterialTagNumbers = N 0 1 ... N-1`
      - `sv:Ge/<comp>/MaterialNames = N "mat0" "mat1" ...`
    """
    table = bins if bins is not None else DEFAULT_TG186_HU_TABLE
    tags = " ".join(str(i) for i in range(len(table)))
    mats = " ".join(f'"{b.topas_material}"' for b in table)
    return (
        f"# TG-186 Discrete Material-Tag Converter (verified against TsImagingToMaterialByTagNumber.cc)\n"
        f's:Ge/{component_name}/ImagingToMaterialConverter = "MaterialTagNumber"\n'
        f"iv:Ge/{component_name}/MaterialTagNumbers = {len(table)} {tags}\n"
        f"sv:Ge/{component_name}/MaterialNames      = {len(table)} {mats}\n"
    )
