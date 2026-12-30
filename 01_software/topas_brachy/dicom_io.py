"""DICOM-RT (CT, RTSTRUCT, RTPLAN HDR/LDR, RTDOSE) I/O and Zero-PHI Synthetic Phantom Builder.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only. Strict Zero-PHI governance.
"""
from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import contourpy
import numpy as np
import pydicom
from matplotlib.path import Path as MplPath
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from .geometry_transform import catheter_tangents_from_positions
from .models import BrachyPlan, CTVolume, CatheterChannel, DoseGrid, DwellPosition, StructureMask


_NON_CLINICAL_STUDY_DESC = "NON-CLINICAL RESEARCH ONLY (ZERO-PHI)"

_DICOM_ROI_TYPE_TO_EXPORT = {
    "CTV": "CTV",
    "PTV": "PTV",
    "GTV": "GTV",
    "OAR": "ORGAN",
    "ORGAN": "ORGAN",
    "APPLICATOR": "BRACHY_SRC_APP",
    "BRACHY_SRC_APP": "BRACHY_SRC_APP",
    "EXTERNAL": "EXTERNAL",
}

_DICOM_ROI_TYPE_FROM_IMPORT = {
    "ORGAN": "OAR",
    "BRACHY_SRC_APP": "APPLICATOR",
    "CTV": "CTV",
    "PTV": "PTV",
    "GTV": "GTV",
    "EXTERNAL": "EXTERNAL",
    "OAR": "OAR",
    "APPLICATOR": "APPLICATOR",
}

_ISOTOPE_HALF_LIFE_DAYS = {
    "Ir-192": 73.827,
    "Co-60": 1925.28,
    "Yb-169": 32.018,
    "I-125": 59.40,
    "Pd-103": 16.991,
    "Cs-131": 9.689,
    "Se-75": 119.78,
}


def _validate_axial_lps_iop(ds: pydicom.Dataset, context: str) -> None:
    """Validate that ImageOrientationPatient matches standard axial LPS [1,0,0,0,1,0]."""
    if hasattr(ds, "ImageOrientationPatient"):
        iop = np.asarray([float(v) for v in ds.ImageOrientationPatient], dtype=np.float64)
        expected = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        if iop.shape != (6,) or not np.allclose(iop, expected, atol=1e-2):
            raise ValueError(
                f"{context}: non-axial/non-LPS ImageOrientationPatient {iop.tolist()} is not supported "
                "(expected [1, 0, 0, 0, 1, 0]). Resample to axial LPS before import."
            )


def _parse_isotope_name(iso_raw: str, half_life_days: Optional[float] = None) -> Tuple[str, str]:
    """Map DICOM SourceIsotopeName (with optional half-life fallback) to canonical isotope and default source_model_id."""
    s = iso_raw.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    if "co60" in s or "60co" in s or "cobalt60" in s or s == "60":
        return "Co-60", "Co60_BEBIG_Co0A86"
    if "yb169" in s or "169yb" in s or "ytterbium169" in s:
        return "Yb-169", "Yb169_Model4140"
    if "ir192" in s or "192ir" in s or "iridium192" in s:
        return "Ir-192", "Ir192_TG186"
    if "i125" in s or "125i" in s or "iodine125" in s:
        return "I-125", "I125_OncoSeed6711"
    if "pd103" in s or "103pd" in s or "palladium103" in s:
        return "Pd-103", "Pd103_Theraseed200"
    if "cs131" in s or "131cs" in s or "cesium131" in s:
        return "Cs-131", "Cs131_Generic_LDR"
    if "se75" in s or "75se" in s or "selenium75" in s:
        return "Se-75", "Se75_Generic_HDR"
    if half_life_days is not None and math.isfinite(half_life_days) and half_life_days > 0.0:
        hl_map = (
            ("Ir-192", "Ir192_TG186", 73.827),
            ("Co-60", "Co60_BEBIG_Co0A86", 1925.28),
            ("Yb-169", "Yb169_Model4140", 32.018),
            ("I-125", "I125_OncoSeed6711", 59.40),
            ("Pd-103", "Pd103_Theraseed200", 16.991),
            ("Cs-131", "Cs131_Generic_LDR", 9.689),
            ("Se-75", "Se75_Generic_HDR", 119.78),
        )
        for iso_k, sid_k, hl_ref in hl_map:
            if abs(half_life_days - hl_ref) / hl_ref <= 0.03:
                return iso_k, sid_k
    # Generic WG-MBDCA "TG-186" label without a distinguishing half-life defaults to Ir-192
    if "tg186" in s:
        return "Ir-192", "Ir192_TG186"
    raise ValueError(f"Unsupported or unrecognized SourceIsotopeName: '{iso_raw}'")


# ---------------------------------------------------------------------------
# CT Series Reader / Writer
# ---------------------------------------------------------------------------

def load_ct_series(ct_dir: Path) -> CTVolume:
    """Load a DICOM CT slice directory into a 3D LPS CTVolume (Z, Y, X) in HU."""
    dcm_files = sorted(Path(ct_dir).glob("*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"No .dcm CT slices found in {ct_dir}")

    slices: List[Tuple[float, pydicom.Dataset]] = []
    series_uids: set[str] = set()
    for f in dcm_files:
        ds = pydicom.dcmread(str(f))
        if getattr(ds, "Modality", "") != "CT":
            continue
        _validate_axial_lps_iop(ds, f"CT slice {f.name}")
        if hasattr(ds, "SeriesInstanceUID"):
            series_uids.add(str(ds.SeriesInstanceUID))
        z_pos = float(ds.ImagePositionPatient[2])
        slices.append((z_pos, ds))
    if not slices:
        raise ValueError(f"No CT modality slices found in {ct_dir}")
    if len(series_uids) > 1:
        raise ValueError(
            f"Directory {ct_dir} contains {len(series_uids)} distinct CT SeriesInstanceUIDs; "
            "isolate a single CT series before import."
        )

    slices.sort(key=lambda pair: pair[0])
    first = slices[0][1]
    if len(slices) > 1:
        z_coords = np.array([z for z, _ in slices], dtype=np.float64)
        diffs = np.diff(z_coords)
        if np.any(diffs <= 1e-4):
            raise ValueError(f"Duplicate or non-increasing CT slice Z positions detected in {ct_dir}")
        dz = float(np.median(diffs))
        if float(np.max(np.abs(diffs - dz))) > max(0.05, 0.05 * dz):
            raise ValueError(
                f"Variable CT slice spacing detected in {ct_dir} (min={diffs.min():.3f}, max={diffs.max():.3f} mm)"
            )
    else:
        dz = float(getattr(first, "SliceThickness", 2.0))
        if dz <= 0.0:
            raise ValueError(f"Invalid CT SliceThickness={dz}")

    dy, dx = float(first.PixelSpacing[0]), float(first.PixelSpacing[1])
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError(f"Invalid CT PixelSpacing=({dy}, {dx})")
    x0, y0, z0 = (
        float(first.ImagePositionPatient[0]),
        float(first.ImagePositionPatient[1]),
        float(first.ImagePositionPatient[2]),
    )

    vol = np.stack(
        [
            s.pixel_array.astype(np.float32) * float(getattr(s, "RescaleSlope", 1.0))
            + float(getattr(s, "RescaleIntercept", 0.0))
            for _, s in slices
        ],
        axis=0,
    )
    return CTVolume(
        hu_zyx=vol,
        origin_mm=(x0, y0, z0),
        spacing_mm=(dx, dy, dz),
        frame_of_reference_uid=str(getattr(first, "FrameOfReferenceUID", generate_uid())),
        study_instance_uid=str(getattr(first, "StudyInstanceUID", generate_uid())),
        series_instance_uid=str(getattr(first, "SeriesInstanceUID", generate_uid())),
        patient_id=str(getattr(first, "PatientID", "SYNTHETIC_PHANTOM")),
    )


def write_ct_series(ct: CTVolume, out_dir: Path) -> List[Path]:
    """Write a CTVolume to standard DICOM CT slices (strictly Zero-PHI synthetic metadata)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = ct.shape_zyx
    dx, dy, dz = ct.spacing_mm
    x0, y0, z0 = ct.origin_mm
    written: List[Path] = []

    intercept = -1024.0
    for k in range(nz):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(str(out_dir / f"CT_{k:04d}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = ct.study_instance_uid
        ds.SeriesInstanceUID = ct.series_instance_uid
        ds.FrameOfReferenceUID = ct.frame_of_reference_uid
        ds.PatientName = "SYNTHETIC^PHANTOM"
        ds.PatientID = ct.patient_id[:64]
        ds.StudyDescription = _NON_CLINICAL_STUDY_DESC
        ds.SeriesDescription = "TOPAS_BRACHY_SYNTHETIC_CT"
        ds.Modality = "CT"
        ds.SeriesNumber = 1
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
        ds.RescaleIntercept = f"{intercept:.1f}"
        ds.RescaleSlope = "1.0"

        raw = np.clip(np.rint(ct.hu_zyx[k] - intercept), 0, 65535).astype(np.uint16)
        ds.PixelData = raw.tobytes()
        out_path = out_dir / f"CT_{k:04d}.dcm"
        ds.save_as(str(out_path), enforce_file_format=True)
        written.append(out_path)
    return written


# ---------------------------------------------------------------------------
# RTSTRUCT Reader / Writer (Even-Odd XOR Hole Parity + contourpy Zero-Padded)
# ---------------------------------------------------------------------------

def load_rtstruct(rtstruct_path: Path, ct: CTVolume) -> Dict[str, StructureMask]:
    """Rasterize DICOM RTSTRUCT polygons onto the target CTVolume grid with even-odd XOR hole parity."""
    from .dosimetry import validate_frame_of_reference_match

    ds = pydicom.dcmread(str(rtstruct_path))
    rs_for_uid = str(getattr(ds, "FrameOfReferenceUID", "") or "").strip()
    if not rs_for_uid:
        for ref_for in getattr(ds, "ReferencedFrameOfReferenceSequence", []):
            cand = str(getattr(ref_for, "FrameOfReferenceUID", "") or "").strip()
            if cand:
                rs_for_uid = cand
                break
    if not rs_for_uid:
        for ss_item in getattr(ds, "StructureSetROISequence", []):
            cand = str(getattr(ss_item, "ReferencedFrameOfReferenceUID", "") or "").strip()
            if cand:
                rs_for_uid = cand
                break
    validate_frame_of_reference_match(ct.frame_of_reference_uid, rs_for_uid, has_valid_registration=False)

    roi_names: Dict[int, str] = {}
    for item in getattr(ds, "StructureSetROISequence", []):
        roi_names[int(item.ROINumber)] = str(item.ROIName)

    roi_types: Dict[int, str] = {}
    roi_overrides: Dict[int, str] = {}
    for item in getattr(ds, "RTROIObservationsSequence", []):
        ref_num = int(item.ReferencedROINumber)
        raw_t = str(getattr(item, "RTROIInterpretedType", "ORGAN")).upper()
        roi_types[ref_num] = _DICOM_ROI_TYPE_FROM_IMPORT.get(raw_t, raw_t)
        obs_desc = str(getattr(item, "ROIObservationDescription", "") or "").strip()
        if obs_desc.startswith("MaterialOverride="):
            ov_val = obs_desc.split("=", 1)[1].strip()
            if ov_val:
                roi_overrides[ref_num] = ov_val

    nz, ny, nx = ct.shape_zyx
    dx, dy, dz = ct.spacing_mm
    x0, y0, z0 = ct.origin_mm
    xs = x0 + np.arange(nx, dtype=np.float64) * dx
    ys = y0 + np.arange(ny, dtype=np.float64) * dy

    structures: Dict[str, StructureMask] = {}
    for rc in getattr(ds, "ROIContourSequence", []):
        num = int(rc.ReferencedROINumber)
        name = roi_names.get(num, f"ROI_{num}")
        rtype = roi_types.get(num, "CTV" if "ctv" in name.lower() else "OAR")
        mask = np.zeros((nz, ny, nx), dtype=bool)
        for contour in getattr(rc, "ContourSequence", []):
            geom_type = str(getattr(contour, "ContourGeometricType", "CLOSED_PLANAR")).upper()
            if geom_type != "CLOSED_PLANAR":
                continue
            pts = np.asarray([float(v) for v in contour.ContourData], dtype=np.float64).reshape(-1, 3)
            if pts.shape[0] < 3:
                continue
            z_mm = float(pts[0, 2])
            z_idx = int(round((z_mm - z0) / dz))
            if 0 <= z_idx < nz and abs(z_mm - (z0 + z_idx * dz)) <= 0.51 * dz:
                # Tight 2D bounding-box crop: 100% bit-exact & 10x-100x faster on 512x512 clinical CTs!
                ix0 = max(0, int(math.floor((float(pts[:, 0].min()) - x0) / dx)) - 1)
                ix1 = min(nx, int(math.ceil((float(pts[:, 0].max()) - x0) / dx)) + 2)
                iy0 = max(0, int(math.floor((float(pts[:, 1].min()) - y0) / dy)) - 1)
                iy1 = min(ny, int(math.ceil((float(pts[:, 1].max()) - y0) / dy)) + 2)
                if ix0 >= ix1 or iy0 >= iy1:
                    continue
                gx, gy = np.meshgrid(xs[ix0:ix1], ys[iy0:iy1])
                sub_pts = np.column_stack([gx.ravel(), gy.ravel()])
                poly = MplPath(pts[:, :2])
                inside = poly.contains_points(sub_pts).reshape(iy1 - iy0, ix1 - ix0)
                # Even-odd XOR parity properly preserves nested cavities / applicator holes!
                mask[z_idx, iy0:iy1, ix0:ix1] ^= inside
        ab = 10.0 if ("ctv" in name.lower() or rtype.upper() in ("CTV", "PTV", "GTV")) else 3.0
        structures[name] = StructureMask(
            name=name,
            roi_type=rtype,
            mask_zyx=mask,
            material_override=roi_overrides.get(num),
            alpha_beta_gy=ab,
        )
    return structures


def write_rtstruct(structures: Dict[str, StructureMask], ct: CTVolume, out_path: Path) -> Path:
    """Export binary StructureMasks as a valid DICOM RTSTRUCT using border-safe contourpy polygons."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = ct.study_instance_uid
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = ct.frame_of_reference_uid
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = ct.patient_id[:64]
    ds.StudyDescription = _NON_CLINICAL_STUDY_DESC
    ds.SeriesDescription = "TOPAS_BRACHY_RTSTRUCT"
    ds.Modality = "RTSTRUCT"
    ds.StructureSetLabel = "TOPAS_BRACHY"

    dx, dy, dz = ct.spacing_mm
    x0, y0, z0 = ct.origin_mm

    ss_seq = Sequence()
    rc_seq = Sequence()
    obs_seq = Sequence()

    for idx, (name, st) in enumerate(structures.items(), start=1):
        ss_item = Dataset()
        ss_item.ROINumber = idx
        ss_item.ReferencedFrameOfReferenceUID = ct.frame_of_reference_uid
        ss_item.ROIName = name[:64]
        ss_item.ROIGenerationAlgorithm = "AUTOMATIC"
        ss_seq.append(ss_item)

        obs_item = Dataset()
        obs_item.ObservationNumber = idx
        obs_item.ReferencedROINumber = idx
        obs_item.RTROIInterpretedType = _DICOM_ROI_TYPE_TO_EXPORT.get(st.roi_type.upper(), "ORGAN")
        if st.material_override:
            obs_item.ROIObservationDescription = f"MaterialOverride={st.material_override}"
        obs_seq.append(obs_item)

        rc_item = Dataset()
        rc_item.ReferencedROINumber = idx
        c_seq = Sequence()
        for k in range(st.mask_zyx.shape[0]):
            sl = st.mask_zyx[k]
            if not np.any(sl):
                continue
            # 1-pixel zero padding guarantees every contour is closed even when touching slice borders
            padded = np.pad(sl.astype(np.float64), pad_width=1, mode="constant", constant_values=0.0)
            cg = contourpy.contour_generator(z=padded)
            segs = cg.lines(0.5)
            z_mm = z0 + k * dz
            for seg in segs:
                if len(seg) < 3:
                    continue
                coords: List[str] = []
                for col_x, row_y in seg:
                    # Subtract 1.0 to undo padding offset back to original slice indices
                    wx = x0 + (float(col_x) - 1.0) * dx
                    wy = y0 + (float(row_y) - 1.0) * dy
                    coords.extend([f"{wx:.3f}", f"{wy:.3f}", f"{z_mm:.3f}"])
                c_item = Dataset()
                c_item.ContourGeometricType = "CLOSED_PLANAR"
                c_item.NumberOfContourPoints = len(seg)
                c_item.ContourData = coords
                c_seq.append(c_item)
        rc_item.ContourSequence = c_seq
        rc_seq.append(rc_item)

    ds.StructureSetROISequence = ss_seq
    ds.ROIContourSequence = rc_seq
    ds.RTROIObservationsSequence = obs_seq
    ds.save_as(str(out_path), enforce_file_format=True)
    return out_path


# ---------------------------------------------------------------------------
# RTPLAN (HDR / LDR Brachytherapy) Reader / Writer
# ---------------------------------------------------------------------------

def _resolve_source_catalog_id(raw_id: str) -> str:
    """Resolve exact or truncated 16-char DICOM SH SourceModelID against catalog if available."""
    try:
        from .source_library import SourceApplicatorLibrary
        lib = SourceApplicatorLibrary()
        return lib.resolve_source_id(raw_id)
    except Exception:
        return raw_id


def _opt_float(ds: Dataset, attr: str, default: float) -> float:
    """Safely read an optional / Type-2 DICOM numeric tag that may be missing, empty/whitespace string, or None."""
    val = getattr(ds, attr, None)
    if val is None or (isinstance(val, str) and not val.strip()):
        return float(default)
    return float(val)


def _opt_int(ds: Dataset, attr: str, default: int) -> int:
    """Safely read an optional / Type-2 DICOM integer tag that may be missing, empty/whitespace string, or None."""
    val = getattr(ds, attr, None)
    if val is None or (isinstance(val, str) and not val.strip()):
        return int(default)
    return int(val)


def load_rtplan_brachy(rtplan_path: Path, default_source_id: str = "Ir192_TG186") -> BrachyPlan:
    """Parse DICOM Brachytherapy RTPLAN (HDR stepwise & LDR fixed seeds)."""
    ds = pydicom.dcmread(str(rtplan_path))
    plan_label = str(getattr(ds, "RTPlanLabel", "") or "").strip() or "BRACHY_PLAN"
    plan_for_uid = str(getattr(ds, "FrameOfReferenceUID", "") or "").strip() or None
    b_type = str(getattr(ds, "BrachyTreatmentType", "HDR"))
    b_type_up = b_type.upper()
    modality = "LDR" if "LDR" in b_type_up else "HDR"

    # Map SourceNumber -> Source dataset for multi-source RTPLAN support
    sources_by_num: Dict[int, Dataset] = {}
    for src in getattr(ds, "SourceSequence", []):
        sources_by_num[_opt_int(src, "SourceNumber", len(sources_by_num) + 1)] = src

    def extract_source_meta(src: Dataset) -> Tuple[str, str, float, float]:
        iso_raw_val = getattr(src, "SourceIsotopeName", None)
        iso_raw = str(iso_raw_val) if iso_raw_val is not None else "Ir-192"
        hl_attr = getattr(src, "SourceIsotopeHalfLife", None)
        hl_hint = float(hl_attr) if (hl_attr is not None and not (isinstance(hl_attr, str) and not hl_attr.strip())) else None
        iso, def_sid = _parse_isotope_name(iso_raw, half_life_days=hl_hint)
        sid = def_sid
        # Prefer full SourceDescription (LO, 64 chars) over truncated SourceModelID (SH, 16 chars)
        desc_val = getattr(src, "SourceDescription", None)
        model_val = getattr(src, "SourceModelID", None)
        desc_s = str(desc_val).strip() if desc_val is not None else ""
        model_s = str(model_val).strip() if model_val is not None else ""
        if desc_s:
            sid = _resolve_source_catalog_id(desc_s)
        elif model_s:
            sid = _resolve_source_catalog_id(model_s)
        elif default_source_id and iso == "Ir-192":
            sid = default_source_id
        sk_val = _opt_float(src, "ReferenceAirKermaRate", 40700.0)
        hl_days = _opt_float(src, "SourceIsotopeHalfLife", _ISOTOPE_HALF_LIFE_DAYS.get(iso, 73.827))
        return iso, sid, sk_val, hl_days

    isotope, src_model_id, sk_u, half_life_days = "Ir-192", default_source_id, 40700.0, 73.827
    if sources_by_num:
        first_src = sources_by_num[min(sources_by_num)]
        isotope, src_model_id, sk_u, half_life_days = extract_source_meta(first_src)

    # DICOM PS3.3 valid BrachyTreatmentType="MANUAL" is used by Nucletron/VariSeed/CLRP LDR seed plans
    all_ch_ds = [
        ch_ds
        for app in getattr(ds, "ApplicationSetupSequence", [])
        for ch_ds in getattr(app, "ChannelSequence", [])
    ]
    all_fixed = bool(all_ch_ds) and all(
        str(getattr(c, "SourceMovementType", "STEPWISE")).upper() == "FIXED" for c in all_ch_ds
    )
    if b_type_up == "MANUAL" and (isotope in ("I-125", "Pd-103", "Cs-131") or all_fixed):
        modality = "LDR"
    # Pre-scan whether ANY channel in the plan carries positive CumulativeTimeWeight values
    plan_uses_pos_weights = False
    for c_scan in all_ch_ds:
        for cp_scan in getattr(c_scan, "BrachyControlPointSequence", []):
            val_w = getattr(cp_scan, "CumulativeTimeWeight", None)
            if val_w is not None and not (isinstance(val_w, str) and not val_w.strip()):
                if float(val_w) > 1e-9:
                    plan_uses_pos_weights = True
                    break
        if plan_uses_pos_weights:
            break

    rx_gy = 7.0
    n_fx = 4
    if hasattr(ds, "FractionGroupSequence") and len(ds.FractionGroupSequence) > 0:
        fg = ds.FractionGroupSequence[0]
        n_fx = _opt_int(fg, "NumberOfFractionsPlanned", 4)
    if hasattr(ds, "DoseReferenceSequence") and len(ds.DoseReferenceSequence) > 0:
        dr = ds.DoseReferenceSequence[0]
        rx_gy = _opt_float(dr, "TargetPrescriptionDose", rx_gy)

    channels: List[CatheterChannel] = []
    for app in getattr(ds, "ApplicationSetupSequence", []):
        for ch_ds in getattr(app, "ChannelSequence", []):
            ch_num = _opt_int(ch_ds, "ChannelNumber", len(channels) + 1)
            ch_len = _opt_float(ch_ds, "ChannelLength", 120.0)
            tt_len = _opt_float(ch_ds, "TransferTubeLength", 1000.0)
            ch_total_time = _opt_float(ch_ds, "ChannelTotalTime", 0.0)
            mv_type = str(getattr(ch_ds, "SourceMovementType", "STEPWISE")).upper()

            ref_src_num = _opt_int(ch_ds, "ReferencedSourceNumber", min(sources_by_num) if sources_by_num else 1)
            if ref_src_num in sources_by_num and not channels:
                isotope, src_model_id, sk_u, half_life_days = extract_source_meta(sources_by_num[ref_src_num])

            cps = list(getattr(ch_ds, "BrachyControlPointSequence", []))
            raw_positions: List[Tuple[float, float, float]] = []
            raw_times: List[float] = []
            raw_rel: List[float] = []
            raw_orient: List[Optional[Tuple[float, float, float]]] = []

            if mv_type == "FIXED" or modality == "LDR":
                # Permanent / fixed LDR seeds:
                # 1. Detect Nucletron / SPOT-PRO permanent LDR RTPLAN exports that encode
                #    ChannelTotalTime as mean life in DAYS (T_1/2 / ln 2, e.g. 85.6961 d for I-125)
                #    instead of seconds, and convert unambiguously to seconds (* 86400).
                mean_life_days = half_life_days / math.log(2.0)
                if (
                    0.0 < ch_total_time < 10_000.0
                    and isotope in ("I-125", "Pd-103", "Cs-131")
                    and abs(ch_total_time - mean_life_days) / max(mean_life_days, 1e-6) <= 0.05
                ):
                    ch_total_time = ch_total_time * 86400.0

                tau_per_seed_s = half_life_days * 86400.0 / math.log(2.0)
                eff_lifetime_s = ch_total_time if ch_total_time > 0.0 else tau_per_seed_s

                # 2. Parse CumulativeTimeWeight safely:
                #    - Missing/blank intermediate Type-2 tags carry forward prev_w_ldr (never reset to 0).
                #    - Negative numeric weights fail closed (ValueError).
                #    - Filter CPs missing ControlPoint3DPosition BEFORE computing weight sums.
                has_any_weight_tag = False
                pos_transitions: List[Tuple[int, float]] = []
                prev_w_ldr = 0.0
                for idx_cp, cp in enumerate(cps):
                    val_w = getattr(cp, "CumulativeTimeWeight", None)
                    is_present = val_w is not None and not (isinstance(val_w, str) and not val_w.strip())
                    if is_present:
                        has_any_weight_tag = True
                        w_cp = float(val_w)
                        if w_cp < -1e-9:
                            raise ValueError(
                                f"Negative CumulativeTimeWeight ({w_cp}) in channel {ch_num} CP {idx_cp}"
                            )
                    else:
                        w_cp = prev_w_ldr
                    dw_cp = w_cp - prev_w_ldr
                    if dw_cp > 1e-9:
                        if hasattr(cp, "ControlPoint3DPosition") and cp.ControlPoint3DPosition is not None:
                            pos_transitions.append((idx_cp, dw_cp))
                    prev_w_ldr = w_cp

                fin_w_ldr = _opt_float(ch_ds, "FinalCumulativeTimeWeight", 0.0)
                if pos_transitions:
                    total_dw_ldr = sum(dw for _, dw in pos_transitions)
                    w_denom = fin_w_ldr if fin_w_ldr > 1e-9 else total_dw_ldr
                    mean_dw = total_dw_ldr / float(len(pos_transitions))
                    for idx_cp, dw_cp in pos_transitions:
                        cp = cps[idx_cp]
                        pos = (
                            float(cp.ControlPoint3DPosition[0]),
                            float(cp.ControlPoint3DPosition[1]),
                            float(cp.ControlPoint3DPosition[2]),
                        )
                        rel_pos = _opt_float(cp, "ControlPointRelativePosition", 0.0)
                        orient = None
                        for cand_idx in (idx_cp, max(0, idx_cp - 1)):
                            c_cand = cps[cand_idx]
                            if (
                                hasattr(c_cand, "ControlPointOrientation")
                                and c_cand.ControlPointOrientation is not None
                                and len(c_cand.ControlPointOrientation) == 3
                            ):
                                orient = tuple(float(v) for v in c_cand.ControlPointOrientation)
                                break
                        if ch_total_time > 0.0:
                            dt_seed = ch_total_time * (dw_cp / w_denom)
                        else:
                            # Permanent-seed fallback: tau_per_seed_s is per-seed mean lifetime
                            dt_seed = tau_per_seed_s * (dw_cp / mean_dw)
                        raw_positions.append(pos)
                        raw_times.append(dt_seed)
                        raw_rel.append(rel_pos)
                        raw_orient.append(orient)
                elif has_any_weight_tag and (plan_uses_pos_weights or fin_w_ldr > 1e-9):
                    # Explicit all-zero CumulativeTimeWeight channel in a weighted plan (dummy/spacer needle) -> 0 active seeds
                    pass
                else:
                    # Weightless FIXED LDR channel: deduplicate paired enter/exit CPs within 0.1 mm
                    for cp in cps:
                        if not hasattr(cp, "ControlPoint3DPosition") or cp.ControlPoint3DPosition is None:
                            continue
                        pos = (
                            float(cp.ControlPoint3DPosition[0]),
                            float(cp.ControlPoint3DPosition[1]),
                            float(cp.ControlPoint3DPosition[2]),
                        )
                        rel_pos = _opt_float(cp, "ControlPointRelativePosition", 0.0)
                        orient = None
                        if (
                            hasattr(cp, "ControlPointOrientation")
                            and cp.ControlPointOrientation is not None
                            and len(cp.ControlPointOrientation) == 3
                        ):
                            orient = tuple(float(v) for v in cp.ControlPointOrientation)
                        if raw_positions and math.dist(pos, raw_positions[-1]) <= 0.1:
                            if raw_orient[-1] is None and orient is not None:
                                raw_orient[-1] = orient
                            continue
                        raw_positions.append(pos)
                        raw_times.append(eff_lifetime_s)
                        raw_rel.append(rel_pos)
                        raw_orient.append(orient)
            else:
                # HDR stepwise paired control points (enter dwell, exit dwell) — Type-2/2C safe
                last_w = _opt_float(cps[-1], "CumulativeTimeWeight", 0.0) if cps else 0.0
                fin_w_tag = _opt_float(ch_ds, "FinalCumulativeTimeWeight", 0.0)
                if fin_w_tag > 0.0:
                    final_cum_w = fin_w_tag
                elif last_w > 0.0:
                    final_cum_w = last_w
                else:
                    final_cum_w = 1.0

                prev_w = 0.0
                enter_orient: Optional[Tuple[float, float, float]] = None
                for cp in cps:
                    w = _opt_float(cp, "CumulativeTimeWeight", prev_w)
                    dw = w - prev_w
                    prev_w = w
                    cp_orient = None
                    if (
                        hasattr(cp, "ControlPointOrientation")
                        and cp.ControlPointOrientation is not None
                        and len(cp.ControlPointOrientation) == 3
                    ):
                        cp_orient = tuple(float(v) for v in cp.ControlPointOrientation)
                    if dw <= 1e-9:
                        # Enter control point: preserve its orientation for the upcoming exit CP
                        enter_orient = cp_orient
                        continue
                    if not hasattr(cp, "ControlPoint3DPosition") or cp.ControlPoint3DPosition is None:
                        continue
                    pos = tuple(float(v) for v in cp.ControlPoint3DPosition)
                    dt_s = ch_total_time * (dw / final_cum_w)
                    rel_pos = _opt_float(cp, "ControlPointRelativePosition", 0.0)
                    raw_positions.append((pos[0], pos[1], pos[2]))
                    raw_times.append(dt_s)
                    raw_rel.append(rel_pos)
                    raw_orient.append(cp_orient if cp_orient is not None else enter_orient)
                    enter_orient = None

            auto_tangents = catheter_tangents_from_positions(raw_positions, relative_positions_mm=raw_rel)
            dwells: List[DwellPosition] = []
            for idx, (pos, dt_s, rel_p, orient, auto_u) in enumerate(
                zip(raw_positions, raw_times, raw_rel, raw_orient, auto_tangents)
            ):
                dwells.append(
                    DwellPosition(
                        channel_number=ch_num,
                        index=idx,
                        position_mm=pos,
                        orientation_vec=orient if orient is not None else auto_u,
                        dwell_time_s=dt_s,
                        relative_position_mm=rel_p,
                        is_orientation_known=(orient is not None) or (modality.upper() != "LDR"),
                    )
                )
            channels.append(
                CatheterChannel(
                    channel_number=ch_num,
                    channel_length_mm=ch_len,
                    transfer_tube_length_mm=tt_len,
                    dwells=dwells,
                )
            )

    return BrachyPlan(
        plan_label=plan_label,
        modality=modality,
        source_model_id=src_model_id,
        isotope=isotope,
        air_kerma_strength_u=sk_u,
        prescription_dose_gy=rx_gy,
        number_of_fractions=n_fx,
        channels=channels,
        frame_of_reference_uid=plan_for_uid,
    )


def write_rtplan_brachy(plan: BrachyPlan, out_path: Path, ct: Optional[CTVolume] = None) -> Path:
    """Export a BrachyPlan to a standards-compliant DICOM Brachytherapy RTPLAN file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.5"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = ct.study_instance_uid if ct else generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = ct.frame_of_reference_uid if ct else generate_uid()
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = (ct.patient_id if ct else "SYNTHETIC_PHANTOM")[:64]
    ds.StudyDescription = _NON_CLINICAL_STUDY_DESC
    ds.SeriesDescription = "TOPAS_BRACHY_RTPLAN"
    ds.Modality = "RTPLAN"
    ds.RTPlanLabel = plan.plan_label[:16]
    ds.RTPlanGeometry = "PATIENT"
    ds.BrachyTreatmentTechnique = "INTERSTITIAL" if plan.modality.upper() == "LDR" else "INTRACAVITARY"
    ds.BrachyTreatmentType = plan.modality

    src = Dataset()
    src.SourceNumber = 1
    src.SourceType = "LINE"
    src.SourceIsotopeName = plan.isotope
    src.SourceIsotopeHalfLife = f"{_ISOTOPE_HALF_LIFE_DAYS.get(plan.isotope, 73.827):.4f}"
    # Store full catalog ID in VR LO SourceDescription (64 chars) & truncated VR SH SourceModelID (16 chars)
    src.SourceDescription = plan.source_model_id[:64]
    src.SourceModelID = plan.source_model_id[:16]
    src.ReferenceAirKermaRate = f"{plan.air_kerma_strength_u:.3f}"
    src.SourceStrengthReferenceDate = datetime.date.today().strftime("%Y%m%d")
    src.SourceStrengthReferenceTime = "120000"
    ds.SourceSequence = Sequence([src])

    fg = Dataset()
    fg.FractionGroupNumber = 1
    fg.NumberOfFractionsPlanned = plan.number_of_fractions
    fg.NumberOfBrachyApplicationSetups = 1
    ds.FractionGroupSequence = Sequence([fg])

    dr = Dataset()
    dr.DoseReferenceNumber = 1
    dr.DoseReferenceStructureType = "SITE"
    dr.DoseReferenceType = "TARGET"
    dr.TargetPrescriptionDose = f"{plan.prescription_dose_gy:.3f}"
    ds.DoseReferenceSequence = Sequence([dr])

    app = Dataset()
    app.ApplicationSetupType = "GYNECOLOGICAL"
    app.ApplicationSetupNumber = 1
    ch_seq = Sequence()
    is_ldr = plan.modality.upper() == "LDR"

    for ch in plan.channels:
        ch_ds = Dataset()
        ch_ds.ChannelNumber = ch.channel_number
        ch_ds.ChannelLength = f"{ch.channel_length_mm:.2f}"
        ch_ds.TransferTubeLength = f"{ch.transfer_tube_length_mm:.2f}"
        total_t = ch.total_dwell_time_s
        # Permanent-seed LDR channels store ChannelTotalTime = 0.0 so re-import recomputes
        # per-seed mean decay lifetime tau = T_{1/2}/ln(2) deterministically without N-folding!
        ch_ds.ChannelTotalTime = "0.0000" if is_ldr else f"{total_t:.4f}"
        ch_ds.SourceMovementType = "FIXED" if is_ldr else "STEPWISE"
        ch_ds.ReferencedSourceNumber = 1

        cp_seq = Sequence()
        if is_ldr:
            ch_ds.NumberOfControlPoints = len(ch.dwells)
            for cp_idx, d in enumerate(ch.dwells):
                cp = Dataset()
                cp.ControlPointIndex = cp_idx
                cp.ControlPointRelativePosition = f"{d.relative_position_mm:.3f}"
                cp.ControlPoint3DPosition = [f"{v:.4f}" for v in d.position_mm]
                cp.ControlPointOrientation = [float(v) for v in d.orientation_vec]
                cp_seq.append(cp)
        else:
            ch_ds.NumberOfControlPoints = 2 * len(ch.dwells)
            ch_ds.FinalCumulativeTimeWeight = f"{total_t:.4f}" if total_t > 0 else "1.0"
            cum_t = 0.0
            cp_idx = 0
            for d in ch.dwells:
                cp_in = Dataset()
                cp_in.ControlPointIndex = cp_idx
                cp_in.ControlPointRelativePosition = f"{d.relative_position_mm:.3f}"
                cp_in.ControlPoint3DPosition = [f"{v:.4f}" for v in d.position_mm]
                cp_in.ControlPointOrientation = [float(v) for v in d.orientation_vec]
                cp_in.CumulativeTimeWeight = f"{cum_t:.4f}"
                cp_seq.append(cp_in)
                cp_idx += 1

                cum_t += d.dwell_time_s
                cp_out = Dataset()
                cp_out.ControlPointIndex = cp_idx
                cp_out.ControlPointRelativePosition = f"{d.relative_position_mm:.3f}"
                cp_out.ControlPoint3DPosition = [f"{v:.4f}" for v in d.position_mm]
                cp_out.ControlPointOrientation = [float(v) for v in d.orientation_vec]
                cp_out.CumulativeTimeWeight = f"{cum_t:.4f}"
                cp_seq.append(cp_out)
                cp_idx += 1

        ch_ds.BrachyControlPointSequence = cp_seq
        ch_seq.append(ch_ds)

    app.ChannelSequence = ch_seq
    ds.ApplicationSetupSequence = Sequence([app])
    ds.save_as(str(out_path), enforce_file_format=True)
    return out_path


# ---------------------------------------------------------------------------
# RTDOSE Reader / Writer (32-bit unsigned scaled DICOM RTDOSE)
# ---------------------------------------------------------------------------

def _validated_iop_basis(iop: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate a 6-element DICOM ImageOrientationPatient and return orthonormal (row_cos, col_cos, slc_cos)."""
    iop_arr = np.asarray(iop, dtype=np.float64)
    if iop_arr.shape != (6,) or not np.all(np.isfinite(iop_arr)):
        raise ValueError(f"Invalid non-finite ImageOrientationPatient: {iop_arr.tolist()}")
    n_row = float(np.linalg.norm(iop_arr[0:3]))
    n_col = float(np.linalg.norm(iop_arr[3:6]))
    if n_row < 1e-6 or n_col < 1e-6:
        raise ValueError(f"Degenerate zero-norm ImageOrientationPatient: {iop_arr.tolist()}")
    row_cos = iop_arr[0:3] / n_row
    col_cos = iop_arr[3:6] / n_col
    if abs(float(np.dot(row_cos, col_cos))) > 1e-2:
        raise ValueError(
            f"Non-orthogonal ImageOrientationPatient (dot={float(np.dot(row_cos, col_cos)):.4f}): {iop_arr.tolist()}"
        )
    slc_cos = np.cross(row_cos, col_cos)
    n_slc = float(np.linalg.norm(slc_cos))
    if n_slc < 1e-6:
        raise ValueError(f"Collinear ImageOrientationPatient: {iop_arr.tolist()}")
    return row_cos, col_cos, slc_cos / n_slc


def _resample_oblique_volume_to_axial_lps(
    arr_zyx: np.ndarray,
    origin_mm: Tuple[float, float, float],
    dx: float,
    dy: float,
    dz: float,
    iop: np.ndarray,
    fill_value: float = 0.0,
) -> Tuple[np.ndarray, Tuple[float, float, float], Tuple[float, float, float]]:
    """Resample an oblique-orientation 3D DICOM volume onto a canonical axial LPS [1,0,0,0,1,0] grid."""
    from scipy.ndimage import affine_transform

    row_cos, col_cos, slc_cos = _validated_iop_basis(iop)

    nz, ny, nx = arr_zyx.shape
    orig = np.asarray(origin_mm, dtype=np.float64)

    # Basis matrix R: columns map source (k, j, i) -> world LPS (X, Y, Z)
    # P(k, j, i) = orig + k*dz*slc_cos + j*dy*col_cos + i*dx*row_cos
    M_kji_to_xyz = np.column_stack([dz * slc_cos, dy * col_cos, dx * row_cos])  # 3x3
    corners_kji = np.array(
        [[k, j, i] for k in (0, nz - 1) for j in (0, ny - 1) for i in (0, nx - 1)],
        dtype=np.float64,
    )
    corners_xyz = orig[None, :] + corners_kji @ M_kji_to_xyz.T
    min_xyz = corners_xyz.min(axis=0)
    max_xyz = corners_xyz.max(axis=0)

    # Target canonical axial LPS spacings projected onto world X/Y/Z (prevents aliasing on 90 deg rotated anisotropic grids)
    abs_basis = np.abs(np.column_stack([row_cos, col_cos, slc_cos]))
    src_sp = np.array([float(dx), float(dy), float(dz)], dtype=np.float64)
    # World axis a takes the finest contributing source spacing weighted by dominant projection (>= 0.1)
    dx_t = float(min(src_sp[j] for j in range(3) if abs_basis[0, j] >= 0.1))
    dy_t = float(min(src_sp[j] for j in range(3) if abs_basis[1, j] >= 0.1))
    dz_t = float(min(src_sp[j] for j in range(3) if abs_basis[2, j] >= 0.1))
    nx_t = max(1, int(math.ceil((max_xyz[0] - min_xyz[0]) / dx_t)) + 1)
    ny_t = max(1, int(math.ceil((max_xyz[1] - min_xyz[1]) / dy_t)) + 1)
    nz_t = max(1, int(math.ceil((max_xyz[2] - min_xyz[2]) / dz_t)) + 1)
    orig_t = (float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2]))

    # Target (kt, jt, it) -> world (X, Y, Z) = orig_t + diag(dx_t, dy_t, dz_t) @ [it, jt, kt]
    M_tgt_kji_to_xyz = np.array(
        [[0.0, 0.0, dx_t], [0.0, dy_t, 0.0], [dz_t, 0.0, 0.0]],
        dtype=np.float64,
    )
    M_xyz_to_src_kji = np.linalg.inv(M_kji_to_xyz)
    A = M_xyz_to_src_kji @ M_tgt_kji_to_xyz
    b = M_xyz_to_src_kji @ (np.asarray(orig_t, dtype=np.float64) - orig)

    resampled = affine_transform(
        np.asarray(arr_zyx, dtype=np.float64),
        matrix=A,
        offset=b,
        output_shape=(nz_t, ny_t, nx_t),
        order=1,
        mode="constant",
        cval=float(fill_value),
    )
    return resampled, orig_t, (dx_t, dy_t, dz_t)


def load_rtdose(
    rtdose_path: Path,
    label: str = "RTDOSE",
    dose_quantity: str = "Dm,m",
    allow_empty_units: bool = True,
    allow_oblique_resample: bool = False,
    expected_grid_center_mm: Optional[Tuple[float, float, float]] = None,
    require_topas_manufacturer: bool = True,
) -> DoseGrid:
    """Read a DICOM RTDOSE file into a 3D DoseGrid in Gy (Z ascending, Y, X).

    Fail-closed on non-axial ImageOrientationPatient by default; set `allow_oblique_resample=True`
    to trilinearly resample tilted/oblique RTDOSE grids onto a canonical axial LPS [1,0,0,0,1,0] grid.
    Set `expected_grid_center_mm` (from `GeneratedPCFMetadata.grid_center_mm`) when loading
    OpenTOPAS 4.0 `TsBox` DICOM exports on off-center clinical CTs, because OpenTOPAS 4.0
    `TsVBinnedScorer::WriteToDicom()` omits `Ge/DoseGrid/TransX/Y/Z` from `ImagePositionPatient`.
    By default (`require_topas_manufacturer=True`), the origin shift is strictly gated on
    `Manufacturer` / `ManufacturerModelName` containing `"TOPAS"` so legitimately origin-centered
    third-party TPS RTDOSE grids are never inadvertently shifted.
    """
    ds = pydicom.dcmread(str(rtdose_path))
    is_oblique = False
    iop = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    if hasattr(ds, "ImageOrientationPatient"):
        iop = np.asarray([float(v) for v in ds.ImageOrientationPatient], dtype=np.float64)
        if iop.shape != (6,) or not np.allclose(iop, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-2):
            if not allow_oblique_resample:
                _validate_axial_lps_iop(ds, f"RTDOSE {Path(rtdose_path).name}")
            if iop.shape != (6,):
                raise ValueError(f"Invalid ImageOrientationPatient shape in {rtdose_path}: {iop.shape}")
            is_oblique = True

    units = str(getattr(ds, "DoseUnits", "")).strip().upper()
    if units not in ("GY", "") or (units == "" and not allow_empty_units):
        raise ValueError(f"Unsupported RTDOSE DoseUnits='{units}' in {rtdose_path} (expected 'GY')")

    arr = ds.pixel_array.astype(np.float64) * float(ds.DoseGridScaling)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    x0, y0, z0 = (
        float(ds.ImagePositionPatient[0]),
        float(ds.ImagePositionPatient[1]),
        float(ds.ImagePositionPatient[2]),
    )
    dy, dx = float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError(f"Invalid RTDOSE PixelSpacing=({dy}, {dx})")

    raw_gfov = getattr(ds, "GridFrameOffsetVector", None)
    if raw_gfov is None or raw_gfov == "":
        offsets = np.array([0.0], dtype=np.float64)
    elif hasattr(raw_gfov, "__iter__") and not isinstance(raw_gfov, (str, bytes)):
        offsets = np.asarray([float(v) for v in raw_gfov], dtype=np.float64)
    else:
        offsets = np.asarray([float(raw_gfov)], dtype=np.float64)
    if offsets.size > 1:
        if offsets.size != arr.shape[0]:
            raise ValueError(
                f"GridFrameOffsetVector length ({offsets.size}) != RTDOSE frame count ({arr.shape[0]}) in {rtdose_path}"
            )
        order = np.argsort(offsets)
        if not np.array_equal(order, np.arange(offsets.size)):
            arr = arr[order, :, :]
            offsets = offsets[order]
        diffs = np.diff(offsets)
        if np.any(diffs <= 1e-4):
            raise ValueError(f"Duplicate/zero Z offsets in RTDOSE {rtdose_path}")
        med_dz = float(np.median(diffs))
        if float(np.max(np.abs(diffs - med_dz))) > max(0.05, 0.05 * med_dz):
            raise ValueError(
                f"Non-uniform GridFrameOffsetVector spacing in RTDOSE {rtdose_path} "
                f"(min={diffs.min():.4f}, max={diffs.max():.4f} mm)"
            )
        span_dz = float((offsets[-1] - offsets[0]) / max(offsets.size - 1, 1))
        dz = span_dz if abs(span_dz - med_dz) <= 1e-3 else med_dz
        if is_oblique:
            _, _, slc_cos = _validated_iop_basis(iop)
            o_shift = np.array([x0, y0, z0], dtype=np.float64) + float(offsets[0]) * slc_cos
            x0, y0, z0 = float(o_shift[0]), float(o_shift[1]), float(o_shift[2])
        else:
            z0 = float(z0 + offsets[0])
    else:
        dz = abs(_opt_float(ds, "SliceThickness", 2.0)) or 2.0

    if is_oblique:
        arr, (x0, y0, z0), (dx, dy, dz) = _resample_oblique_volume_to_axial_lps(
            arr, (x0, y0, z0), dx, dy, dz, iop, fill_value=0.0
        )

    if expected_grid_center_mm is not None:
        mfr_str = (
            f"{getattr(ds, 'Manufacturer', '')} {getattr(ds, 'ManufacturerModelName', '')}"
        ).upper()
        is_topas_export = "TOPAS" in mfr_str
        if is_topas_export or (not require_topas_manufacturer):
            nz_d, ny_d, nx_d = arr.shape
            cx_actual = x0 + 0.5 * (nx_d - 1) * dx
            cy_actual = y0 + 0.5 * (ny_d - 1) * dy
            cz_actual = z0 + 0.5 * (nz_d - 1) * dz
            ex, ey, ez = (float(v) for v in expected_grid_center_mm)
            # Tolerance accommodates 4-to-6-sig-fig DICOM DS decimal rounding on large clinical grids
            tol_mm = max(0.15, 0.25 * min(dx, dy, dz))
            if (
                abs(cx_actual) <= tol_mm
                and abs(cy_actual) <= tol_mm
                and abs(cz_actual) <= tol_mm
                and (abs(ex) > 1e-3 or abs(ey) > 1e-3 or abs(ez) > 1e-3)
            ):
                x0 += (ex - cx_actual)
                y0 += (ey - cy_actual)
                z0 += (ez - cz_actual)

    for_uid_val = str(getattr(ds, "FrameOfReferenceUID", "") or "").strip() or None
    return DoseGrid(
        dose_gy_zyx=arr.astype(np.float32),
        origin_mm=(x0, y0, z0),
        spacing_mm=(dx, dy, dz),
        label=label,
        dose_quantity=dose_quantity,
        frame_of_reference_uid=for_uid_val,
    )


def write_rtdose(dose: DoseGrid, out_path: Path, ct: Optional[CTVolume] = None) -> Path:
    """Export a DoseGrid (Gy) as a valid 32-bit DICOM RTDOSE file."""
    arr = np.asarray(dose.dose_gy_zyx, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("DoseGrid contains NaN or Inf values; refusing to write corrupt DICOM RTDOSE")
    arr = np.maximum(arr, 0.0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.2"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = ct.study_instance_uid if ct else generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = (
        ct.frame_of_reference_uid
        if ct is not None
        else (dose.frame_of_reference_uid or generate_uid())
    )
    ds.PatientName = "SYNTHETIC^PHANTOM"
    ds.PatientID = (ct.patient_id if ct else "SYNTHETIC_PHANTOM")[:64]
    ds.StudyDescription = _NON_CLINICAL_STUDY_DESC
    ds.SeriesDescription = "TOPAS_BRACHY_RTDOSE"
    ds.Modality = "RTDOSE"
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "FRACTION"
    ds.DoseComment = f"topas_brachy {dose.dose_quantity} (Non-clinical research)"[:64]

    nz, ny, nx = dose.shape_zyx
    dx, dy, dz = dose.spacing_mm
    x0, y0, z0 = dose.origin_mm
    ds.ImagePositionPatient = [f"{x0:.4f}", f"{y0:.4f}", f"{z0:.4f}"]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = [f"{dy:.4f}", f"{dx:.4f}"]
    ds.SliceThickness = f"{dz:.4f}"
    ds.NumberOfFrames = str(nz)
    ds.FrameIncrementPointer = (0x3004, 0x000C)
    ds.GridFrameOffsetVector = [f"{k * dz:.4f}" for k in range(nz)]

    ds.Rows = ny
    ds.Columns = nx
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 32
    ds.BitsStored = 32
    ds.HighBit = 31
    ds.PixelRepresentation = 0

    dmax = float(np.max(arr))
    scaling = (dmax / float(2**31 - 1)) if dmax > 0 else 1e-6
    ds.DoseGridScaling = f"{scaling:.9e}"
    scaled = np.clip(np.rint(arr / scaling), 0, 2**32 - 1).astype(np.uint32)
    ds.PixelData = scaled.tobytes()
    ds.save_as(str(out_path), enforce_file_format=True)
    return out_path


# ---------------------------------------------------------------------------
# Zero-PHI Synthetic GYN Vaginal-Cuff Shielded-Cylinder HDR Phantom Generator
# ---------------------------------------------------------------------------

def create_synthetic_gyn_phantom_case(
    shape_zyx: Tuple[int, int, int] = (51, 51, 51),
    spacing_mm: Tuple[float, float, float] = (4.0, 4.0, 4.0),
    source_model_id: str = "Ir192_TG186",
    isotope: str = "Ir-192",
    air_kerma_strength_u: float = 40700.0,
    inject_metal_streaks: bool = True,
    applicator_id: str = "TG186_ShieldedCylinder",
    streak_severity: str = "standard",
) -> Tuple[CTVolume, Dict[str, StructureMask], BrachyPlan]:
    """Build a Zero-PHI anatomically consistent synthetic GYN pelvic phantom + HDR plan.

    Strict DICOM LPS Coordinate Convention:
      - +X = Patient Left, -X = Patient Right
      - -Y = Patient Anterior (Bladder & unshielded anterior vaginal-cuff HR-CTV)
      - +Y = Patient Posterior (Rectum & rectal gas, protected by posterior tungsten shield)
      - +Z = Patient Superior (Sigmoid superior to applicator dome)

    Supported Public Applicators (0.0% overlap with HR-CTV, Bladder, Rectum, or Sigmoid):
      - `TG186_ShieldedCylinder` (R = 18.0 mm, z in [-61, +61] mm + dome; anterior HR-CTV Y <= -2.0 mm)
      - `GYN_Multichannel_VaginalCylinder` (R = 15.0 mm, 7-channel PEEK + 120-deg +Y shield; 3 active channels)
      - `GYN_TandemAndOvoids_Parametric` (Ti tandem + bilateral shielded PMMA ovoids; 3 active channels)

    `streak_severity`: `"mild"`, `"standard"`, or `"severe"` metallic streak artifact stress test.
    """
    if streak_severity not in ("mild", "standard", "severe"):
        raise ValueError(f"streak_severity must be 'mild', 'standard', or 'severe', got '{streak_severity}'")
    valid_apps = ("TG186_ShieldedCylinder", "GYN_Multichannel_VaginalCylinder", "GYN_TandemAndOvoids_Parametric")
    if applicator_id not in valid_apps:
        raise ValueError(f"Unsupported synthetic applicator_id '{applicator_id}'; expected one of {valid_apps}")
    nz, ny, nx = shape_zyx
    dx, dy, dz = spacing_mm
    x0 = -0.5 * (nx - 1) * dx
    y0 = -0.5 * (ny - 1) * dy
    z0 = -0.5 * (nz - 1) * dz

    xs = x0 + np.arange(nx) * dx
    ys = y0 + np.arange(ny) * dy
    zs = z0 + np.arange(nz) * dz
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    hu = np.full(shape_zyx, -1000.0, dtype=np.float32)

    # Outer elliptical pelvis body (R_x = 92 mm, R_y = 76 mm)
    pelvis = ((X / 92.0) ** 2 + (Y / 76.0) ** 2) <= 1.0
    adipose = pelvis & (((X / 80.0) ** 2 + (Y / 64.0) ** 2) > 1.0)
    hu[pelvis] = 25.0  # Soft tissue (+15..+45 HU -> TG186_SoftTissue)
    hu[adipose] = -90.0  # Adipose (-200..-30 HU -> TG186_Adipose)

    # Bilateral pelvic iliac/femoral cortical bone heterogeneity (HU = 950 -> TG186_CorticalBone)
    bone_l = (((X + 55.0) / 14.0) ** 2 + ((Y + 5.0) / 22.0) ** 2 + (Z / 60.0) ** 2) <= 1.0
    bone_r = (((X - 55.0) / 14.0) ** 2 + ((Y + 5.0) / 22.0) ** 2 + (Z / 60.0) ** 2) <= 1.0
    hu[bone_l | bone_r] = 950.0

    # Applicator geometry matching exact public library dimensions (zero PMMA/Ti overlap!)
    r_xy = np.sqrt(X * X + Y * Y)
    if applicator_id == "GYN_TandemAndOvoids_Parametric":
        tandem = (r_xy <= 1.6) & (Z >= -10.0) & (Z <= 60.0)
        ovoid_l = (np.sqrt((X - 15.0) ** 2 + Y * Y) <= 10.0) & (Z >= -20.0) & (Z <= 6.0)
        ovoid_r = (np.sqrt((X + 15.0) ** 2 + Y * Y) <= 10.0) & (Z >= -20.0) & (Z <= 6.0)
        app_body = tandem | ovoid_l | ovoid_r
        hu[app_body] = 120.0
        r_ov_l = np.sqrt((X - 15.0) ** 2 + Y * Y)
        r_ov_r = np.sqrt((X + 15.0) ** 2 + Y * Y)
        metal_core = (
            tandem
            | ((r_ov_l >= 5.5) & (r_ov_l <= 8.0) & (np.abs(Y) >= np.abs(X - 15.0)) & (Z >= -17.0) & (Z <= 3.0))
            | ((r_ov_r >= 5.5) & (r_ov_r <= 8.0) & (np.abs(Y) >= np.abs(X + 15.0)) & (Z >= -17.0) & (Z <= 3.0))
        )
        hu[metal_core] = 3200.0
        app_r_mm = 18.0
    elif applicator_id == "GYN_Multichannel_VaginalCylinder":
        app_r_mm = 15.0
        app_cyl = (r_xy <= app_r_mm) & (Z >= -55.0) & (Z <= 45.0)
        app_dome = (Z > 45.0) & ((X * X + Y * Y + (Z - 45.0) ** 2) <= app_r_mm ** 2)
        app_body = app_cyl | app_dome
        hu[app_body] = 120.0
        metal_core = ((r_xy >= 2.5) & (r_xy <= 7.5) & (Y >= 0.0) & (Z >= -51.0) & (Z <= 41.0)) | (
            (r_xy <= 2.5) & (Z >= -51.0) & (Z <= 41.0)
        )
        hu[metal_core] = 3200.0
    else:
        app_r_mm = 18.0
        app_cyl = (r_xy <= app_r_mm) & (Z >= -61.0) & (Z <= 61.0)
        app_dome = (Z > 61.0) & ((X * X + Y * Y + (Z - 61.0) ** 2) <= app_r_mm ** 2)
        app_body = app_cyl | app_dome
        hu[app_body] = 120.0  # PMMA/PEEK
        metal_core = ((r_xy <= 12.0) & (Y >= 0.0) & (Z >= -55.0) & (Z <= 50.0)) | (
            (r_xy <= 3.0) & (Z >= -55.0) & (Z <= 50.0)
        )
        hu[metal_core] = 3200.0

    if inject_metal_streaks:
        sev_params = {
            "mild": (9.0, 0.18, -320.0, 720.0),
            "standard": (11.0, 0.25, -420.0, 1150.0),
            "severe": (14.0, 0.34, -560.0, 1650.0),
        }
        halo_w, ang_w, dark_hu, bright_hu = sev_params[streak_severity]
        angle = np.arctan2(Y, X)
        if applicator_id == "GYN_TandemAndOvoids_Parametric":
            in_halo = (
                (~app_body)
                & (~(bone_l | bone_r))
                & (r_xy <= 34.0)
                & (Z >= -22.0)
                & (Z <= 12.0)
            )
        else:
            in_halo = (r_xy > app_r_mm) & (r_xy <= app_r_mm + halo_w) & (Z >= -35.0) & (Z <= 30.0) & (~(bone_l | bone_r))
        dark_streak = in_halo & (np.abs(np.sin(2.0 * angle)) < ang_w) & (X > 0)
        bright_streak = in_halo & (np.abs(np.cos(2.0 * angle)) < ang_w) & (X < 0)
        hu[dark_streak] = dark_hu
        hu[bright_streak] = bright_hu

    # Strict DICOM LPS Anatomical ROIs (0% inside Applicator!):
    if applicator_id == "GYN_TandemAndOvoids_Parametric":
        hr_ctv = (
            (((X / 24.0) ** 2 + (Y / 19.0) ** 2 + ((Z - 14.0) / 26.0) ** 2) <= 1.0)
            & (~app_body)
        )
        bladder = (
            (((X / 26.0) ** 2 + ((Y + 38.0) / 13.0) ** 2 + ((Z - 6.0) / 22.0) ** 2) <= 1.0)
            & (~hr_ctv)
            & (~app_body)
        )
        rectum = (
            (((X / 18.0) ** 2 + ((Y - 31.0) / 11.0) ** 2 + ((Z + 2.0) / 30.0) ** 2) <= 1.0)
            & (~hr_ctv)
            & (~app_body)
        )
        rectal_gas = (
            (((X / 9.0) ** 2 + ((Y - 31.0) / 5.5) ** 2 + ((Z + 2.0) / 20.0) ** 2) <= 1.0)
            & (~hr_ctv)
            & (~app_body)
        )
        sigmoid = (
            (((X - 22.0) / 15.0) ** 2 + ((Y - 24.0) / 14.0) ** 2 + ((Z - 64.0) / 14.0) ** 2) <= 1.0
        ) & (~app_body)
    else:
        hr_ctv = (
            (r_xy > app_r_mm + 0.1)
            & (r_xy <= app_r_mm + 12.5)
            & (Y <= -2.0)
            & (Z >= -16.0)
            & (Z <= 34.0)
            & (~app_body)
        )
        bladder = (
            (((X / 26.0) ** 2 + ((Y + 46.0) / 14.0) ** 2 + ((Z - 8.0) / 22.0) ** 2) <= 1.0)
            & (~hr_ctv)
            & (~app_body)
        )
        rectum = (
            (((X / 18.0) ** 2 + ((Y - 34.0) / 12.0) ** 2 + ((Z - 4.0) / 36.0) ** 2) <= 1.0)
            & (~app_body)
        )
        rectal_gas = (
            (((X / 10.0) ** 2 + ((Y - 34.0) / 6.5) ** 2 + ((Z - 4.0) / 24.0) ** 2) <= 1.0)
            & (~app_body)
        )
        sigmoid = (
            (((X - 24.0) / 15.0) ** 2 + ((Y - 26.0) / 14.0) ** 2 + ((Z - 58.0) / 16.0) ** 2) <= 1.0
        ) & (~app_body)
    hu[bladder] = 0.0
    hu[rectal_gas] = -980.0

    ct = CTVolume(
        hu_zyx=hu,
        origin_mm=(x0, y0, z0),
        spacing_mm=spacing_mm,
        patient_id="SYNTHETIC_GYN_PHANTOM_01",
    )

    structures = {
        "HR-CTV": StructureMask("HR-CTV", "CTV", hr_ctv, material_override="TG186_SoftTissue", alpha_beta_gy=10.0),
        "Bladder": StructureMask("Bladder", "OAR", bladder, material_override="WaterTG43", alpha_beta_gy=3.0),
        "Rectum": StructureMask("Rectum", "OAR", rectum, material_override="TG186_SoftTissue", alpha_beta_gy=3.0),
        "Sigmoid": StructureMask("Sigmoid", "OAR", sigmoid, material_override="TG186_SoftTissue", alpha_beta_gy=3.0),
        "PelvicBone": StructureMask("PelvicBone", "OAR", bone_l | bone_r, material_override="TG186_CorticalBone", alpha_beta_gy=3.0),
        "Applicator": StructureMask("Applicator", "APPLICATOR", app_body, material_override="PMMA_TG186", alpha_beta_gy=3.0),
    }

    # Build applicator-specific clinical-style HDR channel loading calibrated for ~7.0 Gy/fx HR-CTV D90
    if applicator_id == "GYN_TandemAndOvoids_Parametric":
        ch_tandem = CatheterChannel(
            channel_number=1,
            channel_length_mm=120.0,
            transfer_tube_length_mm=1000.0,
            dwells=[
                DwellPosition(1, i, (0.0, 0.0, z), (0.0, 0.0, 1.0), t, float(i * 10.0))
                for i, (z, t) in enumerate(zip([48.0, 38.0, 28.0, 18.0, 8.0, 0.0], [55.0, 50.0, 48.0, 45.0, 40.0, 35.0]))
            ],
            transit_speed_cm_s=40.0,
            inter_dwell_speed_cm_s=30.0,
        )
        ch_ov_l = CatheterChannel(
            channel_number=2,
            channel_length_mm=120.0,
            transfer_tube_length_mm=1000.0,
            dwells=[
                DwellPosition(2, i, (15.0, 0.0, z), (0.0, 0.0, 1.0), t, float(i * 5.0))
                for i, (z, t) in enumerate(zip([0.0, -5.0, -10.0], [45.0, 50.0, 45.0]))
            ],
            transit_speed_cm_s=40.0,
            inter_dwell_speed_cm_s=30.0,
        )
        ch_ov_r = CatheterChannel(
            channel_number=3,
            channel_length_mm=120.0,
            transfer_tube_length_mm=1000.0,
            dwells=[
                DwellPosition(3, i, (-15.0, 0.0, z), (0.0, 0.0, 1.0), t, float(i * 5.0))
                for i, (z, t) in enumerate(zip([0.0, -5.0, -10.0], [45.0, 50.0, 45.0]))
            ],
            transit_speed_cm_s=40.0,
            inter_dwell_speed_cm_s=30.0,
        )
        channels = [ch_tandem, ch_ov_l, ch_ov_r]
        plan_lbl = "SYNTH_TO_HDR4"
    elif applicator_id == "GYN_Multichannel_VaginalCylinder":
        z_pts = [25.0, 15.0, 5.0, -5.0]
        ch_c = CatheterChannel(
            1, 120.0, 1000.0,
            dwells=[DwellPosition(1, i, (0.0, 0.0, z), (0.0, 0.0, 1.0), 40.0, float(i * 10.0)) for i, z in enumerate(z_pts)],
            transit_speed_cm_s=40.0, inter_dwell_speed_cm_s=30.0,
        )
        ch_ar = CatheterChannel(
            2, 120.0, 1000.0,
            dwells=[DwellPosition(2, i, (-5.25, -9.093, z), (0.0, 0.0, 1.0), 50.0, float(i * 10.0)) for i, z in enumerate(z_pts)],
            transit_speed_cm_s=40.0, inter_dwell_speed_cm_s=30.0,
        )
        ch_al = CatheterChannel(
            3, 120.0, 1000.0,
            dwells=[DwellPosition(3, i, (5.25, -9.093, z), (0.0, 0.0, 1.0), 50.0, float(i * 10.0)) for i, z in enumerate(z_pts)],
            transit_speed_cm_s=40.0, inter_dwell_speed_cm_s=30.0,
        )
        channels = [ch_c, ch_ar, ch_al]
        plan_lbl = "SYNTH_MCVC_HDR4"
    else:
        dwell_z_mm = [25.0, 20.0, 15.0, 10.0, 5.0, 0.0, -5.0]
        dwell_t_s = [115.0, 100.0, 90.0, 90.0, 90.0, 100.0, 115.0]  # total 700 s
        dwells = [
            DwellPosition(
                channel_number=1,
                index=i,
                position_mm=(0.0, 0.0, z),
                orientation_vec=(0.0, 0.0, 1.0),
                dwell_time_s=t,
                relative_position_mm=float(i * 5.0),
            )
            for i, (z, t) in enumerate(zip(dwell_z_mm, dwell_t_s))
        ]
        channels = [
            CatheterChannel(
                channel_number=1,
                channel_length_mm=120.0,
                transfer_tube_length_mm=1000.0,
                dwells=dwells,
                transit_speed_cm_s=40.0,
                inter_dwell_speed_cm_s=30.0,
            )
        ]
        plan_lbl = "SYNTH_GYN_HDR4"

    plan = BrachyPlan(
        plan_label=plan_lbl,
        modality="HDR",
        source_model_id=source_model_id,
        isotope=isotope,
        air_kerma_strength_u=air_kerma_strength_u,
        prescription_dose_gy=7.0,
        number_of_fractions=4,
        channels=channels,
        applicator_id=applicator_id,
    )
    return ct, structures, plan


def create_synthetic_prostate_ldr_phantom_case(
    shape_zyx: Tuple[int, int, int] = (35, 51, 51),
    spacing_mm: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    source_model_id: str = "I125_OncoSeed6711",
    isotope: str = "I-125",
    air_kerma_strength_u: float = 0.58,
    include_calcification: bool = True,
) -> Tuple[CTVolume, Dict[str, StructureMask], BrachyPlan]:
    """Create a synthetic Zero-PHI multi-seed permanent prostate LDR phantom with intraprostatic calcification.

    Contains 27 non-overlapping permanent LDR seeds arranged in 9 peripheral/interior needles
    (7–10 mm transverse spacing, 10 mm axial pitch, 0 capsule collisions), Target prostate (~35 cc),
    Urethra, Rectum, Bladder, and an optional high-Z Calcification cluster (`HU = +400`,
    `TG186_Calcification_ICRU46`, 3.06 g/cm^3) for rapid out-of-the-box ISA-ON & Dale-1985 demos.
    """
    nz, ny, nx = shape_zyx
    dx, dy, dz = spacing_mm
    x0 = -0.5 * (nx - 1) * dx
    y0 = -0.5 * (ny - 1) * dy
    z0 = -0.5 * (nz - 1) * dz

    zz = z0 + np.arange(nz) * dz
    yy = y0 + np.arange(ny) * dy
    xx = x0 + np.arange(nx) * dx
    Z, Y, X = np.meshgrid(zz, yy, xx, indexing="ij")

    hu = np.full(shape_zyx, 0.0, dtype=np.float32)  # Background male soft tissue (0 HU)
    prostate = ((X / 21.0) ** 2 + (Y / 18.0) ** 2 + (Z / 22.0) ** 2) <= 1.0
    bladder = (((X / 20.0) ** 2 + ((Y + 12.0) / 12.0) ** 2 + ((Z - 26.0) / 8.0) ** 2) <= 1.0) & (~prostate)
    urethra = (((X / 3.5) ** 2 + ((Y + 2.0) / 3.5) ** 2) <= 1.0) & (np.abs(Z) <= 20.0) & (~bladder)
    rectum = (((X / 16.0) ** 2 + ((Y - 26.0) / 9.0) ** 2 + (Z / 26.0) ** 2) <= 1.0) & (~prostate)
    calc = (
        (((X - 6.0) / 5.5) ** 2 + ((Y - 3.0) / 4.5) ** 2 + ((Z + 2.0) / 6.0) ** 2) <= 1.0
    ) & prostate & (~urethra) if include_calcification else np.zeros(shape_zyx, dtype=bool)

    hu[prostate] = 40.0
    hu[rectum] = -40.0
    hu[bladder] = 0.0
    if include_calcification:
        hu[calc] = 400.0  # Intraprostatic calcification sentinel HU

    ct = CTVolume(
        hu_zyx=hu,
        origin_mm=(x0, y0, z0),
        spacing_mm=spacing_mm,
        patient_id="SYNTHETIC_PROSTATE_LDR_01",
    )

    structures: Dict[str, StructureMask] = {
        "Target": StructureMask("Target", "CTV", prostate, material_override="TG186_Prostate_WW86", alpha_beta_gy=3.1),
        "Urethra": StructureMask("Urethra", "OAR", urethra, material_override="TG186_Prostate_WW86", alpha_beta_gy=3.0),
        "Rectum": StructureMask("Rectum", "OAR", rectum, material_override="TG186_Rectum_ICRP23", alpha_beta_gy=3.0),
        "Bladder": StructureMask("Bladder", "OAR", bladder, material_override="TG186_Bladder_ICRU46", alpha_beta_gy=3.0),
    }
    if include_calcification:
        structures["Calcification"] = StructureMask(
            "Calcification", "OAR", calc, material_override="TG186_Calcification_ICRU46", alpha_beta_gy=3.0
        )

    # 9 needles x 3 seeds/needle = 27 seeds (7-10 mm transverse, 10 mm axial -> zero capsule collisions)
    half_life_d = 16.991 if isotope == "Pd-103" else (9.689 if isotope == "Cs-131" else 59.40)
    tau_s = half_life_d * 86400.0 / math.log(2.0)
    rx_gy = 125.0 if isotope == "Pd-103" else 145.0
    needle_xy = [
        (-12.0, -8.0), (0.0, -10.0), (12.0, -8.0),
        (-14.0, 2.0), (14.0, 2.0),
        (-10.0, 10.0), (0.0, 11.0), (10.0, 10.0),
        (0.0, 4.0),
    ]
    z_levels = [-10.0, 0.0, 10.0]
    channels: List[CatheterChannel] = []
    for ch_idx, (nx_mm, ny_mm) in enumerate(needle_xy, start=1):
        dwells = [
            DwellPosition(
                channel_number=ch_idx,
                index=s_idx,
                position_mm=(nx_mm, ny_mm, z_mm),
                orientation_vec=(0.0, 0.0, 1.0),
                dwell_time_s=tau_s,
                relative_position_mm=float(s_idx * 10.0),
            )
            for s_idx, z_mm in enumerate(z_levels)
        ]
        channels.append(
            CatheterChannel(
                channel_number=ch_idx,
                channel_length_mm=150.0,
                transfer_tube_length_mm=0.0,
                dwells=dwells,
                transit_speed_cm_s=0.0,
                inter_dwell_speed_cm_s=0.0,
            )
        )

    plan = BrachyPlan(
        plan_label="SYNTH_PROSTATE_LDR27",
        modality="LDR",
        source_model_id=source_model_id,
        isotope=isotope,
        air_kerma_strength_u=air_kerma_strength_u,
        prescription_dose_gy=rx_gy,
        number_of_fractions=1,
        channels=channels,
        applicator_id=None,
    )
    return ct, structures, plan


def create_asymmetric_landmark_phantom_case() -> Tuple[CTVolume, Dict[str, StructureMask], BrachyPlan, DoseGrid, Dict[str, Tuple[float, float, float]]]:
    """Build a strictly asymmetric DICOM LPS landmark phantom for 3D geometric registration QA.

    Uses anisotropic spacing (2.0, 2.5, 3.0 mm), non-zero asymmetric origin (-31.0, -37.5, -27.0 mm),
    and uniquely positioned spherical landmarks in distinct octants so any axis swap, mirror flip,
    half-voxel shift, or cm/mm unit scaling error is immediately detected.
    """
    nz, ny, nx = 21, 31, 33
    dx, dy, dz = 2.0, 2.5, 3.0
    x0, y0, z0 = -31.0, -37.5, -27.0
    zs = z0 + np.arange(nz, dtype=np.float64) * dz
    ys = y0 + np.arange(ny, dtype=np.float64) * dy
    xs = x0 + np.arange(nx, dtype=np.float64) * dx
    ZZ, YY, XX = np.meshgrid(zs, ys, xs, indexing="ij")

    landmarks_mm: Dict[str, Tuple[float, float, float]] = {
        "LM_Left_PosX": (15.0, -5.0, 3.0),        # +X (Left), -Y (Ant), +Z (Sup)
        "LM_Post_PosY": (-9.0, 17.5, -6.0),       # -X (Right), +Y (Post), -Z (Inf)
        "LM_Sup_PosZ": (5.0, 7.5, 15.0),          # +X, +Y, +Z
        "LM_OriginRef": (x0 + 6 * dx, y0 + 5 * dy, z0 + 4 * dz),
    }

    hu = np.full((nz, ny, nx), 0.0, dtype=np.float32)
    structures: Dict[str, StructureMask] = {}
    for name, (lx, ly, lz) in landmarks_mm.items():
        r2 = (XX - lx) ** 2 + (YY - ly) ** 2 + (ZZ - lz) ** 2
        m = r2 <= (6.5 ** 2)
        hu[m] = 850.0
        structures[name] = StructureMask(name=name, roi_type="ORGAN", mask_zyx=m, alpha_beta_gy=3.0)

    # Known smooth asymmetric analytical dose field peaked at LM_Left_PosX (20 Gy peak, exact spherical shells)
    lx0, ly0, lz0 = landmarks_mm["LM_Left_PosX"]
    dist_peak = np.sqrt((XX - lx0) ** 2 + (YY - ly0) ** 2 + (ZZ - lz0) ** 2)
    dose_arr = (20.0 * np.exp(-((dist_peak / 14.0) ** 2))).astype(np.float32)

    ct = CTVolume(
        hu_zyx=hu,
        origin_mm=(x0, y0, z0),
        spacing_mm=(dx, dy, dz),
        frame_of_reference_uid="1.2.826.0.1.3680043.10.511.99.2026",
        patient_id="SYNTH_ASYM_LANDMARK_QA",
    )
    dose = DoseGrid(
        dose_gy_zyx=dose_arr,
        origin_mm=(x0, y0, z0),
        spacing_mm=(dx, dy, dz),
        label="ASYM_ANALYTICAL_REF",
        dose_quantity="Dm,m",
        frame_of_reference_uid=ct.frame_of_reference_uid,
    )
    dwells = [
        DwellPosition(1, 0, landmarks_mm["LM_Left_PosX"], (0.0, 0.0, 1.0), 100.0, 0.0, True),
        DwellPosition(1, 1, landmarks_mm["LM_Post_PosY"], (0.0, 1.0, 0.0), 120.0, 25.0, True),
        DwellPosition(1, 2, landmarks_mm["LM_Sup_PosZ"], (1.0, 0.0, 0.0), 80.0, 50.0, False),
    ]
    plan = BrachyPlan(
        plan_label="ASYM_QA_PLAN",
        modality="LDR",
        source_model_id="I125_OncoSeed6711",
        isotope="I-125",
        air_kerma_strength_u=0.58,
        prescription_dose_gy=10.0,
        number_of_fractions=1,
        channels=[CatheterChannel(1, 120.0, 0.0, dwells, 0.0, 0.0)],
    )
    return ct, structures, plan, dose, landmarks_mm
