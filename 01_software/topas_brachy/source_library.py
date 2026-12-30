"""Source & applicator catalog loader and physics-aware CPE regime advisor.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


def _resolve_default_lib_root() -> Path:
    """Resolve `02_source_applicator_lib` cleanly across editable and installed packages."""
    env_override = os.environ.get("TOPAS_BRACHY_LIB_ROOT")
    if env_override:
        p = Path(env_override)
        if (p / "sources" / "source_catalog.json").exists():
            return p
    candidates = [
        Path(__file__).resolve().parents[2] / "02_source_applicator_lib",
        Path(__file__).resolve().parent / "data" / "02_source_applicator_lib",
        Path.cwd() / "02_source_applicator_lib",
        Path.cwd().parent / "02_source_applicator_lib",
    ]
    for cand in candidates:
        if (cand / "sources" / "source_catalog.json").exists():
            return cand
    return candidates[0]


LIB_ROOT = _resolve_default_lib_root()


@dataclass(frozen=True)
class PhysicsRegimeAdvice:
    """Physics-aware recommendation on TLE vs full secondary-electron Analog transport."""

    source_model_id: str
    isotope: str
    mean_photon_energy_keV: float
    cpe_buildup_radius_mm: float
    tle_safe_beyond_mm: float
    recommended_engine_mode: str
    warning_message: str


class SourceApplicatorLibrary:
    """Manages verified public OpenTOPAS brachytherapy sources, applicators, and Muen tables."""

    def __init__(self, lib_root: Path | None = None) -> None:
        self.lib_root = Path(lib_root) if lib_root is not None else _resolve_default_lib_root()
        catalog_path = self.lib_root / "sources" / "source_catalog.json"
        if not catalog_path.exists():
            raise FileNotFoundError(
                f"Source catalog not found: {catalog_path} "
                "(set TOPAS_BRACHY_LIB_ROOT if installed outside repository tree)"
            )
        self._catalog: Dict[str, Any] = json.loads(catalog_path.read_text(encoding="utf-8"))

    @property
    def sources(self) -> Dict[str, Dict[str, Any]]:
        return self._catalog["sources"]

    @property
    def applicators(self) -> Dict[str, Dict[str, Any]]:
        return self._catalog["applicators"]

    def list_source_ids(self) -> List[str]:
        return list(self.sources.keys())

    def list_applicator_ids(self) -> List[str]:
        return list(self.applicators.keys())

    def resolve_source_id(self, candidate: str) -> str:
        """Resolve an exact or 16-char DICOM-SH truncated source_id against the catalog."""
        if candidate in self.sources:
            return candidate
        matches = [sid for sid in self.sources if sid.startswith(candidate)]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(f"Unknown source_id '{candidate}'. Available: {self.list_source_ids()}")

    def get_source_info(self, source_id: str) -> Dict[str, Any]:
        sid = self.resolve_source_id(source_id)
        return self.sources[sid]

    def get_applicator_info(self, applicator_id: str) -> Dict[str, Any]:
        if applicator_id not in self.applicators:
            raise KeyError(f"Unknown applicator_id '{applicator_id}'. Available: {self.list_applicator_ids()}")
        return self.applicators[applicator_id]

    def get_source_pcf_path(self, source_id: str) -> Path:
        path = self.lib_root / self.get_source_info(source_id)["pcf_file"]
        if not path.exists():
            raise FileNotFoundError(f"Source PCF missing: {path}")
        return path

    def get_applicator_pcf_path(self, applicator_id: str) -> Path:
        path = self.lib_root / self.get_applicator_info(applicator_id)["pcf_file"]
        if not path.exists():
            raise FileNotFoundError(f"Applicator PCF missing: {path}")
        return path

    def get_materials_pcf_path(self) -> Path:
        path = self.lib_root / "materials" / "TG186_Materials.txt"
        if not path.exists():
            raise FileNotFoundError(f"Materials PCF missing: {path}")
        return path

    def get_muen_path(self, mode: str = "medium") -> Path:
        mapping = {
            "medium": "Muen.dat",
            "water": "Muen_water_allZ.dat",
            "dryair": "Muen_dryair_allZ.dat",
        }
        if mode not in mapping:
            raise ValueError(f"Unknown Muen mode '{mode}'. Choose from {list(mapping)}")
        path = self.lib_root / "data" / mapping[mode]
        if not path.exists():
            raise FileNotFoundError(f"Muen table missing: {path}")
        return path

    def advise_physics_regime(
        self,
        source_id: str,
        min_clinical_distance_mm: float = 5.0,
        has_high_z_shield: bool = True,
    ) -> PhysicsRegimeAdvice:
        """Advise whether Dual-TLE is accurate or full electron transport (Analog) is needed.

        Grounded in AAPM/ESTRO HEBD Report 229 and Safigholi et al. (Med. Phys. 2023).
        """
        if min_clinical_distance_mm < 0.0:
            raise ValueError(f"min_clinical_distance_mm must be >= 0, got {min_clinical_distance_mm}")

        sid = self.resolve_source_id(source_id)
        info = self.get_source_info(sid)
        iso = str(info["isotope"])
        e_mean = float(info["mean_photon_energy_keV"])
        cpe_r = float(info["cpe_buildup_radius_mm"])

        if iso == "Co-60":
            warn = (
                f"Co-60 (E_mean={e_mean:.1f} keV, CSDA e- range ~{cpe_r:.1f} mm): "
                "TLE collisional kerma breaks down for r < 6 mm and near high-Z/air/bone interfaces "
                "(~1.0-1.3% DRC underestimation at r=1 cm). Use full Analog electron transport "
                "(g4em-penelope, CutForElectron <= 0.05 mm) for interfacial or near-source accuracy; "
                "use Dual-TLE only for rapid far-field (r >= 10 mm) screening."
            )
            mode = "analog" if (min_clinical_distance_mm < 8.0 or has_high_z_shield) else "dual_tle"
            return PhysicsRegimeAdvice(sid, iso, e_mean, cpe_r, 8.0, mode, warn)
        if iso == "Yb-169":
            warn = (
                f"Yb-169 (E_mean={e_mean:.1f} keV, CSDA e- range ~{cpe_r:.2f} mm): "
                "Dual-TLE agrees with full electron transport within <=0.2% beyond 1 mm. "
                "Ensure delta = 10 keV photon cutoff is active for S_K calibration (avoids 2.8% L-X-ray bias)."
            )
            return PhysicsRegimeAdvice(sid, iso, e_mean, cpe_r, 1.0, "dual_tle", warn)
        if iso == "Ir-192":
            warn = (
                f"Ir-192 (E_mean={e_mean:.1f} keV, CSDA e- range ~{cpe_r:.1f} mm): "
                "Dual-TLE is accurate within ~0.2-0.5% beyond 2 mm in water/tissue; "
                "verify with Analog electron transport if evaluating sub-2 mm mucosal dose adjacent to tungsten shielding."
            )
            mode = "analog" if (min_clinical_distance_mm < 2.0 and has_high_z_shield) else "dual_tle"
            return PhysicsRegimeAdvice(sid, iso, e_mean, cpe_r, 2.0, mode, warn)
        if iso in ("I-125", "Pd-103", "Cs-131"):
            warn = (
                f"{iso} LDR (E_mean={e_mean:.1f} keV, CSDA e- range <0.05 mm): "
                "Dual-TLE is accurate across clinical distances; apply delta = 5 keV cutoff for S_K."
            )
            return PhysicsRegimeAdvice(sid, iso, e_mean, cpe_r, 0.5, "dual_tle", warn)

        # Conservative fail-closed default for any unprofiled radionuclide
        warn = (
            f"Unprofiled isotope '{iso}' (E_mean={e_mean:.1f} keV): "
            "Verify CPE buildup radius with full Analog electron transport before relying on TLE."
        )
        return PhysicsRegimeAdvice(sid, iso, e_mean, cpe_r, max(2.0 * cpe_r, 5.0), "analog", warn)
