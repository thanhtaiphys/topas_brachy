# `topas_brachy v2.0.0`

### A DICOM-Integrated Graphical Monte Carlo Workstation for Model-Based HDR and LDR Brachytherapy Dosimetry Using OpenTOPAS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10--3.13-0072B2.svg)](01_software/pyproject.toml)
[![PySide6 + VTK 3D](https://img.shields.io/badge/GUI-PySide6%20Qt6%20%2B%20VTK%203D-009E73.svg)](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md)
[![Research Use Only](https://img.shields.io/badge/Scope-Non--Clinical%20Research%20%26%20Education-D55E00.svg)](DISCLAIMER.md)

**Author:** [Thanh Tai Duong, PhD](https://thanhtaiduong.com) (`dttai@ntt.edu.vn`, Website: https://thanhtaiduong.com, Department of Medical Physics, Faculty of Medicine, Nguyen Tat Thanh University, Ho Chi Minh City, Viet Nam).

![topas_brachy v2.0 graphical workstation showing synchronized 2x2 DICOM LPS MPR, VTK 3D applicator and isodose surfaces, contextual inspector, and GEC-ESTRO DVH/EQD2 table](docs/topas_brachy_v2_0_workstation.png)

---

## Overview

`topas_brachy v2.0.0` is an open-source, DICOM-integrated graphical Monte Carlo research workstation (**PySide6/Qt6 + VTK/PyVistaQt 3D**) and scriptable command-line interface (**CLI**) built on a single shared Python computational core for **OpenTOPAS** (`Geant4 11.1.3`). It supports both **high-dose-rate (HDR)** and **permanent multi-seed low-dose-rate (LDR)** model-based brachytherapy dosimetry beyond the AAPM TG-43 formalism (AAPM TG-186).

### Key Capabilities
- **Unified GUI & CLI Architecture (`01_software/`):** Dockable 2 × 2 synchronized DICOM LPS multiplanar reconstruction (MPR) + interactive VTK/PyVistaQt 3D viewport (dark navy/cyan default & WCAG 2.1 AA light theme; graceful 2D fallback when OpenGL/VTK is unavailable), strict `FrameOfReferenceUID` mismatch guards, nearest-neighbor (`order = 0`) NaN-safe truncated-organ DVH coverage (`Cov%`), non-blocking background OpenTOPAS execution with live telemetry, cancel/checkpoint/resume, and automatic stale-result invalidation.
- **Interactive 3D & 4D Visualization:** Verified anatomy surfaces, OpenTOPAS-matched applicator and tungsten shield orientations, permanent LDR seed capsules with exact 0.02 mm 3D surface-clearance checking, decoupled display-only 50%–200% isodose surfaces, clipping planes, bidirectional 3D–MPR crosshair sync, and 4D HDR source entry/dwell/transit/exit animation.
- **Paired Dual-TLE Large-Cavity Scoring & CPE Advisor:** Simultaneous shared-track collision-kerma estimation of $D_{m,m}$ and large-cavity $D_{w,m}^{\mathrm{LC}}$ using densified NIST XCOM tables (preserving the Argon K-edge at 3.2029 keV), paired with coupled photon–electron transport for charged-particle equilibrium (CPE) checks near $^{60}\mathrm{Co}$ sources and high-$Z$ shields.
- **Public Peer-Reviewed Source & Applicator Library (`02_source_applicator_lib/`):** 29 AAPM TG-186 / ICRU Report 46 media, 6 HDR sources ($^{192}\mathrm{Ir}$ TG-186, GammaMed Plus, VariSource VS2000; $^{60}\mathrm{Co}$ Co0.A86, GK60M21; $^{169}\mathrm{Yb}$ Model 4140), 2 permanent LDR seeds ($^{125}\mathrm{I}$ OncoSeed 6711, $^{103}\mathrm{Pd}$ TheraSeed 200) with simultaneous multi-seed interseed attenuation (ISA-ON), and 3 public gynecologic applicators — zero proprietary vendor blueprints.
- **Adaptive 3D Brachy-MAR, 3D Gamma & Radiobiology:** Bone- and air-preserving 3D proximity metallic artifact reduction for synthetic/benchmark CT streaks, convex-hull 3D Gamma evaluation, GEC-ESTRO / ICRU-89 HDR EQD2, and Dale (1985) / AAPM TG-137 permanent LDR BED/EQD2.

---

## Quick Start

```bash
# 1. Clone, create virtual environment, and install (GUI + 3D + dev tests)
git clone https://github.com/thanhtaiphys/topas_brachy.git
cd topas_brachy
python -m venv .venv
pip install -e "01_software[all,dev]"

# 2. Run the full 60-test verification suite (zero warnings)
pytest 01_software/tests -v -W error

# 3. Launch the graphical workstation (try 'Demo: HDR' or 'Demo: LDR')
python -m topas_brachy gui

# 4. Or use the shared headless CLI
python -m topas_brachy catalog --verbose
python -m topas_brachy advise Co60_BEBIG_Co0A86 --min-dist-mm 4.0
```

- **Full Step-by-Step Illustrated User Guide (English):** [docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md) | [PDF Version](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.pdf)
- **Installation & Reproducibility Reference:** [INSTALL_AND_RUN.md](INSTALL_AND_RUN.md)

---

## Verification & Multi-Code Benchmark Highlights

| Verification Domain | Summary Result (Verified on OpenTOPAS v4.0.0 / Geant4 11.1.3) |
|---|---|
| **Workstation & 3D Registration** | `60/60` pytest PASS (0 warnings); `0.0000 mm` asymmetric 3D landmark error; `0.000%` GUI-vs-CLI MC target $D_{90}$ parity (HDR & 27-seed LDR); p95 UI tick `75.9–76.2 ms` |
| **Six-Source HDR TG-43U1** | $\Lambda$ within `0.10%–0.92%` of CLRP; $g_L(r)$ max $|\Delta| \le 0.74\%$; $F(r,\theta)$ ($20^\circ$–$160^\circ$) max $|\Delta| \le 1.21\%$ |
| **Paired Dual-TLE & Finite Cavities** | Cortical-bone $D_{m,m}/D_{w,m}$ ratio FOM gain `13×–160×` over equal-cost unpaired runs (`+2.41%` time overhead); coupled `0.1–10.0 mm` water cavities bridge Bragg–Gray to TG-186 large-cavity limits |
| **Matched-Physics CPE** | Confirms $^{60}\mathrm{Co}$ near-field buildup (`+7.5%–7.9%` at `3 mm`) and high-$Z$ interface perturbations under matched `g4em-penelope` and `g4em-livermore` |
| **WG-DCAB Cervical HDR Models A & B** | Target $D_{90}$ within `+0.82%` (Model A) and `+0.30%` (Model B) vs. MCNP6; local `3%/2 mm` Gamma `99.52%` / `99.58%` (global `2%/2 mm`: `99.97%`) |
| **WG-DCAB 58-Seed $^{125}\mathrm{I}$ Prostate LDR** | Global `3%/2 mm` Gamma (`144 Gy`, `eb_gui` ref) `99.82%–99.99%` across TC3–TC6; decoupled grid matrix isolates spacing, sub-voxel phase, and trilinear boundary bleeding |

Summary JSON datasets from the verification suite are archived in [`validation_summaries/`](validation_summaries/). Public CC-BY-4.0 benchmark datasets (Peppa et al., 2026: `doi:10.5281/zenodo.15720996`; Akbari et al., 2026: `doi:10.5281/zenodo.15282647`) are not redistributed in Git and can be fetched reproducibly using [`05_open_source_test_cases/`](05_open_source_test_cases/).

---

## Repository Layout

```text
topas_brachy/
├── 01_software/                # Python package (topas-brachy v2.0.0), PySide6 + VTK 3D GUI, CLI & 60 pytest tests
├── 02_source_applicator_lib/   # 29 TG-186/ICRU-46 media, 6 HDR + 2 LDR sources, 3 GYN applicators, Muen tables
├── 05_open_source_test_cases/  # Reproducible download scripts & manifest for public CC-BY-4.0 benchmarks
├── docs/                       # Illustrated English User Guide (Markdown + PDF + annotated screenshots)
├── validation_summaries/       # Scrubbed JSON summaries of GUI/3D and Monte Carlo verification campaigns
├── .github/workflows/ci.yml    # Automated headless Qt6 pytest CI across Python 3.10–3.13
├── CITATION.cff                # Structured academic citation metadata
├── DISCLAIMER.md               # Non-clinical research & educational scope notice
├── INSTALL_AND_RUN.md          # Installation, demos, CLI & OpenTOPAS environment setup
├── LICENSE                     # Verbatim MIT License
├── THIRD_PARTY_NOTICES.md      # OpenTOPAS MIT, NIST XCOM, NNDC, CLRP & CC-BY-4.0 attributions
└── requirements_lock.txt       # 47 pinned runtime, GUI, 3D & test dependencies
```

---

## Non-Clinical Research and Governance Notice

- **Non-Clinical Research & Education Only:** `topas_brachy` is intended strictly for computational medical physics research and education under the [MIT License](LICENSE). See [DISCLAIMER.md](DISCLAIMER.md). Physical phantom dosimetry and institutional commissioning are mandatory prior to any clinical use.
- **Zero-PHI Policy:** Never commit clinical patient DICOMs or protected health information (PHI) to this repository. All bundled examples use exclusively synthetic phantoms or public anonymized CC-BY-4.0 benchmark datasets.
- **Acknowledgements:** The author acknowledges Nguyen Tat Thanh University, Ho Chi Minh City, Vietnam for supporting this study. During software engineering and documentation refinement, the author used large-language-model and coding assistance (Google Antigravity environment powered by Google Gemini models); all code, simulations, tests, and documentation were critically reviewed and independently verified by the author.
