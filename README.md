# `topas_brachy v2.0.1`

### A DICOM-Integrated Graphical Monte Carlo Workstation for Model-Based HDR and LDR Brachytherapy Dosimetry Using OpenTOPAS

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10--3.13-0072B2.svg)](01_software/pyproject.toml)
[![PySide6 + VTK 3D](https://img.shields.io/badge/GUI-PySide6%20Qt6%20%2B%20VTK%203D-009E73.svg)](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md)
[![Research Use Only](https://img.shields.io/badge/Scope-Non--Clinical%20Research%20%26%20Education-D55E00.svg)](DISCLAIMER.md)

**Author:** [Thanh Tai Duong, PhD](https://thanhtaiduong.com) (`dttai@ntt.edu.vn`, Website: https://thanhtaiduong.com, Department of Medical Physics, Faculty of Medicine, Nguyen Tat Thanh University, Ho Chi Minh City, Viet Nam).

![topas_brachy v2.0 graphical workstation showing synchronized 2x2 DICOM LPS MPR, VTK 3D applicator and isodose surfaces, contextual inspector, and GEC-ESTRO DVH/EQD2 table](docs/topas_brachy_v2_0_workstation.png)

---

## Live 4D GUI Workflow Step-by-Step Video Tutorial

Watch the complete **5 min 02 sec narrated step-by-step live walkthrough** recorded directly from the running `topas_brachy v2.0.0` PySide6 + VTK 3D/4D workstation (Zero-PHI `Demo: HDR` and 27-seed `Demo: LDR` with verified OpenTOPAS MBDCA outputs):

[![Live 4D GUI Workflow Preview — Click to Watch/Download Full 1080p Narrated Tutorial](docs/media/topas_brachy_4D_workflow_preview.gif)](https://github.com/thanhtaiphys/topas_brachy/releases/download/v2.0.0/topas_brachy_v2_0_4D_GUI_workflow_tutorial_1080p.mp4)

- **Full HD 1080p MP4 (30 fps, English Narration + Captions, 46.5 MB):** [Download / Watch 1080p Master (GitHub Release `v2.0.0`)](https://github.com/thanhtaiphys/topas_brachy/releases/download/v2.0.0/topas_brachy_v2_0_4D_GUI_workflow_tutorial_1080p.mp4)
- **Compact 720p MP4 (Bundled in Repo, 23.4 MB):** [`docs/media/topas_brachy_v2_0_4D_GUI_workflow_tutorial_720p.mp4`](docs/media/topas_brachy_v2_0_4D_GUI_workflow_tutorial_720p.mp4)
- **English Subtitles / Chapters (`.srt`):** [`docs/media/topas_brachy_v2_0_4D_GUI_workflow_tutorial.srt`](docs/media/topas_brachy_v2_0_4D_GUI_workflow_tutorial.srt) · **1080p Poster:** [`docs/media/topas_brachy_4D_tutorial_poster.png`](docs/media/topas_brachy_4D_tutorial_poster.png)

<details>
<summary><strong>Video Chapter Index (14 Steps, 00:00 – 05:02)</strong></summary>

| Timestamp | Workflow Stage | Step Demonstrated Live |
|---|---|---|
| `00:00` | Intro | `topas_brachy v2.0.0` overview, MIT license & Zero-PHI research notice |
| `00:15` | Step 1 / 7 | Launch & 7-zone workspace tour (`Demo: HDR` auto-loaded) |
| `00:36` | Step 2 / 7 | Tab 1 (`1. CT/MAR`): 4 Window/Level presets & live Adaptive 3D Brachy-MAR (176 streak voxels repaired) |
| `00:57` | Step 3 / 7 | Tab 2 (`2. Plan`): `Ir192_TG186` (`40,700 U`), CPE Advisor & 2-way Dwell–MPR–3D crosshair sync |
| `01:16` | Step 3 · Live 4D | Live 4D HDR playback (`Play 4D` + `[+]` Maximize 3D: `TRANSIT_IN`, 7 `DWELL`s, 6 `TRANSIT_STEP`s & `TRANSIT_OUT`; position-only on static dose) |
| `01:38` | Step 4 / 7 | Tab 3 (`3. Engine`): Dual-TLE (`Dm,m` + `Dw,m`), Voxelized CT, Advanced Settings (`g4em-penelope`, checkpoint) & auto-compiled 7-dwell static reference PCF |
| `02:00` | Step 4 · Telemetry | Authentic WSL2 MC stages (`S_K Calibration` → `Running OpenTOPAS` → `Completed` in `15.3 s` MC, `omitted_hits=0`), green `MBDCA CURRENT` & amber `STALE` guard |
| `02:24` | Step 5 / 7 | Tab 4 (`4. Bio`): GEC-ESTRO composite EBRT + HDR EQD2 (`Rectum D2cc` `10.06 -> 0.79 Gy`, `-92.1%`; `HR-CTV EQD2 = 81.37 Gy`) |
| `02:52` | Step 5 · 1D Profile | Off-axis (`X = +20 mm`) unsmoothed Ant–Post `Y` dose profile showing `~92–93%` local attenuation behind the 180° tungsten shield |
| `03:13` | Step 6 / 7 | Tab 5 (`5. Compare/3D`): `TG-43` → `MBDCA Dm,m` → `Dose Diff %`, expected `17.71%` 3D Gamma vs. TG-43 & Posterior Rectum probe (`9.33` vs. `0.71 Gy`) |
| `03:45` | Step 6 · 3D Clip | Interactive 3D isodose shells (`50%–200%`) & live `Clip Z (Axial)` plane sweep with smooth 3D orbit |
| `03:58` | Step 7 · LDR 27-Seed | `Demo: LDR`: 27 oriented `I-125` seeds (`ISA-ON`, Tab 2 `Min Surface Gap = 5.45 mm`), Tab 4 Dale (1985) & `~seed_core`, MBDCA (`16.2 s`, `Target D90` `74.82 -> 66.64 Gy`) & Bladder `100% [TRUNC]` guard |
| `04:29` | Step 7 · Export | Live WCAG 2.1 AA Light/Dark theme toggle, one-click `Export` (3-file Zero-PHI dossier: `RTDOSE`, `DVH CSV`, `PDF`) & `Export High-Res 3D PNG` on Tab 5 |
| `04:49` | Get Started | Quick-start install commands (with `.venv` activation), 60-test pytest verification & User Guide links |

</details>

---

## Overview

`topas_brachy v2.0.1` is an open-source, DICOM-integrated graphical Monte Carlo research workstation (**PySide6/Qt6 + VTK/PyVistaQt 3D**) and scriptable command-line interface (**CLI**) built on a single shared Python computational core for **OpenTOPAS** (`Geant4 11.1.3`). It supports both **high-dose-rate (HDR)** and **permanent multi-seed low-dose-rate (LDR)** model-based brachytherapy dosimetry beyond the AAPM TG-43 formalism (AAPM TG-186).

### Key Capabilities
- **Unified GUI & CLI Architecture (`01_software/`):** Dockable 2 × 2 synchronized DICOM LPS multiplanar reconstruction (MPR) + interactive VTK/PyVistaQt 3D viewport (dark navy/cyan default & high-contrast light UI palette meeting WCAG 2.1 AA for UI text and controls; graceful 2D fallback when OpenGL/VTK is unavailable), strict `FrameOfReferenceUID` mismatch guards, nearest-neighbor (`order = 0`) NaN-safe truncated-organ DVH coverage (`Cov%`), non-blocking background OpenTOPAS execution with live telemetry, cancel/checkpoint/resume, and automatic stale-result invalidation.
- **Interactive 3D & 4D Visualization:** Verified anatomy surfaces, OpenTOPAS-matched applicator and tungsten shield orientations, permanent LDR seed capsules with exact 0.02 mm 3D surface-clearance checking, decoupled display-only 50%–200% isodose surfaces, clipping planes, bidirectional 3D–MPR crosshair sync, and 4D HDR source entry/dwell/transit/exit animation.
- **Paired Dual-TLE Large-Cavity Scoring & CPE Advisor:** Simultaneous shared-track collision-kerma estimation of $D_{m,m}$ and large-cavity $D_{w,m}^{\mathrm{LC}}$ using densified NIST XCOM tables (preserving the Argon K-edge at 3.2029 keV), paired with coupled photon–electron transport for charged-particle equilibrium (CPE) checks near $^{60}\mathrm{Co}$ sources and high-$Z$ shields.
- **Public Peer-Reviewed Source & Applicator Library (`02_source_applicator_lib/`):** 29 AAPM TG-186 / ICRU Report 46 media, 6 HDR sources ($^{192}\mathrm{Ir}$ TG-186, GammaMed Plus, VariSource VS2000; $^{60}\mathrm{Co}$ Co0.A86, GK60M21; $^{169}\mathrm{Yb}$ Model 4140), 2 permanent LDR seeds ($^{125}\mathrm{I}$ OncoSeed 6711, $^{103}\mathrm{Pd}$ TheraSeed 200) with simultaneous multi-seed interseed attenuation (ISA-ON), and 3 public gynecologic applicators — zero proprietary vendor blueprints.
- **Adaptive 3D Brachy-MAR, 3D Gamma & Radiobiology:** Bone- and air-preserving 3D proximity metallic artifact reduction for synthetic/benchmark CT streaks, convex-hull 3D Gamma evaluation, GEC-ESTRO / ICRU-89 HDR EQD2, and Dale (1985) / AAPM TG-137 permanent LDR BED/EQD2.

---

## Quick Start

```bash
# 1. Clone, create & activate virtual environment, and install (GUI + 3D + dev tests)
git clone https://github.com/thanhtaiphys/topas_brachy.git
cd topas_brachy
python -m venv .venv
# Activate: .\.venv\Scripts\Activate.ps1 (Windows PowerShell) or source .venv/bin/activate (Linux/macOS)
pip install -e "01_software[all,dev]"

# 2. Run the full 69-test verification suite (zero warnings)
pytest 01_software/tests -v -W error

# 3. Launch the graphical workstation (try 'Demo: HDR' or 'Demo: LDR')
python -m topas_brachy gui

# 4. Or use the shared headless CLI
python -m topas_brachy catalog --verbose
python -m topas_brachy advise Co60_BEBIG_Co0A86 --min-dist-mm 4.0
```

- **Full Step-by-Step Illustrated User Guide (English):** [docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md) | [PDF Version](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.pdf)
- **Live 4D GUI Workflow Video Tutorial (Narrated MP4 + Subtitles):** [Watch 1080p MP4 (Release `v2.0.0`)](https://github.com/thanhtaiphys/topas_brachy/releases/download/v2.0.0/topas_brachy_v2_0_4D_GUI_workflow_tutorial_1080p.mp4) | [Compact 720p MP4](docs/media/topas_brachy_v2_0_4D_GUI_workflow_tutorial_720p.mp4) | [English `.srt`](docs/media/topas_brachy_v2_0_4D_GUI_workflow_tutorial.srt)
- **Installation & Reproducibility Reference:** [INSTALL_AND_RUN.md](INSTALL_AND_RUN.md)

---

## Verification & Multi-Code Benchmark Highlights

| Verification Domain | Summary Result (Verified on OpenTOPAS v4.0.0 / Geant4 11.1.3) |
|---|---|
| **Workstation & 3D Registration** | `69/69` pytest PASS (0 warnings); `0.0000 mm` asymmetric 3D landmark error; `0.000%` GUI-vs-CLI MC target $D_{90}$ parity (HDR & 27-seed LDR); p95 UI tick `75.9–76.2 ms` (max `198.4 ms`) |
| **Six-Source HDR TG-43U1** | $\Lambda$ within `0.10%–0.92%` of CLRP; $g_L(r)$ max $|\Delta| \le 0.74\%$; $F(r,\theta)$ max $|\Delta| \le 1.21\%$ ($20^\circ$–$160^\circ$) and $\le 3.08\%$ ($10^\circ$–$170^\circ$) |
| **Paired Dual-TLE & Finite Cavities** | Cortical-bone $D_{m,m}/D_{w,m}^{\mathrm{LC}}$ ratio FOM gain `10.8×–147.1×` (independent-quadrature unpaired baseline; `196×–27,672×` in soft tissue/PMMA; `+2.41%` time overhead); coupled `0.1–10.0 mm` water cavities at `10 mm` demonstrate transition from small-cavity toward intermediate/large-cavity behavior (still below asymptotic large-cavity limit at `10 mm`) |
| **Matched-Physics CPE** | Confirms $^{60}\mathrm{Co}$ near-field buildup (`+7.5%–7.9%` at `3 mm`) under matched `g4em-penelope` and `g4em-livermore` (radial), and high-$Z$ interface perturbations (`+9.3%` bone, `+61.3%` / `-20.6%` Densimet) under matched `g4em-penelope` |
| **WG-DCAB Cervical HDR Models A & B** | Target $D_{90}$ within `+0.82%` (Model A) and `+0.30%` (Model B) vs. MCNP6; local `3%/2 mm` Gamma `99.52%` / `99.58%` (global `2%/2 mm`: `99.97%`) |
| **WG-DCAB 58-Seed $^{125}\mathrm{I}$ Prostate LDR** | Global `3%/2 mm` Gamma (`144 Gy`, `eb_gui` ref) `99.82%–99.99%` across TC3–TC6; decoupled grid matrix isolates spacing, sub-voxel phase, and trilinear boundary bleeding |

Summary JSON datasets from the verification suite — including the exact R4 statistical single-source-of-truth summary ([`validation_summaries/r4_verified_stats_ssot.json`](validation_summaries/r4_verified_stats_ssot.json)) — are archived in [`validation_summaries/`](validation_summaries/). Public CC-BY-4.0 benchmark datasets (Peppa et al., 2026: `doi:10.5281/zenodo.15720996`; Akbari et al., 2026: `doi:10.5281/zenodo.15282647`) are not redistributed in Git and can be fetched reproducibly using [`05_open_source_test_cases/`](05_open_source_test_cases/).

---

## Repository Layout

```text
topas_brachy/
├── 01_software/                # Python package (topas-brachy v2.0.1), PySide6 + VTK 3D GUI, CLI & 69 pytest tests
├── 02_source_applicator_lib/   # 29 TG-186/ICRU-46 media, 6 HDR + 2 LDR sources, 3 GYN applicators, Muen tables
├── 05_open_source_test_cases/  # Reproducible download scripts & manifest for public CC-BY-4.0 benchmarks
├── docs/                       # Illustrated English User Guide (Markdown + PDF + screenshots) & Live 4D GUI Tutorial Video (media/)
├── validation_summaries/       # Scrubbed JSON summaries of GUI/3D and Monte Carlo verification campaigns
├── .github/workflows/ci.yml    # Automated headless Qt6 pytest CI across Python 3.10–3.13
├── CITATION.cff                # Structured academic citation metadata
├── DISCLAIMER.md               # Non-clinical research & educational scope notice
├── INSTALL_AND_RUN.md          # Installation, demos, CLI & OpenTOPAS environment setup
├── LICENSE                     # Verbatim MIT License
├── THIRD_PARTY_NOTICES.md      # OpenTOPAS MIT, NIST XCOM, NNDC, CLRP & CC-BY-4.0 attributions
└── requirements_lock.txt       # 47 pinned runtime, GUI, 3D & test dependencies (Python 3.13 reference lock; use `pip install -e "01_software[all,dev]"` on Python 3.10–3.12)
```

---

## Non-Clinical Research and Governance Notice

- **Non-Clinical Research & Education Only:** `topas_brachy` is intended strictly for computational medical physics research and education under the [MIT License](LICENSE). See [DISCLAIMER.md](DISCLAIMER.md). Physical phantom dosimetry and institutional commissioning are mandatory prior to any clinical use.
- **Zero-PHI Policy:** Never commit clinical patient DICOMs or protected health information (PHI) to this repository. All bundled examples use exclusively synthetic phantoms or public anonymized CC-BY-4.0 benchmark datasets.
- **Acknowledgements:** The author acknowledges Nguyen Tat Thanh University, Ho Chi Minh City, Vietnam for supporting this study. During software engineering and documentation refinement, the author used large-language-model and coding assistance (Google Antigravity environment powered by Google Gemini models); all code, simulations, tests, and documentation were critically reviewed and independently verified by the author.
