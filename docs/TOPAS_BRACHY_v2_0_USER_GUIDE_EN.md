# topas_brachy v2.0 User Guide: A Complete Step-by-Step Manual for Beginners

*DICOM-Integrated Graphical Monte Carlo Workstation (PySide6 Qt6 + VTK/PyVistaQt 3D) for Model-Based HDR and Permanent LDR Brachytherapy Dosimetry Using OpenTOPAS*

**Author:** **Thanh Tai Duong, PhD** | **Website:** [https://thanhtaiduong.com](https://thanhtaiduong.com) | **Email:** `dttai@ntt.edu.vn` | **GitHub:** [https://github.com/thanhtaiphys/topas_brachy](https://github.com/thanhtaiphys/topas_brachy)

**Software Version:** `topas_brachy v2.0.0` (MIT License) | **Monte Carlo Backend:** OpenTOPAS v4.0 / Geant4 11.1.3 [MT] | **Target Audience:** Medical physics students, trainees, and first-time Monte Carlo researchers

> **MANDATORY RESEARCH-ONLY & ZERO-PHI SAFETY NOTICE:** topas_brachy v2.0 is open-source computational software designed strictly for medical physics research and education (MIT License). It is NOT cleared by regulatory authorities for clinical treatment planning, patient dose prescription, or clinical decision making. Only anonymized, de-identified, or synthetic DICOM datasets (Zero-PHI) may be loaded into the workstation. All annotated screenshots in this manual were captured live from topas_brachy v2.0 using synthetic Zero-PHI test cases and verified OpenTOPAS simulations.

**How to Use This Guide:** This manual assumes zero prior experience with TOPAS parameter scripting, Geant4 C++ physics lists, or brachytherapy Monte Carlo codes. In **Chapter 1**, you will learn seven core brachytherapy concepts in plain English. In **Chapter 2**, you will install, test, and launch the workstation step by step. In **Chapter 3**, you will tour the seven workspace regions using **Figure 1**. In **Chapter 4**, you will walk sequentially from **Tab 1** through **Tab 5** on the built-in shielded gynecologic HDR case (**Figures 2–7**). In **Chapter 5**, you will run the 27-seed prostate LDR implant with intraprostatic calcifications (**Figure 8**). Finally, **Chapters 6–7** and the **Appendix** provide clean export steps, copy-paste CLI commands, beginner troubleshooting, and a quick reference glossary.


## Chapter 1. Essential Brachytherapy & Monte Carlo Concepts (Plain-English Primer)

Before clicking buttons on the workstation, spending five minutes on seven foundational terms will ensure you understand *why* each control exists and *what* the resulting numbers mean physically.


### 1.1 Why Monte Carlo (MBDCA) Matters Beyond AAPM TG-43

In **brachytherapy**, small radioactive sources are placed directly inside or next to a tumor target (for example, inside a gynecologic vaginal cylinder or implanted permanently into the prostate). Conventional clinical treatment planning systems typically calculate dose using the **AAPM TG-43** formalism. TG-43 assumes the entire patient—bone, rectal air pockets, intraprostatic calcifications, and even heavy tungsten-alloy applicator shields—behaves like an infinite, uniform block of liquid water. While TG-43 is very fast, it can substantially misestimate dose wherever real tissues or metallic shields differ strongly from water.

**Model-Based Dose Calculation Algorithms (MBDCA)**, formalized in **AAPM TG-186**, overcome this limitation by modeling actual tissue atomic compositions, mass densities, and applicator shielding. **Monte Carlo radiation transport** (performed here by **OpenTOPAS / Geant4**) is the gold-standard MBDCA method: the computer simulates hundreds of thousands to tens of millions of individual photons, tracking every photoelectric absorption, Compton scatter, and attenuation event through voxelized CT anatomy and metal shields. Previously, writing OpenTOPAS parameter control files (PCFs) by hand required hundreds of lines of error-prone scripting. **topas_brachy v2.0** automates the entire DICOM-to-OpenTOPAS-to-3D-analysis pipeline inside one unified graphical workstation and matching command-line interface (CLI).


### 1.2 Seven Core Concepts You Will See in the Interface

- **DICOM Study (CT + RTSTRUCT + RTPLAN + RTDOSE):** Standard medical imaging files that work together in the **DICOM LPS** (Left–Posterior–Superior) coordinate system. CT provides 3D anatomy (Hounsfield Units, HU); RTSTRUCT stores contoured Regions of Interest (ROIs), such as tumor targets and Organs at Risk (OARs); RTPLAN defines source positions, orientations, dwell times, and air-kerma strength (`S_K`); and RTDOSE stores 3D dose grids in Gray (Gy). All files in one study share an identical `FrameOfReferenceUID` so overlays align to 0.00 mm.
- **HDR vs. Permanent LDR Brachytherapy:** High-Dose-Rate (**HDR**) uses a single high-activity source (e.g., `¹⁹²Ir` with mean photon energy `~360–380 keV`—`360.6 keV` encapsulated fluence mean in our catalog—or `⁶⁰Co` at `~1.25 MeV`) stepped sequentially through applicator catheters for a few minutes per fraction (`Demo: HDR`). Permanent Low-Dose-Rate (**LDR**) implants dozens of tiny radioactive seeds (e.g., 27 `¹²⁵I` seeds at `~28 keV`, half-life `59.40 days`) permanently inside the prostate (`Demo: LDR`), where dose accumulates continuously until complete radioactive decay (total integrated decay time across all seeds equals `N_seeds · T_1/2 / ln 2`, where `τ = T_1/2 / ln 2` per seed).
- **Dm,m vs. Dw,m (TG-186 Large-Cavity Convention):** `Dm,m` is absorbed dose to the actual local tissue medium transported in the heterogeneous patient. `Dw,m` is dose to a reference water cavity embedded in that same heterogeneous photon fluence field. In `topas_brachy` Dual-TLE mode, `Dw,m` follows the **AAPM TG-186 large-cavity** definition (ratio of mass energy-absorption coefficients `μ_en/ρ`), whereas stock OpenTOPAS `DoseToWater` applies small-cavity Bragg–Gray stopping-power ratios. At the `¹²⁵I` mean photon energy (`28.37 keV`), photoelectric absorption scales steeply with atomic number `Z`, making `Dm,m` approximately **6–7× higher** than `Dw,m` inside cortical bone (`TG186_CorticalBone`, `μ_en/ρ` ratio `6.83×` relative to water at `28.37 keV`) and approximately **10× higher** inside intraprostatic calcification (`TG186_Calcification_ICRU46`, `10.0–10.3×` in Monte Carlo, `μ_en/ρ` ratio `11.10×`).
- **Dual-TLE (~56× Single-Tally Figure-of-Merit Gain) and CPE:** Track-Length Estimation (**TLE**) scores photon collision kerma along every step a photon takes through each voxel instead of waiting for sparse discrete electron collisions. **Dual-TLE** tallies `Dm,m` and `Dw,m` simultaneously on identical photon tracks. In our 10-million-history 8-thread benchmark (`Ir192_TG186` at `r = 2 cm` in water), Dual-TLE ran in `83.25 s` (`0.305%` relative Standard Error of the Mean, **SEM**; `FOM = 1,287.8 s⁻¹`) compared with `75.39 s` (`2.411%` relative SEM; `FOM = 22.8 s⁻¹`) for Analog electron transport—achieving **~56× higher single-tally Figure of Merit** (`FOM = 1 / (σ² · T)`, where `σ` is the dimensionless fractional relative SEM, e.g., `0.00305` for `0.305%`), meaning Analog requires roughly **56× more compute time** to reach the same statistical precision `σ`. TLE relies on **Charged-Particle Equilibrium (CPE)**; very close to high-energy `⁶⁰Co` sources or directly against high-Z tungsten shields (`< 2 mm`), secondary electron disequilibrium occurs, which is why the workstation provides a live **CPE Advisor** and an optional **Coupled Analog** mode.
- **Brachy-MAR (Metal Artifact Reduction):** High-density metallic applicators create bright/dark CT streak artifacts. The built-in **Adaptive 3D Proximity MAR** replaces streak voxels near the applicator while strictly preserving legitimate cortical bone and air cavities (such as rectal gas).
- **Interseed Attenuation (ISA):** In permanent multi-seed LDR implants, photons emitted by one seed can be absorbed by the titanium capsule and metallic internal marker (silver/lead) of neighboring seeds. Enabling **ISA-ON** simulates all seeds simultaneously in one geometry so self-shielding is modeled accurately.
- **DVH & Composite EQD2 (GEC-ESTRO HDR and Dale 1985 LDR):** A cumulative **Dose–Volume Histogram (DVH)** summarizes target coverage (`D90`, `D98`, `V100%`) and OAR hotspots (`D2cc`, `D0.1cc`). **EQD2** converts physical brachytherapy doses (optionally combined with external-beam EBRT) into biologically equivalent 2-Gy-per-fraction doses using GEC-ESTRO/ICRU-89 for HDR and Dale (1985) continuous decaying-dose radiobiology for LDR.


## Chapter 2. System Requirements, Installation & First Launch


### 2.1 Supported Hardware & Software Prerequisites

- **Operating System:** Windows 10 or Windows 11 (64-bit) with PowerShell; Linux and macOS also run the Python/Qt6/VTK workstation natively. On Windows, live OpenTOPAS execution runs cleanly through **WSL2 (Ubuntu 22.04 LTS or newer)**.
- **Recommended Hardware:** Multi-core CPU (4–16 threads; 8+ threads recommended for Monte Carlo), ≥ 8 GB RAM (16 GB+ recommended for fine CT grids), ≥ 5 GB free disk space, and standard OpenGL 3.2+ display support for interactive 3D VTK rendering. If a remote desktop or headless machine lacks OpenGL, the workstation automatically activates **2D Fallback Mode** without crashing.
- **Python Environment:** Python `3.10`–`3.13` (reference release verified on Python `3.13.3` with `47` pinned packages in `requirements_lock.txt`, including `PySide6==6.12.1`, `vtk==9.7.3`, `pyvista==0.49.3`, `pyvistaqt==0.14.2`, `numpy==2.4.3`, `scipy==1.18.1`, `pydicom==3.0.1`, and `matplotlib==3.10.8`).
- **Monte Carlo Engine (Optional for Viewing/TG-43, Required for Live MBDCA Runs):** **OpenTOPAS v4.0** (Geant4 11.1.3 MT) installed in WSL2 Ubuntu (default launcher path `~/shellScripts/topas`). Even without OpenTOPAS installed yet, beginners can explore the entire GUI, load demos or anonymized DICOM sets, run Brachy-MAR, view interactive 3D scenes, compute TG-43 2D baselines, inspect DVH/EQD2 tables, and export ready-to-run OpenTOPAS PCF files for an institutional High-Performance Computing (**HPC**) cluster.


### 2.2 Step-by-Step Installation & Self-Test (Windows PowerShell)

Open **Windows PowerShell**, clone the repository (`git clone https://github.com/thanhtaiphys/topas_brachy.git`) or navigate to your local `topas_brachy` folder (replace `C:\path\to\topas_brachy` with your actual local path), and execute the commands below in order:

*Listing 1. Complete zero-to-verified PowerShell setup sequence (expected output: 'topas_brachy 2.0.0' and '60 passed').*

```powershell
# Step 1: Enter the release directory
Set-Location "C:\path\to\topas_brachy"

# Step 2: Create an isolated Python virtual environment
python -m venv .venv

# Step 3: Install all 47 verified pinned dependencies (Qt6, VTK, PyVistaQt, pydicom, SciPy)
& ".\.venv\Scripts\python.exe" -m pip install -r requirements_lock.txt

# Step 4: Install topas_brachy v2.0 in editable mode
& ".\.venv\Scripts\python.exe" -m pip install -e 01_software --no-deps

# Step 5: Verify installation and run the 60-test automated Quality Assurance (QA) suite
& ".\.venv\Scripts\python.exe" -m topas_brachy --version
& ".\.venv\Scripts\python.exe" -m pytest -q -W error "01_software\tests"

# Step 6 (Optional): Check that OpenTOPAS is reachable inside WSL2 Ubuntu
wsl bash -lc "ls -l ~/shellScripts/topas"
```


### 2.3 Launching the Graphical Workstation

*Listing 2. Command to start the PySide6 Qt6 + VTK/PyVistaQt 3D graphical workstation.*

```powershell
Set-Location "C:\path\to\topas_brachy"
& ".\.venv\Scripts\python.exe" -m topas_brachy gui
```

> **WHAT HAPPENS AT STARTUP (AND 2D FALLBACK MODE):** When you run `python -m topas_brachy gui`, the workstation opens in the default Dark Navy / Cyan theme and automatically pre-loads the built-in **Demo: HDR** synthetic case so you can begin exploring immediately—you do not need external DICOM files to start learning. Verify the bottom-left status bar: on 3D-capable systems it reads `Ready | 3D Backend: VTK 9.7.3 | Non-clinical research & educational software only (Zero-PHI)`. If OpenGL/VTK is absent, the status bar reads `Ready | 3D Backend: 2D Fallback` and the bottom-right pane displays `3D Visualization Unavailable on This Environment — 2D MPR Mode Active`; all 2D MPR, MAR, Monte Carlo, DVH, and export features remain fully operational.


## Chapter 3. Guided Tour of the Workstation Interface (7 Major Zones)

The `topas_brachy v2.0` interface is organized like a modern radiotherapy research workstation so your eyes move naturally from **data selection (left)** to **2D/3D visual inspection (center)**, **sequential configuration (right)**, and **quantitative analysis (bottom)**. Study the seven numbered zones in **Figure 1** before starting the hands-on walkthrough.

![guide_en_01_workspace_overview.png](screenshots_en/guide_en_01_workspace_overview.png)

**Figure 1.** Anatomy of the `topas_brachy v2.0` graphical workstation after completing OpenTOPAS MBDCA `Dm,m` transport on `Demo: HDR`, highlighting all seven primary workspace zones (callouts **(1)**–**(7)**).

- **(1) Primary Command Toolbar (Top):** Provides single-click buttons for DICOM import (`CT`, `RTSTRUCT`, `RTPLAN`), built-in demos (`Demo: HDR`, `Demo: LDR`), four interactive MPR mouse tools (`Crosshair`, `Probe`, `Measure`, `Zoom`), simulation controls (`Run MC`, `Stop`), clean dossier export (`Export`), theme switching (`Light`), and layout restoration (`Reset`).
- **(2) Study, ROIs & Sources Navigator (Left Dock):** Displays three panels from top to bottom: (a) **Active Case & Validation Summary** (CT matrix, voxel size, MAR status, plan summary, and `Input Validation` check), (b) **ROIs & TG-186 Materials** (toggle contour visibility and scroll horizontally to inspect voxel counts, volumes, and assigned TG-186 tissue materials), and (c) **Dwells / Seeds** (click any row to snap the 2D/3D crosshair directly to that source position; scroll horizontally to view dwell times).
- **(3) Safety, Provenance & Result-State Guard Badges:** Three color-and-text badges stay locked above the viewports at all times: amber `NON-CLINICAL RESEARCH & EDUCATION ONLY · ZERO-PHI`, blue data-origin tag (`DATA: DEMO PHANTOM` vs `DATA: DICOM`), and result-freshness badge (`RESULTS: TG-43 BASELINE`, green `RESULTS: MBDCA CURRENT`, or amber `RESULTS: STALE (PARAMETERS MODIFIED)`).
- **(4) Synchronized 2×2 DICOM LPS MPR & 3D Viewport (Center):** Displays **Axial (XY)**, **Coronal (XZ)**, **Sagittal (YZ)**, and **3D WORKSPACE (DICOM LPS)** simultaneously. Moving the crosshair in any pane updates the other three panes instantaneously. Click `[+]` at the upper-right corner of any viewport to maximize it to full center width, and click `[-]` to restore the 2×2 grid.
- **(5) 5-Step Contextual Inspector (Right Dock):** Arranged strictly left-to-right in workflow order: **`1. CT/MAR`** → **`2. Plan`** → **`3. Engine`** → **`4. Bio`** → **`5. Compare/3D`**. Beginners never have to guess where a setting lives—simply step through Tabs 1 to 5 in order.
- **(6) Quantitative Analysis Dock (Bottom):** Contains four analysis tabs: **`DVH & Radiobiology`** (interactive cumulative DVH plot + 12-column metrics table), **`Dose Profile (1D)`** (unsmoothed X/Y/Z dose lineouts through the crosshair), **`MC Progress & Telemetry`** (live background run metrics), and **`PCF & Log Console`** (read-only OpenTOPAS script preview + execution log).
- **(7) Status Bar & 3D Backend Indicator (Bottom Edge):** Confirms the active 3D rendering backend (`VTK 9.7.3` or `2D Fallback`) and displays the persistent Zero-PHI research disclaimer.

**Table 1.** Exact mouse and keyboard controls across the 2D MPR slices and 3D VTK viewport.

| Viewport / Tool | Exact Action | Observed Behavior |
| --- | --- | --- |
| 2D MPR — Crosshair (Default) | Left-click on any slice; scroll wheel or drag blue slice slider | Repositions synchronized LPS crosshair across all 4 panes; wheel/slider steps slice index. |
| 2D MPR — Probe | Hover pointer over any CT/dose pixel (no click needed) | Updates live unsmoothed LPS (X, Y, Z) mm, HU, TG43, Dm,m, and Dw,m readout bar. |
| 2D MPR — Measure | Click Point 1 (left-click), then click Point 2 (second left-click) | Draws a calibrated ruler overlay and prints exact Euclidean distance in millimeters (mm). |
| 2D MPR — Zoom | Scroll wheel to zoom in/out; left-click-drag to pan slice | Magnifies fine applicator/calcification anatomy smoothly; drag repositions zoomed field. |
| 3D Workspace (VTK) | Left-drag: orbit; Wheel: zoom; Middle-drag: pan; Right-click: pick | Orbits 3D scene freely; right-clicking an object picks/syncs 3D point probe & crosshair. |
| 3D Camera & Maximize | Click Iso / Ax / Cor / Sag / Reset buttons, or click [+]/[-] | Snaps camera to canonical anatomical orientations or maximizes/restores any single pane. |
| Dock Layout Recovery | Click Reset on far right of top toolbar | Restores default 2×2 viewport proportions and re-opens any accidentally closed dock panels. |


## Chapter 4. Complete Hands-On HDR Walkthrough (Sequential Steps 1–7)

In this guided lab, you will run a full end-to-end **shielded gynecologic HDR brachytherapy** case (`¹⁹²Ir` `Ir192_TG186` inside a 180° posterior Densimet-shielded vaginal cylinder, `Rx = 7.0 Gy × 4 fractions` plus `45.0 Gy` EBRT in `25` fractions). Follow Steps 1 through 7 in exact order—moving naturally from **Tab 1** to **Tab 5** on the right-hand Contextual Inspector.


### 4.1 Steps 1–2: Load the Case & Clean CT Metal Artifacts (Tab 1. CT/MAR)

**Step 1 — Load Demo: HDR (or Import Your Own Anonymized DICOM Study):** Because launching the GUI auto-loads `Demo: HDR`, your workspace is already populated. To reload it at any time, click **`Demo: HDR`** (callout **(1)** in **Figure 2**). If working with your own anonymized dataset instead, click **`CT`** (select the folder of `.dcm` CT slices), then **`RTSTRUCT`**, then **`RTPLAN`** (callout **(2)**). Check the **Active Case & Validation Summary** panel on the left (callout **(6)**).

> *What you should see on screen:* Before MAR, the left summary displays `Study: SYNTHETIC_GYN_PHANTOM_01 | Grid: (41, 41, 41) @ (4.00, 4.00, 4.00) mm | MAR: OFF`, `Plan: SYNTH_GYN_HDR4 (HDR) | Ir192_TG186 (Ir-192) | S_K=40700.00 U | Rx=7.0 Gy | N=7 (700.0 s)`, and neutral-text confirmation `Input Validation: PASS (0 warnings)`. The top guard badge reads `RESULTS: TG-43 BASELINE` because only the fast analytical TG-43 baseline has been computed so far.

**Step 2 — Inspect CT Window/Level, Confirm Applicator & Apply Brachy-MAR (Tab 1. CT/MAR):** On the right dock, select **`1. CT/MAR`**. First, explore **`CT Window / Level`** (callout **(3)**), which provides four exact presets: `Pelvis / Soft Tissue (W400/L40)`, `Wide Brachy + Shield (W900/L150)` (default), `Bone / Calcification (W1500/L350)`, and `Air / Rectum (W1200/L-400)`. Second, confirm **`Applicator:`** (callout **(4)**) is set to `TG186_ShieldedCylinder — WG-MBDCA TG-186 Generic 180-deg Shielded Cylinder (OD 36 mm)`. Third, keep **`Adaptive 3D Proximity MAR (preserves bone & air)`** checked and click **`Apply Brachy MAR`** (callout **(5)**).

> *What you should see on screen:* The bright/dark streak artifacts radiating around the metallic cylinder vanish on the Axial CT slice, the left summary updates to `MAR: ON`, the MAR status reports `MAR Applied (Adaptive 3D): 176 streak voxels repaired (bone & air preserved)`, and the top guard remains cleanly on `RESULTS: TG-43 BASELINE` (since pure-water TG-43 is CT-independent; if you re-run MAR *after* an MBDCA run, the badge turns amber `STALE` automatically).

![guide_en_02_tab1_ct_mar.png](screenshots_en/guide_en_02_tab1_ct_mar.png)

**Figure 2.** Steps 1–2 in true pre-MC baseline state (`RESULTS: TG-43 BASELINE`): loading `Demo: HDR` **(1)** or anonymized DICOM files **(2)**, adjusting the 4 CT Window/Level presets **(3)**, confirming the applicator model **(4)**, running Adaptive 3D Proximity MAR **(5)**, and verifying `Input Validation: PASS (0 warnings)` **(6)**.


### 4.2 Step 3: Verify Source Model, Air-Kerma Strength & 4D Transit (Tab 2. Plan)

**Step 3 — Check Source Library, CPE Advisor & Preview 4D HDR Source Motion (Tab 2. Plan):** Click **`2. Plan`** in the Contextual Inspector (**Figure 3**). Verify **`Source:`** is `Ir192_TG186 (Ir-192)` (callout **(1)**; the library provides 6 peer-reviewed HDR models and 2 LDR seed models) and **`S_K:`** is `40700.00 U` (~10 Ci; callout **(2)**). Read the **`CPE Advisor:`** box (callout **(3)**), which dynamically evaluates whether Dual-TLE is valid or whether near-source/high-Z electron transport deserves an Analog spot-check. Under **`4D HDR Transit & Source Position Animation`** (callout **(4)**), leave **`Include 4D TimeFeature Inter-Dwell Transit`** checked (`40.00 cm/s`; preview summary shows `700.00 s` dwell + `0.68 s` transit = `700.67 s` across 21 segments). Click **`Play 4D`** or drag the **`Timeline:`** slider (callout **(5)**), and try clicking rows in the **`Dwells / Seeds`** table on the left (callout **(6)**).

> *What you should see on screen:* Dragging the `Timeline` slider moves the **yellow/gold** animated source capsule along the static red dwell markers inside the 3D scene while updating the phase label (`t=336.3/700.7s | DWELL (Ch 1) — Position animation only (no time-resolved dose)`). Clicking any dwell row snaps all three MPR crosshairs and the 3D cursor straight to that dwell's `(X, Y, Z)` coordinates. Click **`Reset` (next to `Play 4D`)** when finished so you do not reset the entire dock layout.

![guide_en_03_tab2_plan_4d.png](screenshots_en/guide_en_03_tab2_plan_4d.png)

**Figure 3.** Step 3 (`Tab 2. Plan`, pre-MC `RESULTS: TG-43 BASELINE` state): inspecting the standardized source catalog **(1)**, air-kerma strength `S_K` **(2)**, physics CPE Advisor **(3)**, 4D inter-dwell transit parameters **(4)**, interactive position-only 4D yellow/gold capsule playback **(5)**, and clickable Dwells/Seeds coordinates **(6)**.


### 4.3 Step 4: Configure OpenTOPAS Monte Carlo & Inspect Auto-PCF (Tab 3. Engine)

**Step 4 — Configure Scoring, Phantom, Histories & Launch OpenTOPAS (Tab 3. Engine):** Click **`3. Engine`** on the right dock and open **`PCF & Log Console`** on the bottom dock (**Figure 4**). Set **`Scoring:`** to `Dual-TLE (Dm,m + Dw,m, Large-Cavity)` (callout **(1)**), **`Phantom:`** to `Voxelized CT (TsDicomPatient + LayeredMass)` (callout **(2)**), and **`Histories:`** to `200000` for your first fast learning run (callout **(3)**; see **Table 2** for history guidelines). Optionally check **`Show Advanced Engine & Checkpoint Settings`** (callout **(5)**) to inspect `EM Physics: g4em-penelope`, `Threads: 4` (or `8`), `Enable Disk Checkpoint / Resume`, and `Export PCF (.txt)...` (for standalone HPC execution). Preview the auto-generated OpenTOPAS script in the bottom-left pane (callout **(6)**; note that the compiled PCF reports `700.400 s` across `55 TimeFeature steps` because the compiler clamps proximal entry offset to `45 mm` inside the applicator lumen and subdivides transit motion into `4 mm` steps), then click the cyan **`Run OpenTOPAS MBDCA (WSL)`** button (callout **(4)**; equivalent to `Run MC` on the top bar).

> *What you should see on screen:* OpenTOPAS launches cleanly in a background thread via WSL2 without freezing the interface. When finished (~17 s for `200,000` histories on 4 threads), the bottom-right log (callout **(7)**) prints `[DONE] WSL OpenTOPAS PASS: S_K_MC=1.1917e-13 Gy*cm^2/hist (cached, SEM=2.207%) | MBDCA=200,000 hist (17.3s, omitted_hits=0)`. If OpenTOPAS ever fails, the log immediately reports the exit code and any Geant4 exceptions.

![guide_en_04_tab3_engine_pcf.png](screenshots_en/guide_en_04_tab3_engine_pcf.png)

**Figure 4.** Step 4 (`Tab 3. Engine` with Advanced Settings expanded): selecting Dual-TLE scoring **(1)**, voxelized CT phantom **(2)**, primary histories **(3)**, non-blocking Run/Cancel controls **(4)**, physics/checkpoint/PCF export options **(5)**, read-only auto-compiled PCF preview **(6)**, and real-time execution log **(7)**.

**Table 2.** Recommended primary photon history counts for beginners versus publication-grade research studies (Dual-TLE mode).

| Study Goal | Histories | Approx. Wall Time* | Practical Purpose |
| --- | --- | --- | --- |
| Quick GUI learning / sanity check | 50,000 – 200,000 | 5 – 20 s | Verify geometry, shield orientation, DVH trends, and workflow mechanics rapidly. |
| Exploratory sensitivity testing | 1,000,000 – 2,000,000 | 1.5 – 3 min | Evaluate MAR, source models, or grid sensitivity with smooth DVH curves. |
| Publication-grade research run | 5,000,000 – 15,000,000 | 6 – 20 min | Achieve <1% statistical uncertainty in target and OAR voxels (Dual-TLE ~56× FOM gain over Analog). |

*Wall times measured on an 8-core workstation under WSL2 Ubuntu (`OpenTOPAS v4.0` / `Geant4 11.1.3 MT`); exact timing scales linearly with history count and inversely with active CPU threads. Step 1 in-vacuum `S_K` calibration uses a persistent disk cache across sessions, while `Enable Disk Checkpoint / Resume` on Tab 3 (Advanced) caches Step 2 voxelized MBDCA runs via SHA-256 fingerprint (uncheck it whenever you want to force a fresh Step 2 MBDCA re-simulation from the GUI).


### 4.4 Step 5: Monitor Telemetry & Understand CURRENT vs. STALE Guards

**Step 5 — Track Background Progress & Respect the Automatic STALE Invalidation Guard:** While Monte Carlo runs (or immediately after completion), switch the bottom dock to **`MC Progress & Telemetry`** (**Figure 5**). Inspect the progress bar and `Stage: Completed` label (callout **(1)**), completed histories / elapsed time / ETA (callout **(2)**), and active threads / host RAM / `S_K` standard error (callout **(3)**). Any quantity not directly reported in OpenTOPAS stdout (such as per-voxel 3D statistical uncertainty when variance scoring is not enabled) is transparently labeled `Unavailable` rather than estimated.

> *What you should see on screen:* Upon completion, the top badge turns green—**`RESULTS: MBDCA CURRENT`** (callout **(4)**)—and the DVH and 3D viewport update to MBDCA automatically. **Important Beginner Note:** As visible in **Figures 4–5**, the 2D MPR `Active Layer` stays on `TG-43 2D Baseline (Gy)` until you explicitly switch it to `MBDCA Dm,m (Gy)` or `Dose Diff %` on Tab 5 (`5. Compare/3D`), so layers never swap silently behind your back. If you edit any upstream parameter (e.g., changing `Histories` from `200,000` to `300,000`), the badge immediately turns amber—**`RESULTS: STALE (PARAMETERS MODIFIED)`** (callout **(5)** inset)—reminding you to re-run `Run MC` before recording or exporting results.

![guide_en_05_telemetry_and_stale.png](screenshots_en/guide_en_05_telemetry_and_stale.png)

**Figure 5.** Step 5 (`MC Progress & Telemetry` tab): live two-phase progress bar and `Completed` stage **(1)**, completed histories and runtime **(2)**, threads/RAM/`S_K` SEM **(3)**, green `RESULTS: MBDCA CURRENT` confirmation **(4)**, and real inset capture of the amber `RESULTS: STALE (PARAMETERS MODIFIED)` guard triggered immediately upon modifying `Histories` **(5)**.


### 4.5 Step 6: Evaluate Radiobiology, DVH/EQD2 & 1D Profiles (Tab 4. Bio)

**Step 6a — Configure GEC-ESTRO Radiobiology & Read the Interactive DVH Table (Tab 4. Bio):** Click **`4. Bio`** on the right dock and **`DVH & Radiobiology`** on the bottom dock (**Figure 6a**). Verify the auto-selected formalism (`GEC-ESTRO / ICRU-89 (EBRT + HDR)`, callout **(1)**): `EBRT Dose/fx = 1.80 Gy/fx`, `EBRT Fx = 25` (`45.0 Gy` physical EBRT), `HDR Fx = 4`, and click **`Recalculate EQD2 & BED`** if you change fractionation. Compare the dotted **TG-43** curves against the solid **MBDCA Dm,m** curves in the DVH plot (callout **(2)**) and read the 12-column table (callout **(3)**; scroll down to view Row 5, `PelvicBone`).

> *What you should see on screen:* Look at Row 3 (**Rectum**): the solid green MBDCA curve shifts dramatically to the left compared with dotted TG-43—`Rectum D2cc` drops from `10.06 Gy` (TG-43) down to **`0.79 Gy` (MBDCA `Dm,m`, a `92.1%` local reduction)**, lowering composite `EQD2 D2cc` from `148.26 Gy` to **`45.60 Gy`** while `HR-CTV` preserves high coverage (`EQD2 D90 = 81.37 Gy`). Always check the **`Cov%`** column before citing any DVH metric: `[TRUNC]` flags any organ whose `Cov% < 100%` OR that touches the outer boundary of the dose grid, ensuring cropped anatomy is never misreported as a whole organ.

![guide_en_06a_bio_dvh.png](screenshots_en/guide_en_06a_bio_dvh.png)

**Figure 6(a).** Step 6a (`Tab 4. Bio` + `DVH & Radiobiology`): GEC-ESTRO/ICRU-89 radiobiology settings **(1)**, cumulative TG-43 vs. MBDCA `Dm,m` DVH curves **(2)**, and quantitative 12-column DVH/EQD2 table with `Cov%` truncation guard **(3)**.

**Step 6b — Plot an Unsmoothed 1D Shielded Dose Profile (`Dose Profile (1D)` Tab):** Click **`Dose Profile (1D)`** on the bottom dock (**Figure 6b**). Click an Axial CT point slightly offset from the central catheter (e.g., `X = +20.0 mm, Y = 0.0 mm, Z = 0.0 mm`) so the `1/r²` singularity directly inside the source capsule does not compress the vertical axis. Set **`Profile Axis through Crosshair:`** to `Y (Ant–Post)` (callout **(4)**) and inspect the three unsmoothed curves (callout **(5)**).

> *What you should see on screen:* In the anterior direction (`Y < 0 mm`, toward Bladder), solid cyan `MBDCA Dm,m` closely tracks dashed white `TG-43 2D`. In the posterior direction (`Y > 0 mm`, behind the 180° Densimet tungsten-alloy shield toward Rectum), `MBDCA Dm,m` plunges by **~92–93% locally** while `TG-43 2D` continues smoothly as if the shield did not exist.

![guide_en_06b_dose_profile.png](screenshots_en/guide_en_06b_dose_profile.png)

**Figure 6(b).** Step 6b (`Dose Profile 1D` tab): selecting the `Y (Ant–Post)` axis through `X = +20.0 mm` **(4)** reveals unsmoothed TG-43 vs. `Dm,m` vs. `Dw,m` curves **(5)** with sharp ~92–93% local MBDCA attenuation behind the posterior shield.


### 4.6 Step 7: Compare Dose Layers, Probe Points & Explore in 3D (Tab 5. Compare/3D)

**Step 7 — Switch Dose Overlays, Probe Posterior Rectum & Slice the 3D Scene (Tab 5. Compare/3D):** Click **`5. Compare/3D`** on the right dock (**Figure 7**). Select **`Active Layer:`** → `Dose Diff % (Dm,m - TG-43) / Rx` (callout **(3)**; also explore `MBDCA Dm,m (Gy)`, `MBDCA Dw,m (Gy)`, `Dose Diff % (Dm,m - Dw,m) / Rx`, and `3D Gamma Map`). Notice the blue-to-red colorwash scale: `Dose Diff %` displays **global percentage of `Rx` (`7.0 Gy`) clipped to `[-20%, +20%]`** for visual contrast (inside the shielded Rectum, true values span `-43%` to `-174%` of `Rx`, corresponding to `~92–93%` local attenuation). Now select **`Crosshair`** or **`Probe`** on the top toolbar (callout **(1)**) and inspect Posterior Rectum behind the shield at `LPS = (0.0, +28.0, 0.0) mm` (callout **(2)**). Adjust **`Wash Opacity`**, toggle the **`50%–200%` Rx isodoses** or enter custom levels (e.g., `5, 7, 10`) in **`Custom Gy`** (callout **(4)**), read the explicit **`Gamma:`** summary (callout **(5)**), and experiment with **`3D Layers & Clipping Planes`** (callout **(6)**) plus the 3D VTK camera controls (callout **(7)**).

> *What you should see on screen:* At `LPS = (+0.0, +28.0, +0.0) mm`, the unsmoothed probe bar reads `TG43=9.33 Gy | Dm,m=0.71 Gy | Dw,m=0.78 Gy`—a **92.4% local dose reduction**! In the 3D viewport, selecting `Clip Plane: Clip Z (Axial)` and dragging `Clip Pos (mm)` slices cleanly through the translucent organs, tungsten shield, source dwells, and 3D isodose shells.

![guide_en_07_compare_3d_tools.png](screenshots_en/guide_en_07_compare_3d_tools.png)

**Figure 7.** Step 7 (`Tab 5. Compare/3D`): MPR interaction tools **(1)**, live unsmoothed point-dose probe readout at Posterior Rectum **(2)**, Active Overlay selector displaying global `Dose Diff % (Dm,m - TG-43) / Rx` **(3)**, opacity/isodose/custom Gy controls **(4)**, explicitly parameterized 3D Gamma readout **(5)**, 3D layer/clipping controls **(6)**, and interactive VTK 3D viewport **(7)**.

> **HOW TO INTERPRET 3D GAMMA IN BRACHYTHERAPY (AVOIDING A COMMON BEGINNER MISTAKE):** In **Figure 7**, the Gamma label reads `3D Global Gamma (2%/2mm, Ref=TG-43_2D, Eval=Dm,m, Rx=7.0 Gy, thr=10% Rx, Applicator excluded): 17.71%`. A low pass rate between **MBDCA** and **TG-43** on a shielded cylinder is **physically expected**, not a software bug—because MBDCA models the tungsten shield whereas TG-43 ignores it! Reserve 3D Gamma for verifying two MBDCA codes modeling the *same* physics (e.g., OpenTOPAS vs. MCNP6 or `egs_brachy`, where pass rates exceed 99%). Note also that **AAPM TG-218** is an external-beam IMRT QA standard and must **not** be applied as a default clinical acceptance threshold for brachytherapy.

**Table 3.** Verified `Demo: HDR` dosimetric benchmark comparison (`TG-43 2D` vs. `OpenTOPAS MBDCA Dm,m`, 200k histories, 4 HDR fx + 45 Gy EBRT; Row 5 `PelvicBone` is also available in the scrollable DVH table).

| ROI Structure | α/β (Gy) | Vol (cc) | Cov% | TG-43 D90; D2cc (Gy) | MBDCA Dm,m D90; D2cc (Gy) | MBDCA Composite EQD2 (Gy) |
| --- | --- | --- | --- | --- | --- | --- |
| HR-CTV (Target) | 10.0 | 45.76 | 100% | D90 = 7.06; D2cc = 16.71 | D90 = 6.68; D2cc = 16.60 | EQD2 D90 = 81.37 |
| Bladder (OAR) | 3.0 | 32.00 | 100% | D90 = 2.70; D2cc = 5.75 | D90 = 2.40; D2cc = 5.51 | EQD2 D2cc = 80.67 |
| Rectum (Shielded OAR) | 3.0 | 31.62 | 100% | D90 = 4.07; D2cc = 10.06 | D90 = 0.22; D2cc = 0.79 (-92.1%) | EQD2 D2cc = 45.60 (vs 148.26 TG-43) |
| Sigmoid (OAR) | 3.0 | 14.08 | 100% | D90 = 1.76; D2cc = 3.27 | D90 = 0.06; D2cc = 0.26 | EQD2 D2cc = 43.87 |


## Chapter 5. Permanent Multi-Seed LDR Brachytherapy Walkthrough (27 ¹²⁵I Seeds)

Permanent low-energy prostate LDR brachytherapy (`¹²⁵I`, mean photon energy `~28 keV`) introduces three distinct physics challenges compared with HDR: (1) **Interseed Attenuation (ISA)** among closely packed titanium/silver-marker seed capsules, (2) **Intraprostatic Calcifications**, where intense photoelectric absorption raises local `Dm,m` to `~10×` `Dw,m` and casts downstream shadows, and (3) **Grid-Boundary & Resampling Sensitivity**—because trilinear interpolation across a calcification edge bleeds `~10×` calcification dose into adjacent prostate soft tissue, `topas_brachy` preserves native nearest-neighbor (order-0) alignment across material boundaries. The built-in `Demo: LDR` case walks you through every one of these controls in two minutes.

**Step 1 — Load Demo: LDR & Inspect Automatic Modality Adaptation:** Click **`Demo: LDR`** on the top command bar. The workstation builds a synthetic 2 mm prostate CT (`35 × 51 × 51` voxels) containing **Target**, **Urethra**, **Rectum**, **Bladder**, and **Calcification** (`TG186_Calcification_ICRU46`, `3.06 g/cm³`), together with **27 oriented `I125_OncoSeed6711` seeds** (`S_K = 0.58 U`, `Rx = 145.0 Gy`).

> *What you should see on screen:* The workstation automatically adapts across all five tabs: `Applicator` resets to `None`, 4D HDR transit disables, **`Simultaneous Multi-Seed LDR ISA-ON`** enables on Tab 3, Tab 4 switches to **`Dale (1985) LDR`** (`T_rep = 1.50 h` default—editable on Tab 4, e.g., `0.27 h` for prostate per AAPM TG-137), and **`Exclude LDR Seed Cores (~seed_core) in Tissue DVH`** activates so metallic seed interiors never distort soft-tissue DVHs.

**Step 2 — Run ISA-ON OpenTOPAS Transport & Analyze Calcification Shadowing (Figure 8):** Switch to **`3. Engine`**, verify **`Simultaneous Multi-Seed LDR ISA-ON`** is checked, set **`Histories:`** to `200000` (or higher for production), and click **`Run OpenTOPAS MBDCA (WSL)`**. After completion (~17 s), switch to **`5. Compare/3D`** and select `MBDCA Dm,m (Gy)` (**Figure 8**).

> *What you should see on screen:* Review all six highlighted zones in **Figure 8**: metadata confirms `N=27 (ISA-ON)` and `Input Validation: PASS` **(1)**; the ROI list displays `Calcification` (Row 5) **(2)**; the 3D scene renders all 27 oriented seed capsules alongside calcifications and 50%–200% `Rx` shells with automatic 3D capsule surface-gap checking **(3)**; the DVH table reports `Target D90` dropping from `74.82 Gy` (TG-43) to **`66.64 Gy`** (`-10.9%`, `Dale EQD2 D90 = 41.42 Gy`) due to tissue heterogeneity, ISA, and calcification shadowing, **Bladder** displays **`100% [TRUNC]`** in amber because its contour touches the outer dose-grid boundary, and **Urethra** shows `D2cc = 0.00 Gy` by ICRU-89 convention because its total volume (`1.51 cc`) is smaller than `2.0 cc` (evaluate its hotspot via `D0.1cc = 149.77 Gy`) **(4)**; and clean export **(5)** plus the `Light` / `Reset` controls **(6)** are ready at the right and top.

![guide_en_08_ldr_workflow_and_export.png](screenshots_en/guide_en_08_ldr_workflow_and_export.png)

**Figure 8.** Permanent 27-seed `¹²⁵I` prostate LDR implant (`Demo: LDR`, ISA-ON): LDR metadata & validation **(1)**, `Calcification` ROI with TG-186 material **(2)**, 3D oriented seed capsules & isodose surfaces **(3)**, Dale (1985) DVH table showing `~seed_core` exclusion and `100% [TRUNC]` boundary flag on Bladder **(4)**, one-click clean export buttons **(5)**, and `Light` theme / `Reset` layout buttons **(6)**.

**Table 4.** Side-by-side summary of HDR versus Permanent LDR workflows inside `topas_brachy v2.0`.

| Workflow Dimension | HDR Workflow (e.g., Demo: HDR — ¹⁹²Ir / ⁶⁰Co) | Permanent LDR Workflow (e.g., Demo: LDR — ¹²⁵I / ¹⁰³Pd) |
| --- | --- | --- |
| Geometry & Shielding | Select HDR applicator on Tab 1 (`TG186_ShieldedCylinder`, 7-ch MCVC, Tandem & Ovoids). | Keep `Applicator = None`; enable `Simultaneous Multi-Seed LDR ISA-ON` on Tab 3. |
| Time Structure | Optional 4D `TimeFeature` inter-dwell transit (`40 cm/s`) + 3D position animation. | Continuous permanent decay integrated over `N_seeds · T_1/2 / ln 2` (no catheter transit). |
| Geometry Safety Checks | 3-layer `LayeredMassGeometry` (CT / Applicator / Source) eliminates overlap errors. | Exact 3D capsule surface-gap check (`≥ 0.02 mm`) + explicit warning for missing seed orientations. |
| Radiobiology (Tab 4) | GEC-ESTRO / ICRU-89 (`EBRT + N` HDR fractions; `α/β = 10` target, `3` OAR). | Dale (1985) continuous decay (`T_rep` default `1.50 h`, editable; `~seed_core` exclusion). |
| Key Physics Watch-Outs | High-Z metal shielding (`~92–93%` rectal reduction) & near-`⁶⁰Co` CPE buildup. | Photoelectric spike in calcification (`Dm,m ~10× Dw,m`, bone `~6–7×`); avoid trilinear boundary blur. |


## Chapter 6. Clean Export & Scriptable Command-Line Interface (CLI)


### 6.1 One-Click Anonymized Dossier & High-Resolution Figure Export

Whenever the result guard reads green **`RESULTS: MBDCA CURRENT`**, click **`Export`** on the top toolbar—or **`Export DICOM RTDOSE + CSV + PDF...`** on Tab 5 (callout **(5)** in **Figure 8**)—and pick a destination folder. The workstation generates three clean, Zero-PHI deliverables:

- **`topas_brachy_rtdose.dcm`:** Standard DICOM `RTDOSE` 3D volume preserving exact `FrameOfReferenceUID`, LPS `ImagePositionPatient`, `PixelSpacing`, `GridFrameOffsetVector`, and `DoseGridScaling` for seamless round-trip opening in 3D Slicer or Python.
- **`topas_brachy_gec_estro_dvh.csv`:** Complete tabular DVH and EQD2 summary (with coverage/truncation flags and header disclaimer; CLI `tg43-eval` CSV additionally exports `brachy_bed_d90_gy`) ready for Excel, R, or Python/pandas analysis.
- **`topas_brachy_dossier_report.pdf`:** Self-contained PDF case summary with clean metadata and zero personally identifiable patient fields.

For publication slides or manuscript panels, click **`Export High-Res 3D PNG...`** to save a crisp 3D snapshot with anatomical orientation triad and isodose legend. Click **`Light`** on the top toolbar (callout **(6)** in **Figure 8**) whenever you prefer a print-friendly high-contrast Light theme (verified WCAG 2.1 AA contrast `≥ 4.5:1`).


### 6.2 Five Copy-Paste CLI Commands for Batch Automation & HPC

The GUI and CLI share **the exact same Python backend**—verified to `0.000%` target `D90` difference (and `≤ 0.002%` target mean dose difference) across both HDR and LDR end-to-end parity benchmarks. Once you are comfortable with the GUI, use these five verified PowerShell commands from `topas_brachy` (`__main__.py`) to automate batch cohorts or prepare PCF scripts for Linux HPC clusters:

*Listing 3. Five verified topas_brachy v2.0 CLI subcommands with PowerShell line continuations (note: custom RNG --seed is set via generate-pcf).*

```powershell
$py = ".\.venv\Scripts\python.exe"

# 1. List all peer-reviewed HDR/LDR source models and applicators in the catalog
& $py -m topas_brachy catalog --verbose

# 2. Query the physics CPE Regime Advisor for Co-60 at 5.0 mm clinical distance
& $py -m topas_brachy advise Co60_BEBIG_Co0A86 --min-dist-mm 5.0

# 3. Inspect any anonymized DICOM RTPLAN (modality, S_K, dwells/seeds, 4D transit, seed gaps)
& $py -m topas_brachy inspect-plan "path\to\RTPLAN.dcm"

# 4. Run headless TG-43 2D + DVH + EQD2 (for LDR add: --exclude-seed-cores --ldr-repair-t-half-h 0.27)
& $py -m topas_brachy tg43-eval `
    --ct-dir "path\to\dicom_ct" --rtstruct "path\to\RTSTRUCT.dcm" --rtplan "path\to\RTPLAN.dcm" `
    --out-dir "out_tg43" --apply-mar --ebrt-dose-fx 1.8 --ebrt-fractions 25

# 5. Compile OpenTOPAS PCF + CT material tags (for LDR, omit --applicator and add --isa)
& $py -m topas_brachy generate-pcf "path\to\RTPLAN.dcm" --out "run_mbdca.txt" `
    --mode dual_tle --phantom dicom_ct --ct-dir "path\to\dicom_ct" --rtstruct "path\to\RTSTRUCT.dcm" `
    --write-ct-tags --applicator TG186_ShieldedCylinder --histories 1000000 --threads 8 --seed 20261227
```


## Chapter 7. Beginner Troubleshooting & Frequently Asked Questions (10 Scenarios)

**Table 5.** Ten most common beginner questions and error messages in `topas_brachy v2.0`, with verified resolutions.

| Symptom / Message | Root Cause | Exact Resolution |
| --- | --- | --- |
| 1. FrameOfReferenceUID mismatch error on RTSTRUCT or RTDOSE import | Imported file belongs to a different CT acquisition or coordinate frame. | Load the matching CT folder from the same DICOM study. The workstation intentionally blocks cross-frame overlays without valid registration. |
| 2. Top guard badge turns amber: RESULTS: STALE (PARAMETERS MODIFIED) | Histories, source model, S_K, applicator, or MAR (post-MC) changed after a dose run. | Click Run MC (or Compute TG-43 2D Baseline) to re-synchronize the dose array. Never export or report numbers while STALE is displayed. |
| 3. 2D MPR still shows TG-43 right after MC finishes | By design, 2D MPR Active Layer does not silently swap overlays behind your back. | Open Tab 5 (5. Compare/3D) and set Active Layer to MBDCA Dm,m (Gy) or Dose Diff % (Dm,m - TG-43) / Rx. |
| 4. DVH Cov% shows <100% or 100% [TRUNC] in amber | ROI extends outside the dose grid (Cov% < 100%) or contacts its outer boundary. | Interpret metrics strictly within the covered sub-volume (never report as whole-organ DVH) or enlarge the CT/scoring grid. |
| 5. Status bar shows Ready \| 3D Backend: 2D Fallback | VTK/PyVistaQt is missing or session runs over Remote Desktop without OpenGL. | Re-install requirements_lock.txt or launch on a local GPU/OpenGL display. All 2D MPR, MC, DVH, and CLI tools still work normally. |
| 6. Run MC cannot find OpenTOPAS inside WSL2 | WSL2 Ubuntu is not installed or OpenTOPAS is not at ~/shellScripts/topas. | Test `wsl bash -lc "ls ~/shellScripts/topas"`. Meanwhile, use TG-43 2D, 3D visualization, and Export PCF (.txt) for external HPC runs. |
| 7. 3D Gamma pass rate is only ~17.7% on Demo: HDR | Expected physics! Demo: HDR has a 180-deg Densimet shield that TG-43 ignores. | Use Gamma to benchmark MBDCA vs MBDCA (OpenTOPAS vs MCNP6/egs_brachy >99%), not MBDCA vs TG-43, and never use EBRT TG-218 as a brachy threshold. |
| 8. 1D Dose Profile looks flat near zero with one giant >1000 Gy spike | The crosshair passes directly through a source dwell/seed (1/r² singularity). | Click 15–20 mm off-axis on the Axial CT (e.g., X = +20 mm, Figure 6b) to inspect soft-tissue and shielded OAR gradients on a 0–20 Gy scale. |
| 9. Second Run MC finishes in <1 s with 'cached' / checkpoint resumed | Step 2 PCF and CT material-tag SHA-256 fingerprint matched a prior run (Step 1 S_K is also persistently cached). | Helpful when reopening cases! To force a fresh Step 2 MBDCA run in GUI, expand Tab 3 Advanced and uncheck Enable Disk Checkpoint / Resume (or use CLI --seed). |
| 10. Dock panel accidentally closed or layout looks cramped | DockWidget title bar was dragged or closed manually. | Click Reset at the far right of the top toolbar to restore the exact default 2×2 MPR/3D layout and all three docks immediately. |


## Appendix. Quick Reference Glossary of Medical Physics & GUI Terms

**Table 6.** Concise definitions of core physical quantities, algorithms, and UI labels used throughout `topas_brachy v2.0`.

| Term / Symbol | Plain-English Definition |
| --- | --- |
| Air-Kerma Strength (S_K, unit U) | Standardized brachytherapy source strength: 1 U = 1 cGy·cm²·h⁻¹; scales Monte Carlo dose/history into absolute Gy. |
| Brachy-MAR | Adaptive 3D Proximity Metal Artifact Reduction algorithm that suppresses applicator CT streaks while preserving cortical bone and air. |
| CPE (Charged-Particle Equilibrium) | Condition where secondary electrons entering and leaving a voxel balance; required for pure kerma (TLE) to equal absorbed dose. |
| Dm,m / Dw,m (Large-Cavity) | Absorbed dose in local tissue medium (Dm,m) vs. dose to a TG-186 large water cavity in that same heterogeneous photon fluence (Dw,m). |
| Dual-TLE | Simultaneous Track-Length Estimation of Dm,m and Dw,m on shared photon tracks (~56× single-tally FOM gain over Analog at equal precision). |
| D90 / D98 / D2cc / D0.1cc / V100% | Target near-minimum coverage doses (D90, D98), OAR hot-spot volumes (D2cc, D0.1cc), and % target volume receiving ≥ 100% of Rx. |
| EQD2 (GEC-ESTRO / Dale 1985) | Biologically equivalent total dose delivered in 2-Gy fractions, supporting composite EBRT + HDR and decaying permanent LDR implants. |
| FrameOfReferenceUID & DICOM LPS | Unique DICOM study coordinate tag enforcing exact Left–Posterior–Superior alignment across CT, RTSTRUCT, RTPLAN, and RTDOSE. |
| ISA (Interseed Attenuation) | Self-shielding caused by photons traversing neighboring titanium/silver-marker LDR seed capsules during simultaneous multi-seed transport. |
| LayeredMassGeometry | OpenTOPAS 3-layer geometry hierarchy (CT → Applicator → Source) eliminating Geant4 volume overlap crashes cleanly. |
| PCF (Parameter Control File) | Text input script (.txt) consumed by OpenTOPAS; compiled automatically by topas_brachy GUI and CLI with zero manual editing. |
| [TRUNC] & Cov% | DVH guard flagging any ROI with <100% grid coverage or touching the outer dose-grid boundary so partial volumes are never misreported. |
