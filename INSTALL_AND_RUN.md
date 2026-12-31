# `topas_brachy v2.0.1` — Installation & Quick-Start Guide

> **Non-Clinical Research & Educational Software Only (MIT License).** Not cleared for clinical treatment planning or clinical decision-making. See [DISCLAIMER.md](DISCLAIMER.md).

## 1. Python Workstation Setup (Windows / Linux / macOS)

```bash
git clone https://github.com/thanhtaiphys/topas_brachy.git
cd topas_brachy
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e "01_software[all,dev]"
# Linux / macOS:
# source .venv/bin/activate && pip install -e "01_software[all,dev]"
```

The 47 pinned runtime, GUI, 3D, and test dependencies verified on Python 3.13.3 (`PySide6 6.12.1`, `vtk 9.7.3`, `pyvista 0.49.3`, `pyvistaqt 0.14.2`) are recorded in `requirements_lock.txt`.

## 2. Launch the Graphical Workstation (PySide6 Qt6 + VTK/PyVistaQt 3D)

```bash
python -m topas_brachy gui
```

Inside the workstation, click **`Demo: HDR`** (shielded gynecologic cylinder with synthetic metallic streaks) or **`Demo: LDR`** (27-seed permanent `I-125` prostate implant with intraprostatic calcifications) on the top toolbar to run complete interactive workflows with zero external clinical data.

For detailed step-by-step illustrated tutorials, see **[docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.md)** and **[docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.pdf](docs/TOPAS_BRACHY_v2_0_USER_GUIDE_EN.pdf)**.

## 3. Command-Line Interface (Shared Physics Core)

```bash
python -m topas_brachy --version
python -m topas_brachy catalog --verbose
python -m topas_brachy advise Co60_BEBIG_Co0A86 --min-dist-mm 4.0
python -m topas_brachy inspect-plan path/to/RTPLAN.dcm
python -m topas_brachy generate-pcf path/to/RTPLAN.dcm --out plan.txt --mode dual_tle --isa
python -m topas_brachy tg43-eval --ct-dir path/to/CT --rtstruct path/to/RS.dcm --rtplan path/to/RP.dcm --out-dir out_eval
```

## 4. Automated Test Suite (69 Tests, Zero Warnings)

```bash
pytest 01_software/tests -v -W error
```

## 5. OpenTOPAS / WSL2 or Native Linux/macOS Environment Variables (Optional for Live MC Transport)

- `TOPAS_CMD`: Path to OpenTOPAS executable (default: `$HOME/shellScripts/topas`, fallback `command -v topas`). On Windows the runner bridges through `wsl --exec bash -lc`; on Linux/macOS it executes native `bash -lc` directly.
- `TOPAS_BRACHY_WSL_BASE`: Staging directory for OpenTOPAS runs (default: `$HOME/topas_brachy_runs`).
- `TOPAS_BRACHY_LIB_ROOT`: Optional override path to `02_source_applicator_lib/`.
- `TOPAS_BRACHY_SK_CACHE`: Optional path to the air-kerma strength (`S_K`) calibration cache JSON.
