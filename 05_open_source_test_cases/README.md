# `05_open_source_test_cases` — Verified Public Open-Source Brachytherapy Benchmark Datasets

This directory catalogs and provides reproducible downloaders for **100% public, open-license, Zero-PHI brachytherapy DICOM-RT & Monte Carlo benchmark datasets** used as external interoperability and dosimetry benchmarks for `topas_brachy v2.0.1`.

> **Licensing & Redistribution Policy:** Large third-party benchmark archives (`*.zip`, `*.rar`, and extracted DICOM directories) are excluded via `.gitignore` so this repository remains lightweight and respects upstream CC-BY-4.0 / MIT attribution cleanly. Run `python 05_open_source_test_cases/download_open_source_test_cases.py` to download, verify SHA-256 digests against `DOWNLOAD_MANIFEST.json`, and extract the 6 compact datasets below; run `download_wgdcab_cervical_hdr.py` for Peppa et al. (2026) (`Zenodo 15720996`); and run `download_wgdcab_prostate_ldr.py` for Akbari et al. (2026) (`Zenodo 15282647`).

## Cataloged Public Open-Source Test Cases

| Dataset ID | Provenance / Source | License | Contents (Modalities & Reference Data) | Purpose in `topas_brachy v2.0.1` |
| :--- | :--- | :---: | :--- | :--- |
| **`WGDCAB_Case1_Varian`** | AAPM/ESTRO/ABG WG-MBDCA — [Zenodo `10.5281/zenodo.18375155`](https://doi.org/10.5281/zenodo.18375155) | `CC-BY-4.0` | `511³` CT, RTSTRUCT, RTPLAN (`SourceIsotopeName="TG-186"`), official MCNP6 & Acuros BV RTDOSE | TG-186 Case 1 (`51 cm` water) DICOM-RT interoperability & cross-code reference |
| **`WGDCAB_Case2_Varian`** | AAPM/ESTRO/ABG WG-MBDCA — [Zenodo `10.5281/zenodo.18454708`](https://doi.org/10.5281/zenodo.18454708) | `CC-BY-4.0` | `511³` CT, RTSTRUCT, RTPLAN, official MCNP6 & Acuros BV RTDOSE | TG-186 Case 2 (`20 cm` water cube in air) finite-scatter DICOM benchmark |
| **`WGDCAB_Case3_Varian`** | AAPM/ESTRO/ABG WG-MBDCA — [Zenodo `10.5281/zenodo.18454898`](https://doi.org/10.5281/zenodo.18454898) | `CC-BY-4.0` | `511³` CT, RTSTRUCT, RTPLAN, official MCNP6 & Acuros BV RTDOSE | TG-186 Case 3 (source displaced `+7 cm`) boundary-effect DICOM benchmark |
| **`WGDCAB_Case4_Varian`** | AAPM/ESTRO/ABG WG-MBDCA — [Zenodo `10.5281/zenodo.18455402`](https://doi.org/10.5281/zenodo.18455402) | `CC-BY-4.0` | `511³` CT, RTSTRUCT, RTPLAN, official MCNP6 & Acuros BV RTDOSE | TG-186 Case 4 (`180°` Densimet-shielded cylinder) shielded DICOM benchmark |
| **`Cervical_IC_IS_Brachy_Robust`** | Hybrid IC/IS Cervical Benchmark — [Zenodo `10.5281/zenodo.25458796`](https://doi.org/10.5281/zenodo.25458796) | `MIT` | Synthetic multi-channel hybrid IC/IS cervical RTPLAN (`P901`, `P902`, 6 channels / 44 dwells), RTSTRUCT, RTDOSE | Multi-channel intracavitary + interstitial HDR cervical RTPLAN/RTDOSE test case |
| **`CLRP_eb_gui_Public`** | Carleton Lab for Radiotherapy Physics — [`clrp-code/eb_gui`](https://github.com/clrp-code/eb_gui) | `GNU AGPLv3` (local only) | `LDR_Prostate_Phantom_TestCase` (63 CT, RTSTRUCT, 95 I-125 seed RTPLAN) + `3by3by3seeds` Breast Phantom (40 CT, RTSTRUCT, 27 Pd-103 seed RTPLAN, RTDOSE) | Real-world multi-seed LDR prostate (`I-125`) & breast (`Pd-103`) DICOM test cases |

### Clinical GYN Tandem & Ring HDR Benchmark (Peppa et al., 2026)
- **AAPM WG-DCAB Report 372 Clinical GYN $^{192}\text{Ir}$ HDR Tandem & Ring Models A & B** ([Zenodo `10.5281/zenodo.15720996`](https://doi.org/10.5281/zenodo.15720996), `CC-BY-4.0`, `Varian.rar` `399.5 MB` + User Guides): anonymized computational anatomy benchmark (`111` CT slices, `24` dwells, official `MCNP6` & `Acuros BV v16.1` `RTDOSE`). Verification summaries are archived in `validation_summaries/section_5_1_benchmark_reanalysis.json`.

### Permanent Implant Prostate LDR Benchmark (Akbari et al., 2026)
- **AAPM WG-DCAB Permanent Implant Prostate LDR Virtual Patient (`TC1–TC6`, `58 × I-125 OncoSeed 6711`)** (Akbari et al., *Med. Phys.* 53(2):e70309, 2026, `DOI:10.1002/mp.70309`; [Zenodo `10.5281/zenodo.15282647`](https://doi.org/10.5281/zenodo.15282647), `CC-BY-4.0`; `~434 MB` across 4 archives normalized to underscore filenames locally: `DICOM_data.zip`, `Input_files_eb_gui.zip`, `Input_files_MCNP6.zip`, `MC_reference_dose_MCNP.zip`): zero-PHI virtual patient with and without intraprostatic calcifications (`3.06 g/cm³`). Verification summaries are archived in `validation_summaries/`.

## Quick Start
```powershell
# Download & SHA-256-verify all 6 compact public benchmark datasets (~140 MB total)
.\.venv\Scripts\python.exe 05_open_source_test_cases\download_open_source_test_cases.py

# Download & checksum-verify WG-DCAB Cervical HDR Models A & B (Zenodo 15720996, CC-BY-4.0, 399.5 MB)
.\.venv\Scripts\python.exe 05_open_source_test_cases\download_wgdcab_cervical_hdr.py

# Download & MD5-verify WG-DCAB Prostate LDR 58-seed benchmark (Zenodo 15282647, CC-BY-4.0, ~434 MB)
.\.venv\Scripts\python.exe 05_open_source_test_cases\download_wgdcab_prostate_ldr.py
```
