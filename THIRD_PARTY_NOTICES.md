# Third-Party Notices & Data Provenance (`topas_brachy v2.0.1`)

`topas_brachy` is distributed under the MIT License (see `LICENSE`). This repository
incorporates, adapts, or benchmarks against public scientific reference data, geometries,
and interfaces from the following upstream open-source and public-domain projects:

## 1. OpenTOPAS / TOPAS Collaboration & Laval Brachytherapy Group (MIT License)
- **Files:** `02_source_applicator_lib/data/Muen.dat` (verbatim copy of
  `OpenTOPAS/examples/Brachytherapy/Muen.dat`), derived densified mixture tables
  `Muen_water_allZ.dat` and `Muen_dryair_allZ.dat`, and LDR seed geometries adapted into
  pure nested mass-world OpenTOPAS PCFs (`02_source_applicator_lib/sources/I125_OncoSeed6711.txt`
  and `Pd103_Theraseed200.txt`).
- **Upstream Geometry Provenance:**
  - `Ir192_TG186.txt` & `TG186_ShieldedCylinder.txt`: adapted from public AAPM WG-MBDCA / TG-186
    benchmark specifications (Ballester et al., *Med. Phys.* 42(6), 3048–3062, 2015; Berumen et al.,
    *Brachytherapy* 20(4), 911–921, 2021) and `OpenTOPAS/OpenTOPAS` examples (MIT License).
  - `I125_OncoSeed6711.txt` & `Pd103_Theraseed200.txt`: adapted from `OpenTOPAS/OpenTOPAS`
    brachytherapy LDR examples (Poher et al., *Physica Medica* 107, 102516, 2023,
    DOI:10.1016/j.ejmp.2022.102516; Berumen et al., *Brachytherapy* 20(4), 911–921, 2021,
    DOI:10.1016/j.brachy.2020.12.007; MIT License), refactored to pure nested mass-world
    `Ge/SourceCapsule` trees with zero parallel worlds and NNDC `35.4922 keV` I-125 line.
- **Upstream Copyright Notice:**
  > Copyright 2022–2024 The TOPAS Collaboration / OpenTOPAS Collaboration.
  > Licensed under the MIT License.
  > Track-Length Estimator scorer (`TsScoreTrackLengthEstimator`) originally developed by
  > the Medical Physics Group, Laval University.

## 2. NIST XCOM / Hubbell & Seltzer Mass Energy-Absorption Coefficients (Public Domain)
- Underlying elemental mass attenuation ($\mu/\rho$) and mass energy-absorption
  ($\mu_{\mathrm{en}}/\rho$) coefficients originate from NIST Standard Reference Database
  126 (Hubbell & Seltzer, National Institute of Standards and Technology, USA).

## 3. NNDC NuDat / AAPM-ESTRO Reports & CLRP TG-43v2 Public Benchmarks
- Photon emission spectra (**Ir-192, Co-60, Yb-169, I-125, Pd-103**) and published TG-43 /
  TG-186 reference constants are sourced exclusively from peer-reviewed scientific publications:
  - Rivard et al., AAPM TG-43U1, *Med. Phys.* 31(3), 633–674 (2004), DOI:10.1118/1.1646040.
  - Perez-Calatayud et al., AAPM/ESTRO HEBD Report 229, *Med. Phys.* 39(5), 2904–2929 (2012), DOI:10.1118/1.3703892.
  - Beaulieu et al., AAPM TG-186, *Med. Phys.* 39(10), 6208–6236 (2012), DOI:10.1118/1.4747264.
  - Ballester et al., WG-MBDCA, *Med. Phys.* 42(6), 3048–3062 (2015), DOI:10.1118/1.4921020.
  - Ma et al., WG-MBDCA Case 4, *Med. Phys.* 44(11), 5961–5976 (2017), DOI:10.1002/mp.12459.
  - Safigholi et al., CLRP TG-43v2 Low-Energy Update, *Med. Phys.* 47(9), 4656–4669 (2020), DOI:10.1002/mp.14249.
  - Safigholi et al., CLRP TG-43v2 High-Energy Update, *Med. Phys.* 50(3), 1928–1941 (2023), DOI:10.1002/mp.16176.
  - Beaulieu et al., AAPM WG-DCAB Report 372, *Med. Phys.* 50(8), e946–e960 (2023), DOI:10.1002/mp.16571.
  - Akbari, Peppa, Ouellet, Moghadam, Oliver, Gimenez-Alventosa, Beaulieu, Vijande, and Thomson (AAPM WG-DCAB), Permanent Implant Prostate LDR MBDCA Benchmark, *Med. Phys.* 53(2), e70309 (2026), DOI:10.1002/mp.70309.
  - Independent cross-code verification executed against `egs_brachy` (Chamberland et al.,
    *Phys. Med. Biol.* 61(23), 8214–8231, 2016; GNU AGPLv3 — invoked strictly as an
    external independent benchmark binary; zero `egs_brachy` source code is bundled here).

## 4. Public Open-License Benchmark Datasets (Downloaded Reproducibly; Not Redistributed in Git)
The benchmark datasets referenced in `05_open_source_test_cases/` and evaluated in `v1.3.0`–`v2.0.1`
validation scripts/figures are NOT redistributed inside the Git repository; users download
them directly from upstream DOIs under their original open licenses:
- **AAPM WG-DCAB Permanent Implant Prostate LDR Brachytherapy Test Cases TC1–TC6** (Fatemeh
  Akbari, Vasiliki Peppa, Samuel Ouellet, Narjes Moghadam, Sandra Oliver, Vicent
  Gimenez-Alventosa, Luc Beaulieu, Javier Vijande, and Rowan M. Thomson; AAPM WG-DCAB,
  *Med. Phys.* 53(2):e70309, 2026; Zenodo Record `15282647`,
  `DOI:10.5281/zenodo.15282647`): Licensed under **Creative Commons Attribution 4.0
  International (CC-BY-4.0)**, `https://creativecommons.org/licenses/by/4.0/`.
  Virtual patient (58 `I125_OncoSeed6711` seeds with and without intraprostatic calcifications;
  zero PHI) used in `Phase 3 v5` validation with attribution.
- **AAPM WG-DCAB Clinical GYN HDR Brachytherapy Test Cases A & B** (Vasiliki Peppa, Maude
  Robitaille, Fatemeh Akbari, Shirin A. Enger, Rowan Thomson, Firas Mourtada, and Gabriel P.
  Fonseca; AAPM WG-DCAB, Zenodo Record `15720996`, `DOI:10.5281/zenodo.15720996`):
  Licensed under **Creative Commons Attribution 4.0 International (CC-BY-4.0)**,
  `https://creativecommons.org/licenses/by/4.0/`. Used in multi-code cervical HDR validation with attribution.
- **AAPM WG-MBDCA Generic Ir-192 Test Cases 1–4** (Varian Acuros BV & MCNP6 DICOM reference
  datasets, Zenodo Records `18375155`, `18454708`, `18454898`, `18455402`;
  `DOI:10.5281/zenodo.18375155`, `10.5281/zenodo.18454708`, `10.5281/zenodo.18454898`,
  `10.5281/zenodo.18455402`): Licensed under **CC-BY-4.0**,
  `https://creativecommons.org/licenses/by/4.0/`.
- **Cervical IC/IS Brachytherapy Robust Phantom Dataset (`P901`/`P902`)** (Zenodo Record
  `25458796`, `DOI:10.5281/zenodo.25458796`): Licensed under the **MIT License**.
- **CLRP `eb_gui` Public LDR Phantom Test Cases** (`LDR_Prostate_Phantom_TestCase` &
  `3by3by3seeds`, Carleton Laboratory for Radiotherapy Physics, GitHub `clrp-code/eb_gui`;
  **GNU AGPLv3** — downloaded locally only; not redistributed in this repository):
  Used strictly as local non-clinical DICOM parser and multi-seed LDR interseed-attenuation
  benchmark fixtures (`05_open_source_test_cases/`).

## 5. Trademark Non-Endorsement Notice
All commercial product, TPS, software, manufacturer, and alloy names — including **Varian**,
**BrachyVision**, **Acuros BV**, **GammaMed Plus**, **VariSource VS2000**, **Eckert & Ziegler
BEBIG**, **Co0.A86**, **GK60M21**, **GE Healthcare**, **Amersham**, **OncoSeed**,
**Theragenics**, **TheraSeed**, **Implant Sciences Model 4140**, **Densimet**, and **MCNP6** —
are trademarks or registered trademarks of their respective owners. Their mention serves solely
to identify published peer-reviewed benchmark geometries, public reference datasets, and
standardized material compositions without vendor affiliation, sponsorship, or endorsement.


For regulatory scope and non-clinical research usage terms, see [DISCLAIMER.md](DISCLAIMER.md).
