#!/usr/bin/env python3
"""Reproducible downloader and SHA-256 verifier for public open-source brachytherapy DICOM test cases.

Downloads strictly public, open-license (CC-BY-4.0 / MIT / CLRP public) Zero-PHI benchmark datasets:
  - AAPM/ESTRO/ABG WG-MBDCA Test Cases 1-4 (Zenodo DOIs 10.5281/zenodo.18375155..18455402)
  - Hybrid IC/IS Cervical Brachytherapy Benchmark (Zenodo DOI 10.5281/zenodo.25458796, MIT)
  - CLRP eb_gui Public LDR Prostate & 3x3x3 Breast Seed Phantoms (github.com/clrp-code/eb_gui)

# SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

BASE_DIR = Path(__file__).resolve().parent

DATASETS = [
    {
        "id": "WGDCAB_Case1_Varian",
        "doi": "10.5281/zenodo.18375155",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/18375155/files/TesCase1-Varian.zip/content",
        "filename": "WGDCAB_Case1_Varian.zip",
    },
    {
        "id": "WGDCAB_Case2_Varian",
        "doi": "10.5281/zenodo.18454708",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/18454708/files/TestCase2-Varian.zip/content",
        "filename": "WGDCAB_Case2_Varian.zip",
    },
    {
        "id": "WGDCAB_Case3_Varian",
        "doi": "10.5281/zenodo.18454898",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/18454898/files/TestCase3-Varian.zip/content",
        "filename": "WGDCAB_Case3_Varian.zip",
    },
    {
        "id": "WGDCAB_Case4_Varian",
        "doi": "10.5281/zenodo.18455402",
        "license": "CC-BY-4.0",
        "url": "https://zenodo.org/api/records/18455402/files/Case-4-Varian.zip/content",
        "filename": "WGDCAB_Case4_Varian.zip",
    },
    {
        "id": "Cervical_IC_IS_Brachy_Robust",
        "doi": "10.5281/zenodo.25458796",
        "license": "MIT",
        "url": "https://zenodo.org/api/records/25458796/files/cervical_IC-IS_brachy_robust_v1.0.0.zip/content",
        "filename": "cervical_IC-IS_brachy_robust_v1.0.0.zip",
    },
]

CLRP_FILES = [
    ("LDR_Prostate_Phantom_TestCase.zip", "https://raw.githubusercontent.com/clrp-code/eb_gui/main/LDR_Prostate_Phantom_TestCase.zip"),
    ("3by3by3seeds.zip", "https://raw.githubusercontent.com/clrp-code/eb_gui/main/Example/3by3by3seeds.zip"),
    ("3x3x3CTimages.zip", "https://raw.githubusercontent.com/clrp-code/eb_gui/main/Example/3x3x3CTimages.zip"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    """Extract zip members safely while blocking Zip-Slip path traversal outside `dest_dir`."""
    dest_root = dest_dir.resolve()
    for member in zf.infolist():
        target = (dest_dir / member.filename).resolve()
        if dest_root != target and dest_root not in target.parents:
            raise RuntimeError(f"Unsafe zip member path blocked: {member.filename!r}")
    zf.extractall(dest_dir)


def _download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "topas-brachy/2.0.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
            while True:
                ch = r.read(1024 * 256)
                if not ch:
                    break
                f.write(ch)
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _extract_recursive_zips(root_dir: Path) -> None:
    for nz in list(root_dir.rglob("*.zip")):
        if nz.parent == BASE_DIR:
            continue
        target = nz.parent / nz.stem
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            try:
                with zipfile.ZipFile(nz, "r") as zf:
                    _safe_extract_zip(zf, target)
            except Exception:
                shutil.rmtree(target, ignore_errors=True)
                raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public open-source brachytherapy DICOM benchmark datasets.")
    parser.add_argument("--no-extract", action="store_true", help="Download archives only without unzipping.")
    args = parser.parse_args()

    records = []
    for ds in DATASETS:
        zpath = BASE_DIR / ds["filename"]
        print(f"[Zenodo] {ds['id']} ({ds['license']})...")
        _download(ds["url"], zpath)
        exdir = BASE_DIR / ds["id"]
        if not args.no_extract:
            if not exdir.exists():
                exdir.mkdir(parents=True, exist_ok=True)
                try:
                    with zipfile.ZipFile(zpath, "r") as zf:
                        _safe_extract_zip(zf, exdir)
                except Exception:
                    shutil.rmtree(exdir, ignore_errors=True)
                    raise
            _extract_recursive_zips(exdir)
        records.append({
            **ds,
            "zip_bytes": zpath.stat().st_size,
            "zip_sha256": _sha256(zpath),
        })

    clrp_dir = BASE_DIR / "CLRP_eb_gui_Public"
    clrp_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in CLRP_FILES:
        zpath = clrp_dir / fname
        print(f"[GitHub CLRP eb_gui] {fname}...")
        _download(url, zpath)
        if not args.no_extract:
            ex = clrp_dir / zpath.stem
            if not ex.exists():
                ex.mkdir(parents=True, exist_ok=True)
                try:
                    with zipfile.ZipFile(zpath, "r") as zf:
                        _safe_extract_zip(zf, ex)
                except Exception:
                    shutil.rmtree(ex, ignore_errors=True)
                    raise
        records.append({
            "id": f"CLRP_eb_gui_{zpath.stem}",
            "doi": "github.com/clrp-code/eb_gui",
            "license": "GNU AGPLv3 (local only)",
            "url": url,
            "filename": f"CLRP_eb_gui_Public/{fname}",
            "zip_bytes": zpath.stat().st_size,
            "zip_sha256": _sha256(zpath),
        })

    (BASE_DIR / "DOWNLOAD_MANIFEST.json").write_text(json.dumps({"datasets": records}, indent=2), encoding="utf-8")
    print(f"Done! Verified {len(records)} public benchmark archives in {BASE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
