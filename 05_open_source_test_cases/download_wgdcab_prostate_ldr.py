#!/usr/bin/env python3
"""Download, MD5-verify, and inspect AAPM WG-DCAB Permanent Implant Prostate LDR dataset
(Akbari et al., Med. Phys. 53(2):e70309, 2026; Zenodo DOI: 10.5281/zenodo.15282647, CC-BY-4.0).

Zero-PHI virtual patient benchmark; excluded from Git via .gitignore (`05_open_source_test_cases/WGDCAB_*/`).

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

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "05_open_source_test_cases" / "WGDCAB_Prostate_LDR_Zenodo15282647"
RECORD_URL = "https://zenodo.org/api/records/15282647"

DEFAULT_FILES = [
    "DICOM data.zip",
    "Input files_eb_gui.zip",
    "Input files_MCNP6.zip",
    "MC reference dose_MCNP.zip",
]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    """Extract zip members safely while blocking Zip-Slip path traversal outside `dest_dir`."""
    dest_root = dest_dir.resolve()
    for member in zf.infolist():
        target = (dest_dir / member.filename).resolve()
        if dest_root != target and dest_root not in target.parents:
            raise RuntimeError(f"Unsafe zip member path blocked: {member.filename!r}")
    zf.extractall(dest_dir)


def download_files(include_eb_gui_ref: bool = False, include_penred_ref: bool = False) -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(RECORD_URL, headers={"User-Agent": "topas-brachy/2.0.1"})
    rec = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    by_name = {f["key"]: f for f in rec["files"]}

    wanted = list(DEFAULT_FILES)
    if include_eb_gui_ref:
        wanted.append("MC reference dose_eb_gui.zip")
    if include_penred_ref:
        wanted.append("MC reference dose_PenRed.zip")

    for fname in wanted:
        info = by_name[fname]
        out_p = DEST / fname.replace(" ", "_")
        checksum_raw = str(info.get("checksum", ""))
        if not checksum_raw.startswith("md5:"):
            raise RuntimeError(f"Unexpected checksum format for {fname}: {checksum_raw!r}")
        exp_md5 = checksum_raw.split(":", 1)[1]
        if out_p.exists() and md5_file(out_p) == exp_md5:
            print(f"[SKIP] {out_p.name} already verified (MD5 {exp_md5[:12]})", flush=True)
        else:
            size_mb = info["size"] / 1e6
            print(f"[GET ] {fname} ({size_mb:.2f} MB)...", flush=True)
            dl_req = urllib.request.Request(info["links"]["self"], headers={"User-Agent": "topas-brachy/2.0.0"})
            tmp_p = out_p.with_suffix(".zip.part")
            downloaded = 0
            try:
                with urllib.request.urlopen(dl_req, timeout=300) as r, tmp_p.open("wb") as fh:
                    while chunk := r.read(4 * 1024 * 1024):
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if size_mb > 50 and (downloaded % (64 * 1024 * 1024) < 4 * 1024 * 1024):
                            print(f"       {downloaded/1e6:.1f} / {size_mb:.1f} MB", flush=True)
                got_md5 = md5_file(tmp_p)
                if got_md5 != exp_md5:
                    tmp_p.unlink(missing_ok=True)
                    raise RuntimeError(f"MD5 mismatch for {fname}: {got_md5} != {exp_md5}")
                tmp_p.replace(out_p)
            except Exception:
                tmp_p.unlink(missing_ok=True)
                raise
            print(f"[OK  ] {out_p.name} verified (MD5 {got_md5[:12]})", flush=True)

        ex_dir = DEST / out_p.stem
        if not ex_dir.exists():
            print(f"[ZIP ] Extracting {out_p.name} -> {ex_dir.name}...", flush=True)
            ex_dir.mkdir(parents=True, exist_ok=True)
            try:
                with zipfile.ZipFile(out_p) as zf:
                    _safe_extract_zip(zf, ex_dir)
            except Exception:
                shutil.rmtree(ex_dir, ignore_errors=True)
                raise

    print("\n=== Dataset Inspection Summary ===")
    readme = next(DEST.rglob("readme_DICOM.txt"), None)
    if readme:
        print("--- readme_DICOM.txt ---")
        print(readme.read_text(encoding="utf-8", errors="replace")[:2000])

    hu_file = next(DEST.rglob("HU-to-density.hu2rho"), None)
    if hu_file:
        print("\n--- HU-to-density.hu2rho ---")
        print(hu_file.read_text(encoding="utf-8", errors="replace")[:1500])

    print("\n--- Prostate_testCase1..6_eb_gui.egsinp ---")
    for p in sorted(DEST.rglob("Prostate_testCase*.egsinp")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        print(f"*** {p.name} ***")
        for ln in txt.splitlines():
            s = ln.strip()
            if any(k in s.lower() for k in ("phantom file", "transformation", "muen for", "superposition", "ncase", "source geometry", "media", "dose", "egsphant", "water", "calc")):
                if not s.startswith("#"):
                    print("  ", s)

    mcnp_ref_dir = DEST / "MC_reference_dose_MCNP"
    if mcnp_ref_dir.exists():
        print("\n--- MC_reference_dose_MCNP files ---")
        for p in sorted(mcnp_ref_dir.rglob("*")):
            if p.is_file():
                print(f"  {p.relative_to(mcnp_ref_dir)} ({p.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-eb-gui-ref", action="store_true")
    ap.add_argument("--with-penred-ref", action="store_true")
    args = ap.parse_args()
    download_files(include_eb_gui_ref=args.with_eb_gui_ref, include_penred_ref=args.with_penred_ref)
