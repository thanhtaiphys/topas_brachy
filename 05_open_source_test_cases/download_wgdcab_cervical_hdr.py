#!/usr/bin/env python3
"""Download and checksum-verify AAPM WG-DCAB Cervical HDR Brachytherapy Benchmark dataset
(Peppa et al., Med. Phys. 53(1):e70260, 2026; Zenodo DOI: 10.5281/zenodo.15720996, CC-BY-4.0).

Zero-PHI virtual patient benchmark (Models A and B sharing one anonymized cervical patient anatomy
and 24-dwell Ir-192 plan); excluded from Git via .gitignore (`05_open_source_test_cases/WGDCAB_*/`).

# SPDX-License-Identifier: MIT
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "05_open_source_test_cases" / "WGDCAB_Cervical_HDR_Zenodo15720996"
RECORD_URL = "https://zenodo.org/api/records/15720996"
DEFAULT_FILES = ["Varian.rar"]
PINNED_SHA256_PREFIX = {"Varian.rar": "ae70265526529fab"}


def _hash_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_files(files: list[str] | None = None) -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(RECORD_URL, headers={"User-Agent": "topas-brachy/2.0.1"})
    rec = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    by_name = {f["key"]: f for f in rec["files"]}
    wanted = files or DEFAULT_FILES

    for fname in wanted:
        if fname not in by_name:
            raise KeyError(f"File '{fname}' not found in Zenodo 15720996 record (available: {sorted(by_name)})")
        info = by_name[fname]
        out_p = DEST / fname
        checksum_raw = str(info.get("checksum", ""))
        if not checksum_raw.startswith("md5:"):
            raise RuntimeError(f"Unexpected Zenodo checksum format for {fname}: {checksum_raw!r}")
        exp_md5 = checksum_raw.split(":", 1)[1]

        if out_p.exists() and _hash_file(out_p, "md5") == exp_md5:
            print(f"[SKIP] {out_p.name} already verified (MD5 {exp_md5[:12]})", flush=True)
        else:
            size_mb = info["size"] / 1e6
            print(f"[GET ] {fname} ({size_mb:.2f} MB)...", flush=True)
            dl_req = urllib.request.Request(info["links"]["self"], headers={"User-Agent": "topas-brachy/2.0.1"})
            tmp_p = out_p.with_suffix(out_p.suffix + ".part")
            try:
                with urllib.request.urlopen(dl_req, timeout=600) as r, tmp_p.open("wb") as fh:
                    while chunk := r.read(4 * 1024 * 1024):
                        fh.write(chunk)
                got_md5 = _hash_file(tmp_p, "md5")
                if got_md5 != exp_md5:
                    tmp_p.unlink(missing_ok=True)
                    raise RuntimeError(f"MD5 mismatch for {fname}: {got_md5} != {exp_md5}")
                tmp_p.replace(out_p)
            except Exception:
                tmp_p.unlink(missing_ok=True)
                raise
            print(f"[OK  ] {out_p.name} verified (MD5 {got_md5[:12]})", flush=True)

        sha256_hex = _hash_file(out_p, "sha256")
        if fname in PINNED_SHA256_PREFIX and not sha256_hex.startswith(PINNED_SHA256_PREFIX[fname]):
            raise RuntimeError(
                f"SHA-256 prefix mismatch for {fname}: got {sha256_hex[:16]}, expected {PINNED_SHA256_PREFIX[fname]}"
            )
        print(f"[INFO] {out_p.name}: {out_p.stat().st_size} bytes | SHA-256={sha256_hex[:16]}...", flush=True)

    print(
        "\nNote: Varian.rar is a RAR archive; extract locally using 7-Zip (`7z x Varian.rar`) "
        "or `unrar x Varian.rar` inside " + str(DEST)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download WG-DCAB Cervical HDR benchmark (Peppa et al., 2026).")
    ap.add_argument("--file", action="append", help="Specific Zenodo filename(s) to fetch (default: Varian.rar).")
    args = ap.parse_args()
    download_files(files=args.file)
