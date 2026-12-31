"""Windows <-> WSL OpenTOPAS execution bridge with strict shell safety, CT staging & log forensics.

# SPDX-License-Identifier: MIT
# Non-clinical research & educational software only.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .source_library import SourceApplicatorLibrary


_SAFE_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_safe_run_name(run_name: str) -> str:
    """Enforce strict allowlist on run_name to prevent shell injection or path traversal."""
    if not run_name or run_name in (".", "..") or not _SAFE_RUN_NAME_RE.fullmatch(run_name):
        raise ValueError(
            f"Invalid run_name '{run_name}': must match ^[A-Za-z0-9._-]+$ and not be '.' or '..'"
        )
    return run_name


def validate_safe_filename(fname: str) -> str:
    """Enforce basename-only allowlist on retrieved output filenames."""
    if not fname or fname in (".", "..") or not _SAFE_FILENAME_RE.fullmatch(fname):
        raise ValueError(
            f"Invalid output filename '{fname}': must be a safe basename matching ^[A-Za-z0-9._-]+$"
        )
    return fname


def parse_topas_log_forensics(combined_log: str) -> Dict[str, object]:
    """Case-insensitive forensic audit of OpenTOPAS stdout+stderr logs."""
    lines = combined_log.splitlines()
    g4_exc: List[str] = []
    aborts: List[str] = []
    omitted_lines: List[str] = []
    omitted_hits = 0

    fatal_tokens = (
        "abort",
        "topas is exiting",
        "topas quitting",
        "killed a stuck track",
        "overlap is detected",
        "steps not scored",
        "histories were not scored",
        "fatal exception",
        "segmentation fault",
    )
    warn_tokens = (
        "omitted scoring",
        "omitted a hit",
        "corrupted state",
    )

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        low = s.lower()
        if "g4exception" in low:
            g4_exc.append(s)
        if any(tok in low for tok in fatal_tokens):
            aborts.append(s)
        if any(tok in low for tok in warn_tokens):
            omitted_lines.append(s)
            m = re.search(r"(\d+)\s+hits?", low)
            if m:
                omitted_hits += int(m.group(1))
            elif "omitted a hit" in low:
                omitted_hits += 1

    return {
        "g4_exceptions": g4_exc,
        "abort_lines": aborts,
        "omitted_scoring_lines": omitted_lines,
        "omitted_hits_count": omitted_hits,
    }


def parse_sk_air_kerma_csv(csv_path: Path, n_histories: int, scoring_radius_cm: float = 100.0) -> Tuple[float, float]:
    """Parse OpenTOPAS in-vacuum S_K ring CSV (`Mean`, `Standard_Deviation`) -> (S_K [Gy*cm^2/hist], rel_SEM)."""
    if not math.isfinite(scoring_radius_cm) or scoring_radius_cm <= 0.0:
        raise ValueError(f"scoring_radius_cm must be finite and > 0, got {scoring_radius_cm}")
    for ln in Path(csv_path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) >= 2:
            mean_gy = float(parts[-2])
            sd_gy = float(parts[-1])
            if not (math.isfinite(mean_gy) and math.isfinite(sd_gy)) or mean_gy <= 0.0 or sd_gy < 0.0:
                raise RuntimeError(f"Invalid S_K values in {csv_path}: mean={mean_gy}, sd={sd_gy}")
            sk_mc = mean_gy * (float(scoring_radius_cm) ** 2)
            sem = sd_gy / math.sqrt(max(int(n_histories), 1))
            rel_sem = sem / mean_gy
            return sk_mc, rel_sem
    raise RuntimeError(f"Could not parse S_K air-kerma CSV: {csv_path}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SKCalibrationCache:
    """Cryptographic SHA-256 disk/memory cache for self-consistent in-vacuum S_K calibrations.

    Any edit to source geometry, TG186_Materials.txt, Muen_dryair_allZ.dat, physics_list,
    histories, or seed changes the cache key automatically (zero stale-cache risk!).
    """

    def __init__(self, cache_file: Optional[Path] = None) -> None:
        if cache_file is None:
            env_path = os.environ.get("TOPAS_BRACHY_SK_CACHE")
            cache_file = (
                Path(env_path)
                if env_path
                else Path.home() / ".cache" / "topas_brachy" / "sk_calibration_cache_v1.json"
            )
        self.cache_file = Path(cache_file)
        self._mem: Dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self.cache_file.exists():
            try:
                data = json.loads(self.cache_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._mem = data
            except Exception:
                self._mem = {}

    def _save(self) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_file.with_suffix(f".tmp.{os.getpid()}.{time.time_ns()}")
        tmp.write_text(json.dumps(self._mem, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.cache_file)

    def make_key(
        self,
        lib: SourceApplicatorLibrary,
        source_model_id: str,
        physics_list: str,
        histories: int,
        seed: int,
    ) -> str:
        resolved_id = lib.resolve_source_id(source_model_id)
        src_path = lib.get_source_pcf_path(resolved_id)
        mat_path = lib.lib_root / "materials" / "TG186_Materials.txt"
        muen_path = lib.lib_root / "data" / "Muen_dryair_allZ.dat"
        iso = str(lib.get_source_info(resolved_id).get("isotope", "Ir-192"))
        is_ldr = iso in ("I-125", "Pd-103", "Cs-131")
        payload = json.dumps(
            {
                "schema": "sk_cache_v3_wafac_5um" if is_ldr else "sk_cache_v1",
                "source_model_id": resolved_id,
                "physics_list": physics_list,
                "histories": int(histories),
                "seed": int(seed),
                "source_sha256": _sha256_file(src_path),
                "materials_sha256": _sha256_file(mat_path),
                "muen_dryair_sha256": _sha256_file(muen_path),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[dict]:
        return self._mem.get(key)

    def put(self, key: str, entry: dict) -> None:
        self._mem[key] = entry
        self._save()


@dataclass
class OpenTOPASRunResult:
    """Structured execution record for a single OpenTOPAS simulation."""

    run_name: str
    exit_code: int
    elapsed_seconds: float
    stdout: str
    stderr: str
    g4_exceptions: List[str]
    abort_lines: List[str]
    output_files: Dict[str, Path]
    omitted_scoring_lines: List[str] = field(default_factory=list)
    omitted_hits_count: int = 0

    @property
    def passed_l1(self) -> bool:
        return self.exit_code == 0 and len(self.g4_exceptions) == 0 and len(self.abort_lines) == 0


class WSLOpenTOPASRunner:
    """Stages OpenTOPAS PCF + 02_source_applicator_lib (+ optional DICOM CT) and runs OpenTOPAS.

    Automatically bridges via `wsl --exec bash -lc` on Windows and runs native `bash -lc` directly
    on Linux/macOS hosts (overrideable with `use_wsl=True/False`).
    """

    def __init__(
        self,
        lib: Optional[SourceApplicatorLibrary] = None,
        wsl_base_dir: Optional[str] = None,
        topas_cmd: Optional[str] = None,
        timeout_s: Optional[float] = None,
        sk_cache: Optional[SKCalibrationCache] = None,
        use_wsl: Optional[bool] = None,
    ) -> None:
        self.lib = lib if lib is not None else SourceApplicatorLibrary()
        self.wsl_base_dir = wsl_base_dir or os.environ.get("TOPAS_BRACHY_WSL_BASE", "$HOME/topas_brachy_runs")
        self.topas_cmd = topas_cmd or os.environ.get("TOPAS_CMD", "$HOME/shellScripts/topas")
        self.timeout_s = timeout_s
        self.sk_cache = sk_cache if sk_cache is not None else SKCalibrationCache()
        self.use_wsl = sys.platform.startswith("win") if use_wsl is None else bool(use_wsl)

    def _build_shell_cmd(self, bash_script: str, args: Optional[List[str]] = None) -> List[str]:
        prefix = ["wsl", "--exec", "bash", "-lc", bash_script, "_"] if self.use_wsl else ["bash", "-lc", bash_script, "_"]
        if args:
            prefix.extend(args)
        return prefix

    def _run_wsl(
        self,
        bash_script: str,
        args: Optional[List[str]] = None,
        stdin_bytes: Optional[bytes] = None,
        timeout_s: Optional[float] = None,
        cancel_callback: Optional[Callable[[], bool]] = None,
    ) -> subprocess.CompletedProcess:
        cmd = self._build_shell_cmd(bash_script, args=args)
        eff_timeout = timeout_s if timeout_s is not None else self.timeout_s
        if cancel_callback is None:
            return subprocess.run(
                cmd,
                input=stdin_bytes,
                capture_output=True,
                check=False,
                timeout=eff_timeout,
            )

        with tempfile.TemporaryFile() as f_out, tempfile.TemporaryFile() as f_err:
            f_in = None
            try:
                if stdin_bytes is not None:
                    f_in = tempfile.TemporaryFile()
                    f_in.write(stdin_bytes)
                    f_in.seek(0)
                proc = subprocess.Popen(
                    cmd,
                    stdin=f_in if f_in is not None else subprocess.DEVNULL,
                    stdout=f_out,
                    stderr=f_err,
                )
                t_start = time.perf_counter()
                while proc.poll() is None:
                    if cancel_callback():
                        try:
                            proc.terminate()
                            proc.wait(timeout=2.0)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        f_out.seek(0)
                        f_err.seek(0)
                        return subprocess.CompletedProcess(
                            cmd, returncode=-15, stdout=f_out.read(), stderr=f_err.read() + b"\n[CANCELLED BY USER]\n"
                        )
                    if eff_timeout is not None and (time.perf_counter() - t_start) > eff_timeout:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                        f_out.seek(0)
                        f_err.seek(0)
                        raise subprocess.TimeoutExpired(cmd, eff_timeout, output=f_out.read(), stderr=f_err.read())
                    time.sleep(0.15)
                rc = int(proc.returncode or 0)
                f_out.seek(0)
                f_err.seek(0)
                return subprocess.CompletedProcess(cmd, returncode=rc, stdout=f_out.read(), stderr=f_err.read())
            finally:
                if f_in is not None:
                    f_in.close()

    def _build_staging_tar(
        self,
        pcf_filename: str,
        pcf_content: str,
        extra_dirs: Optional[Dict[str, Path]] = None,
    ) -> bytes:
        """Pack 02_source_applicator_lib + PCF + optional DICOM CT dirs into one tar stream."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for sub in ("materials", "sources", "applicators", "data"):
                local_sub = self.lib.lib_root / sub
                if not local_sub.exists():
                    continue
                for p in local_sub.iterdir():
                    if p.is_file() and p.suffix in (".txt", ".dat"):
                        tf.add(p, arcname=f"{sub}/{p.name}")

            # Add PCF directly inside tar
            pcf_bytes = pcf_content.encode("utf-8")
            ti = tarfile.TarInfo(name=pcf_filename)
            ti.size = len(pcf_bytes)
            tf.addfile(ti, io.BytesIO(pcf_bytes))

            # Optional extra directories (e.g., staged MAR-cleaned TG-186 DICOM CT slices)
            if extra_dirs:
                for arc_subdir, local_dir in extra_dirs.items():
                    safe_sub = validate_safe_filename(arc_subdir)
                    ld = Path(local_dir)
                    if not ld.is_dir():
                        raise FileNotFoundError(f"Extra staging directory not found: {ld}")
                    for f in sorted(ld.iterdir()):
                        if f.is_file():
                            tf.add(f, arcname=f"{safe_sub}/{f.name}")
        return buf.getvalue()

    def _resolve_wsl_path_expr(self, raw_path: str) -> tuple[str, str]:
        """Split a WSL path into (mode, clean_path) without interpolating user strings into bash code."""
        p = raw_path.strip()
        if p.startswith("~/"):
            return "home_rel", p[2:]
        if p.startswith("$HOME/"):
            return "home_rel", p[6:]
        if p in ("~", "$HOME"):
            return "home_rel", ""
        return "abs", p

    def run_pcf(
        self,
        run_name: str,
        pcf_content: str,
        local_out_dir: Path,
        retrieve_filenames: List[str],
        extra_dirs: Optional[Dict[str, Path]] = None,
        timeout_s: Optional[float] = None,
        cancel_callback: Optional[Callable[[], bool]] = None,
    ) -> OpenTOPASRunResult:
        """Cleanly stage PCF & library in an isolated WSL dir, run OpenTOPAS, audit logs, retrieve outputs."""
        safe_run = validate_safe_run_name(run_name)
        safe_retrievals = [validate_safe_filename(f) for f in retrieve_filenames]

        local_out_dir = Path(local_out_dir)
        local_out_dir.mkdir(parents=True, exist_ok=True)
        # Purge stale retrieved outputs before execution so crashes can never reuse old files
        for fname in safe_retrievals:
            stale = local_out_dir / fname
            if stale.exists():
                stale.unlink()
        pcf_local = local_out_dir / f"{safe_run}.txt"
        pcf_local.write_text(pcf_content, encoding="utf-8", newline="\n")

        # Clean & recreate per-run WSL directory before extracting tar (eliminates stale output leaks!)
        tar_bytes = self._build_staging_tar(f"{safe_run}.txt", pcf_content, extra_dirs=extra_dirs)
        b_mode, b_path = self._resolve_wsl_path_expr(self.wsl_base_dir)
        t_mode, t_path = self._resolve_wsl_path_expr(self.topas_cmd)

        stage_script = (
            'if [ "$1" = "home_rel" ]; then BASE="$HOME/$2"; else BASE="$2"; fi; '
            'RUN_DIR="$BASE/$3"; rm -rf -- "$RUN_DIR" && mkdir -p -- "$RUN_DIR" && tar -xf - -C "$RUN_DIR"'
        )
        res_stage = self._run_wsl(stage_script, args=[b_mode, b_path, safe_run], stdin_bytes=tar_bytes, timeout_s=120.0)
        if res_stage.returncode != 0:
            raise RuntimeError(
                f"Failed staging run '{safe_run}' to WSL: {res_stage.stderr.decode('utf-8', 'ignore')}"
            )

        # Execute OpenTOPAS with safe positional parameter passing (zero shell interpolation!)
        exec_script = (
            'if [ "$1" = "home_rel" ]; then BASE="$HOME/$2"; else BASE="$2"; fi; '
            'if [ "$3" = "home_rel" ]; then TOPAS_BIN="$HOME/$4"; else TOPAS_BIN="$4"; fi; '
            'if [ ! -x "$TOPAS_BIN" ]; then TOPAS_BIN="$(command -v topas)"; fi; '
            'cd -- "$BASE/$5" && "$TOPAS_BIN" "$6"'
        )
        t0 = time.perf_counter()
        res = self._run_wsl(
            exec_script,
            args=[b_mode, b_path, t_mode, t_path, safe_run, f"{safe_run}.txt"],
            timeout_s=timeout_s,
            cancel_callback=cancel_callback,
        )
        if cancel_callback is not None and cancel_callback():
            # Cleanly terminate any lingering WSL topas child process for this run_name
            try:
                self._run_wsl('pkill -f -- "$1" >/dev/null 2>&1 || true', args=[f"{safe_run}.txt"], timeout_s=5.0)
            except Exception:
                pass
        elapsed = time.perf_counter() - t0

        stdout_txt = res.stdout.decode("utf-8", errors="replace")
        stderr_txt = res.stderr.decode("utf-8", errors="replace")
        (local_out_dir / f"{safe_run}.log").write_text(
            f"=== STDOUT ===\n{stdout_txt}\n\n=== STDERR ===\n{stderr_txt}\n",
            encoding="utf-8",
        )

        forensics = parse_topas_log_forensics(stdout_txt + "\n" + stderr_txt)

        retrieved: Dict[str, Path] = {}
        if res.returncode == 0:
            fetch_script = (
                'if [ "$1" = "home_rel" ]; then BASE="$HOME/$2"; else BASE="$2"; fi; '
                'FPATH="$BASE/$3/$4"; test -f "$FPATH" && cat -- "$FPATH"'
            )
            for fname in safe_retrievals:
                chk = self._run_wsl(fetch_script, args=[b_mode, b_path, safe_run, fname], timeout_s=60.0)
                if chk.returncode == 0 and len(chk.stdout) > 0:
                    dest = local_out_dir / fname
                    dest.write_bytes(chk.stdout)
                    retrieved[fname] = dest

        return OpenTOPASRunResult(
            run_name=safe_run,
            exit_code=res.returncode,
            elapsed_seconds=elapsed,
            stdout=stdout_txt,
            stderr=stderr_txt,
            g4_exceptions=list(forensics["g4_exceptions"]),
            abort_lines=list(forensics["abort_lines"]),
            output_files=retrieved,
            omitted_scoring_lines=list(forensics["omitted_scoring_lines"]),
            omitted_hits_count=int(forensics["omitted_hits_count"]),
        )

    def get_or_run_sk_calibration(
        self,
        source_model_id: str,
        local_out_dir: Path,
        histories: int = 3_000_000,
        threads: int = 8,
        seed: int = 20260401,
        physics_list: str = "g4em-penelope",
        use_cache: bool = True,
        cancel_callback: Optional[Callable[[], bool]] = None,
    ) -> Tuple[float, float, bool, float]:
        """Return `(sk_mc, sk_rel_sem, cache_hit, elapsed_s)` using SHA-256 invalidated S_K cache."""
        t0 = time.perf_counter()
        key = self.sk_cache.make_key(self.lib, source_model_id, physics_list, histories, seed)
        if use_cache:
            hit = self.sk_cache.get(key)
            if (
                hit is not None
                and "sk_mc" in hit
                and "sk_rel_sem" in hit
                and math.isfinite(float(hit["sk_mc"]))
                and float(hit["sk_mc"]) > 0.0
                and math.isfinite(float(hit["sk_rel_sem"]))
            ):
                return float(hit["sk_mc"]), float(hit["sk_rel_sem"]), True, time.perf_counter() - t0

        from .pcf_generator import generate_sk_calibration_pcf

        sk_pcf = generate_sk_calibration_pcf(
            source_model_id,
            self.lib,
            histories=histories,
            threads=threads,
            seed=seed,
            physics_list=physics_list,
        )
        sk_csv = f"SK_AirKerma_{source_model_id}.csv"
        res = self.run_pcf(
            f"sk_cal_{source_model_id}", sk_pcf, local_out_dir, [sk_csv], cancel_callback=cancel_callback
        )
        if not res.passed_l1 or sk_csv not in res.output_files:
            raise RuntimeError(
                f"OpenTOPAS S_K calibration failed for {source_model_id}: "
                f"exit={res.exit_code}, G4Exc={res.g4_exceptions}, Aborts={res.abort_lines}"
            )
        sk_mc, sk_rel = parse_sk_air_kerma_csv(res.output_files[sk_csv], histories)
        if use_cache:
            self.sk_cache.put(
                key,
                {
                    "source_model_id": source_model_id,
                    "physics_list": physics_list,
                    "histories": int(histories),
                    "seed": int(seed),
                    "sk_mc": sk_mc,
                    "sk_rel_sem": sk_rel,
                    "elapsed_seconds": round(res.elapsed_seconds, 3),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
        return sk_mc, sk_rel, False, res.elapsed_seconds

    def run_pcf_parallel_shards(
        self,
        base_run_name: str,
        pcf_builder: Callable[[int, int, int], str],
        local_out_dir: Path,
        retrieve_filenames: List[str],
        total_histories: int,
        n_shards: int = 4,
        base_seed: int = 20268000,
        seed_stride: int = 97,
        max_workers: int = 2,
        extra_dirs: Optional[Dict[str, Path]] = None,
        resume_existing: bool = True,
        timeout_s: Optional[float] = None,
    ) -> List[Tuple[int, int, OpenTOPASRunResult]]:
        """Execute a large history budget across `n_shards` deterministic independent-seed OpenTOPAS runs.

        `pcf_builder(shard_idx, shard_histories, shard_seed)` returns the PCF text for that shard.
        Supports disk checkpoint resume (skipping shards whose retrieved files + clean log already exist),
        enforces strict L1 forensics on every shard, and returns `[(shard_idx, shard_histories, result), ...]`.
        """
        if n_shards < 1 or total_histories < n_shards:
            raise ValueError(f"Invalid shard config: total_histories={total_histories}, n_shards={n_shards}")
        if n_shards > 1 and int(seed_stride) == 0:
            raise ValueError("seed_stride must be non-zero when n_shards > 1 to prevent duplicate shard seeds")
        safe_base = validate_safe_run_name(base_run_name)
        safe_retrievals = [validate_safe_filename(f) for f in retrieve_filenames]
        local_out_dir = Path(local_out_dir)
        local_out_dir.mkdir(parents=True, exist_ok=True)

        q, rem = divmod(int(total_histories), int(n_shards))
        shard_specs = [
            (i, q + (1 if i < rem else 0), int(base_seed) + i * int(seed_stride))
            for i in range(n_shards)
        ]

        def _exec_one(spec: Tuple[int, int, int]) -> Tuple[int, int, OpenTOPASRunResult]:
            idx, n_h, s_val = spec
            s_name = f"{safe_base}_s{idx:02d}"
            s_dir = local_out_dir / f"shard_{idx:02d}"
            pcf_text = pcf_builder(idx, n_h, s_val)
            pcf_path = s_dir / f"{s_name}.txt"
            log_path = s_dir / f"{s_name}.log"
            # Resume ONLY if stored PCF matches current pcf_text identically, clean log exists, and all outputs exist!
            if resume_existing and pcf_path.exists() and log_path.exists():
                if pcf_path.read_text(encoding="utf-8", errors="replace") == pcf_text:
                    cached_files = {
                        fn: s_dir / fn
                        for fn in safe_retrievals
                        if (s_dir / fn).exists() and (s_dir / fn).stat().st_size > 0
                    }
                    if cached_files and len(cached_files) == len(safe_retrievals):
                        forensics = parse_topas_log_forensics(log_path.read_text(encoding="utf-8", errors="replace"))
                        if not forensics["g4_exceptions"] and not forensics["abort_lines"]:
                            return idx, n_h, OpenTOPASRunResult(
                                run_name=s_name,
                                exit_code=0,
                                elapsed_seconds=0.0,
                                stdout="",
                                stderr="",
                                g4_exceptions=[],
                                abort_lines=[],
                                output_files=cached_files,
                                omitted_scoring_lines=list(forensics["omitted_scoring_lines"]),
                                omitted_hits_count=int(forensics["omitted_hits_count"]),
                            )

            res = self.run_pcf(
                s_name,
                pcf_text,
                s_dir,
                safe_retrievals,
                extra_dirs=extra_dirs,
                timeout_s=timeout_s,
            )
            if not res.passed_l1 or len(res.output_files) != len(safe_retrievals):
                missing = [fn for fn in safe_retrievals if fn not in res.output_files]
                raise RuntimeError(
                    f"Shard {s_name} failed L1/completeness check: exit={res.exit_code}, "
                    f"missing={missing}, G4Exc={res.g4_exceptions}, Aborts={res.abort_lines}"
                )
            return idx, n_h, res

        eff_workers = max(1, min(int(max_workers), n_shards))
        if eff_workers == 1:
            results = [_exec_one(sp) for sp in shard_specs]
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                results = list(pool.map(_exec_one, shard_specs))
        results.sort(key=lambda item: item[0])
        return results


# Cross-platform alias (Windows WSL2 + native Linux/macOS)
OpenTOPASRunner = WSLOpenTOPASRunner
