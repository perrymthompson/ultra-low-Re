r"""
Screen and rank Selig-format airfoils with XFOIL. Full documentation: README.md.

  ZIP -> Stage 1 -> B -> C -> D -> E -> F           (default run, see main())
  then separately: score -> score-f / plot, or scorex -> plot

Each stage writes a shortlist that the next one reads. The "STEP" comments
inside each function describe the logic where it happens.

HOW TO RUN (PowerShell, from this folder)
  "python" below means .\.venv\Scripts\python.exe
  The airfoils come from coord_seligFmt.zip; xfoil.exe must be beside this
  script or on PATH. Every command writes into a new folder under runs\.

1. SCREENING: all stages (1, B, C, D, E, F)
    python rank_aerofoil.py
  Keep every airfoil that passes, instead of the top 50% at each cut:
    python rank_aerofoil.py --keep-pct 100 --stage-b-keep-pct 100 --stage-c-keep-pct 100 --stage-d-keep-pct 100 --stage-e-keep-pct 100

2. ONE STAGE ONLY
    python rank_aerofoil.py --stage F
    python rank_aerofoil.py --stage C --shortlist runs\<run>\stage_b_shortlist.txt
  --stage takes 1, B, C, D, E or F. Without --shortlist, stages B to F use the
  newest shortlist from the stage before. score and scorex only accept a full
  run (step 1), not a set of single-stage runs.

3. SCORE: rank the latest full run with the standard weighting
    python rank_aerofoil.py --stage score
  Writes score_rankings.csv and score_shortlist.txt.

4. SCORE-F: keep only the Stage F passers from the latest score run
    python rank_aerofoil.py --stage score-f
  Ranks and scores are not recalculated.

5. SCOREX: re-rank with your own weights and Re ranges (cached polars only)
    python rank_aerofoil.py --stage scorex --scorex-weights 60 20 10 10 --scorex-peak-re 20000 50000 --scorex-sum-re 20000 50000 --scorex-max-cl-re 20000 50000
  Weights: peak CL/CD, fixed-angle sum, sensitivity, max CL; they total 100.
  Ranges: MIN MAX within 10000-70000, in cached steps of 10000. A range is
  only required if a weight that uses it is non-zero (the peak range serves
  the first three weights). The default list is stage_e_shortlist.txt of the
  latest full run; --shortlist replaces it, for example with that run's
  stage_f_shortlist.txt.

6. PLOT: web page of the airfoil outlines
    python rank_aerofoil.py --stage plot
  Plots the latest score run (not score-f or scorex). To plot a scorex result:
    python rank_aerofoil.py --stage plot --shortlist runs\<scorex run>\scorex_shortlist.txt

To compare polar curves, see compare_polars.py.

OTHER OPTIONS (python rank_aerofoil.py --help lists all)
  --no-resume        recompute, ignoring cached results AND cached failures
  --workers N        parallel XFOIL tasks (default: CPU count)
  --timeout S        seconds per XFOIL run (default 60); raising it does not
                     retry a cached timeout
  --limit N          only the first N airfoils in the ZIP (quick trial)
  --stage1-re RE     Stage 1 Reynolds number (default 50000)
  --tip-chord-mm MM  Stage F tip chord (default 15)
  --min-feature-mm MM  Stage F minimum thickness (default 0.4)
"""

# Future annotations keep result and mapping type hints independent of the
# interpreter's ability to evaluate forward references while the script runs.
from __future__ import annotations

# Standard-library imports provide CLI parsing, thread dispatch, ZIP access,
# process execution, checkpoint I/O, metric math, and temporary work directories.
import argparse
import concurrent.futures
import csv
import hashlib
import html
import io
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, TextIO, Tuple
from uuid import uuid4


# Resolve inputs, cache, and the run-output root from the script's directory.
# This keeps shell working-directory changes from selecting different assets.
SCRIPT_DIR = Path(__file__).resolve().parent
# Inputs and outputs are anchored to the script directory, not the current shell.
XFOIL_ENV_NAME = "xfoil.exe"
ZIP_NAME = "coord_seligFmt.zip"
STAGE1_CHECKPOINT_NAME = "stage1_checkpoint.jsonl"
STAGE1_RANKING_NAME = "stage1_prefilter.csv"
STAGE1_SHORTLIST_NAME = "stage1_shortlist.txt"
STAGE_B_CHECKPOINT_NAME = "stage_b_checkpoint.jsonl"
STAGE_B_RANKING_NAME = "stage_b_prefilter.csv"
STAGE_B_SHORTLIST_NAME = "stage_b_shortlist.txt"
STAGE_C_CHECKPOINT_NAME = "stage_c_checkpoint.jsonl"
STAGE_C_RANKING_NAME = "stage_c_prefilter.csv"
STAGE_C_SHORTLIST_NAME = "stage_c_shortlist.txt"
STAGE_D_CHECKPOINT_NAME = "stage_d_checkpoint.jsonl"
STAGE_D_RANKING_NAME = "stage_d_prefilter.csv"
STAGE_D_SHORTLIST_NAME = "stage_d_shortlist.txt"
STAGE_E_CHECKPOINT_NAME = "stage_e_checkpoint.jsonl"
STAGE_E_RANKING_NAME = "stage_e_prefilter.csv"
STAGE_E_SHORTLIST_NAME = "stage_e_shortlist.txt"
STAGE_F_CHECKPOINT_NAME = "stage_f_checkpoint.jsonl"
STAGE_F_RESULTS_NAME = "stage_f_results.csv"
STAGE_F_SHORTLIST_NAME = "stage_f_shortlist.txt"
SCORE_RANKING_NAME = "score_rankings.csv"
SCORE_SHORTLIST_NAME = "score_shortlist.txt"
SCORE_F_RANKING_NAME = "score_f_rankings.csv"
SCORE_F_SHORTLIST_NAME = "score_f_shortlist.txt"
PLOT_NAME = "score_geometries.html"
ERROR_LOG_NAME = "run_errors.log"
CACHE_DB_NAME = "polar_cache.sqlite3"
RUNS_DIR_NAME = "runs"
# Both versions are part of the cache key, so bumping one makes old entries
# unreachable. Increment when XFOIL output parsing or physical-polar validation
# changes (polar), or when normalize_geometry changes (geometry).
POLAR_CACHE_VERSION = 1
GEOMETRY_CACHE_VERSION = 1
# Stages B, C, E and scorex all use STAGE_B_RE_VALUES (10k to 70k).
STAGE_B_RE_VALUES = tuple(range(10_000, 70_001, 10_000))
# Largest accepted difference between a coordinate file's chord and 1.
MAX_CHORD_ERROR = 0.05
# Stage F flags marking shapes that must not take part in score normalization.
BROKEN_GEOMETRY_FLAGS = frozenset(("BAD_CHORD", "GEOMETRY_ERROR"))
POLAR_FILENAME = "polar.pol"
# Windows STATUS_CONTROL_C_EXIT and POSIX SIGINT: the user stopped the run.
INTERRUPT_RETURN_CODES = (0xC000013A, -2)


# Polar keys are rounded angles; records retain the original alpha, CL, and CD.
# Result is a checkpoint- and CSV-compatible dictionary rather than a formal class.
Result = Dict[str, object]
# A polar record stores the original XFOIL alpha together with its CL and CD.
PolarRecord = Tuple[float, float, float]
# Members store a ZIP pathname and the exact Selig-format bytes supplied to XFOIL.
Members = Sequence[Tuple[str, bytes]]
# A task result ties every worker output back to its ZIP member and Reynolds number.
TaskResult = Tuple[str, int, Optional[Dict[float, PolarRecord]], List[str], str]
CachedPolarResult = Tuple[Optional[Dict[float, PolarRecord]], List[str], str]


class GeometryError(ValueError):
    """A coordinate file or its intersections cannot be evaluated safely."""


class NormalizedGeometry(NamedTuple):
    # points are rescaled so x runs exactly 0..1; the original x bounds are kept
    # so the file's own scale can be recovered (see original_chord).
    points: List[Tuple[float, float]]
    original_x_min: float
    original_x_max: float


class GeometryCache:
    """Persist normalized geometry independently of XFOIL and polar settings."""

    def __init__(self, database_path: Path, refresh: bool = False) -> None:
        # refresh (--no-resume): pretend entries are missing until this run has
        # rewritten them; _written records which keys are fresh.
        self._refresh = refresh
        self._written: set = set()
        self._connection = sqlite3.connect(str(database_path), timeout=30.0)
        try:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA busy_timeout=30000")
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS normalized_geometry ("
                "cache_key TEXT PRIMARY KEY, geometry_json TEXT NOT NULL, "
                "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            self._connection.commit()
        except sqlite3.Error:
            self._connection.close()
            raise

    @staticmethod
    def _cache_key(dat_bytes: bytes) -> str:
        return "{}:{}".format(GEOMETRY_CACHE_VERSION, hashlib.sha256(dat_bytes).hexdigest())

    def get(self, dat_bytes: bytes) -> Optional[NormalizedGeometry]:
        """Return cached geometry, or raise the cached GeometryError."""
        # None means "not cached": the caller then parses the file itself.
        cache_key = self._cache_key(dat_bytes)
        if self._refresh and cache_key not in self._written:
            return None
        row = self._connection.execute(
            "SELECT geometry_json FROM normalized_geometry WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        try:
            encoded = json.loads(row[0])
            # A cached parse failure is replayed as the same exception.
            if "error" in encoded:
                raise GeometryError(str(encoded["error"]))
            points = [(float(point[0]), float(point[1])) for point in encoded["points"]]
            x_min, x_max = float(encoded["original_x_min"]), float(encoded["original_x_max"])
            # Sanity-check the stored entry so a damaged row is never used.
            if (
                len(points) < 3 or not math.isfinite(x_min) or not math.isfinite(x_max)
                or not math.isfinite(x_max - x_min) or x_min >= x_max
                or any(not math.isfinite(x) or not math.isfinite(y) for x, y in points)
                or not math.isclose(min(x for x, _ in points), 0.0, abs_tol=1e-12)
                or not math.isclose(max(x for x, _ in points), 1.0, abs_tol=1e-12)
            ):
                raise ValueError("invalid normalized coordinates or original bounds")
            return NormalizedGeometry(points, x_min, x_max)
        except GeometryError:
            raise
        except (IndexError, KeyError, OverflowError, TypeError, ValueError) as exc:
            raise sqlite3.DatabaseError("invalid normalized geometry cache entry: {!r}".format(exc)) from exc

    def put(self, dat_bytes: bytes, geometry: NormalizedGeometry) -> None:
        encoded = json.dumps({
            "points": geometry.points,
            "original_x_min": geometry.original_x_min,
            "original_x_max": geometry.original_x_max,
        }, separators=(",", ":"), allow_nan=False)
        self._store(dat_bytes, encoded)

    def put_error(self, dat_bytes: bytes, error: GeometryError) -> None:
        self._store(dat_bytes, json.dumps({"error": str(error)}))

    def _store(self, dat_bytes: bytes, encoded: str) -> None:
        cache_key = self._cache_key(dat_bytes)
        self._connection.execute(
            "INSERT OR REPLACE INTO normalized_geometry (cache_key, geometry_json) VALUES (?, ?)",
            (cache_key, encoded),
        )
        self._connection.commit()
        self._written.add(cache_key)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "GeometryCache":
        return self

    def __exit__(self, _exc_type: object, _exc_value: object, _traceback: object) -> None:
        self.close()


class PolarCache:
    """Persist XFOIL polar results and failures, and reuse matching inputs.

    With refresh=True, entries from earlier runs are ignored and overwritten.
    """

    def __init__(self, database_path: Path, xfoil_path: Path, refresh: bool = False) -> None:
        self._refresh = refresh
        self._written: set = set()
        # The XFOIL binary is hashed once; a different xfoil.exe misses the cache.
        self._xfoil_sha256 = self._file_sha256(xfoil_path)
        # One connection is shared by all worker threads, guarded by the lock.
        self._connection = sqlite3.connect(str(database_path), timeout=30.0, check_same_thread=False)
        self._lock = threading.Lock()
        try:
            with self._lock:
                self._connection.execute("PRAGMA journal_mode=WAL")
                self._connection.execute("PRAGMA busy_timeout=30000")
                self._connection.execute(
                    "CREATE TABLE IF NOT EXISTS polar_cache ("
                    "cache_key TEXT PRIMARY KEY, result_json TEXT NOT NULL, "
                    "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
                )
                self._connection.commit()
        except sqlite3.Error:
            self._connection.close()
            raise

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _cache_key(self, dat_bytes: bytes, reynolds: int, commands: Optional[str] = None) -> str:
        # The key covers everything that can change a polar: coordinate bytes,
        # XFOIL binary, and the command script (which includes the Re). File
        # names are not included, so a renamed but identical file still hits.
        # The timeout is not included either: a cached timeout stays cached.
        inputs = (
            str(POLAR_CACHE_VERSION),
            hashlib.sha256(dat_bytes).hexdigest(),
            self._xfoil_sha256,
            hashlib.sha256(
                (build_xfoil_commands(reynolds) if commands is None else commands).encode("utf-8")
            ).hexdigest(),
        )
        return hashlib.sha256("\0".join(inputs).encode("ascii")).hexdigest()

    def get(
        self, dat_bytes: bytes, reynolds: int, commands: Optional[str] = None
    ) -> Optional[CachedPolarResult]:
        cache_key = self._cache_key(dat_bytes, reynolds, commands)
        with self._lock:
            # --no-resume: hide old entries until this run has rewritten them.
            if self._refresh and cache_key not in self._written:
                return None
            row = self._connection.execute(
                "SELECT result_json FROM polar_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
        if row is None:
            return None

        # Turn the stored JSON back into {angle: (alpha, CL, CD)}.
        try:
            cached = json.loads(row[0])
            encoded_records = cached["records"]
            records = None if encoded_records is None else {
                float(item[0]): (float(item[1]), float(item[2]), float(item[3]))
                for item in encoded_records
            }
            return records, list(cached["flags"]), str(cached["diagnostic"])
        except (IndexError, KeyError, OverflowError, TypeError, ValueError) as exc:
            raise sqlite3.DatabaseError("invalid polar cache entry: {!r}".format(exc)) from exc

    def put(
        self,
        dat_bytes: bytes,
        reynolds: int,
        result: CachedPolarResult,
        commands: Optional[str] = None,
    ) -> None:
        # records is None for a failed polar; flags/diagnostic say why.
        records, flags, diagnostic = result
        encoded_records = None if records is None else [
            [key, record[0], record[1], record[2]]
            for key, record in sorted(records.items())
        ]
        result_json = json.dumps({
            "records": encoded_records,
            "flags": flags,
            "diagnostic": diagnostic,
        }, separators=(",", ":"), sort_keys=True)
        cache_key = self._cache_key(dat_bytes, reynolds, commands)
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO polar_cache (cache_key, result_json) VALUES (?, ?)",
                (cache_key, result_json),
            )
            self._connection.commit()
            self._written.add(cache_key)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> "PolarCache":
        return self

    def __exit__(self, _exc_type: object, _exc_value: object, _traceback: object) -> None:
        self.close()


LAST_RUN_OUTPUT_DIR: Optional[Path] = None


def create_run_output_dir(script_dir: Path) -> Path:
    """Create a unique output directory for one invocation."""
    # Name = UTC timestamp plus a random suffix, so two runs never collide.
    runs_dir = script_dir / RUNS_DIR_NAME
    runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = runs_dir / "{}-{}".format(timestamp, uuid4().hex[:8])
    output_dir.mkdir()
    return output_dir


def find_latest_shortlist(script_dir: Path) -> Optional[Path]:
    """Find the newest generated Stage 1 shortlist, including a legacy root file."""
    # Check run folders newest first; fall back to a file beside the script.
    runs_dir = script_dir / RUNS_DIR_NAME
    if runs_dir.is_dir():
        run_dirs = sorted(
            (path for path in runs_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        for run_dir in run_dirs:
            shortlist = run_dir / STAGE1_SHORTLIST_NAME
            if shortlist.is_file():
                return shortlist
    legacy_shortlist = script_dir / STAGE1_SHORTLIST_NAME
    return legacy_shortlist if legacy_shortlist.is_file() else None


def find_latest_completed_shortlist(
    script_dir: Path, shortlist_name: str, checkpoint_name: str, ranking_name: str
) -> Optional[Path]:
    """Find the most recently written shortlist with its completed-stage files."""
    # "Latest" means by file modification time, not by the run folder's name.
    # Requiring all three files skips runs that stopped partway through a stage.
    runs_dir = script_dir / RUNS_DIR_NAME
    if not runs_dir.is_dir():
        return None
    candidates = [
        path / shortlist_name
        for path in runs_dir.iterdir()
        if path.is_dir()
        and (path / shortlist_name).is_file()
        and (path / checkpoint_name).is_file()
        and (path / ranking_name).is_file()
    ]
    return max(candidates, key=lambda path: path.stat().st_mtime_ns, default=None)


def find_latest_stage_b_shortlist(script_dir: Path) -> Optional[Path]:
    """Find the latest completed Stage B shortlist."""
    return find_latest_completed_shortlist(
        script_dir, STAGE_B_SHORTLIST_NAME, STAGE_B_CHECKPOINT_NAME, STAGE_B_RANKING_NAME
    )


def find_latest_stage_c_shortlist(script_dir: Path) -> Optional[Path]:
    """Find the latest completed Stage C shortlist."""
    return find_latest_completed_shortlist(
        script_dir, STAGE_C_SHORTLIST_NAME, STAGE_C_CHECKPOINT_NAME, STAGE_C_RANKING_NAME
    )


def find_latest_stage_d_shortlist(script_dir: Path) -> Optional[Path]:
    """Find the latest completed Stage D shortlist."""
    return find_latest_completed_shortlist(
        script_dir, STAGE_D_SHORTLIST_NAME, STAGE_D_CHECKPOINT_NAME, STAGE_D_RANKING_NAME
    )


def find_latest_stage_e_shortlist(script_dir: Path) -> Optional[Path]:
    """Find the latest completed Stage E shortlist."""
    return find_latest_completed_shortlist(
        script_dir, STAGE_E_SHORTLIST_NAME, STAGE_E_CHECKPOINT_NAME, STAGE_E_RANKING_NAME
    )


def resolve_xfoil(script_dir: Path) -> Optional[Path]:
    """Return the absolute path to xfoil.exe, or None if it cannot be found."""
    # Prefer the documented same-directory executable so workers are deterministic.
    local = script_dir / XFOIL_ENV_NAME
    if local.is_file():
        return local.resolve()

    # shutil.which also searches system PATH and supports executable extensions.
    found = shutil.which(XFOIL_ENV_NAME)
    if found:
        return Path(found).resolve()

    # Explicit None lets the caller record a clear configuration error.
    return None


def build_xfoil_commands(reynolds: int) -> str:
    """Return the keystrokes that make XFOIL write one polar.pol at this Re."""
    # Blank commands exit XFOIL submenus or accept its default filenames.
    commands = [
        # Disable plotting, then load and repanel the task's isolated foil.dat.
        "PLOP",
        "G",
        "",
        "LOAD foil.dat",
        "PANE",
        # Enter viscous operation, set the requested Re and VPAR N value.
        "OPER",
        "VISC {}".format(reynolds),
        "VPAR",
        # N is the e^N transition criterion (turbulence level); lower it to
        # model a noisier flow with earlier transition.
        "N 9",
        "",
        # Maximum solver iterations per angle before it counts as unconverged.
        "ITER 200",
        # PACC starts recording before the positive and negative angle sweeps.
        "PACC",
        POLAR_FILENAME,
        "",
        # ASEQ start end step: sweeping outward from 0 deg lets each angle start
        # from its neighbour's solution, which helps convergence.
        "ASEQ 0 12 0.5",
        # Reset the boundary-layer state before sweeping towards negative alpha.
        "INIT",
        "ASEQ 0 -8 -0.5",
        # Toggle PACC off and quit the process.
        "PACC",
        "",
        "QUIT",
    ]
    # Trailing newline causes XFOIL to consume every menu command completely.
    return "\n".join(commands) + "\n"


def build_stage_d_commands(reynolds: int, alpha: float) -> str:
    """Extend the usual polar and retry the two sensitivity angles."""
    # Widen the sweeps (rounded to 0.5 deg) so alpha +/- 3 is always covered.
    upper = max(12.0, math.ceil((alpha + 3.0) * 2.0) / 2.0)
    lower = min(-8.0, math.floor((alpha - 3.0) * 2.0) / 2.0)
    commands = build_xfoil_commands(reynolds)
    commands = commands.replace("ASEQ 0 12 0.5", "ASEQ 0 {:.2f} 0.5".format(upper))
    commands = commands.replace("ASEQ 0 -8 -0.5", "ASEQ 0 {:.2f} -0.5".format(lower))
    # For each of the three needed angles: reset the boundary layer, march up to
    # the angle again, then request it directly with ALFA as a second chance.
    retry = []
    for target in (alpha - 3.0, alpha, alpha + 3.0):
        step = 0.5 if target >= 0.0 else -0.5
        retry.extend(("INIT", "ASEQ 0 {:.2f} {}".format(target, step), "ALFA {:.2f}".format(target)))
    # Splice the retries in just before the closing PACC, so they are recorded.
    return commands.replace("\nPACC\n\nQUIT\n", "\n" + "\n".join(retry) + "\nPACC\n\nQUIT\n")


def parse_polar(text: str) -> Dict[float, Tuple[float, float, float]]:
    """Parse .pol text into {rounded alpha: (alpha, CL, CD)}.

    Only checks that the numbers are finite; execute_polar judges the physics.
    """
    records: Dict[float, Tuple[float, float, float]] = {}
    # XFOIL writes a text table, so inspect each line independently and ignore
    # headers, separators, and any row that cannot supply all three aerodynamic values.
    for line in text.splitlines():
        fields = line.strip().split()
        if len(fields) < 3:
            continue
        try:
            # Parsing only the first three columns avoids depending on trailing labels.
            alpha = float(fields[0])
            cl = float(fields[1])
            cd = float(fields[2])
        except (TypeError, ValueError):
            continue
        # Finite values are required because NaN or infinity would break sorting,
        # peak selection, normalization, and JSON-compatible output.
        if not all(math.isfinite(value) for value in (alpha, cl, cd)):
            continue

        # Two decimal rounding makes 0.0 from separate sweeps a stable key.
        key = round(alpha, 2)
        if key not in records:
            records[key] = (alpha, cl, cd)
    return records


def execute_polar(
    xfoil_path: Path,
    temp_dir: Path,
    reynolds: int,
    timeout_seconds: float,
    commands: Optional[str] = None,
) -> Tuple[Optional[Dict[float, Tuple[float, float, float]]], List[str], str]:
    """Run XFOIL once in temp_dir and return (records, flags, diagnostic).

    records is None on any failure, and the flags say which one.
    """
    flags: List[str] = []
    log_lines: List[str] = []
    # STEP 1: clear any old polar so it cannot be mistaken for this run's output.
    # PACC writes into this fixed filename in the task-local working directory,
    # so every Reynolds result is kept separate from every other worker.
    polar_path = temp_dir / POLAR_FILENAME

    # Removing stale data is essential because PACC may otherwise leave a
    # previous .pol file in place if XFOIL crashes before creating it.
    try:
        if polar_path.exists():
            polar_path.unlink()
    except OSError as exc:
        flags.append("XFOIL_POLAR_CLEAN_ERROR")
        log_lines.append("Re={} could not remove stale polar.pol: {}".format(reynolds, exc))

    proc: Optional[subprocess.Popen[str]] = None
    try:
        # STEP 2: start XFOIL and type the commands into it.
        # Popen plus communicate is used instead of subprocess.run so TimeoutExpired
        # can explicitly kill the exact process as required.
        proc = subprocess.Popen(
            [str(xfoil_path)],
            cwd=str(temp_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # Feeding the complete command protocol lets XFOIL run unattended,
            # including both positive and negative angle sweeps for this Reynolds number.
            stdout, stderr = proc.communicate(
                build_xfoil_commands(reynolds) if commands is None else commands,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            # Reap the killed child and drain its pipes before returning.
            proc.kill()
            proc.communicate()
            flag = "TIMEOUT_RE_{}".format(reynolds)
            flags.append(flag)
            log_lines.append("Re={} hard timeout after {}s".format(reynolds, timeout_seconds))
            return None, flags, "\n".join(log_lines)

        # STEP 3: check that the process ended properly and wrote something.
        # An interrupt is not a solver failure; abort so it is never cached.
        if proc.returncode in INTERRUPT_RETURN_CODES:
            raise KeyboardInterrupt

        # A failed process cannot produce a trustworthy polar for this task.
        if proc.returncode != 0:
            flags.append("CRASH_RE_{}".format(reynolds))
            detail = (stderr or "")[-2000:].strip().replace("\n", " | ")
            log_lines.append("Re={} exit code {} stderr={} stdout_tail={}".format(
                reynolds, proc.returncode, detail, (stdout or "")[-500:].replace("\n", " | ")
            ))
            return None, flags, "\n".join(log_lines)

        # A zero exit status alone does not guarantee XFOIL wrote a polar.
        if not polar_path.is_file():
            flags.append("MISSING_POL_RE_{}".format(reynolds))
            log_lines.append("Re={} missing polar.pol".format(reynolds))
            return None, flags, "\n".join(log_lines)

        # Require a nonempty file; stale-file cleanup failures are flagged above.
        raw = polar_path.read_text(encoding="utf-8", errors="replace")
        if not raw.strip():
            flags.append("EMPTY_POL_RE_{}".format(reynolds))
            log_lines.append("Re={} empty polar.pol".format(reynolds))
            return None, flags, "\n".join(log_lines)

        # STEP 4: read the rows from the file.
        records = parse_polar(raw)
        if not records:
            flags.append("MALFORMED_POL_RE_{}".format(reynolds))
            log_lines.append("Re={} polar.pol contained no valid alpha/CL/CD rows".format(reynolds))
            return None, flags, "\n".join(log_lines)

        # STEP 5: physics check.
        # Reject the entire Re polar if XFOIL drops onto an unphysical low-CD branch
        # (below 85% of 2-sided Blasius laminar flat-plate drag: 2 * 1.328 / sqrt(Re))
        # or exceeds a plausible CL/CD ceiling for low-Re flows.
        # One bad row discards the whole Re: it suggests the sweep jumped onto a
        # false solution, so neighbouring rows cannot be trusted either.
        blasius_cd = 2.656 / math.sqrt(reynolds)
        cd_floor = 0.85 * blasius_cd
        cl_cd_ceiling = 150.0 if reynolds <= 200_000 else 500.0

        bad_rows = [
            (alpha, cl, cd)
            for alpha, cl, cd in records.values()
            if cd <= 0.0 or cd < cd_floor or abs(cl / cd) > cl_cd_ceiling
        ]
        if bad_rows:
            flags.append("UNPHYSICAL_POL_RE_{}".format(reynolds))
            log_lines.append(
                "Re={} rejected polar ({} unphysical rows; cd_floor={:.5f}, max_abs_cl_cd={:.1f})".format(
                    reynolds, len(bad_rows), cd_floor, cl_cd_ceiling
                )
            )
            return None, flags, "\n".join(log_lines)

        return records, flags, "\n".join(log_lines)

    except (OSError, subprocess.SubprocessError) as exc:
        # Access violations and other Windows process/OSError failures are isolated here.
        if proc is not None:
            try:
                proc.kill()
            except OSError as kill_exc:
                log_lines.append("Re={} could not kill XFOIL: {!r}".format(reynolds, kill_exc))
        flags.append("CRASH_RE_{}".format(reynolds))
        log_lines.append("Re={} XFOIL OS/subprocess error: {!r}".format(reynolds, exc))
        return None, flags, "\n".join(log_lines)


def lookup_cl_cd(records: Mapping[float, Tuple[float, float, float]], alpha: float) -> Optional[float]:
    """Return CL/CD at this angle, or None. No interpolation between angles."""
    key = round(alpha, 2)
    record = records.get(key)
    if record is None:
        return None
    cd = record[2]
    if cd <= 0.0:
        return None
    return record[1] / cd


def run_isolated_polar(
    dat_bytes: bytes,
    xfoil_path: Path,
    reynolds: int,
    timeout_seconds: float,
    cache: Optional[PolarCache] = None,
    commands: Optional[str] = None,
) -> CachedPolarResult:
    """Return the cached outcome, or run XFOIL once and cache success or failure."""
    # The single gateway to XFOIL for every stage. A cached failure counts as a
    # hit, so it is not retried. Ctrl+C raises KeyboardInterrupt, which is not an
    # Exception subclass, so it escapes below and nothing is cached.
    cached = cache.get(dat_bytes, reynolds, commands) if cache is not None else None
    if cached is not None:
        return cached
    try:
        with tempfile.TemporaryDirectory(prefix="rank_aerofoil_") as tmp:
            # Isolate all files per task so different Reynolds numbers can overlap.
            temp_dir = Path(tmp)
            (temp_dir / "foil.dat").write_bytes(dat_bytes)
            extra = () if commands is None else (commands,)
            result = execute_polar(xfoil_path, temp_dir, reynolds, timeout_seconds, *extra)
    except Exception as exc:
        result = None, ["WORKER_EXCEPTION"], "Re={} WORKER_EXCEPTION: {!r}".format(reynolds, exc)
    if cache is not None:
        cache.put(dat_bytes, reynolds, result, commands)
    return result


def run_single_re_task(
    dat_filename: str,
    dat_bytes: bytes,
    xfoil_path: Path,
    reynolds: int,
    timeout_seconds: float,
    cache: Optional[PolarCache] = None,
) -> TaskResult:
    """Get one airfoil/Re polar and tag the result with its name and Re."""
    records, flags, diagnostic = run_isolated_polar(
        dat_bytes, xfoil_path, reynolds, timeout_seconds, cache
    )
    return dat_filename, reynolds, records, flags, diagnostic


def iter_re_results(
    members: Members,
    reynolds_values: Sequence[int],
    xfoil_path: Path,
    timeout_seconds: float,
    workers: int,
    cache: Optional[PolarCache] = None,
) -> Iterator[TaskResult]:
    """Run every airfoil x Re task in parallel, yielding results as they finish."""
    # STEP 1: build a lazy list of every (airfoil, Re) combination.
    # Keep one immutable byte string per member while expanding its Re tasks.
    # The nested generator order is ZIP member first, Reynolds number second,
    # while future completion determines the order in which results are yielded.
    tasks = iter(
        (name, data, reynolds)
        for name, data in members
        for reynolds in reynolds_values
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures: Dict[concurrent.futures.Future[TaskResult], Tuple[str, int]] = {}
        exhausted = False
        while futures or not exhausted:
            # STEP 2: top up the queue.
            # Keep enough queued tasks to use all workers without queuing the ZIP.
            while not exhausted and len(futures) < workers * 2:
                try:
                    name, data, reynolds = next(tasks)
                except StopIteration:
                    exhausted = True
                    break
                future = executor.submit(
                    run_single_re_task, name, data, xfoil_path, reynolds, timeout_seconds, cache
                )
                futures[future] = (name, reynolds)
            if not futures:
                break
            # STEP 3: wait for at least one task to finish and hand it back.
            done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                # The saved name/Re pair identifies even a failed future.
                name, reynolds = futures.pop(future)
                try:
                    result = future.result()
                except sqlite3.Error:
                    raise
                except Exception as exc:
                    result = (name, reynolds, None, ["WORKER_EXCEPTION"],
                              "Re={} WORKER_FUTURE_EXCEPTION: {!r}".format(reynolds, exc))
                yield result


def read_checkpoint(checkpoint_path: Path) -> Dict[str, Result]:
    """Load a JSON Lines checkpoint as {dat_filename: result}."""
    # Stages resume from the checkpoint in their *own* output folder. main() makes
    # a new folder each time, so in normal use that is empty and reuse comes from
    # the SQLite cache. This is also used to read a previous stage's results.
    completed: Dict[str, Result] = {}
    if not checkpoint_path.is_file():
        return completed
    # JSON Lines lets each completed profile be flushed and recovered incrementally.
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                dat_filename = item.get("dat_filename")
                # The last complete entry for a member is the resume candidate.
                if isinstance(dat_filename, str):
                    completed[dat_filename] = item
            except json.JSONDecodeError as exc:
                report_issue(checkpoint_path.parent, "WARN: invalid checkpoint {} line {}: {}".format(
                    checkpoint_path, line_no, exc))
                continue
    return completed


def zip_member_is_airfoil(filename: str) -> bool:
    """True for a .dat file that is not hidden and not inside __MACOSX."""
    # Split into folder/file parts so each one can be checked.
    normalized = filename.replace("\\", "/")
    components = [component for component in normalized.split("/") if component]
    if not components:
        return False
    if "__MACOSX" in components:
        return False
    if any(component.startswith(".") for component in components):
        return False
    if not components[-1].lower().endswith(".dat"):
        return False
    return True


def append_log_message(output_dir: Path, message: str) -> None:
    """Append a message to this run's error log without printing it."""
    with (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def report_issue(output_dir: Path, message: str) -> None:
    """Print a message to stderr and also append it to the error log."""
    print(message, file=sys.stderr, flush=True)
    append_log_message(output_dir, message)


def append_checkpoint(checkpoint_handle: TextIO, result: Result) -> None:
    """Write one result as a JSON line, flushed at once so it survives a crash."""
    checkpoint_handle.write(json.dumps(result, sort_keys=True) + "\n")
    checkpoint_handle.flush()


def append_error_log(log_handle: TextIO, dat_filename: str, lines: Sequence[str]) -> None:
    """Write the non-empty lines to the log (callers include the airfoil name)."""
    for line in lines:
        if line:
            log_handle.write("{}\n".format(line))
    log_handle.flush()


class LoggingArgumentParser(argparse.ArgumentParser):
    """Log invalid CLI arguments before argparse reports them and exits."""

    def error(self, message: str) -> None:
        """Append the argument error and preserve argparse's stderr behavior."""
        global LAST_RUN_OUTPUT_DIR
        try:
            LAST_RUN_OUTPUT_DIR = create_run_output_dir(SCRIPT_DIR)
            append_log_message(LAST_RUN_OUTPUT_DIR, "{}: error: {}".format(self.prog, message))
        except OSError as exc:
            print("ERROR: could not write argument error to log: {!r}".format(exc),
                  file=sys.stderr, flush=True)
        super().error(message)


def parse_args() -> argparse.Namespace:
    """Read and validate the command-line options."""
    # STEP 1: declare the options.
    # ArgumentParser is subclassed so each invalid invocation gets its own log.
    parser = LoggingArgumentParser(description="Parallel XFOIL airfoil screening and ranking")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N airfoils")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Parallel Reynolds task count")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-Re XFOIL timeout in seconds")
    parser.add_argument("--stage", choices=("1", "B", "C", "D", "E", "F", "score", "scorex", "score-f", "plot", "all", "both"), default="all",
                        help="Run one stage, score or plot the latest results, or run all stages 1/B/C/D/E/F "
                             "(both is an alias for all)")
    parser.add_argument("--stage1-re", type=int, default=50_000, help="Stage 1 Reynolds number (default: 50000)")
    parser.add_argument(
        "--keep-pct",
        type=float,
        default=50.0,
        help="Percentage of passing Stage 1 profiles retained (default: 50)",
    )
    parser.add_argument(
        "--stage-b-keep-pct",
        type=float,
        default=50.0,
        help="Percentage of eligible Stage B profiles retained (default: 50)",
    )
    parser.add_argument(
        "--stage-c-keep-pct",
        type=float,
        default=50.0,
        help="Percentage of Stage C profiles retained (default: 50)",
    )
    parser.add_argument(
        "--stage-d-keep-pct",
        type=float,
        default=50.0,
        help="Percentage of passing Stage D profiles retained (default: 50)",
    )
    parser.add_argument(
        "--stage-e-keep-pct",
        type=float,
        default=50.0,
        help="Percentage of passing Stage E profiles retained (default: 50)",
    )
    parser.add_argument("--tip-chord-mm", type=float, default=15.0,
                        help="Stage F tip chord in mm (default: 15)")
    parser.add_argument("--min-feature-mm", type=float, default=0.4,
                        help="Stage F minimum thickness in mm (default: 0.4)")
    parser.add_argument("--shortlist", type=Path, default=None,
                        help="Input shortlist for standalone Stage B, C, D, E, F, scorex, or a scorex plot")
    parser.add_argument("--scorex-weights", type=float, nargs=4, metavar=("PEAK", "SUM", "SENSITIVITY", "MAXCL"),
                        help="Scorex component weights as percentages totaling 100")
    parser.add_argument("--scorex-peak-re", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Scorex peak CL/CD Re range, inclusive (use equal endpoints for one Re)")
    parser.add_argument("--scorex-sum-re", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Scorex fixed-angle sum Re range, inclusive")
    parser.add_argument("--scorex-max-cl-re", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Scorex maximum CL Re range, inclusive")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore results and errors cached by earlier runs, recompute, and overwrite them",
    )
    args = parser.parse_args()

    # STEP 2: validate. Everything below rejects invalid or contradictory options
    # before any work. parser.error() logs the message and exits.
    if args.stage == "scorex":
        if args.limit is not None or args.no_resume:
            parser.error("--stage scorex does not support --limit or --no-resume")
        weights = args.scorex_weights
        if weights is None or any(not math.isfinite(w) or w < 0 or w > 100 for w in weights) or not math.isclose(sum(weights), 100.0, rel_tol=0.0, abs_tol=1e-9):
            parser.error("--scorex-weights must contain four nonnegative percentages totaling 100")
        ranges = (
            ("--scorex-peak-re", args.scorex_peak_re, any(weights[:3])),
            ("--scorex-sum-re", args.scorex_sum_re, weights[1] > 0),
            ("--scorex-max-cl-re", args.scorex_max_cl_re, weights[3] > 0),
        )
        for option, bounds, required in ranges:
            if required and bounds is None:
                parser.error("{} is required for its enabled components".format(option))
            if bounds is not None and (
                bounds[0] < STAGE_B_RE_VALUES[0] or bounds[1] > STAGE_B_RE_VALUES[-1]
                or bounds[0] > bounds[1]
                or not any(bounds[0] <= value <= bounds[1] for value in STAGE_B_RE_VALUES)
            ):
                parser.error("{} must be within 10000-70000 and contain a cached 10000-step Re".format(option))
    elif any(value is not None for value in (
        args.scorex_weights, args.scorex_peak_re, args.scorex_sum_re, args.scorex_max_cl_re
    )):
        parser.error("--scorex-* options require --stage scorex")
    if args.stage in ("score", "score-f") and (args.shortlist is not None or args.limit is not None):
        parser.error("--stage {} selects the latest complete run; --shortlist and --limit are not supported".format(
            args.stage
        ))
    if args.stage == "plot" and args.limit is not None:
        parser.error("--stage plot does not support --limit")
    if args.limit is not None:
        args.limit = max(0, args.limit)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        parser.error("--timeout must be greater than 0")
    if args.stage1_re <= 0:
        parser.error("--stage1-re must be greater than 0")
    if not math.isfinite(args.keep_pct) or not 0.0 < args.keep_pct <= 100.0:
        parser.error("--keep-pct must be greater than 0 and at most 100")
    if not math.isfinite(args.stage_b_keep_pct) or not 0.0 < args.stage_b_keep_pct <= 100.0:
        parser.error("--stage-b-keep-pct must be greater than 0 and at most 100")
    if not math.isfinite(args.stage_c_keep_pct) or not 0.0 < args.stage_c_keep_pct <= 100.0:
        parser.error("--stage-c-keep-pct must be greater than 0 and at most 100")
    if not math.isfinite(args.stage_d_keep_pct) or not 0.0 < args.stage_d_keep_pct <= 100.0:
        parser.error("--stage-d-keep-pct must be greater than 0 and at most 100")
    if not math.isfinite(args.stage_e_keep_pct) or not 0.0 < args.stage_e_keep_pct <= 100.0:
        parser.error("--stage-e-keep-pct must be greater than 0 and at most 100")
    if not math.isfinite(args.tip_chord_mm) or args.tip_chord_mm <= 0.0:
        parser.error("--tip-chord-mm must be finite and greater than 0")
    if not math.isfinite(args.min_feature_mm) or args.min_feature_mm <= 0.0:
        parser.error("--min-feature-mm must be finite and greater than 0")
    ratio = args.min_feature_mm / args.tip_chord_mm
    if not 0.0 < ratio < 1.0 or not 0.0 < 1.0 - ratio < 1.0:
        parser.error("--min-feature-mm / --tip-chord-mm must produce two stations strictly inside the chord")
    return args


def count_timeout_errors(result: Mapping[str, object]) -> int:
    """Count the TIMEOUT_RE_* flags in one result (used in progress lines)."""
    flags = result.get("flags", [])
    if not isinstance(flags, (list, tuple, set)):
        return 0
    return sum(1 for flag in flags if str(flag).startswith("TIMEOUT_RE_"))


def has_airfoil_error(result: Mapping[str, object]) -> bool:
    """True if any flag is an execution failure (MISSING_RE_* etc. are not)."""
    flags = result.get("flags", [])
    if not isinstance(flags, (list, tuple, set)):
        return False
    return any(
        str(flag).startswith((
            "CRASH_RE_", "TIMEOUT_RE_", "MISSING_POL_RE_", "MALFORMED_POL_RE_",
            "EMPTY_POL_RE_", "UNPHYSICAL_POL_RE_", "XFOIL_POLAR_CLEAN_ERROR",
        ))
        or str(flag) == "WORKER_EXCEPTION"
        for flag in flags
    )


def run_stage1_prefilter(
    members: Members,
    xfoil_path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    cache: Optional[PolarCache] = None,
) -> None:
    """Cheap first cut: one Re per airfoil, keep the best by peak CL/CD."""
    # STEP 1: reload anything already finished in this output folder.
    # Checkpoints are append-only unless a fresh run was explicitly requested.
    checkpoint_path = output_dir / STAGE1_CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    # Ignore stale airfoils and results produced at a different screening Re.
    results: Dict[str, Result] = {
        name: previous[name] for name, _ in members
        if name in previous and previous[name].get("stage1_re") == args.stage1_re
    }
    # Accept legacy checkpoint keys without rewriting the append-only file.
    for result in results.values():
        for key in ("max_cl_cd", "opt_alpha", "converged"):
            legacy_key = key + "_50k"
            if key not in result and legacy_key in result:
                result[key] = result[legacy_key]
    # Resumed results count toward progress, but not towards this run's rate.
    initial_count = len(results)
    pending = [(name, data) for name, data in members if name not in results]
    timeouts = sum(count_timeout_errors(result) for result in results.values())
    errors = sum(has_airfoil_error(result) for result in results.values())
    start = time.monotonic()

    # STEP 2: run XFOIL for the rest, handling each result as it arrives.
    mode = "w" if args.no_resume else "a"
    with checkpoint_path.open(mode, encoding="utf-8") as checkpoint, \
            (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
        for name, reynolds, records, flags, diagnostic in iter_re_results(
            pending, (args.stage1_re,), xfoil_path, args.timeout, args.workers, cache
        ):
            # Retain only a positive efficiency peak; failed sweeps score zero.
            best_ratio = 0.0
            opt_alpha = 0.0
            for key in sorted(records or {}):
                alpha, cl, cd = (records or {})[key]
                if cd > 0.0 and cl / cd > best_ratio:
                    best_ratio = cl / cd
                    opt_alpha = alpha
            # Convergence means an accepted polar; passing also needs CL/CD > 0.
            result: Result = {
                "dat_filename": name,
                "airfoil_name": Path(name).stem,
                "stage1_re": reynolds,
                "max_cl_cd": best_ratio,
                "opt_alpha": opt_alpha,
                "converged": bool(records),
                "flags": sorted(set(flags)),
            }
            # Flush each result and its diagnostics before advancing progress.
            append_checkpoint(checkpoint, result)
            log_lines = ["{} {}".format(name, diagnostic)] if diagnostic else []
            if flags:
                log_lines.append("{} EXECUTION_FLAGS: {}".format(name, ";".join(sorted(set(flags)))))
            if log_lines:
                append_error_log(log, name, log_lines)
            results[name] = result
            timeouts += count_timeout_errors(result)
            errors += has_airfoil_error(result)
            elapsed = time.monotonic() - start
            # Estimate remaining time from newly completed work, not resumed work.
            newly_completed = len(results) - initial_count
            rate = newly_completed / elapsed if elapsed > 0.0 else 0.0
            eta = (len(members) - len(results)) / rate if rate > 0.0 else 0.0
            print("[Stage 1] {} | {}/{} completed | Re={} | max_cl_cd={:.4f} | "
                  "elapsed {:.1f}s | ETA {:.1f}s | timeouts={} | errors={}".format(
                      name, len(results), len(members), reynolds, best_ratio, elapsed, eta, timeouts, errors
                  ), flush=True)

    # STEP 3: rank all airfoils and write the CSV.
    # Preserve ZIP order on ties, independent of thread completion order.
    ranked = [results[name] for name, _ in members if name in results]
    ranked.sort(key=lambda item: (bool(item["converged"]), float(item["max_cl_cd"])), reverse=True)
    columns = ("stage1_rank", "airfoil_name", "dat_filename", "stage1_re", "max_cl_cd",
               "opt_alpha", "converged", "flags")
    with (output_dir / STAGE1_RANKING_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for index, result in enumerate(ranked, 1):
            row = dict(result)
            row["stage1_rank"] = index
            row["flags"] = ";".join(str(flag) for flag in result["flags"])
            writer.writerow(row)

    # STEP 4: write the shortlist of the best airfoils.
    # Calculate the percentage from passing profiles, not all screened profiles.
    passing = [
        item for item in ranked
        if bool(item["converged"]) and float(item["max_cl_cd"]) > 0.0
    ]
    # Rounding up retains one profile for any nonempty passing set and keep > 0.
    keep_count = math.ceil(len(passing) * args.keep_pct / 100.0)
    selected = passing[:keep_count]
    shortlist_path = output_dir / STAGE1_SHORTLIST_NAME
    with shortlist_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in selected:
            handle.write(str(item["dat_filename"]) + "\n")
    cutoff = "{:.4f}".format(float(selected[-1]["max_cl_cd"])) if selected else "none"
    print("[Stage 1] Shortlisted {} airfoils | Re={} | cutoff max_cl_cd={} | {}".format(
        len(selected), args.stage1_re, cutoff, shortlist_path), flush=True)


def read_ordered_shortlist(shortlist_path: Path) -> List[str]:
    """Read unique shortlisted names in their original order."""
    # dict.fromkeys removes duplicates while keeping order (a set would not).
    return list(dict.fromkeys(
        line.strip() for line in shortlist_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ))


def run_stage_b_prefilter(
    members: Members,
    shortlist_path: Path,
    xfoil_path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    cache: Optional[PolarCache] = None,
) -> None:
    """Sweep the Stage 1 shortlist over seven Reynolds numbers and filter it.

    A profile is eligible when at least one accepted Re polar has a positive
    CL/CD. Failed or non-positive Re values remain visible in the output but do
    not prevent the profile from being ranked by its best available value.
    """
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage B shortlist not found: {}".format(shortlist_path))

    # STEP 1: pick the shortlisted airfoils out of the ZIP members.
    shortlist_order = read_ordered_shortlist(shortlist_path)
    shortlist = set(shortlist_order)
    selected = [(name, data) for name, data in members if name in shortlist]
    available_names = {name for name, _ in selected}
    for name in sorted(shortlist - available_names):
        message = "WARN: Stage B shortlist member not found in selected ZIP inputs: {}".format(name)
        print(message, file=sys.stderr, flush=True)
        with (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
            log.write(message + "\n")

    # STEP 2: reload finished airfoils.
    # Stages B to E share this shape: load finished results, run only the rest,
    # fold each XFOIL reply into a per-airfoil record, save the record once all
    # its Re values are in, then rank everything and keep the top percentage.
    checkpoint_path = output_dir / STAGE_B_CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    results: Dict[str, Result] = {
        name: previous[name] for name, _ in selected if name in previous
    }
    initial_count = len(results)
    pending = [(name, data) for name, data in selected if name not in results]
    # remaining counts outstanding Re runs; partial holds unfinished records.
    remaining = {name: len(STAGE_B_RE_VALUES) for name, _ in pending}
    partial: Dict[str, Result] = {}
    timeouts = sum(count_timeout_errors(result) for result in results.values())
    errors = sum(has_airfoil_error(result) for result in results.values())
    start = time.monotonic()
    mode = "w" if args.no_resume else "a"

    with checkpoint_path.open(mode, encoding="utf-8") as checkpoint, \
            (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
        for name, reynolds, records, flags, diagnostic in iter_re_results(
            pending, STAGE_B_RE_VALUES, xfoil_path, args.timeout, args.workers, cache
        ):
            # STEP 3: first reply for this airfoil creates an empty record.
            if name not in partial:
                result: Result = {
                    "dat_filename": name,
                    "airfoil_name": Path(name).stem,
                    "best_cl_cd": 0.0,
                    "best_re": None,
                    "best_opt_alpha": None,
                    "flags": [],
                }
                for value in STAGE_B_RE_VALUES:
                    result["max_cl_cd_{}".format(value)] = 0.0
                    result["opt_alpha_{}".format(value)] = None
                    result["converged_{}".format(value)] = False
                partial[name] = result

            # This Re's best CL/CD over all converged angles (0 if none).
            best_ratio = 0.0
            opt_alpha: Optional[float] = None
            for key in sorted(records or {}):
                alpha, cl, cd = (records or {})[key]
                if cd > 0.0 and cl / cd > best_ratio:
                    best_ratio = cl / cd
                    opt_alpha = alpha

            result = partial[name]
            result["max_cl_cd_{}".format(reynolds)] = best_ratio
            result["opt_alpha_{}".format(reynolds)] = opt_alpha
            result["converged_{}".format(reynolds)] = bool(records)
            result["flags"] = list(result["flags"]) + list(flags)
            # Track the best Re so far; ties go to the lower Re so the outcome
            # does not depend on which thread finished first.
            current_best = float(result["best_cl_cd"])
            current_re = result["best_re"]
            if best_ratio > current_best or (
                best_ratio > 0.0 and best_ratio == current_best
                and (current_re is None or reynolds < int(current_re))
            ):
                result["best_cl_cd"] = best_ratio
                result["best_re"] = reynolds
                result["best_opt_alpha"] = opt_alpha

            if diagnostic:
                append_error_log(log, name, ["{} {}".format(name, diagnostic)])
            if flags:
                append_error_log(log, name, [
                    "{} EXECUTION_FLAGS: {}".format(name, ";".join(sorted(set(flags))))
                ])

            # STEP 4: once all seven Re are in, save the airfoil.
            remaining[name] -= 1
            if remaining[name] != 0:
                continue

            result["flags"] = sorted(set(str(flag) for flag in result["flags"]))
            result["eligible"] = float(result["best_cl_cd"]) > 0.0
            append_checkpoint(checkpoint, result)
            results[name] = result
            timeouts += count_timeout_errors(result)
            errors += has_airfoil_error(result)
            elapsed = time.monotonic() - start
            newly_completed = len(results) - initial_count
            rate = newly_completed / elapsed if elapsed > 0.0 else 0.0
            eta = (len(selected) - len(results)) / rate if rate > 0.0 else 0.0
            best_re = result["best_re"] if result["best_re"] is not None else "none"
            print("[Stage B] {} | {}/{} completed | best_cl_cd={:.4f} at Re={} | "
                  "elapsed {:.1f}s | ETA {:.1f}s | timeouts={} | errors={}".format(
                      name, len(results), len(selected), float(result["best_cl_cd"]),
                      best_re, elapsed, eta, timeouts, errors
                  ), flush=True)

    # STEP 5: rank by the best CL/CD (highest first) and write the CSV.
    ranked = [results[name] for name, _ in selected if name in results]
    ranked.sort(
        key=lambda item: (bool(item.get("eligible")), float(item["best_cl_cd"])),
        reverse=True,
    )
    # Ranking decides who survives, but files are written in the incoming
    # (Stage 1) order; stage_b_rank records the ranking. Same in later stages.
    ranks = {str(result["dat_filename"]): index for index, result in enumerate(ranked, 1)}
    ordered_results = [results[name] for name in shortlist_order if name in results]
    columns = ["stage_b_rank", "airfoil_name", "dat_filename", "best_cl_cd",
               "best_re", "best_opt_alpha"]
    for reynolds in STAGE_B_RE_VALUES:
        columns.extend((
            "max_cl_cd_{}".format(reynolds),
            "opt_alpha_{}".format(reynolds),
            "converged_{}".format(reynolds),
        ))
    columns.extend(("eligible", "flags"))
    ranking_path = output_dir / STAGE_B_RANKING_NAME
    with ranking_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for result in ordered_results:
            row = dict(result)
            row["stage_b_rank"] = ranks[str(result["dat_filename"])]
            row["flags"] = ";".join(str(flag) for flag in result["flags"])
            writer.writerow(row)

    # STEP 6: keep the top percentage of eligible airfoils.
    eligible = [item for item in ranked if bool(item.get("eligible"))]
    keep_count = math.ceil(len(eligible) * args.stage_b_keep_pct / 100.0)
    retained = eligible[:keep_count]
    retained_names = {str(item["dat_filename"]) for item in retained}
    stage_b_shortlist = output_dir / STAGE_B_SHORTLIST_NAME
    # Write to a temporary file then rename, so an interrupted run never leaves
    # a half-written shortlist that looks complete.
    temporary_shortlist = stage_b_shortlist.with_suffix(".tmp")
    with temporary_shortlist.open("w", encoding="utf-8", newline="\n") as handle:
        for name in shortlist_order:
            if name in retained_names:
                handle.write(name + "\n")
    temporary_shortlist.replace(stage_b_shortlist)
    cutoff = "{:.4f}".format(float(retained[-1]["best_cl_cd"])) if retained else "none"
    print("[Stage B] Shortlisted {} airfoils | keep={}% | cutoff best_cl_cd={} | {}".format(
        len(retained), args.stage_b_keep_pct, cutoff, stage_b_shortlist
    ), flush=True)


def run_stage_c_prefilter(
    members: Members,
    shortlist_path: Path,
    xfoil_path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    cache: Optional[PolarCache] = None,
) -> None:
    """Rank the Stage B shortlist by summed CL/CD at its saved best angle.

    The angle is fixed per airfoil (from its best Stage B Re), so this rewards
    foils that stay efficient across Re without changing incidence.
    """
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage C shortlist not found: {}".format(shortlist_path))
    stage_b_checkpoint = shortlist_path.parent / STAGE_B_CHECKPOINT_NAME
    if not stage_b_checkpoint.is_file():
        raise FileNotFoundError("Stage B checkpoint not found: {}".format(stage_b_checkpoint))

    # STEP 1: pick the shortlisted airfoils and fetch each one's best angle.
    shortlist_order = read_ordered_shortlist(shortlist_path)
    shortlist = set(shortlist_order)
    selected = [(name, data) for name, data in members if name in shortlist]
    for name in sorted(shortlist - {name for name, _ in selected}):
        report_issue(output_dir, "WARN: Stage C shortlist member not found in selected ZIP inputs: {}".format(name))

    stage_b_results = read_checkpoint(stage_b_checkpoint)
    angles: Dict[str, float] = {}
    for name, _ in selected:
        stage_b_result = stage_b_results.get(name)
        alpha = stage_b_result.get("best_opt_alpha") if stage_b_result else None
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
            raise ValueError("Stage B checkpoint has no valid best angle for {}".format(name))
        angles[name] = float(alpha)

    # STEP 2: reload finished airfoils and list the ones still to do.
    checkpoint_path = output_dir / STAGE_C_CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    results: Dict[str, Result] = {
        name: previous[name] for name, _ in selected if name in previous
    }
    initial_count = len(results)
    pending = [(name, data) for name, data in selected if name not in results]
    remaining = {name: len(STAGE_B_RE_VALUES) for name, _ in pending}
    partial: Dict[str, Result] = {}
    start = time.monotonic()
    timeouts = sum(count_timeout_errors(result) for result in results.values())
    errors = sum(has_airfoil_error(result) for result in results.values())
    mode = "w" if args.no_resume else "a"

    with checkpoint_path.open(mode, encoding="utf-8") as checkpoint, \
            (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
        for name, reynolds, records, flags, diagnostic in iter_re_results(
            pending, STAGE_B_RE_VALUES, xfoil_path, args.timeout, args.workers, cache
        ):
            if name not in partial:
                partial[name] = {
                    "dat_filename": name,
                    "airfoil_name": Path(name).stem,
                    "best_opt_alpha": angles[name],
                    "best_re": stage_b_results[name].get("best_re"),
                    "best_cl_cd": stage_b_results[name].get("best_cl_cd"),
                    "flags": [],
                }
            # STEP 3: CL/CD at the fixed angle for this Re.
            result = partial[name]
            ratio = lookup_cl_cd(records, angles[name]) if records else None
            point_flags = list(flags)
            # No converged point at this angle counts as zero, which lowers the sum.
            if ratio is None:
                ratio = 0.0
                point_flags.append("MISSING_ALPHA_RE_{}".format(reynolds))
            result["cl_cd_{}".format(reynolds)] = ratio
            result["flags"] = list(result["flags"]) + point_flags
            if diagnostic:
                append_error_log(log, name, ["{} {}".format(name, diagnostic)])
            if point_flags:
                append_error_log(log, name, [
                    "{} STAGE_C_FLAGS: {}".format(name, ";".join(sorted(set(point_flags))))
                ])

            # STEP 4: once all Re are in, add the seven values and save.
            remaining[name] -= 1
            if remaining[name] != 0:
                continue
            result["sum_cl_cd"] = math.fsum(
                float(result["cl_cd_{}".format(value)]) for value in STAGE_B_RE_VALUES
            )
            result["flags"] = sorted(set(str(flag) for flag in result["flags"]))
            append_checkpoint(checkpoint, result)
            results[name] = result
            del partial[name]
            timeouts += count_timeout_errors(result)
            errors += has_airfoil_error(result)
            elapsed = time.monotonic() - start
            newly_completed = len(results) - initial_count
            rate = newly_completed / elapsed if elapsed > 0.0 else 0.0
            eta = (len(selected) - len(results)) / rate if rate > 0.0 else 0.0
            print("[Stage C] {} | {}/{} completed | alpha={} | sum_cl_cd={:.4f} | "
                  "elapsed {:.1f}s | ETA {:.1f}s | timeouts={} | errors={}".format(
                      name, len(results), len(selected), angles[name], float(result["sum_cl_cd"]),
                      elapsed, eta, timeouts, errors
                  ), flush=True)

    # STEP 5: rank by the sum, write the CSV, then keep the top percentage.
    ranked = [results[name] for name, _ in selected if name in results]
    ranked.sort(key=lambda item: float(item["sum_cl_cd"]), reverse=True)
    ranks = {str(result["dat_filename"]): index for index, result in enumerate(ranked, 1)}
    ordered_results = [results[name] for name in shortlist_order if name in results]
    columns = ["stage_c_rank", "airfoil_name", "dat_filename", "best_opt_alpha",
               "best_re", "best_cl_cd", "sum_cl_cd"]
    columns.extend("cl_cd_{}".format(value) for value in STAGE_B_RE_VALUES)
    columns.append("flags")
    with (output_dir / STAGE_C_RANKING_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for result in ordered_results:
            row = dict(result)
            row["stage_c_rank"] = ranks[str(result["dat_filename"])]
            row["flags"] = ";".join(str(flag) for flag in result["flags"])
            writer.writerow(row)

    keep_count = math.ceil(len(ranked) * args.stage_c_keep_pct / 100.0)
    retained = ranked[:keep_count]
    retained_names = {str(item["dat_filename"]) for item in retained}
    shortlist_output = output_dir / STAGE_C_SHORTLIST_NAME
    temporary_shortlist = shortlist_output.with_suffix(".tmp")
    with temporary_shortlist.open("w", encoding="utf-8", newline="\n") as handle:
        for name in shortlist_order:
            if name in retained_names:
                handle.write(name + "\n")
    temporary_shortlist.replace(shortlist_output)
    cutoff = "{:.4f}".format(float(retained[-1]["sum_cl_cd"])) if retained else "none"
    print("[Stage C] Shortlisted {} airfoils | keep={}% | cutoff sum_cl_cd={} | {}".format(
        len(retained), args.stage_c_keep_pct, cutoff, shortlist_output
    ), flush=True)


def run_stage_d_task(
    name: str,
    dat_bytes: bytes,
    xfoil_path: Path,
    reynolds: int,
    alpha: float,
    best_ratio: float,
    timeout: float,
    cache: Optional[PolarCache],
) -> Tuple[Result, List[str]]:
    """Evaluate the saved optimum and its two sensitivity points.

    Passing needs a positive CL/CD at the optimum and a value at both alpha - 3
    and alpha + 3. Drops are measured against the Stage B peak (best_ratio).
    """
    # STEP 1: CL/CD from the standard polar at alpha and alpha +/- 3.
    _, _, records, flags, diagnostic = run_single_re_task(
        name, dat_bytes, xfoil_path, reynolds, timeout, cache
    )
    diagnostics = [diagnostic] if diagnostic else []
    point_angles = {"at_best": alpha, "minus3": alpha - 3.0, "plus3": alpha + 3.0}
    values = {
        key: lookup_cl_cd(records, angle) if records else None
        for key, angle in point_angles.items()
    }

    # STEP 2: retry missing points.
    # Only if the standard polar lacks a point: run the extended retry sweep and
    # fill the gaps, never overwriting values the standard polar already gave.
    if any(value is None for value in values.values()):
        commands = build_stage_d_commands(reynolds, alpha)
        expanded_records, expanded_flags, expanded_diagnostic = run_isolated_polar(
            dat_bytes, xfoil_path, reynolds, timeout, cache, commands
        )
        flags.extend(expanded_flags)
        if expanded_diagnostic:
            diagnostics.append(expanded_diagnostic)
        if expanded_records:
            for key, angle in point_angles.items():
                if values[key] is None:
                    values[key] = lookup_cl_cd(expanded_records, angle)

    # STEP 3: decide pass/fail and compute the percentage drop on each side.
    # A negative drop means CL/CD is higher there than at the saved optimum.
    for key, value in values.items():
        if value is None:
            flags.append("MISSING_STAGE_D_{}".format(key.upper()))
    peak = values["at_best"]
    minus = values["minus3"]
    plus = values["plus3"]
    passed = peak is not None and peak > 0.0 and minus is not None and plus is not None
    if peak is not None and peak <= 0.0:
        flags.append("NON_POSITIVE_STAGE_D_PEAK")
    drop_minus = (best_ratio - minus) / best_ratio * 100.0 if passed and minus is not None else None
    drop_plus = (best_ratio - plus) / best_ratio * 100.0 if passed and plus is not None else None
    worst_drop = max(drop_minus, drop_plus) if drop_minus is not None and drop_plus is not None else None
    result: Result = {
        "dat_filename": name,
        "airfoil_name": Path(name).stem,
        "best_re": reynolds,
        "best_opt_alpha": alpha,
        "best_cl_cd": best_ratio,
        "cl_cd_at_best": peak,
        "cl_cd_minus3": minus,
        "cl_cd_plus3": plus,
        "drop_minus3_pct": drop_minus,
        "drop_plus3_pct": drop_plus,
        "worst_drop_pct": worst_drop,
        "passed": passed,
        "flags": sorted(set(flags)),
    }
    return result, diagnostics


def run_stage_d_prefilter(
    members: Members,
    shortlist_path: Path,
    xfoil_path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    cache: Optional[PolarCache] = None,
) -> None:
    """Rank Stage C's shortlist by the worst CL/CD drop at alpha +/- 3."""
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage D shortlist not found: {}".format(shortlist_path))
    stage_c_checkpoint = shortlist_path.parent / STAGE_C_CHECKPOINT_NAME
    if not stage_c_checkpoint.is_file():
        raise FileNotFoundError("Stage C checkpoint not found: {}".format(stage_c_checkpoint))
    # STEP 1: pick the shortlisted airfoils out of the ZIP members.
    shortlist_order = read_ordered_shortlist(shortlist_path)
    shortlist = set(shortlist_order)
    selected = [(name, data) for name, data in members if name in shortlist]
    for name in sorted(shortlist - {name for name, _ in selected}):
        report_issue(output_dir, "WARN: Stage D shortlist member not found in selected ZIP inputs: {}".format(name))

    # STEP 2: look up each airfoil's optimum (Re, angle, CL/CD) and validate it.
    stage_c_results = read_checkpoint(stage_c_checkpoint)
    # The optimum (Re, angle, CL/CD) originates in Stage B and is carried through
    # Stage C. Older Stage C outputs lack Re and CL/CD, hence the fallback.
    legacy_checkpoint = shortlist_path.parent / STAGE_B_CHECKPOINT_NAME
    legacy_results = read_checkpoint(legacy_checkpoint) if legacy_checkpoint.is_file() else {}
    optima: Dict[str, Tuple[int, float, float]] = {}
    for name, _ in selected:
        item = stage_c_results.get(name, {})
        alpha = item.get("best_opt_alpha")
        reynolds = item.get("best_re")
        best_ratio = item.get("best_cl_cd")
        legacy = legacy_results.get(name, {})
        if (reynolds is None or best_ratio is None) and alpha == legacy.get("best_opt_alpha"):
            reynolds = legacy.get("best_re")
            best_ratio = legacy.get("best_cl_cd")
        valid_alpha = not isinstance(alpha, bool) and isinstance(alpha, (int, float)) and math.isfinite(alpha)
        valid_re = not isinstance(reynolds, bool) and isinstance(reynolds, int) and reynolds in STAGE_B_RE_VALUES
        valid_ratio = (
            not isinstance(best_ratio, bool) and isinstance(best_ratio, (int, float))
            and math.isfinite(best_ratio) and best_ratio > 0.0
        )
        if not (valid_alpha and valid_re and valid_ratio):
            raise ValueError(
                "Stage C checkpoint lacks a valid Stage B optimum for {}; "
                "rerun Stage C using the correct Stage B shortlist".format(name)
            )
        optima[name] = (int(reynolds), float(alpha), float(best_ratio))

    # STEP 3: reload finished airfoils and list the ones still to do.
    checkpoint_path = output_dir / STAGE_D_CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    results: Dict[str, Result] = {name: previous[name] for name, _ in selected if name in previous}
    initial_count = len(results)
    pending = iter((name, data) for name, data in selected if name not in results)
    timeouts = sum(count_timeout_errors(result) for result in results.values())
    errors = sum(has_airfoil_error(result) for result in results.values())
    start = time.monotonic()
    mode = "w" if args.no_resume else "a"

    # STEP 4: run the airfoils in parallel and save each result as it finishes.
    # Unlike other stages this submits one task per airfoil (not per Re), keeping
    # at most 2 x workers queued.
    with checkpoint_path.open(mode, encoding="utf-8") as checkpoint, \
            (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log, \
            concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures: Dict[concurrent.futures.Future[Tuple[Result, List[str]]], str] = {}
        exhausted = False
        while futures or not exhausted:
            while not exhausted and len(futures) < args.workers * 2:
                try:
                    name, dat_bytes = next(pending)
                except StopIteration:
                    exhausted = True
                    break
                reynolds, alpha, best_ratio = optima[name]
                future = executor.submit(
                    run_stage_d_task, name, dat_bytes, xfoil_path, reynolds, alpha,
                    best_ratio, args.timeout, cache,
                )
                futures[future] = name
            if not futures:
                break
            done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                name = futures.pop(future)
                result, diagnostics = future.result()
                append_checkpoint(checkpoint, result)
                append_error_log(log, name, ["{} {}".format(name, line) for line in diagnostics])
                if result["flags"]:
                    append_error_log(log, name, [
                        "{} STAGE_D_FLAGS: {}".format(name, ";".join(str(flag) for flag in result["flags"]))
                    ])
                results[name] = result
                timeouts += count_timeout_errors(result)
                errors += has_airfoil_error(result)
                elapsed = time.monotonic() - start
                newly_completed = len(results) - initial_count
                rate = newly_completed / elapsed if elapsed > 0.0 else 0.0
                eta = (len(selected) - len(results)) / rate if rate > 0.0 else 0.0
                status = (
                    "worst_drop_pct={:.4f}".format(float(result["worst_drop_pct"]))
                    if result["passed"] else "failed"
                )
                print("[Stage D] {} | {}/{} completed | {} | elapsed {:.1f}s | "
                      "ETA {:.1f}s | timeouts={} | errors={}".format(
                          name, len(results), len(selected), status, elapsed, eta, timeouts, errors
                      ), flush=True)

    # STEP 5: rank and write the CSV.
    ranked = [results[name] for name, _ in selected if name in results]
    # Passers first, then smallest drop (lower is better here, unlike B, C, E).
    ranked.sort(key=lambda item: (
        not bool(item["passed"]),
        float(item["worst_drop_pct"]) if item["passed"] else math.inf,
    ))
    ranks = {str(result["dat_filename"]): index for index, result in enumerate(ranked, 1)}
    ordered_results = [results[name] for name in shortlist_order if name in results]
    columns = (
        "stage_d_rank", "airfoil_name", "dat_filename", "best_re", "best_opt_alpha",
        "best_cl_cd", "cl_cd_at_best", "cl_cd_minus3", "cl_cd_plus3",
        "drop_minus3_pct", "drop_plus3_pct", "worst_drop_pct", "passed", "flags",
    )
    with (output_dir / STAGE_D_RANKING_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for result in ordered_results:
            row = dict(result)
            row["stage_d_rank"] = ranks[str(result["dat_filename"])]
            row["flags"] = ";".join(str(flag) for flag in result["flags"])
            writer.writerow(row)
    # STEP 6: keep the top percentage of passers.
    passing = [item for item in ranked if item["passed"]]
    retained = passing[:math.ceil(len(passing) * args.stage_d_keep_pct / 100.0)]
    retained_names = {str(item["dat_filename"]) for item in retained}
    shortlist_output = output_dir / STAGE_D_SHORTLIST_NAME
    temporary_shortlist = shortlist_output.with_suffix(".tmp")
    with temporary_shortlist.open("w", encoding="utf-8", newline="\n") as handle:
        for name in shortlist_order:
            if name in retained_names:
                handle.write(name + "\n")
    temporary_shortlist.replace(shortlist_output)
    cutoff = "{:.4f}".format(float(retained[-1]["worst_drop_pct"])) if retained else "none"
    print("[Stage D] Shortlisted {} airfoils | keep={}% | cutoff worst_drop_pct={} | {}".format(
        len(retained), args.stage_d_keep_pct, cutoff, shortlist_output
    ), flush=True)


def run_stage_e_prefilter(
    members: Members,
    shortlist_path: Path,
    xfoil_path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    cache: Optional[PolarCache] = None,
) -> None:
    """Rank the Stage D shortlist by maximum CL across seven Reynolds polars."""
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage E shortlist not found: {}".format(shortlist_path))
    # STEP 1: pick the shortlisted airfoils out of the ZIP members.
    shortlist_order = read_ordered_shortlist(shortlist_path)
    shortlist = set(shortlist_order)
    selected = [(name, data) for name, data in members if name in shortlist]
    for name in sorted(shortlist - {name for name, _ in selected}):
        report_issue(output_dir, "WARN: Stage E shortlist member not found in selected ZIP inputs: {}".format(name))

    # STEP 2: reload finished airfoils and list the ones still to do.
    checkpoint_path = output_dir / STAGE_E_CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    results: Dict[str, Result] = {name: previous[name] for name, _ in selected if name in previous}
    initial_count = len(results)
    pending = [(name, data) for name, data in selected if name not in results]
    remaining = {name: len(STAGE_B_RE_VALUES) for name, _ in pending}
    partial: Dict[str, Result] = {}
    timeouts = sum(count_timeout_errors(result) for result in results.values())
    errors = sum(has_airfoil_error(result) for result in results.values())
    start = time.monotonic()
    mode = "w" if args.no_resume else "a"

    with checkpoint_path.open(mode, encoding="utf-8") as checkpoint, \
            (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
        for name, reynolds, records, flags, diagnostic in iter_re_results(
            pending, STAGE_B_RE_VALUES, xfoil_path, args.timeout, args.workers, cache
        ):
            # STEP 3: first reply for this airfoil creates an empty record.
            if name not in partial:
                result: Result = {
                    "dat_filename": name,
                    "airfoil_name": Path(name).stem,
                    "max_cl": None,
                    "max_cl_re": None,
                    "max_cl_alpha": None,
                    "flags": [],
                }
                for value in STAGE_B_RE_VALUES:
                    result["max_cl_{}".format(value)] = None
                    result["max_cl_alpha_{}".format(value)] = None
                    result["converged_{}".format(value)] = False
                partial[name] = result

            result = partial[name]
            point_flags = list(flags)
            # Highest CL at this Re, then keep the highest across all Re. If the
            # sweep never stalled by its last angle, this underestimates CL max.
            if records:
                # Sorted angles and strict comparisons give the lower alpha on ties.
                peak_key = max(sorted(records), key=lambda key: records[key][1])
                alpha, max_cl, _ = records[peak_key]
                result["max_cl_{}".format(reynolds)] = max_cl
                result["max_cl_alpha_{}".format(reynolds)] = alpha
                result["converged_{}".format(reynolds)] = True
                current_max = result["max_cl"]
                current_re = result["max_cl_re"]
                if current_max is None or max_cl > float(current_max) or (
                    max_cl == float(current_max) and current_re is not None and reynolds < int(current_re)
                ):
                    result["max_cl"] = max_cl
                    result["max_cl_re"] = reynolds
                    result["max_cl_alpha"] = alpha
            else:
                point_flags.append("MISSING_RE_{}".format(reynolds))
            result["flags"] = list(result["flags"]) + point_flags
            if diagnostic:
                append_error_log(log, name, ["{} {}".format(name, diagnostic)])
            if point_flags:
                append_error_log(log, name, [
                    "{} STAGE_E_FLAGS: {}".format(name, ";".join(sorted(set(point_flags))))
                ])

            # STEP 4: once all Re are in, save the airfoil.
            remaining[name] -= 1
            if remaining[name] != 0:
                continue
            max_cl_value = result["max_cl"]
            result["eligible"] = max_cl_value is not None and float(max_cl_value) > 0.0
            result["flags"] = sorted(set(str(flag) for flag in result["flags"]))
            append_checkpoint(checkpoint, result)
            results[name] = result
            del partial[name]
            timeouts += count_timeout_errors(result)
            errors += has_airfoil_error(result)
            elapsed = time.monotonic() - start
            newly_completed = len(results) - initial_count
            rate = newly_completed / elapsed if elapsed > 0.0 else 0.0
            eta = (len(selected) - len(results)) / rate if rate > 0.0 else 0.0
            status = (
                "max_cl={:.4f} at Re={} alpha={}".format(
                    float(max_cl_value), result["max_cl_re"], result["max_cl_alpha"]
                ) if max_cl_value is not None else "no converged polars"
            )
            print("[Stage E] {} | {}/{} completed | {} | elapsed {:.1f}s | "
                  "ETA {:.1f}s | timeouts={} | errors={}".format(
                      name, len(results), len(selected), status, elapsed, eta, timeouts, errors
                  ), flush=True)

    # STEP 5: rank by max CL (highest first), write the CSV, keep the top ones.
    ranked = [results[name] for name, _ in selected if name in results]
    ranked.sort(
        key=lambda item: (
            bool(item["eligible"]),
            float(item["max_cl"]) if item["max_cl"] is not None else -math.inf,
        ),
        reverse=True,
    )
    ranks = {str(result["dat_filename"]): index for index, result in enumerate(ranked, 1)}
    ordered_results = [results[name] for name in shortlist_order if name in results]
    columns = ["stage_e_rank", "airfoil_name", "dat_filename", "max_cl", "max_cl_re", "max_cl_alpha"]
    for reynolds in STAGE_B_RE_VALUES:
        columns.extend((
            "max_cl_{}".format(reynolds),
            "max_cl_alpha_{}".format(reynolds),
            "converged_{}".format(reynolds),
        ))
    columns.extend(("eligible", "flags"))
    with (output_dir / STAGE_E_RANKING_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for result in ordered_results:
            row = dict(result)
            row["stage_e_rank"] = ranks[str(result["dat_filename"])]
            row["flags"] = ";".join(str(flag) for flag in result["flags"])
            writer.writerow(row)
    passing = [item for item in ranked if item["eligible"]]
    retained = passing[:math.ceil(len(passing) * args.stage_e_keep_pct / 100.0)]
    retained_names = {str(item["dat_filename"]) for item in retained}
    shortlist_output = output_dir / STAGE_E_SHORTLIST_NAME
    temporary_shortlist = shortlist_output.with_suffix(".tmp")
    with temporary_shortlist.open("w", encoding="utf-8", newline="\n") as handle:
        for name in shortlist_order:
            if name in retained_names:
                handle.write(name + "\n")
    temporary_shortlist.replace(shortlist_output)
    cutoff = "{:.4f}".format(float(retained[-1]["max_cl"])) if retained else "none"
    print("[Stage E] Shortlisted {} airfoils | keep={}% | cutoff max_cl={} | {}".format(
        len(retained), args.stage_e_keep_pct, cutoff, shortlist_output
    ), flush=True)


def normalize_geometry(dat_bytes: bytes) -> NormalizedGeometry:
    """Parse one Selig outline and scale its x extent and y coordinates to unit chord.

    Accepts an optional single title line, blank lines and # comments. A blank or
    comment line *between* coordinates is an error, which rejects multi-element
    files and Lednicer files with blank-separated surfaces (Lednicer is not
    otherwise detected). Used by Stage F and plotting only; XFOIL reads raw files.
    """
    # STEP 1: decode the bytes ("utf-8-sig" also drops a byte-order mark).
    try:
        text = dat_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GeometryError("coordinate file is not UTF-8") from exc
    points: List[Tuple[float, float]] = []
    title_seen = False
    section_break = False
    # STEP 2: read line by line, collecting (x, y) pairs.
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        # Blank and comment lines are skipped, but noted if points came before.
        if not stripped or stripped.startswith("#"):
            if points:
                section_break = True
            continue
        fields = stripped.split()
        try:
            if len(fields) != 2:
                raise ValueError("expected two coordinate values")
            x, y = float(fields[0]), float(fields[1])
        except ValueError as exc:
            # The first non-numeric line before any point is taken as the title.
            if not points and not title_seen:
                try:
                    float(fields[0])
                except ValueError:
                    title_seen = True
                    continue
            raise GeometryError("malformed coordinates at line {}".format(line_number)) from exc
        if section_break:
            raise GeometryError("multiple or interrupted coordinate sections at line {}".format(line_number))
        if not math.isfinite(x) or not math.isfinite(y):
            raise GeometryError("non-finite coordinates at line {}".format(line_number))
        points.append((x, y))
    # STEP 3: rescale.
    if len(points) < 3:
        raise GeometryError("fewer than three coordinate points")
    x_min = min(x for x, _ in points)
    x_max = max(x for x, _ in points)
    span = x_max - x_min
    if not math.isfinite(span) or span <= 0.0:
        raise GeometryError("invalid or zero x-coordinate span")
    # Shift x to start at 0 and divide both axes by the same span, preserving
    # shape. No rotation is applied, so a tilted outline stays tilted.
    normalized = [((x - x_min) / span, y / span) for x, y in points]
    if any(not math.isfinite(x) or not math.isfinite(y) for x, y in normalized):
        raise GeometryError("normalized coordinates are not finite")
    return NormalizedGeometry(normalized, x_min, x_max)


def original_chord(geometry: NormalizedGeometry) -> float:
    """Return the chord, from TE midpoint to farthest point, in original file units."""
    # Selig order starts and ends at the trailing edge, so the first/last midpoint
    # is the TE and the farthest point from it is the leading edge.
    first, last = geometry.points[0], geometry.points[-1]
    trailing_edge = ((first[0] + last[0]) / 2.0, (first[1] + last[1]) / 2.0)
    chord = max(math.dist(point, trailing_edge) for point in geometry.points)
    return chord * (geometry.original_x_max - geometry.original_x_min)


def thickness_at_station(points: Sequence[Tuple[float, float]], station: float) -> float:
    """Intersect a closed piecewise-linear outline with a vertical station.

    A valid foil is crossed exactly twice (upper and lower surface); thickness
    is the vertical distance between the crossings.
    """
    # Consecutive points, plus last->first to close the outline; skip zero-length.
    edges = [(point, points[(index + 1) % len(points)]) for index, point in enumerate(points)
             if point != points[(index + 1) % len(points)]]
    # STEP 1: find where each outline segment crosses x = station.
    intersections: List[Tuple[float, int]] = []
    for index, ((x1, y1), (x2, y2)) in enumerate(edges):
        # Segment does not reach the station.
        if not min(x1, x2) <= station <= max(x1, x2):
            continue
        if x1 == x2:
            if station == x1 and y1 != y2:
                raise GeometryError("station overlaps a vertical outline segment")
            continue
        # Height of the crossing (linear interpolation inside a segment).
        if station == x1:
            y = y1
        elif station == x2:
            y = y2
        else:
            y = y1 + (station - x1) / (x2 - x1) * (y2 - y1)
        if not math.isfinite(y):
            raise GeometryError("non-finite station intersection")
        # A station passing exactly through a vertex hits both edges that share
        # it: count that once. Equal crossings from unrelated edges are an error.
        duplicate = False
        for previous, previous_index in intersections:
            if abs(y - previous) > 16 * max(math.ulp(y), math.ulp(previous)):
                continue
            previous_edge = edges[previous_index]
            adjacent = (index - previous_index) in (1, len(edges) - 1)
            shared_vertex = any(
                point[0] == station and point in previous_edge for point in ((x1, y1), (x2, y2))
            )
            if not adjacent or not shared_vertex:
                raise GeometryError("coincident nonadjacent outline intersections")
            duplicate = True
            break
        if not duplicate:
            intersections.append((y, index))
    # STEP 2: exactly two crossings are required; thickness is their gap.
    if len(intersections) != 2:
        raise GeometryError("expected two distinct intersections, found {}".format(len(intersections)))
    thickness = max(y for y, _ in intersections) - min(y for y, _ in intersections)
    if not math.isfinite(thickness):
        raise GeometryError("non-finite station thickness")
    return thickness


def run_stage_f_filter(
    members: Members,
    shortlist_path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    cache: Optional[GeometryCache] = None,
) -> None:
    """Filter the Stage E shortlist by geometry, retaining its original order.

    A shape passes only with no flags: chord close to 1, and thick enough at both
    stations.
    """
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage F shortlist not found: {}".format(shortlist_path))
    # STEP 1: read the shortlist and index the ZIP members by name.
    names = read_ordered_shortlist(shortlist_path)
    member_data: Dict[str, bytes] = {}
    duplicate_members = set()
    for name, data in members:
        if name in member_data:
            duplicate_members.add(name)
        else:
            member_data[name] = data
    # STEP 2: work out the two stations.
    # Example: 0.4 mm on a 15 mm chord gives stations at x = 0.027 and 0.973, and
    # the same number is the minimum thickness as a fraction of chord.
    ratio = args.min_feature_mm / args.tip_chord_mm
    stations = (("leading", ratio), ("trailing", 1.0 - ratio))
    columns = (
        "stage_e_order", "airfoil_name", "dat_filename", "original_x_min", "original_x_max",
        "original_normalized", "original_chord", "tip_chord_mm", "min_feature_mm",
        "leading_station_x", "leading_thickness_ratio", "leading_thickness_mm",
        "trailing_station_x", "trailing_thickness_ratio", "trailing_thickness_mm",
        "passed", "flags", "diagnostic",
    )
    results: List[Result] = []
    # STEP 3: check each airfoil, starting from a record that assumes failure.
    with (output_dir / STAGE_F_CHECKPOINT_NAME).open("w", encoding="utf-8") as checkpoint:
        for index, name in enumerate(names, 1):
            flags: List[str] = []
            diagnostics: List[str] = []
            result: Result = {
                "stage_e_order": index,
                "airfoil_name": Path(name).stem,
                "dat_filename": name,
                "original_x_min": None,
                "original_x_max": None,
                "original_normalized": None,
                "original_chord": None,
                "tip_chord_mm": args.tip_chord_mm,
                "min_feature_mm": args.min_feature_mm,
                "leading_station_x": ratio,
                "leading_thickness_ratio": None,
                "leading_thickness_mm": None,
                "trailing_station_x": 1.0 - ratio,
                "trailing_thickness_ratio": None,
                "trailing_thickness_mm": None,
                "passed": False,
                "flags": flags,
                "diagnostic": "",
            }
            if name in duplicate_members:
                flags.append("AMBIGUOUS_ZIP_MEMBER")
                diagnostics.append("multiple ZIP members have this name")
            elif name not in member_data:
                flags.append("MISSING_ZIP_MEMBER")
                diagnostics.append("member not found in selected ZIP inputs")
            else:
                data = member_data[name]
                try:
                    # Use cached geometry; otherwise parse and cache it, errors too.
                    geometry = cache.get(data) if cache is not None else None
                    if geometry is None:
                        try:
                            geometry = normalize_geometry(data)
                        except GeometryError as exc:
                            if cache is not None:
                                cache.put_error(data, exc)
                            raise
                        if cache is not None:
                            cache.put(data, geometry)
                    result["original_x_min"] = geometry.original_x_min
                    result["original_x_max"] = geometry.original_x_max
                    # Informational only: this flag never fails a shape.
                    result["original_normalized"] = (
                        abs(geometry.original_x_min) <= 0.001
                        and abs(geometry.original_x_max - 1.0) <= 0.001
                    )
                    # STEP 3a: compare the file's real chord with 1.
                    chord = original_chord(geometry)
                    result["original_chord"] = chord
                    if abs(chord - 1.0) > MAX_CHORD_ERROR:
                        flags.append("BAD_CHORD")
                        diagnostics.append("original chord {:.3f} is not 1".format(chord))
                    # STEP 3b: measure thickness at the leading and trailing stations.
                    for label, station in stations:
                        try:
                            thickness = thickness_at_station(geometry.points, station)
                        except GeometryError as exc:
                            flags.append("AMBIGUOUS_{}_INTERSECTION".format(label.upper()))
                            diagnostics.append("{} station: {}".format(label, exc))
                            continue
                        thickness_mm = thickness * args.tip_chord_mm
                        if not math.isfinite(thickness_mm):
                            flags.append("INVALID_{}_THICKNESS".format(label.upper()))
                            diagnostics.append("{} station thickness is not finite".format(label))
                            continue
                        result[label + "_thickness_ratio"] = thickness
                        result[label + "_thickness_mm"] = thickness_mm
                        if thickness < ratio and not math.isclose(thickness, ratio, rel_tol=1e-12):
                            flags.append("THIN_{}".format(label.upper()))
                            diagnostics.append("{} station below minimum thickness".format(label))
                except GeometryError as exc:
                    flags.append("GEOMETRY_ERROR")
                    diagnostics.append(str(exc))
            # Any flag at all is a fail.
            result["passed"] = not flags
            result["diagnostic"] = "; ".join(diagnostics)
            if flags:
                report_issue(output_dir, "WARN: Stage F {}: {} ({})".format(
                    name, ";".join(flags), result["diagnostic"]
                ))
            append_checkpoint(checkpoint, result)
            results.append(result)
            print("[Stage F] {} | {}/{} completed | {}".format(
                name, index, len(names), "passed" if result["passed"] else "failed"
            ), flush=True)

    # STEP 4: write the CSV (all airfoils) and the shortlist (passers only).
    with (output_dir / STAGE_F_RESULTS_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for result in results:
            row = dict(result)
            row["flags"] = ";".join(str(flag) for flag in result["flags"])
            writer.writerow(row)
    shortlist_output = output_dir / STAGE_F_SHORTLIST_NAME
    temporary_shortlist = shortlist_output.with_suffix(".tmp")
    with temporary_shortlist.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            if result["passed"]:
                handle.write(str(result["dat_filename"]) + "\n")
    temporary_shortlist.replace(shortlist_output)
    print("[Stage F] Shortlisted {} passing airfoils | {}".format(
        sum(bool(result["passed"]) for result in results), shortlist_output
    ), flush=True)


def find_latest_complete_run(script_dir: Path) -> Optional[Path]:
    """Find the most recently completed combined screening run."""
    # A run only counts if every checkpoint, CSV and shortlist is present.
    required = (
        STAGE1_CHECKPOINT_NAME, STAGE1_RANKING_NAME, STAGE1_SHORTLIST_NAME,
        STAGE_B_CHECKPOINT_NAME, STAGE_B_RANKING_NAME, STAGE_B_SHORTLIST_NAME,
        STAGE_C_CHECKPOINT_NAME, STAGE_C_RANKING_NAME, STAGE_C_SHORTLIST_NAME,
        STAGE_D_CHECKPOINT_NAME, STAGE_D_RANKING_NAME, STAGE_D_SHORTLIST_NAME,
        STAGE_E_CHECKPOINT_NAME, STAGE_E_RANKING_NAME, STAGE_E_SHORTLIST_NAME,
        STAGE_F_CHECKPOINT_NAME, STAGE_F_RESULTS_NAME, STAGE_F_SHORTLIST_NAME,
    )
    runs_dir = script_dir / RUNS_DIR_NAME
    if not runs_dir.is_dir():
        return None
    candidates = (
        path for path in runs_dir.iterdir()
        if path.is_dir() and all((path / name).is_file() for name in required)
    )
    return max(candidates, key=lambda path: (path / STAGE_F_SHORTLIST_NAME).stat().st_mtime_ns, default=None)


def broken_geometry_flags(f_rows: Sequence[Mapping[str, str]]) -> str:
    """Return the Stage F flags that disqualify a candidate from scoring."""
    flags = {flag for row in f_rows for flag in (row.get("flags") or "").split(";")}
    return ";".join(sorted(flags & BROKEN_GEOMETRY_FLAGS))


def run_score_stage(source_dir: Path, output_dir: Path) -> None:
    """Score Stage E candidates and report their Stage F geometry results.

    Reads CSVs only. Scores are relative: each metric is rescaled so the worst
    candidate is 0 and the best is 1, then weighted 0.6 / 0.2 / 0.1 / 0.1.
    Adding or removing candidates can therefore change everyone's score.
    """
    # (stage, CSV file, metric column, column that must be "True" to count)
    stages = (
        ("B", STAGE_B_RANKING_NAME, "best_cl_cd", "eligible"),
        ("C", STAGE_C_RANKING_NAME, "sum_cl_cd", None),
        ("D", STAGE_D_RANKING_NAME, "worst_drop_pct", "passed"),
        ("E", STAGE_E_RANKING_NAME, "max_cl", "eligible"),
    )
    rows_by_stage: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
    # STEP 1: load the five CSVs, grouping rows by airfoil name.
    stage_files = [(stage, filename) for stage, filename, _, _ in stages]
    stage_files.append(("F", STAGE_F_RESULTS_NAME))
    for stage, filename in stage_files:
        rows: Dict[str, List[Dict[str, str]]] = {}
        with (source_dir / filename).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                name = row.get("dat_filename")
                if name:
                    rows.setdefault(name, []).append(row)
        rows_by_stage[stage] = rows

    # STEP 2: collect the four metrics of every Stage E airfoil. Any missing or
    # invalid value excludes the airfoil.
    metrics: List[Tuple[str, List[float]]] = []
    for name in read_ordered_shortlist(source_dir / STAGE_E_SHORTLIST_NAME):
        values: List[float] = []
        problems: List[str] = []
        # Drop broken shapes before min/max, so they cannot stretch the scale.
        broken = broken_geometry_flags(rows_by_stage["F"].get(name, []))
        if broken:
            report_issue(output_dir, "WARN: scoring excluded {}: Stage F {}".format(name, broken))
            continue
        for stage, _, field, status_field in stages:
            rows = rows_by_stage[stage].get(name, [])
            if len(rows) != 1:
                problems.append("Stage {} has {} matching rows".format(stage, len(rows)))
                continue
            row = rows[0]
            if status_field and row.get(status_field) != "True":
                problems.append("Stage {} {} is not True".format(stage, status_field))
                continue
            raw = row.get(field)
            try:
                value = float(raw) if raw is not None else math.nan
            except (TypeError, ValueError, OverflowError):
                value = math.nan
            if not math.isfinite(value) or (stage in ("B", "E") and value <= 0):
                problems.append("Stage {} {} is invalid: {!r}".format(stage, field, raw))
                continue
            values.append(value)
        if problems:
            report_issue(output_dir, "WARN: scoring excluded {}: {}".format(name, "; ".join(problems)))
        else:
            metrics.append((name, values))

    # STEP 3: min and max of each metric over the remaining airfoils.
    spans = []
    for index in range(len(stages)):
        values = [values[index] for _, values in metrics]
        low = min(values) if values else 0.0
        high = max(values) if values else 0.0
        if not math.isfinite(high - low):
            raise ValueError("Stage {} metric range is too large to normalize".format(stages[index][0]))
        spans.append((low, high))

    # STEP 4: rescale each metric to 0..1, take the weighted sum, sort best first.
    ranked = []
    for name, values in metrics:
        normalized = []
        for index, value in enumerate(values):
            low, high = spans[index]
            span = high - low
            # Index 2 is the sensitivity drop, inverted so a smaller drop scores 1.
            normalized.append(
                0.0 if span <= 1e-15 else
                (high - value) / span if index == 2 else (value - low) / span
            )
        total = sum(weight * value for weight, value in zip((0.6, 0.2, 0.1, 0.1), normalized))
        ranked.append((name, values, normalized, total))
    ranked.sort(key=lambda item: item[3], reverse=True)

    # STEP 5: write the CSV, attaching each airfoil's Stage F result, and the
    # shortlist. The "Scoring source" log line is read later by the plot stage.
    columns = (
        "rank", "airfoil_name", "dat_filename", "total_score",
        "best_cl_cd", "sum_cl_cd", "worst_drop_pct", "max_cl",
        "norm_best_cl_cd", "norm_sum_cl_cd", "norm_sensitivity", "norm_max_cl",
        "stage_f_passed", "stage_f_flags", "stage_f_diagnostic",
        "stage_f_leading_thickness_mm", "stage_f_trailing_thickness_mm",
    )
    with (output_dir / SCORE_RANKING_NAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index, (name, values, normalized, total) in enumerate(ranked, 1):
            f_rows = rows_by_stage["F"].get(name, [])
            if len(f_rows) != 1:
                reason = "Stage F has {} matching rows".format(len(f_rows))
                report_issue(output_dir, "WARN: scoring {}: {}".format(name, reason))
                geometry = ("unknown", "", reason, "", "")
            else:
                f_row = f_rows[0]
                passed = f_row.get("passed")
                if passed not in ("True", "False"):
                    report_issue(output_dir, "WARN: scoring {}: invalid Stage F passed value {!r}".format(
                        name, passed
                    ))
                    passed = "unknown"
                geometry = (
                    passed, f_row.get("flags", ""), f_row.get("diagnostic", ""),
                    f_row.get("leading_thickness_mm", ""), f_row.get("trailing_thickness_mm", ""),
                )
            writer.writerow((index, Path(name).stem, name, total, *values, *normalized, *geometry))
    with (output_dir / SCORE_SHORTLIST_NAME).open("w", encoding="utf-8", newline="\n") as handle:
        for name, _, _, _ in ranked:
            handle.write(name + "\n")
    append_log_message(output_dir, "Scoring source: {}".format(source_dir))
    print("[Score] Scored {} Stage E candidates from {} | {}".format(
        len(ranked), source_dir, output_dir / SCORE_RANKING_NAME
    ), flush=True)


def run_score_f_stage(score_path: Path, output_dir: Path) -> None:
    """Keep scored rows that passed Stage F without changing their ranks or scores."""
    # STEP 1: read the score CSV, keeping rows marked as Stage F passers.
    with score_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"rank", "dat_filename", "total_score"}.issubset(reader.fieldnames):
            raise ValueError("score ranking is missing required columns: {}".format(score_path))
        columns = reader.fieldnames
        retained = []
        for row in reader:
            if None in row:
                raise ValueError("score ranking has extra fields: {}".format(score_path))
            name = row.get("dat_filename")
            if not name:
                raise ValueError("score ranking has a missing airfoil name: {}".format(score_path))
            status = row.get("stage_f_passed")
            if status == "True":
                retained.append(row)
            elif status != "False":
                report_issue(output_dir, "WARN: score-f excluded {}: unknown Stage F status {!r}".format(
                    name, status
                ))
    # STEP 2: write the filtered CSV and shortlist.
    with (output_dir / SCORE_F_RANKING_NAME).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(retained)
    with (output_dir / SCORE_F_SHORTLIST_NAME).open("w", encoding="utf-8", newline="\n") as handle:
        for row in retained:
            handle.write(row["dat_filename"] + "\n")
    append_log_message(output_dir, "Score-F source: {}".format(score_path.resolve()))
    print("[Score-F] Retained {} geometry passers from {} | {}".format(
        len(retained), score_path, output_dir / SCORE_F_RANKING_NAME
    ), flush=True)


def run_plot_stage(
    score_path: Path, zip_path: Path, output_dir: Path, cache: Optional[GeometryCache],
    shortlist_path: Optional[Path] = None,
) -> bool:
    """Plot scored geometries using the originating Stage F chord dimensions."""
    # STEP 1: find the screening run behind these scores: score logs it, scorex
    # records it in scorex_settings.json.
    if shortlist_path is None:
        log_path = score_path.parent / ERROR_LOG_NAME
        sources = [
            line[len("Scoring source: "):]
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.startswith("Scoring source: ")
        ]
        if len(sources) != 1:
            raise ValueError("score run must identify exactly one scoring source in {}".format(log_path))
        source_dir = Path(sources[0])
    else:
        settings_path = score_path.parent / "scorex_settings.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict) or not isinstance(settings.get("source_run"), str) or not settings["source_run"]:
            raise ValueError("scorex settings have no valid source_run: {}".format(settings_path))
        source_dir = Path(settings["source_run"])
    # STEP 2: load the Stage F rows (for chord size) and the score CSV. Hashes
    # are recorded so the page shows exactly which files it came from.
    stage_f_path = source_dir / STAGE_F_RESULTS_NAME
    with stage_f_path.open(newline="", encoding="utf-8") as handle:
        f_rows: Dict[str, List[Dict[str, str]]] = {}
        for row in csv.DictReader(handle):
            name = row.get("dat_filename")
            if name:
                f_rows.setdefault(name, []).append(row)
    score_bytes = score_path.read_bytes()
    score_hash = hashlib.sha256(score_bytes).hexdigest()
    reader = csv.DictReader(io.StringIO(score_bytes.decode("utf-8"), newline=""))
    if not reader.fieldnames or not {"rank", "dat_filename", "total_score"}.issubset(reader.fieldnames):
        raise ValueError("score ranking is missing required columns: {}".format(score_path))
    scored = list(reader)
    names = [row.get("dat_filename") for row in scored]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("score ranking has missing or duplicate airfoil names: {}".format(score_path))

    # STEP 3: for a scorex shortlist, plot only its names, in its order.
    shortlist_description = ""
    if shortlist_path is not None:
        shortlist_bytes = shortlist_path.read_bytes()
        shortlist_names = [line.strip() for line in shortlist_bytes.decode("utf-8").splitlines() if line.strip()]
        if not shortlist_names or len(set(shortlist_names)) != len(shortlist_names):
            raise ValueError("scorex plot shortlist is empty or contains duplicate names: {}".format(shortlist_path))
        by_name = {row["dat_filename"]: row for row in scored}
        missing = [name for name in shortlist_names if name not in by_name]
        if missing:
            raise ValueError("scorex shortlist names missing from {}: {}".format(score_path, ", ".join(missing)))
        scored = [by_name[name] for name in shortlist_names]
        shortlist_hash = hashlib.sha256(shortlist_bytes).hexdigest()
        shortlist_description = (
            '<p>Shortlist source: <a href="{}">{}</a><br>SHA-256: {}</p>'
        ).format(html.escape(shortlist_path.resolve().as_uri(), quote=True),
                 html.escape(str(shortlist_path.resolve())), shortlist_hash)
        append_log_message(output_dir, "Plot shortlist source: {} (SHA-256 {})".format(
            shortlist_path.resolve(), shortlist_hash))

    # STEP 4: load each outline and scale it to millimetres. A failure keeps the
    # airfoil in the list with the reason instead of a drawing.
    plots: List[Tuple[Dict[str, str], Optional[List[Tuple[float, float]]], str]] = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        members: Dict[str, List[zipfile.ZipInfo]] = {}
        for info in archive.infolist():
            if not info.is_dir():
                members.setdefault(info.filename, []).append(info)
        for row in scored:
            name = row["dat_filename"]
            matching_f = f_rows.get(name, [])
            matching_members = members.get(name, [])
            points: Optional[List[Tuple[float, float]]] = None
            reason = ""
            if len(matching_f) != 1:
                reason = "Stage F has {} matching rows".format(len(matching_f))
            elif len(matching_members) != 1:
                reason = "ZIP has {} matching members".format(len(matching_members))
            else:
                try:
                    chord = float(matching_f[0].get("tip_chord_mm", ""))
                    if not math.isfinite(chord) or chord <= 0.0:
                        raise ValueError("invalid Stage F tip chord")
                    data = archive.read(matching_members[0])
                    geometry = cache.get(data) if cache is not None else None
                    if geometry is None:
                        geometry = normalize_geometry(data)
                    points = [(x * chord, y * chord) for x, y in geometry.points]
                    if any(not math.isfinite(x) or not math.isfinite(y) for x, y in points):
                        raise ValueError("scaled coordinates are not finite")
                except (GeometryError, ValueError, OSError, zipfile.BadZipFile) as exc:
                    reason = str(exc)
            if reason:
                report_issue(output_dir, "WARN: cannot plot {}: {}".format(name, reason))
            plots.append((row, points, reason))

    # STEP 5: build one SVG outline and one checkbox per airfoil. Only the first
    # is visible when the page opens.
    available = [points for _, points, _ in plots if points is not None]
    paths: List[str] = []
    controls: List[str] = []
    palette = ("#0066cc", "#d43232", "#008060", "#8e44ad", "#bc6300", "#007c91", "#a52a65", "#52651b")
    first = True
    for index, (row, points, reason) in enumerate(plots):
        color = palette[index % len(palette)]
        passed = "true" if row.get("stage_f_passed") == "True" else "false"
        label = "#{} {} | score {} | Stage F {}".format(
            row["rank"], row["dat_filename"], row["total_score"], row.get("stage_f_passed", "unknown")
        )
        if points is None:
            controls.append('<li data-stage-f-passed="{}"><label><input type="checkbox" disabled> {} — {}</label></li>'.format(
                passed, html.escape(label), html.escape(reason)
            ))
            continue
        # SVG's y axis points down, so y is negated.
        point_text = " ".join("{:.12g},{:.12g}".format(x, -y) for x, y in points)
        checked = " checked" if first else ""
        hidden = "" if first else " hidden"
        paths.append('<polygon id="foil-{}" class="foil" points="{}" stroke="{}"{} />'.format(
            index, point_text, color, hidden
        ))
        controls.append(
            '<li data-stage-f-passed="{}"><label><input type="checkbox" data-target="foil-{}"{}> '
            '<span class="swatch" style="background:{}"></span> {}</label></li>'.format(
                passed, index, checked, color, html.escape(label)
            )
        )
        first = False

    # STEP 6: size the drawing to fit every outline.
    if available:
        all_points = [point for points in available for point in points]
        x_min = min(x for x, _ in all_points)
        x_max = max(x for x, _ in all_points)
        y_min = min(-y for _, y in all_points)
        y_max = max(-y for _, y in all_points)
        width = x_max - x_min
        padding = width * 0.05
        view_box = (x_min - padding, y_min - padding, width + 2 * padding, y_max - y_min + 2 * padding)
        svg = (
            '<svg viewBox="{}" role="img" aria-label="Airfoil geometries in millimetres">'
            '<line x1="{}" y1="0" x2="{}" y2="0" class="axis" />{}</svg>'
        ).format(" ".join("{:.12g}".format(value) for value in view_box),
                 x_min, x_max, "".join(paths))
        svg += '<p>All plotted bounds: x {:.3f} to {:.3f} mm, y {:.3f} to {:.3f} mm.</p>'.format(
            x_min, x_max, -y_max, -y_min
        )
    else:
        svg = '<p>No geometries are available to plot.</p>'

    # STEP 7: fill the page template's __PLACEHOLDERS__ and write the file.
    score_uri = html.escape(score_path.resolve().as_uri(), quote=True)
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scored airfoil geometries</title>
<style>
body { font: 16px system-ui, sans-serif; margin: 1.5rem; color: #17212b; }
.plot { background: #f7f9fb; border: 1px solid #cbd5df; border-radius: 6px; padding: 1rem; }
svg { width: 100%; height: 420px; display: block; }
.foil { fill: none; stroke-width: 2; vector-effect: non-scaling-stroke; }
.foil[hidden] { display: none; }
.axis { stroke: #9caab6; stroke-width: 1; stroke-dasharray: 4 4; vector-effect: non-scaling-stroke; }
ul { list-style: none; padding: 0; display: grid;
     grid-template-columns: repeat(auto-fit, minmax(min(100%, 28rem), 1fr));
     max-height: 16rem; overflow-y: auto; }
li { margin: 0.4rem 0; overflow-wrap: anywhere; }
label { cursor: pointer; } input:disabled + span { opacity: 0.5; }
.swatch { display: inline-block; width: 1.1rem; height: 0.3rem; vertical-align: middle; }
button { margin-right: 0.5rem; padding: 0.35rem 0.7rem; }
</style></head><body>
<h1>Scored airfoil geometries</h1>
<p>Score source: <a href="__SCORE_URI__">__SCORE_PATH__</a><br>SHA-256: __SCORE_HASH__</p>
__SHORTLIST_SOURCE__
<p>Coordinates are in millimetres, using each airfoil's Stage F tip chord.
Geometry comes from the current ZIP; old runs did not record source geometry hashes.</p>
<div class="plot">__SVG__<p>Horizontal: chordwise distance (mm); vertical: height (mm). Dashed line: y = 0.</p></div>
<p><button type="button" id="show-all">Show all</button><button type="button" id="hide-all">Hide all</button></p>
<p><label><input type="checkbox" id="filter-stage-f"> Show only Stage F passers</label></p>
<ul tabindex="0" aria-label="Airfoil options">__CONTROLS__</ul>
<script>
const boxes = Array.from(document.querySelectorAll('input[data-target]'));
const filterStageF = document.getElementById('filter-stage-f');
const items = Array.from(document.querySelectorAll('li[data-stage-f-passed]'));
function update(box) {
  document.getElementById(box.dataset.target).toggleAttribute('hidden', !box.checked || box.closest('li').hidden);
}
boxes.forEach(box => box.addEventListener('change', () => update(box)));
filterStageF.addEventListener('change', () => {
  items.forEach(item => { item.hidden = filterStageF.checked && item.dataset.stageFPassed !== 'true'; });
  boxes.forEach(update);
});
document.getElementById('show-all').addEventListener('click', () => {
  boxes.forEach(box => { box.checked = true; update(box); });
});
document.getElementById('hide-all').addEventListener('click', () => {
  boxes.forEach(box => { box.checked = false; update(box); });
});
</script></body></html>
"""
    page = page.replace("__SCORE_URI__", score_uri).replace("__SCORE_PATH__", html.escape(str(score_path.resolve())))
    page = page.replace("__SCORE_HASH__", score_hash).replace("__SVG__", svg).replace("__CONTROLS__", "".join(controls))
    page = page.replace("__SHORTLIST_SOURCE__", shortlist_description)
    output_path = output_dir / PLOT_NAME
    output_path.write_text(page, encoding="utf-8")
    append_log_message(output_dir, "Plot score source: {} (SHA-256 {})".format(score_path.resolve(), score_hash))
    print("[Plot] Wrote {} geometries from {} to {}".format(len(available), score_path, output_path), flush=True)
    return len(available) == len(scored)


def main() -> int:
    """Run the requested stage(s); return 0 on success, 1 on failure."""
    # STEP 1: read the options and make a new runs/ folder for this invocation.
    global LAST_RUN_OUTPUT_DIR
    LAST_RUN_OUTPUT_DIR = None
    args = parse_args()
    output_dir = SCRIPT_DIR
    try:
        output_dir = create_run_output_dir(SCRIPT_DIR)
        LAST_RUN_OUTPUT_DIR = output_dir
        # STEP 2: the reporting stages work from earlier outputs and return early.
        if args.stage == "score":
            source_dir = find_latest_complete_run(SCRIPT_DIR)
            if source_dir is None:
                report_issue(output_dir, "ERROR: no complete combined Stage 1 through F run found")
                return 1
            run_score_stage(source_dir, output_dir)
            return 0
        if args.stage == "scorex":
            import scorex

            source_dir = find_latest_complete_run(SCRIPT_DIR)
            if source_dir is None:
                report_issue(output_dir, "ERROR: no complete combined Stage 1 through F run found")
                return 1
            xfoil_path = resolve_xfoil(SCRIPT_DIR)
            cache_path = SCRIPT_DIR / CACHE_DB_NAME
            if xfoil_path is None:
                raise FileNotFoundError("xfoil.exe is required to identify matching polar cache entries")
            if not cache_path.is_file():
                raise FileNotFoundError("polar cache not found: {}".format(cache_path))
            with PolarCache(cache_path, xfoil_path) as cache:
                return 0 if scorex.run(source_dir, args.shortlist or source_dir / STAGE_E_SHORTLIST_NAME,
                                       SCRIPT_DIR / ZIP_NAME, output_dir, cache, args) else 1
        if args.stage == "score-f":
            shortlist = find_latest_completed_shortlist(
                SCRIPT_DIR, SCORE_SHORTLIST_NAME, ERROR_LOG_NAME, SCORE_RANKING_NAME
            )
            if shortlist is None:
                report_issue(output_dir, "ERROR: no complete score run found; run --stage score first")
                return 1
            run_score_f_stage(shortlist.parent / SCORE_RANKING_NAME, output_dir)
            return 0
        if args.stage == "plot":
            if args.shortlist is None:
                shortlist = find_latest_completed_shortlist(
                    SCRIPT_DIR, SCORE_SHORTLIST_NAME, ERROR_LOG_NAME, SCORE_RANKING_NAME
                )
                if shortlist is None:
                    report_issue(output_dir, "ERROR: no complete score run found; run --stage score first")
                    return 1
                score_path = shortlist.parent / SCORE_RANKING_NAME
            else:
                score_path = args.shortlist.parent / "scorex_rankings.csv"
            cache_path = SCRIPT_DIR / CACHE_DB_NAME
            cache_context = (
                GeometryCache(cache_path) if cache_path.is_file() and not args.no_resume else nullcontext(None)
            )
            with cache_context as geometry_cache:
                return 0 if run_plot_stage(
                    score_path, SCRIPT_DIR / ZIP_NAME, output_dir, geometry_cache, args.shortlist
                ) else 1
        # STEP 3: screening stages need the ZIP, and XFOIL for all but Stage F.
        # From here on: screening stages, which read airfoils from the ZIP.
        zip_path = SCRIPT_DIR / ZIP_NAME
        xfoil_path = resolve_xfoil(SCRIPT_DIR) if args.stage != "F" else None
        if not zip_path.is_file():
            report_issue(output_dir, "ERROR: missing {}".format(zip_path))
            return 1
        if args.stage != "F" and xfoil_path is None:
            report_issue(output_dir, "ERROR: xfoil.exe was not found beside the script or on PATH")
            return 1

        # STEP 4: choose the input shortlist.
        # A standalone stage needs a shortlist: the one given, or the newest one
        # written by the stage before it.
        if args.stage in ("B", "C", "D", "E", "F"):
            stage_name = "Stage " + args.stage
            if args.stage == "F":
                latest = find_latest_stage_e_shortlist
            elif args.stage == "E":
                latest = find_latest_stage_d_shortlist
            elif args.stage == "D":
                latest = find_latest_stage_c_shortlist
            elif args.stage == "C":
                latest = find_latest_stage_b_shortlist
            else:
                latest = find_latest_shortlist
            shortlist_path = args.shortlist or latest(SCRIPT_DIR)
            if shortlist_path is None:
                predecessor = {"C": "Stage B", "D": "Stage C", "E": "Stage D",
                               "F": "Stage E"}.get(args.stage, "Stage 1")
                report_issue(
                    output_dir,
                    "ERROR: {} shortlist not found; run {} or pass --shortlist".format(
                        stage_name, predecessor
                    ),
                )
                return 1
            if not shortlist_path.is_file():
                report_issue(
                    output_dir,
                    "ERROR: {} shortlist not found: {}".format(stage_name, shortlist_path),
                )
                return 1
        else:
            # Stage B in a combined run must consume this run's Stage 1 output.
            shortlist_path = output_dir / STAGE1_SHORTLIST_NAME

        # STEP 5: read the .dat files from the ZIP into memory.
        # Each run writes diagnostics only into its own output directory.
        members: List[Tuple[str, bytes]] = []
        with (output_dir / ERROR_LOG_NAME).open("w", encoding="utf-8") as log:
            # The ZIP limit is applied before a standalone shortlist is loaded.
            if args.stage in ("B", "C", "D", "E", "F") and args.limit is not None:
                warning = (
                    "WARN: --stage {} with --limit={} limits ZIP members before shortlist filtering; "
                    "shortlisted airfoils beyond the first {} readable entries may be excluded."
                ).format(args.stage, args.limit, args.limit)
                print(warning, file=sys.stderr, flush=True)
                log.write(warning + "\n")
                log.flush()

            # Task threads receive shared immutable bytes from readable entries.
            with zipfile.ZipFile(zip_path, "r") as archive:
                for info in archive.infolist():
                    if info.is_dir() or not zip_member_is_airfoil(info.filename):
                        continue
                    if args.limit is not None and len(members) >= args.limit:
                        break
                    try:
                        members.append((info.filename, archive.read(info)))
                    except (OSError, zipfile.BadZipFile) as exc:
                        # Isolate a corrupt member so later airfoils still run.
                        warning = "WARN: could not read {}: {!r}".format(info.filename, exc)
                        print(warning, file=sys.stderr, flush=True)
                        log.write(warning + "\n")
                        log.flush()

        # STEP 6: run the XFOIL stages (1 to E), then Stage F.
        combined = args.stage in ("all", "both")
        if args.stage != "F":
            assert xfoil_path is not None
            with PolarCache(SCRIPT_DIR / CACHE_DB_NAME, xfoil_path, refresh=args.no_resume) as cache:
                # A combined run passes each newly written shortlist to the next stage.
                if args.stage == "1" or combined:
                    run_stage1_prefilter(members, xfoil_path, args, output_dir, cache)
                if args.stage == "B" or combined:
                    run_stage_b_prefilter(members, shortlist_path, xfoil_path, args, output_dir, cache)
                if args.stage == "C" or combined:
                    stage_c_input = shortlist_path if args.stage == "C" else output_dir / STAGE_B_SHORTLIST_NAME
                    run_stage_c_prefilter(members, stage_c_input, xfoil_path, args, output_dir, cache)
                if args.stage == "D" or combined:
                    stage_d_input = shortlist_path if args.stage == "D" else output_dir / STAGE_C_SHORTLIST_NAME
                    run_stage_d_prefilter(members, stage_d_input, xfoil_path, args, output_dir, cache)
                if args.stage == "E" or combined:
                    stage_e_input = shortlist_path if args.stage == "E" else output_dir / STAGE_D_SHORTLIST_NAME
                    run_stage_e_prefilter(members, stage_e_input, xfoil_path, args, output_dir, cache)
        if args.stage == "F" or combined:
            stage_f_input = shortlist_path if args.stage == "F" else output_dir / STAGE_E_SHORTLIST_NAME
            with GeometryCache(SCRIPT_DIR / CACHE_DB_NAME, refresh=args.no_resume) as geometry_cache:
                run_stage_f_filter(members, stage_f_input, args, output_dir, geometry_cache)
    except (OSError, ValueError, csv.Error, sqlite3.Error, zipfile.BadZipFile) as exc:
        try:
            report_issue(output_dir, "ERROR: {}".format(exc))
        except OSError as log_exc:
            print("ERROR: could not write error to log: {!r}".format(log_exc),
                  file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:
        # Preserve Python's traceback while recording unexpected failures.
        try:
            append_log_message(LAST_RUN_OUTPUT_DIR or SCRIPT_DIR, traceback.format_exc().rstrip())
        except OSError as exc:
            print("ERROR: could not write traceback to log: {!r}".format(exc),
                  file=sys.stderr, flush=True)
        raise
    raise SystemExit(exit_code)
