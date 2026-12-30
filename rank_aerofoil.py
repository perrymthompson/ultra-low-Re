"""
Screen and rank Selig-format airfoils with parallel XFOIL polars.

Purpose
-------
Stage 1 runs one polar per .dat member, at Re=50,000 by default. A polar with
any physically implausible row is rejected as a whole. A profile passes when
its accepted polar has data and a positive peak CL/CD. The top 50% of passing
profiles are shortlisted by default.

Stage B runs Re=10,000 through 70,000 for the Stage 1 shortlist. It ranks each
airfoil by its highest positive CL/CD across the seven Reynolds numbers and
keeps 50% by default. A partial sweep remains eligible when at least one Re
produces a positive CL/CD; each missing or failed Re is retained in the output.

Stage C evaluates the Stage B shortlist at each airfoil's best Stage B angle.
It sums CL/CD at that same angle across Re=10,000 through 70,000, counts
missing or nonconverged points as zero, and keeps the top 50% by default.

Stage D checks the Stage B optimum and its +/-3 degree points at the optimum
Re. It retries missing points, rejects profiles without all three converged
values, and ranks passing profiles by their worst percentage drop from the
Stage B peak. It keeps the best 50% of passing profiles by default.

Stage E finds each shortlisted profile's maximum CL across all accepted
angles at Re=10,000 through 70,000. It ranks profiles with a positive maximum
CL and keeps the best 50% by default, allowing partial Reynolds sweeps.

Stage F checks the Stage E shortlist's thickness at two chordwise stations.
It retains every passing airfoil in Stage E order, without ranking or XFOIL.

The independent scoring stage ranks the Stage E shortlist using Stage B peak
CL/CD (60%), Stage C fixed-angle CL/CD sum (20%), Stage D worst sensitivity
drop (10%), and Stage E peak CL (10%). Metrics are min-max normalized among
valid candidates; a smaller sensitivity drop is better. Stage F geometry results
are reported alongside the scores without filtering or changing them.
XFOIL runs as a separate process for each airfoil/Re task. Threads dispatch
those processes, and each task uses its own temporary directory.

Inputs
------
- coord_seligFmt.zip in the directory containing this script; nested .dat members
  are accepted unless any path component is hidden or named __MACOSX. This
  archive was modified by adding a few more .dat files.
- xfoil.exe in the same directory, or on system PATH if not found there.

Options and resume behavior
---------------------------
--stage chooses 1, B, C, D, E, F, score, scorex, score-f, plot, or all (default). --stage all runs Stage 1,
B, C, D, E, and F; --stage both is an alias for all. --stage score scores the
latest complete combined run without XFOIL. --stage plot creates an interactive
HTML geometry overlay from the latest complete score output. --stage score-f
filters that score output to Stage F passers without changing scores or ranks.
--stage scorex independently scores cached polars with user-specified weights
and Reynolds ranges; it never runs XFOIL.
--stage1-re changes the
screening Re (default 50,000), --keep-pct changes the Stage 1 passing-profile
percentage (default 50), and --stage-b-keep-pct changes Stage B's percentage
(default 50); --stage-c-keep-pct independently changes Stage C's percentage
(default 50), and --stage-d-keep-pct and --stage-e-keep-pct change the
respective Stage D and E percentages (default 50 each).
Standalone Stage B uses the latest Stage 1 shortlist; C, D, and E use the
latest completed shortlist and accompanying checkpoint from the prior stage.
Standalone F uses the latest completed Stage E shortlist, without needing XFOIL.
--tip-chord-mm and --min-feature-mm set its dimensions (defaults 15 and 0.4 mm).
--shortlist overrides the input list for standalone stages. A combined run
feeds each newly generated shortlist to the next stage. --workers defaults to the
logical CPU count (or 4 if unavailable); --timeout defaults to 60 seconds per
XFOIL process. --limit restricts readable ZIP members.
Stages B through F preserve the input shortlist order in their CSV and shortlist
outputs; their stage-specific ranking still determines which profiles advance.

Each invocation writes into its own timestamped directory under runs/. A local
SQLite cache reuses completed polar results when the airfoil bytes, XFOIL binary,
Reynolds number, and command protocol match. Normalized geometry is cached
separately by original coordinate bytes and normalization version. Timeouts and
process crashes are not cached. --no-resume bypasses all cache reads and writes.

CLI usage
---------
  python rank_aerofoil.py --limit 10 --workers 8
  python rank_aerofoil.py --stage 1 --stage1-re 50000 --keep-pct 100
  python rank_aerofoil.py --stage B --stage-b-keep-pct 50
  python rank_aerofoil.py --stage C --stage-c-keep-pct 50
  python rank_aerofoil.py --stage D --stage-d-keep-pct 50
  python rank_aerofoil.py --stage E --stage-e-keep-pct 50
  python rank_aerofoil.py --stage F --tip-chord-mm 15 --min-feature-mm 0.4
  python rank_aerofoil.py --stage score
  python rank_aerofoil.py --stage score-f
  python rank_aerofoil.py --stage plot
  python rank_aerofoil.py --stage all --timeout 60 --no-resume

Outputs
-------
- runs/<run-id>/: unique per-invocation exports, checkpoints, shortlist and log.
- polar_cache.sqlite3: local cache of completed polars and normalized geometry.

The Stage 1 CSV and new checkpoint entries use Reynolds-neutral metric names;
stage1_re identifies the actual screening Re. The CSV metric columns are
max_cl_cd, opt_alpha, and converged, replacing their former *_50k names.
Older checkpoint entries with legacy names are still accepted, without
rewriting the existing file.
Changing Stage 1 Re, airfoil bytes, XFOIL executable, or command protocol
produces a distinct cache entry. The cache and run outputs are local and should
not be committed. Stages B and C use the same cache for their seven
Reynolds polars; their per-run CSV/checkpoints contain derived CL/CD metrics.
Stage C retries missing cached polars and records missing points as zero.
Stage D reuses the optimum-Re polar, caching any expanded/retried polar under
its own command protocol, and flags missing points as failed.
Stage E reuses the seven standard polars, rerunning any missing cache entries.
Stage F normalizes x to 0-1 and scales y by the same span, then interpolates
thickness at min_feature_mm/tip_chord_mm and its complement. Missing or
ambiguous intersections fail. This two-station test is a printability heuristic.
The scoring stage writes ranked CSV and shortlist files in a new run directory.
The plot stage writes an HTML overlay in another run directory.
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
import re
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
from typing import Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, TextIO, Tuple
from uuid import uuid4


# Resolve inputs, cache, and the run-output root from the script's directory.
# This keeps shell working-directory changes from selecting different assets.
SCRIPT_DIR = Path(__file__).resolve().parent
# Inputs and outputs are anchored to the script directory, not the current shell.
XFOIL_ENV_NAME = "xfoil.exe"
ZIP_NAME = "coord_seligFmt.zip"
CHECKPOINT_NAME = "checkpoint_results.jsonl"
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
RANKING_NAME = "airfoil_rankings.csv"
SCORE_RANKING_NAME = "score_rankings.csv"
SCORE_SHORTLIST_NAME = "score_shortlist.txt"
SCORE_F_RANKING_NAME = "score_f_rankings.csv"
SCORE_F_SHORTLIST_NAME = "score_f_shortlist.txt"
PLOT_NAME = "score_geometries.html"
ERROR_LOG_NAME = "run_errors.log"
CACHE_DB_NAME = "polar_cache.sqlite3"
RUNS_DIR_NAME = "runs"
# Increment when XFOIL output parsing or physical-polar validation changes.
POLAR_CACHE_VERSION = 1
GEOMETRY_CACHE_VERSION = 1
# The full search and the lower-Re sum deliberately use different Re ranges.
RE_VALUES = tuple(range(10_000, 110_001, 10_000))
SUM_RE_VALUES = tuple(range(10_000, 70_001, 10_000))
STAGE_B_RE_VALUES = tuple(range(10_000, 70_001, 10_000))
POLAR_FILENAME = "polar.pol"


# Polar keys are rounded angles; records retain the original alpha, CL, and CD.
# Result is a checkpoint- and CSV-compatible dictionary rather than a formal class.
Result = Dict[str, object]
# A polar record stores the original XFOIL alpha together with its CL and CD.
PolarRecord = Tuple[float, float, float]
# Polars index accepted angle records beneath the Reynolds number that produced them.
Polars = Dict[int, Dict[float, PolarRecord]]
# Members store a ZIP pathname and the exact Selig-format bytes supplied to XFOIL.
Members = Sequence[Tuple[str, bytes]]
# A task result ties every worker output back to its ZIP member and Reynolds number.
TaskResult = Tuple[str, int, Optional[Dict[float, PolarRecord]], List[str], str]
CachedPolarResult = Tuple[Optional[Dict[float, PolarRecord]], List[str], str]


class GeometryError(ValueError):
    """A coordinate file or its intersections cannot be evaluated safely."""


class NormalizedGeometry(NamedTuple):
    points: List[Tuple[float, float]]
    original_x_min: float
    original_x_max: float


class GeometryCache:
    """Persist normalized geometry independently of XFOIL and polar settings."""

    def __init__(self, database_path: Path) -> None:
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
        row = self._connection.execute(
            "SELECT geometry_json FROM normalized_geometry WHERE cache_key = ?",
            (self._cache_key(dat_bytes),),
        ).fetchone()
        if row is None:
            return None
        try:
            encoded = json.loads(row[0])
            points = [(float(point[0]), float(point[1])) for point in encoded["points"]]
            x_min, x_max = float(encoded["original_x_min"]), float(encoded["original_x_max"])
            if (
                len(points) < 3 or not math.isfinite(x_min) or not math.isfinite(x_max)
                or not math.isfinite(x_max - x_min) or x_min >= x_max
                or any(not math.isfinite(x) or not math.isfinite(y) for x, y in points)
                or not math.isclose(min(x for x, _ in points), 0.0, abs_tol=1e-12)
                or not math.isclose(max(x for x, _ in points), 1.0, abs_tol=1e-12)
            ):
                raise ValueError("invalid normalized coordinates or original bounds")
            return NormalizedGeometry(points, x_min, x_max)
        except (IndexError, KeyError, OverflowError, TypeError, ValueError) as exc:
            raise sqlite3.DatabaseError("invalid normalized geometry cache entry: {!r}".format(exc)) from exc

    def put(self, dat_bytes: bytes, geometry: NormalizedGeometry) -> None:
        encoded = json.dumps({
            "points": geometry.points,
            "original_x_min": geometry.original_x_min,
            "original_x_max": geometry.original_x_max,
        }, separators=(",", ":"), allow_nan=False)
        self._connection.execute(
            "INSERT OR REPLACE INTO normalized_geometry (cache_key, geometry_json) VALUES (?, ?)",
            (self._cache_key(dat_bytes), encoded),
        )
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "GeometryCache":
        return self

    def __exit__(self, _exc_type: object, _exc_value: object, _traceback: object) -> None:
        self.close()


class PolarCache:
    """Persist completed XFOIL polar results and reuse matching inputs."""

    def __init__(self, database_path: Path, xfoil_path: Path) -> None:
        self._xfoil_sha256 = self._file_sha256(xfoil_path)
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
            row = self._connection.execute(
                "SELECT result_json FROM polar_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
        if row is None:
            return None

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
        records, flags, diagnostic = result
        if any(
            flag == "WORKER_EXCEPTION"
            or flag.startswith(("CRASH_RE_", "TIMEOUT_RE_", "XFOIL_POLAR_CLEAN_ERROR"))
            for flag in flags
        ):
            return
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
    runs_dir = script_dir / RUNS_DIR_NAME
    runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = runs_dir / "{}-{}".format(timestamp, uuid4().hex[:8])
    output_dir.mkdir()
    return output_dir


def find_latest_shortlist(script_dir: Path) -> Optional[Path]:
    """Find the newest generated Stage 1 shortlist, including a legacy root file."""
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
    """Resolve an absolute path to xfoil.exe.

    Parameters
    ----------
    script_dir : Path
        Directory containing this script and, preferably, xfoil.exe.

    Returns
    -------
    Optional[Path]
        Absolute executable path, or None if no executable can be found.

    Edge Cases
    ----------
    Relative PATH entries are converted to absolute locations where possible.
    """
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
    """Build the exact split positive/negative XFOIL command protocol.

    Parameters
    ----------
    reynolds : int
        Reynolds number for this viscous polar.

    Returns
    -------
    str
        Commands with blank lines and PACC state transitions.

    Edge Cases
    ----------
    Each invocation loads foil.dat, produces one local polar.pol, and exits.
    """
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
        "N 9",
        "",
        "ITER 200",
        # PACC starts recording before the positive and negative angle sweeps.
        "PACC",
        POLAR_FILENAME,
        "",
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
    upper = max(12.0, math.ceil((alpha + 3.0) * 2.0) / 2.0)
    lower = min(-8.0, math.floor((alpha - 3.0) * 2.0) / 2.0)
    commands = build_xfoil_commands(reynolds)
    commands = commands.replace("ASEQ 0 12 0.5", "ASEQ 0 {:.2f} 0.5".format(upper))
    commands = commands.replace("ASEQ 0 -8 -0.5", "ASEQ 0 {:.2f} -0.5".format(lower))
    retry = []
    for target in (alpha - 3.0, alpha, alpha + 3.0):
        step = 0.5 if target >= 0.0 else -0.5
        retry.extend(("INIT", "ASEQ 0 {:.2f} {}".format(target, step), "ALFA {:.2f}".format(target)))
    return commands.replace("\nPACC\n\nQUIT\n", "\n" + "\n".join(retry) + "\nPACC\n\nQUIT\n")


def parse_polar(text: str) -> Dict[float, Tuple[float, float, float]]:
    """Parse XFOIL .pol text and deduplicate rounded angle keys.

    Parameters
    ----------
    text : str
        Contents of XFOIL polar.pol.

    Returns
    -------
    Dict[float, Tuple[float, float, float]]
        Mapping rounded alpha to (alpha, CL, CD).

    Edge Cases
    ----------
    Header and malformed lines are ignored; the first valid duplicate alpha
    is retained to avoid later split-sweep inconsistencies. A record is valid
    here when alpha, CL, and CD parse as finite floats; physical filtering is
    performed separately in execute_polar.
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
    """Execute one XFOIL polar with a hard timeout and isolated local files.

    Parameters
    ----------
    xfoil_path : Path
        Absolute XFOIL executable path.
    temp_dir : Path
        Worker-specific TemporaryDirectory used as subprocess cwd.
    reynolds : int
        Reynolds number for this polar.
    timeout_seconds : float
        Per-polar subprocess timeout in seconds.
    commands : Optional[str]
        Optional alternate XFOIL protocol; None uses the standard polar.

    Returns
    -------
    Tuple[Optional[Dict[...]], List[str], str]
        Valid polar mapping, flags, and a diagnostic log string.

    Edge Cases
    ----------
    Timeout, non-zero exit, access violation/OSError, missing file, and empty
    or malformed file return None for records and an explanatory flag. The
    whole Reynolds polar is likewise rejected (None, UNPHYSICAL_POL_RE_*) if
    any parsed row has non-positive CD, CD below 85% of laminar flat-plate
    drag, or |CL/CD| above 150 (500 above Re=200,000); no individual rows are
    dropped. A failed stale-file cleanup is flagged, but execution still
    proceeds.
    """
    flags: List[str] = []
    log_lines: List[str] = []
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

        records = parse_polar(raw)
        if not records:
            flags.append("MALFORMED_POL_RE_{}".format(reynolds))
            log_lines.append("Re={} polar.pol contained no valid alpha/CL/CD rows".format(reynolds))
            return None, flags, "\n".join(log_lines)

        # Reject the entire Re polar if XFOIL drops onto an unphysical low-CD branch
        # (below 85% of 2-sided Blasius laminar flat-plate drag: 2 * 1.328 / sqrt(Re))
        # or exceeds a plausible CL/CD ceiling for low-Re flows.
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
    """Look up CL/CD using the alpha rounded to the polar's two-decimal key.

    Parameters
    ----------
    records : Mapping[float, Tuple[float, float, float]]
        Valid one-record-per-angle polar map.
    alpha : float
        Requested angle of attack.

    Returns
    -------
    Optional[float]
        CL/CD if the exact rounded key is found, otherwise None.

    Edge Cases
    ----------
    A None result means the rounded key is absent or its CD is non-positive;
    this function does not interpolate between angles.
    """
    key = round(alpha, 2)
    record = records.get(key)
    if record is None:
        return None
    cd = record[2]
    if cd <= 0.0:
        return None
    return record[1] / cd


def calculate_airfoil_metrics(
    dat_filename: str,
    polars: Mapping[int, Mapping[float, Tuple[float, float, float]]],
    flags: Iterable[str],
) -> Result:
    """Calculate raw metrics, sensitivity flags, and summary fields.

    Parameters
    ----------
    dat_filename : str
        Name of the source ZIP member.
    polars : Mapping[int, Mapping[float, Tuple[float, float, float]]]
        Valid polar records keyed by Reynolds number.
    flags : Iterable[str]
        Warnings collected during XFOIL execution.

    Returns
    -------
    Result
        A JSON-checkpoint-compatible raw result dictionary.

    Edge Cases
    ----------
    Missing or non-positive per-Re peaks count as zero in the 10k-70k sum and
    receive MISSING_RE flags. Sensitivity uses the peak-CL/CD Re at exactly
    alpha +/- 3 degrees: missing or out-of-range points cost 100%, and negative
    CL/CD is floored at zero. A non-positive peak also costs 100% on both sides.
    The result includes metric and execution flags but never raw polar tables.
    """
    # Copy flags to a set so checkpoint data has no duplicate warning entries.
    result_flags = set(flags)
    best_ratio = -math.inf
    opt_re = 0
    opt_alpha = 0.0
    max_cl = -math.inf
    max_cl_re = 0
    max_cl_alpha = 0.0

    # Find global peak efficiency and peak lift, which may occur at different Re.
    # Ascending Re/alpha and strict comparisons retain the first equal peak.
    converged_re_count = 0
    for re in RE_VALUES:
        records = polars.get(re)
        if records:
            converged_re_count += 1
        for alpha_key in sorted(records or {}):
            alpha, cl, cd = (records or {})[alpha_key]
            if cd <= 0.0:
                continue
            ratio = cl / cd
            if ratio > best_ratio:
                best_ratio = ratio
                opt_re = re
                opt_alpha = alpha
            if cl > max_cl:
                max_cl = cl
                max_cl_re = re
                max_cl_alpha = alpha

    # No usable records must not leak infinite sentinel values into checkpoints.
    if not math.isfinite(best_ratio):
        best_ratio = 0.0
    if not math.isfinite(max_cl):
        max_cl = 0.0

    # A missing or non-positive Reynolds peak contributes zero to the sum.
    # This 10k-70k component is intentionally one of the weighted Stage 2 features.
    sum_ratio = 0.0
    for re in SUM_RE_VALUES:
        records = polars.get(re)
        per_re_max = 0.0
        if records:
            re_values = [cl / cd for _, cl, cd in records.values() if cd > 0.0]
            if re_values:
                per_re_max = max(0.0, max(re_values))
        if per_re_max <= 0.0:
            result_flags.add("MISSING_RE_{}K".format(re // 1000))
        sum_ratio += per_re_max

    # Sensitivity is measured on the same polar that produced peak efficiency.
    # The peak angle is shifted by exactly +/-3 degrees to test off-optimum robustness.
    opt_records = polars.get(opt_re, {})
    plus_target = opt_alpha + 3.0
    minus_target = opt_alpha - 3.0

    # The XFOIL command protocol only requests alpha between -8 and +12 degrees.
    # Missing, out-of-range and non-positive sensitivity points cost at most 100%.
    if best_ratio <= 0.0:
        worst_drop = 100.0
        drop_plus = 100.0
        drop_minus = 100.0
        result_flags.add("NON_POSITIVE_MAX_CL_CD")
    else:
        if plus_target > 12.0 or plus_target < -8.0:
            drop_plus = 100.0
            result_flags.add("OOB_SENS_PLUS3")
        else:
            plus_value = lookup_cl_cd(opt_records, plus_target)
            if plus_value is None:
                drop_plus = 100.0
                result_flags.add("MISSING_SENS_PLUS3")
            else:
                plus_value = max(0.0, plus_value)
                drop_plus = ((best_ratio - plus_value) / best_ratio) * 100.0

        if minus_target > 12.0 or minus_target < -8.0:
            drop_minus = 100.0
            result_flags.add("OOB_SENS_MINUS3")
        else:
            minus_value = lookup_cl_cd(opt_records, minus_target)
            if minus_value is None:
                drop_minus = 100.0
                result_flags.add("MISSING_SENS_MINUS3")
            else:
                minus_value = max(0.0, minus_value)
                drop_minus = ((best_ratio - minus_value) / best_ratio) * 100.0

        worst_drop = max(drop_plus, drop_minus)

    if converged_re_count == 0:
        result_flags.add("NO_CONVERGED_DATA")

    return {
        "dat_filename": dat_filename,
        "airfoil_name": Path(dat_filename).stem,
        "max_cl_cd": best_ratio,
        "opt_re": opt_re,
        "opt_alpha": opt_alpha,
        "sum_cl_cd_10k_70k": sum_ratio,
        "worst_drop_pm3deg_pct": worst_drop,
        "drop_plus3_pct": drop_plus,
        "drop_minus3_pct": drop_minus,
        "max_cl": max_cl,
        "max_cl_re": max_cl_re,
        "max_cl_alpha": max_cl_alpha,
        "converged_re_count": converged_re_count,
        "flags": sorted(result_flags),
    }


def run_single_re_task(
    dat_filename: str,
    dat_bytes: bytes,
    xfoil_path: Path,
    reynolds: int,
    timeout_seconds: float,
    cache: Optional[PolarCache] = None,
) -> TaskResult:
    """Run one Reynolds polar in its own temporary directory.

    Parameters
    ----------
    dat_filename : str
        Original ZIP member name.
    dat_bytes : bytes
        Unmodified Selig file contents.
    xfoil_path : Path
        Absolute executable path.
    reynolds : int
        Reynolds number for this isolated task.
    timeout_seconds : float
        Hard timeout for the XFOIL subprocess.
    cache : Optional[PolarCache]
        Persistent cache shared by the current invocation.

    Returns
    -------
    TaskResult
        Member name, Reynolds number, filtered records, flags and diagnostic.

    Edge Cases
    ----------
    Setup failures are returned as WORKER_EXCEPTION diagnostics; malformed data
    is passed through to XFOIL. Transient process failures are not cached.
    """
    cached_result = cache.get(dat_bytes, reynolds) if cache is not None else None
    if cached_result is not None:
        records, flags, diagnostic = cached_result
        return dat_filename, reynolds, records, flags, diagnostic

    try:
        with tempfile.TemporaryDirectory(prefix="rank_aerofoil_") as tmp:
            # Isolate all files per task so different Reynolds numbers can overlap.
            temp_dir = Path(tmp)
            (temp_dir / "foil.dat").write_bytes(dat_bytes)
            records, flags, diagnostic = execute_polar(xfoil_path, temp_dir, reynolds, timeout_seconds)
    except Exception as exc:
        return dat_filename, reynolds, None, ["WORKER_EXCEPTION"], (
            "Re={} WORKER_EXCEPTION: {!r}".format(reynolds, exc)
        )
    result = (records, flags, diagnostic)
    if cache is not None:
        cache.put(dat_bytes, reynolds, result)
    return dat_filename, reynolds, records, flags, diagnostic


def iter_re_results(
    members: Members,
    reynolds_values: Sequence[int],
    xfoil_path: Path,
    timeout_seconds: float,
    workers: int,
    cache: Optional[PolarCache] = None,
) -> Iterator[TaskResult]:
    """Yield completed isolated tasks while bounding the thread-pool queue.

    Parameters
    ----------
    members : Members
        Airfoil names and bytes to screen.
    reynolds_values : Sequence[int]
        Reynolds numbers to run for each airfoil.
    xfoil_path : Path
        Absolute XFOIL executable path.
    timeout_seconds : float
        Per-task timeout.
    workers : int
        Maximum concurrent subprocesses.
    cache : Optional[PolarCache]
        Persistent cache shared by worker threads.

    Returns
    -------
    Iterator[TaskResult]
        Results in task completion order.

    Edge Cases
    ----------
    Future failures are converted to explicit per-task worker diagnostics.
    Tasks are generated in member/Re order, but results are yielded as they
    finish. At most twice the worker count is queued at once.
    """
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


def iter_airfoil_sweeps(
    members: Members,
    xfoil_path: Path,
    timeout_seconds: float,
    workers: int,
    cache: Optional[PolarCache] = None,
) -> Iterator[Tuple[str, Polars, List[str], List[str]]]:
    """Aggregate task results and yield each airfoil after all Reynolds runs.

    Parameters
    ----------
    members : Members
        Airfoil names and bytes for full sweeps.
    xfoil_path : Path
        Absolute XFOIL executable path.
    timeout_seconds : float
        Per-task timeout.
    workers : int
        Maximum concurrent subprocesses.
    cache : Optional[PolarCache]
        Persistent cache shared by worker threads.

    Returns
    -------
    Iterator[Tuple[str, Polars, List[str], List[str]]]
        Member name, collected polars, flags and diagnostic lines.

    Edge Cases
    ----------
    Failed tasks still count as completed and retain their flags and diagnostics.
    An airfoil is yielded only after every requested Re task has returned;
    its in-memory polar tables are discarded from the accumulator at that point.
    """
    pending: Dict[str, int] = {}
    polars_by_name: Dict[str, Polars] = {}
    flags_by_name: Dict[str, List[str]] = {}
    logs_by_name: Dict[str, List[str]] = {}
    for name, reynolds, records, flags, diagnostic in iter_re_results(
        members, RE_VALUES, xfoil_path, timeout_seconds, workers, cache
    ):
        # Create state when the first Re completes, not when work is submitted.
        if name not in pending:
            pending[name] = len(RE_VALUES)
            polars_by_name[name] = {}
            flags_by_name[name] = []
            logs_by_name[name] = []
        if records is not None:
            polars_by_name[name][reynolds] = records
        flags_by_name[name].extend(flags)
        if diagnostic:
            logs_by_name[name].append("{} {}".format(name, diagnostic))
        # A failed Re must still decrement the completion count.
        pending[name] -= 1
        if pending[name] == 0:
            del pending[name]
            yield name, polars_by_name.pop(name), flags_by_name.pop(name), logs_by_name.pop(name)


def read_checkpoint(checkpoint_path: Path) -> Dict[str, Result]:
    """Load valid completed result objects from a JSON Lines checkpoint.

    Parameters
    ----------
    checkpoint_path : Path
        checkpoint_results.jsonl location.

    Returns
    -------
    Dict[str, Result]
        Mapping of dat_filename to raw or final result.

    Edge Cases
    ----------
    Malformed JSON lines are logged and skipped. Older results with an extra
    max_tc_pct field remain valid and can still be ranked and exported.
    Later entries replace earlier entries with the same dat_filename. A valid
    JSON value that is not an object raises rather than being skipped; objects
    without a string dat_filename are ignored.
    """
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


def is_eligible_for_ranking(item: Mapping[str, object]) -> bool:
    """Require converged data, positive peak CL/CD, and complete 10k-70k coverage."""
    # Eligibility is deliberately independent of the 80k-110k sweep values:
    # partial high-Re convergence is allowed, but low-Re coverage is mandatory.
    if int(item.get("converged_re_count", 0)) <= 0:
        return False
    if float(item.get("max_cl_cd", 0.0)) <= 0.0:
        return False
    flags = item.get("flags", [])
    if isinstance(flags, (list, tuple, set)):
        if any(str(flag).startswith("MISSING_RE_") for flag in flags):
            return False
    return True


def normalize_and_rank(results: Iterable[Result]) -> List[Result]:
    """Normalize eligible metrics and sort the complete result set.

    Parameters
    ----------
    results : Iterable[Result]
        Raw metrics loaded from checkpoint plus newly computed results.

    Returns
    -------
    List[Result]
        Ranked results sorted by eligibility and then descending composite score.

    Edge Cases
    ----------
    Constant ranges and no-convergence entries use normalized 0.0 so no division
    by zero or accidental infinite score can occur. The dictionaries supplied
    by the caller are updated in place. Ineligible profiles receive score zero
    and one reason flag: NO_CONVERGED_DATA, INELIGIBLE_MISSING_10K_70K, or
    NON_POSITIVE_MAX_CL_CD. Partial convergence at 80k-110k remains eligible.
    Stable sorting preserves input order for equal eligibility and score.
    """
    items = list(results)

    eligible = [item for item in items if is_eligible_for_ranking(item)]

    metric_keys = (
        "max_cl_cd",
        "sum_cl_cd_10k_70k",
        "worst_drop_pm3deg_pct",
        "max_cl",
    )
    minima = {key: 0.0 for key in metric_keys}
    maxima = {key: 0.0 for key in metric_keys}

    # Only eligible foils establish the normalization bounds for every metric.
    for key in metric_keys:
        values = [float(item[key]) for item in eligible]
        minima[key] = min(values) if values else 0.0
        maxima[key] = max(values) if values else 0.0

    for item in items:
        eligible_item = is_eligible_for_ranking(item)
        if not eligible_item:
            # Ineligible results always sort below every eligible result.
            item["norm_max_cl_cd"] = 0.0
            item["norm_sum_cl_cd_10k_70k"] = 0.0
            item["norm_sensitivity"] = 0.0
            item["norm_max_cl"] = 0.0
            item["total_score"] = 0.0
            flags = set(item.get("flags", []))
            if int(item.get("converged_re_count", 0)) <= 0:
                flags.add("NO_CONVERGED_DATA")
            elif any(str(flag).startswith("MISSING_RE_") for flag in flags):
                flags.add("INELIGIBLE_MISSING_10K_70K")
            else:
                flags.add("NON_POSITIVE_MAX_CL_CD")
            item["flags"] = sorted(flags)
            continue

        # Higher lift and efficiency are better; sensitivity is inverted below.
        normalized: Dict[str, float] = {}
        for key in ("max_cl_cd", "sum_cl_cd_10k_70k", "max_cl"):
            span = maxima[key] - minima[key]
            normalized[key] = 0.0 if span <= 1e-15 else (float(item[key]) - minima[key]) / span

        # Reverse this metric so the smallest worst-case drop scores highest.
        sensitivity_span = maxima["worst_drop_pm3deg_pct"] - minima["worst_drop_pm3deg_pct"]
        if sensitivity_span <= 1e-15:
            normalized["worst_drop_pm3deg_pct"] = 0.0
        else:
            normalized["worst_drop_pm3deg_pct"] = (
                maxima["worst_drop_pm3deg_pct"] - float(item["worst_drop_pm3deg_pct"])
            ) / sensitivity_span

        item["norm_max_cl_cd"] = normalized["max_cl_cd"]
        item["norm_sum_cl_cd_10k_70k"] = normalized["sum_cl_cd_10k_70k"]
        item["norm_sensitivity"] = normalized["worst_drop_pm3deg_pct"]
        item["norm_max_cl"] = normalized["max_cl"]
        # Combine the normalized components using the configured 60/20/10/10 weights.
        item["total_score"] = (
            0.60 * normalized["max_cl_cd"]
            + 0.20 * normalized["sum_cl_cd_10k_70k"]
            + 0.10 * normalized["worst_drop_pm3deg_pct"]
            + 0.10 * normalized["max_cl"]
        )

    # Eligibility precedes score so a zero-score success ranks above a failure.
    items.sort(
        key=lambda item: (
            is_eligible_for_ranking(item),
            float(item.get("total_score", 0.0)),
        ),
        reverse=True,
    )
    for rank, item in enumerate(items, 1):
        item["rank"] = rank
    return items


def zip_member_is_airfoil(filename: str) -> bool:
    """Determine whether a ZIP entry is an eligible .dat airfoil.

    Parameters
    ----------
    filename : str
        ZIP member pathname.

    Returns
    -------
    bool
        True for a nested non-hidden, non-__MACOSX .dat file.

    Edge Cases
    ----------
    Hidden .dat-like names are excluded by pathname components. The caller
    separately excludes directory entries.
    """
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


def write_ranking_csv(csv_path: Path, ranked: Sequence[Result]) -> None:
    """Write the final ranking deliverable in the requested column order.

    Parameters
    ----------
    csv_path : Path
        Destination CSV path.
    ranked : Sequence[Result]
        Ranked final result objects.

    Returns
    -------
    None

    Edge Cases
    ----------
    Missing floating-point metric fields default to 0.0, and flags are written
    as semicolon-separated text. Extra fields from older checkpoints are ignored.
    """
    columns = [
        "rank", "airfoil_name", "dat_filename", "total_score",
        "max_cl_cd", "opt_re", "opt_alpha", "sum_cl_cd_10k_70k",
        "worst_drop_pm3deg_pct", "drop_plus3_pct", "drop_minus3_pct",
        "max_cl", "max_cl_re", "max_cl_alpha", "norm_max_cl_cd",
        "norm_sum_cl_cd_10k_70k", "norm_sensitivity", "norm_max_cl",
        "converged_re_count", "flags",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        # Copy each item so CSV-specific flag formatting does not alter results.
        for item in ranked:
            row = dict(item)
            row["flags"] = ";".join(sorted(set(str(flag) for flag in item.get("flags", []))))
            for key in ("total_score", "max_cl_cd", "opt_alpha",
                        "sum_cl_cd_10k_70k", "worst_drop_pm3deg_pct",
                        "drop_plus3_pct", "drop_minus3_pct", "max_cl",
                        "max_cl_alpha", "norm_max_cl_cd", "norm_sum_cl_cd_10k_70k",
                        "norm_sensitivity", "norm_max_cl"):
                if key not in row:
                    row[key] = 0.0
            writer.writerow(row)


def append_log_message(output_dir: Path, message: str) -> None:
    """Append a diagnostic to the error log without printing it.

    Parameters
    ----------
    output_dir : Path
        Directory containing the error log.
    message : str
        Diagnostic to append.

    Returns
    -------
    None
        The message is written and the log handle is closed.

    Edge Cases
    ----------
    Log write errors propagate to the caller.
    """
    with (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def report_issue(output_dir: Path, message: str) -> None:
    """Report a diagnostic to stderr and this run's error log.

    Parameters
    ----------
    output_dir : Path
        Directory containing the error log.
    message : str
        Diagnostic to print and append.

    Returns
    -------
    None
        The message is flushed to stderr and appended to the log.

    Edge Cases
    ----------
    Log write errors propagate to the caller.
    """
    print(message, file=sys.stderr, flush=True)
    append_log_message(output_dir, message)


def export_top_polars(
    ranked: Sequence[Result],
    zip_path: Path,
    xfoil_path: Path,
    output_dir: Path,
    timeout_seconds: float,
    workers: int,
    cache: Optional[PolarCache] = None,
) -> bool:
    """Export filtered polars for up to ten eligible ranked airfoils.

    Parameters
    ----------
    ranked : Sequence[Result]
        Results in ranking order, including results loaded from checkpoints.
    zip_path : Path
        Source archive containing the original dat_filename members.
    xfoil_path : Path
        Executable used by the original ranking sweep.
    output_dir : Path
        Parent of the top10_polars directory.
    timeout_seconds : float
        Per-Reynolds XFOIL timeout for uncached tasks.
    workers : int
        Maximum number of concurrent Reynolds tasks.
    cache : Optional[PolarCache]
        Persistent cache shared with the ranking stages.

    Returns
    -------
    bool
        False if a selected airfoil cannot be exported or its metrics disagree.

    Edge Cases
    ----------
    Existing CSVs in a reused output directory are removed even if no airfoils
    qualify. Missing Reynolds data is reported to stderr and the run log, and
    checkpoint metrics are compared with the cached or newly computed sweeps.
    Missing Re data alone does not force failure if the remaining
    data and recalculated scoring metrics match; a changed converged_re_count
    is only a warning. No usable data, worker exceptions, a missing member, or
    a scoring metric mismatch make the return value False.
    """
    # Normally this is a new run directory; cleanup also supports direct reuse.
    polar_dir = output_dir / "top10_polars"
    polar_dir.mkdir(parents=True, exist_ok=True)
    for path in polar_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".csv":
            path.unlink()

    # Rankings already encode the tie-breaker; take eligible entries in order.
    selected = [item for item in ranked if is_eligible_for_ranking(item)][:10]
    if not selected:
        return True

    complete = True
    # Read by the full ZIP member name, including directories, for resumed runs.
    work_members: List[Tuple[str, bytes]] = []
    items_by_name: Dict[str, Result] = {}
    with zipfile.ZipFile(zip_path, "r") as archive:
        for item in selected:
            dat_filename = str(item["dat_filename"])
            try:
                data = archive.read(dat_filename)
            except (KeyError, OSError, zipfile.BadZipFile) as exc:
                report_issue(output_dir, "ERROR: cannot export {}: {}".format(dat_filename, exc))
                complete = False
                continue
            work_members.append((dat_filename, data))
            items_by_name[dat_filename] = item

    if not work_members:
        return complete

    # Export uses the same task cache as Stage 2, avoiding another XFOIL run.
    for name, polars, flags, diagnostics in iter_airfoil_sweeps(
        work_members, xfoil_path, timeout_seconds, workers, cache
    ):
        item = items_by_name[name]
        # Empty and absent per-Re mappings both count as missing export data.
        missing = [reynolds for reynolds in RE_VALUES if not polars.get(reynolds)]
        if flags or missing:
            report_issue(output_dir, "WARN: polar export {} flags={} missing_Re={}".format(
                item["dat_filename"], ", ".join(flags) or "none", missing))
            for diagnostic in diagnostics:
                report_issue(output_dir, "  " + diagnostic)
        if not any(polars.values()) or "WORKER_EXCEPTION" in flags:
            complete = False

        # Report cache or solver results that disagree with the ranking metrics.
        rerun = calculate_airfoil_metrics(str(item["dat_filename"]), polars, flags)
        metric_keys = (
            "max_cl_cd", "opt_re", "opt_alpha", "sum_cl_cd_10k_70k",
            "worst_drop_pm3deg_pct", "drop_plus3_pct", "drop_minus3_pct",
            "max_cl", "max_cl_re", "max_cl_alpha",
        )
        # Compare only metrics present in the stored result, with tight tolerance.
        changed = [
            key for key in metric_keys
            if key in item and not math.isclose(
                float(item[key]), float(rerun[key]), rel_tol=1e-9, abs_tol=1e-9
            )
        ]
        if changed:
            report_issue(output_dir, "WARN: polar export differs from ranking for {}: {}".format(
                item["dat_filename"], ", ".join(changed)))
            complete = False
        elif int(item.get("converged_re_count", 0)) != int(rerun["converged_re_count"]):
            report_issue(
                output_dir,
                "WARN: polar export converged_re_count differed for {} ({} -> {}), scoring metrics unchanged".format(
                    item["dat_filename"], item.get("converged_re_count"), rerun["converged_re_count"]
                ),
            )

        # A rank prefix disambiguates names that sanitize to the same value.
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(item["airfoil_name"]))
        safe_name = safe_name.strip(" .")[:100] or "airfoil"
        csv_path = polar_dir / "rank_{:02d}_{}_polars.csv".format(int(item["rank"]), safe_name)
        # Sort by Re and actual alpha, and calculate the same CL/CD used in scoring.
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("reynolds", "alpha", "cl", "cd", "cl_cd"))
            for reynolds in sorted(polars):
                for alpha, cl, cd in sorted(polars[reynolds].values(), key=lambda row: row[0]):
                    writer.writerow((reynolds, alpha, cl, cd, cl / cd))
        print("Wrote polar CSV: {}".format(csv_path), flush=True)
    return complete


def append_checkpoint(checkpoint_handle: TextIO, result: Result) -> None:
    """Append one completed result and flush it before processing continues.

    Parameters
    ----------
    checkpoint_handle : object
        Open text file handle supporting write and flush.
    result : Result
        Completed raw result object.

    Returns
    -------
    None

    Edge Cases
    ----------
    A malformed partial JSON line is reported and skipped when resuming.
    """
    checkpoint_handle.write(json.dumps(result, sort_keys=True) + "\n")
    checkpoint_handle.flush()


def append_error_log(log_handle: TextIO, dat_filename: str, lines: Sequence[str]) -> None:
    """Append worker diagnostics immediately to run_errors.log.

    Parameters
    ----------
    log_handle : object
        Open text file handle.
    dat_filename : str
        Airfoil whose worker emitted diagnostics; lines already contain its name.
    lines : Sequence[str]
        Diagnostic strings.

    Returns
    -------
    None

    Edge Cases
    ----------
    Empty diagnostics produce no extra log entry. The dat_filename argument is
    not prepended here because callers format the individual lines themselves.
    """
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
    """Parse command-line execution controls.

    Parameters
    ----------
    None
        Arguments are read from the process command line.

    Returns
    -------
    argparse.Namespace
        Stage, shortlist, screening, worker and resume settings.

    Edge Cases
    ----------
    Negative --limit values are normalized to zero and negative/zero workers
    are rejected with argparse errors. Timeout must be finite and positive,
    Stage 1 Re must be positive, and keep percentages must be finite in (0, 100].
    Invalid arguments are logged before argparse exits.
    """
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
        help="Bypass all persistent cache reads and writes and rerun XFOIL tasks",
    )
    args = parser.parse_args()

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
    """Count timeout flags represented in one result object.

    Parameters
    ----------
    result : Mapping[str, object]
        Completed result containing a flags collection.

    Returns
    -------
    int
        Number of TIMEOUT_RE_* warning entries.

    Edge Cases
    ----------
    A missing or non-collection flags field has no countable timeouts. The
    result is a flag count, not the number of affected airfoils.
    """
    flags = result.get("flags", [])
    if not isinstance(flags, (list, tuple, set)):
        return 0
    return sum(1 for flag in flags if str(flag).startswith("TIMEOUT_RE_"))


def has_airfoil_error(result: Mapping[str, object]) -> bool:
    """Identify an airfoil with at least one execution or input error.

    Parameters
    ----------
    result : Mapping[str, object]
        Result containing execution flags.

    Returns
    -------
    bool
        True when any flag denotes an execution failure.

    Edge Cases
    ----------
    A missing or non-collection flags field is not counted as an error. A
    whole polar rejected as unphysical (UNPHYSICAL_POL_RE_*) is an error.
    Metric-only flags such as MISSING_RE_* are not execution errors here.
    """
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
    """Screen each airfoil once and write the ranked prefilter and shortlist.

    Parameters
    ----------
    members : Members
        Limited ZIP members to screen.
    xfoil_path : Path
        XFOIL executable path.
    args : argparse.Namespace
        Reynolds number, keep percentage, timeout, workers and resume options.
    output_dir : Path
        Directory for checkpoints, ranking, shortlist and error log.
    cache : Optional[PolarCache]
        Persistent cache shared with later stages.

    Returns
    -------
    None
        Completed results are flushed incrementally to the Stage 1 checkpoint.

    Edge Cases
    ----------
    A changed Stage 1 Reynolds number invalidates prior entries. Passing
    profiles have converged with positive peak CL/CD; the selected count is
    ceil(passing count * keep percentage / 100). A polar with data but no
    positive CL/CD has converged=True but does not pass. Legacy checkpoint
    metric names are converted in memory. An empty or entirely failed
    selection produces an empty shortlist.
    """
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

    shortlist_order = read_ordered_shortlist(shortlist_path)
    shortlist = set(shortlist_order)
    selected = [(name, data) for name, data in members if name in shortlist]
    available_names = {name for name, _ in selected}
    for name in sorted(shortlist - available_names):
        message = "WARN: Stage B shortlist member not found in selected ZIP inputs: {}".format(name)
        print(message, file=sys.stderr, flush=True)
        with (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
            log.write(message + "\n")

    checkpoint_path = output_dir / STAGE_B_CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    results: Dict[str, Result] = {
        name: previous[name] for name, _ in selected if name in previous
    }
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

    ranked = [results[name] for name, _ in selected if name in results]
    ranked.sort(
        key=lambda item: (bool(item.get("eligible")), float(item["best_cl_cd"])),
        reverse=True,
    )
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

    eligible = [item for item in ranked if bool(item.get("eligible"))]
    keep_count = math.ceil(len(eligible) * args.stage_b_keep_pct / 100.0)
    retained = eligible[:keep_count]
    retained_names = {str(item["dat_filename"]) for item in retained}
    stage_b_shortlist = output_dir / STAGE_B_SHORTLIST_NAME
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
    """Rank the Stage B shortlist by summed CL/CD at its saved best angle."""
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage C shortlist not found: {}".format(shortlist_path))
    stage_b_checkpoint = shortlist_path.parent / STAGE_B_CHECKPOINT_NAME
    if not stage_b_checkpoint.is_file():
        raise FileNotFoundError("Stage B checkpoint not found: {}".format(stage_b_checkpoint))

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
            result = partial[name]
            ratio = lookup_cl_cd(records, angles[name]) if records else None
            point_flags = list(flags)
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
    """Evaluate the saved optimum and its two sensitivity points."""
    _, _, records, flags, diagnostic = run_single_re_task(
        name, dat_bytes, xfoil_path, reynolds, timeout, cache
    )
    diagnostics = [diagnostic] if diagnostic else []
    point_angles = {"at_best": alpha, "minus3": alpha - 3.0, "plus3": alpha + 3.0}
    values = {
        key: lookup_cl_cd(records, angle) if records else None
        for key, angle in point_angles.items()
    }

    if any(value is None for value in values.values()):
        commands = build_stage_d_commands(reynolds, alpha)
        cached = cache.get(dat_bytes, reynolds, commands) if cache is not None else None
        if cached is None:
            with tempfile.TemporaryDirectory(prefix="rank_aerofoil_stage_d_") as tmp:
                temp_dir = Path(tmp)
                (temp_dir / "foil.dat").write_bytes(dat_bytes)
                cached = execute_polar(xfoil_path, temp_dir, reynolds, timeout, commands)
            if cache is not None:
                cache.put(dat_bytes, reynolds, cached, commands)
        expanded_records, expanded_flags, expanded_diagnostic = cached
        flags.extend(expanded_flags)
        if expanded_diagnostic:
            diagnostics.append(expanded_diagnostic)
        if expanded_records:
            for key, angle in point_angles.items():
                if values[key] is None:
                    values[key] = lookup_cl_cd(expanded_records, angle)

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
    shortlist_order = read_ordered_shortlist(shortlist_path)
    shortlist = set(shortlist_order)
    selected = [(name, data) for name, data in members if name in shortlist]
    for name in sorted(shortlist - {name for name, _ in selected}):
        report_issue(output_dir, "WARN: Stage D shortlist member not found in selected ZIP inputs: {}".format(name))

    stage_c_results = read_checkpoint(stage_c_checkpoint)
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

    checkpoint_path = output_dir / STAGE_D_CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    results: Dict[str, Result] = {name: previous[name] for name, _ in selected if name in previous}
    initial_count = len(results)
    pending = iter((name, data) for name, data in selected if name not in results)
    timeouts = sum(count_timeout_errors(result) for result in results.values())
    errors = sum(has_airfoil_error(result) for result in results.values())
    start = time.monotonic()
    mode = "w" if args.no_resume else "a"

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

    ranked = [results[name] for name, _ in selected if name in results]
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
    shortlist_order = read_ordered_shortlist(shortlist_path)
    shortlist = set(shortlist_order)
    selected = [(name, data) for name, data in members if name in shortlist]
    for name in sorted(shortlist - {name for name, _ in selected}):
        report_issue(output_dir, "WARN: Stage E shortlist member not found in selected ZIP inputs: {}".format(name))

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
    """Parse one Selig outline and scale its x extent and y coordinates to unit chord."""
    try:
        text = dat_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GeometryError("coordinate file is not UTF-8") from exc
    points: List[Tuple[float, float]] = []
    title_seen = False
    section_break = False
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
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
    if len(points) < 3:
        raise GeometryError("fewer than three coordinate points")
    x_min = min(x for x, _ in points)
    x_max = max(x for x, _ in points)
    span = x_max - x_min
    if not math.isfinite(span) or span <= 0.0:
        raise GeometryError("invalid or zero x-coordinate span")
    normalized = [((x - x_min) / span, y / span) for x, y in points]
    if any(not math.isfinite(x) or not math.isfinite(y) for x, y in normalized):
        raise GeometryError("normalized coordinates are not finite")
    return NormalizedGeometry(normalized, x_min, x_max)


def thickness_at_station(points: Sequence[Tuple[float, float]], station: float) -> float:
    """Intersect a closed piecewise-linear outline with a vertical station."""
    edges = [(point, points[(index + 1) % len(points)]) for index, point in enumerate(points)
             if point != points[(index + 1) % len(points)]]
    intersections: List[Tuple[float, int]] = []
    for index, ((x1, y1), (x2, y2)) in enumerate(edges):
        if not min(x1, x2) <= station <= max(x1, x2):
            continue
        if x1 == x2:
            if station == x1 and y1 != y2:
                raise GeometryError("station overlaps a vertical outline segment")
            continue
        if station == x1:
            y = y1
        elif station == x2:
            y = y2
        else:
            y = y1 + (station - x1) / (x2 - x1) * (y2 - y1)
        if not math.isfinite(y):
            raise GeometryError("non-finite station intersection")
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
    """Filter the Stage E shortlist by thickness, retaining its original order."""
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage F shortlist not found: {}".format(shortlist_path))
    names = read_ordered_shortlist(shortlist_path)
    member_data: Dict[str, bytes] = {}
    duplicate_members = set()
    for name, data in members:
        if name in member_data:
            duplicate_members.add(name)
        else:
            member_data[name] = data
    ratio = args.min_feature_mm / args.tip_chord_mm
    stations = (("leading", ratio), ("trailing", 1.0 - ratio))
    columns = (
        "stage_e_order", "airfoil_name", "dat_filename", "original_x_min", "original_x_max",
        "original_normalized", "tip_chord_mm", "min_feature_mm",
        "leading_station_x", "leading_thickness_ratio", "leading_thickness_mm",
        "trailing_station_x", "trailing_thickness_ratio", "trailing_thickness_mm",
        "passed", "flags", "diagnostic",
    )
    results: List[Result] = []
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
                    geometry = cache.get(data) if cache is not None else None
                    if geometry is None:
                        geometry = normalize_geometry(data)
                        if cache is not None:
                            cache.put(data, geometry)
                    result["original_x_min"] = geometry.original_x_min
                    result["original_x_max"] = geometry.original_x_max
                    result["original_normalized"] = (
                        abs(geometry.original_x_min) <= 0.001
                        and abs(geometry.original_x_max - 1.0) <= 0.001
                    )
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


def run_score_stage(source_dir: Path, output_dir: Path) -> None:
    """Score Stage E candidates and report their Stage F geometry results."""
    stages = (
        ("B", STAGE_B_RANKING_NAME, "best_cl_cd", "eligible"),
        ("C", STAGE_C_RANKING_NAME, "sum_cl_cd", None),
        ("D", STAGE_D_RANKING_NAME, "worst_drop_pct", "passed"),
        ("E", STAGE_E_RANKING_NAME, "max_cl", "eligible"),
    )
    rows_by_stage: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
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

    metrics: List[Tuple[str, List[float]]] = []
    for name in read_ordered_shortlist(source_dir / STAGE_E_SHORTLIST_NAME):
        values: List[float] = []
        problems: List[str] = []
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

    spans = []
    for index in range(len(stages)):
        values = [values[index] for _, values in metrics]
        low = min(values) if values else 0.0
        high = max(values) if values else 0.0
        if not math.isfinite(high - low):
            raise ValueError("Stage {} metric range is too large to normalize".format(stages[index][0]))
        spans.append((low, high))

    ranked = []
    for name, values in metrics:
        normalized = []
        for index, value in enumerate(values):
            low, high = spans[index]
            span = high - low
            normalized.append(
                0.0 if span <= 1e-15 else
                (high - value) / span if index == 2 else (value - low) / span
            )
        total = sum(weight * value for weight, value in zip((0.6, 0.2, 0.1, 0.1), normalized))
        ranked.append((name, values, normalized, total))
    ranked.sort(key=lambda item: item[3], reverse=True)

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


def run_stage2_ranking(
    members: Members,
    shortlist_path: Path,
    zip_path: Path,
    xfoil_path: Path,
    args: argparse.Namespace,
    output_dir: Path,
    cache: Optional[PolarCache] = None,
) -> bool:
    """Rank shortlisted airfoils and export top-ten polars.

    Parameters
    ----------
    members : Members
        Eligible ZIP members and their contents.
    shortlist_path : Path
        Newline-delimited ZIP member names.
    zip_path : Path
        Archive used to retrieve the top-ten geometry for export.
    xfoil_path : Path
        XFOIL executable path.
    args : argparse.Namespace
        Timeout, worker count and resume settings.
    output_dir : Path
        Directory for ranking, checkpoint, log and polar exports.
    cache : Optional[PolarCache]
        Persistent cache shared with Stage 1 and polar exports.

    Returns
    -------
    bool
        False if the polar export failed or disagreed with its ranking.

    Edge Cases
    ----------
    A missing shortlist raises FileNotFoundError. Unavailable names are reported
    and excluded; checkpoint entries outside the current shortlist are ignored.
    JSON checkpoints are scoped to this output directory; the SQLite polar
    cache fingerprints the geometry, solver, Reynolds number, and command set.
    An empty shortlist writes an empty ranking.
    """
    if not shortlist_path.is_file():
        raise FileNotFoundError("Stage 2 shortlist not found: {}".format(shortlist_path))
    # Set membership ignores blank lines and duplicate shortlist names.
    shortlist = {line.strip() for line in shortlist_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    selected = [(name, data) for name, data in members if name in shortlist]
    missing = shortlist - {name for name, _ in selected}
    for name in sorted(missing):
        message = "WARN: shortlist member not found in selected ZIP inputs: {}".format(name)
        print(message, file=sys.stderr, flush=True)
        with (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
            log.write(message + "\n")

    checkpoint_path = output_dir / CHECKPOINT_NAME
    previous = {} if args.no_resume else read_checkpoint(checkpoint_path)
    # Reuse only results for the current shortlist, never unrelated old entries.
    results: Dict[str, Result] = {name: previous[name] for name, _ in selected if name in previous}
    initial_count = len(results)
    pending = [(name, data) for name, data in selected if name not in results]
    timeouts = sum(count_timeout_errors(result) for result in results.values())
    errors = sum(has_airfoil_error(result) for result in results.values())
    start = time.monotonic()

    mode = "w" if args.no_resume else "a"
    with checkpoint_path.open(mode, encoding="utf-8") as checkpoint, \
            (output_dir / ERROR_LOG_NAME).open("a", encoding="utf-8") as log:
        for name, polars, flags, diagnostics in iter_airfoil_sweeps(
            pending, xfoil_path, args.timeout, args.workers, cache
        ):
            # Persist the completed airfoil before displaying progress.
            result = calculate_airfoil_metrics(name, polars, flags)
            append_checkpoint(checkpoint, result)
            append_error_log(log, name, diagnostics)
            if flags:
                append_error_log(log, name, [
                    "{} EXECUTION_FLAGS: {}".format(name, ";".join(sorted(set(flags))))
                ])
            # Summarize derived metric problems separately from execution flags.
            metric_flags = [
                str(flag) for flag in result.get("flags", [])
                if str(flag).startswith(("OOB_SENS_", "MISSING_SENS_", "MISSING_RE_"))
                or str(flag) in {"NON_POSITIVE_MAX_CL_CD", "NO_CONVERGED_DATA"}
            ]
            if metric_flags:
                append_error_log(log, name, ["{} METRIC_FLAGS: {}".format(name, ";".join(metric_flags))])
            results[name] = result
            timeouts += count_timeout_errors(result)
            errors += has_airfoil_error(result)
            elapsed = time.monotonic() - start
            # Exclude resumed work from the observed throughput used for ETA.
            newly_completed = len(results) - initial_count
            rate = newly_completed / elapsed if elapsed > 0.0 else 0.0
            eta = (len(selected) - len(results)) / rate if rate > 0.0 else 0.0
            converged = int(result["converged_re_count"])
            max_ratio = float(result["max_cl_cd"])
            status = ("max_cl_cd={:.4f}".format(max_ratio) if converged > 0 and max_ratio > 0.0
                      else "flags={}".format(";".join(str(flag) for flag in result["flags"])))
            print("[Stage 2] Progress: {} | {}/{} completed | converged={}/{} | {} | "
                  "elapsed {:.1f}s | ETA {:.1f}s | timeouts={} | errors={}".format(
                      name, len(results), len(selected), converged, len(RE_VALUES),
                      status, elapsed, eta, timeouts, errors
                  ), flush=True)

    # Rank only shortlisted results, preserving ZIP order for equal scores.
    ranked = normalize_and_rank(results[name] for name, _ in selected if name in results)
    ranking_path = output_dir / RANKING_NAME
    write_ranking_csv(ranking_path, ranked)
    try:
        export_complete = export_top_polars(
            ranked, zip_path, xfoil_path, output_dir, args.timeout, args.workers, cache
        )
    except (OSError, zipfile.BadZipFile) as exc:
        try:
            report_issue(output_dir, "ERROR: could not export top polars: {!r}".format(exc))
        except OSError as log_exc:
            print("ERROR: could not write export error to log: {!r}".format(log_exc),
                  file=sys.stderr, flush=True)
        export_complete = False
    print("Wrote {} rankings to {}".format(len(ranked), ranking_path))
    print("Top polars: {}".format(output_dir / "top10_polars"))
    print("Checkpoint: {}".format(checkpoint_path))
    print("Errors/log: {}".format(output_dir / ERROR_LOG_NAME))
    return export_complete


def main() -> int:
    """Run the requested screening stages and return an exit status.

    Parameters
    ----------
    None
        Inputs and options are resolved from the script directory and CLI.

    Returns
    -------
    int
        Zero on success, or one for missing inputs or output/export failure.

    Edge Cases
    ----------
    Every run receives a unique output directory. Standalone stages use an
    explicit shortlist or the latest shortlist from their preceding stage.
    Stage C also requires the Stage B checkpoint beside its input shortlist.
    """
    global LAST_RUN_OUTPUT_DIR
    LAST_RUN_OUTPUT_DIR = None
    args = parse_args()
    output_dir = SCRIPT_DIR
    try:
        output_dir = create_run_output_dir(SCRIPT_DIR)
        LAST_RUN_OUTPUT_DIR = output_dir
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
        zip_path = SCRIPT_DIR / ZIP_NAME
        xfoil_path = resolve_xfoil(SCRIPT_DIR) if args.stage != "F" else None
        if not zip_path.is_file():
            report_issue(output_dir, "ERROR: missing {}".format(zip_path))
            return 1
        if args.stage != "F" and xfoil_path is None:
            report_issue(output_dir, "ERROR: xfoil.exe was not found beside the script or on PATH")
            return 1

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

        combined = args.stage in ("all", "both")
        if args.stage != "F":
            assert xfoil_path is not None
            cache_context = nullcontext(None) if args.no_resume else PolarCache(
                SCRIPT_DIR / CACHE_DB_NAME, xfoil_path
            )
            with cache_context as cache:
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
            geometry_context = nullcontext(None) if args.no_resume else GeometryCache(SCRIPT_DIR / CACHE_DB_NAME)
            with geometry_context as geometry_cache:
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
