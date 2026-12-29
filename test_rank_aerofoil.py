import contextlib
import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rank_aerofoil as rank


def latest_run_dir(root):
    return max((root / rank.RUNS_DIR_NAME).iterdir(), key=lambda path: path.stat().st_mtime_ns)


class MetricsTests(unittest.TestCase):
    def test_polar_cache_persists_and_reuses_matching_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"fake XFOIL")
            records = {0.0: (0.0, 1.0, 0.01)}
            with rank.PolarCache(root / rank.CACHE_DB_NAME, xfoil) as cache:
                with patch.object(rank, "execute_polar", return_value=(records, [], "")) as execute:
                    first = rank.run_single_re_task("a.dat", b"geometry", xfoil, 50000, 1.0, cache)
                self.assertEqual(first[2], records)

            with rank.PolarCache(root / rank.CACHE_DB_NAME, xfoil) as cache:
                with patch.object(rank, "execute_polar", return_value=(records, [], "")) as execute_changed:
                    second = rank.run_single_re_task("renamed.dat", b"geometry", xfoil, 50000, 1.0, cache)
                    changed_geometry = rank.run_single_re_task(
                        "a.dat", b"changed geometry", xfoil, 50000, 1.0, cache
                    )
                self.assertEqual(second[2], records)
                self.assertEqual(changed_geometry[2], records)
                self.assertEqual(execute_changed.call_count, 1)
            self.assertEqual(execute.call_count, 1)

    def test_polar_cache_does_not_store_timeouts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"fake XFOIL")
            with rank.PolarCache(root / rank.CACHE_DB_NAME, xfoil) as cache:
                with patch.object(
                    rank, "execute_polar",
                    return_value=(None, ["TIMEOUT_RE_50000"], "timed out"),
                ) as execute:
                    for _ in range(2):
                        rank.run_single_re_task("a.dat", b"geometry", xfoil, 50000, 1.0, cache)
                self.assertEqual(execute.call_count, 2)

    def test_run_output_directories_are_unique(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = rank.create_run_output_dir(root)
            second = rank.create_run_output_dir(root)
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, root / rank.RUNS_DIR_NAME)
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_separate_stage1_runs_keep_unique_exports_and_reuse_sqlite_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"fake XFOIL")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "geometry")
            args = SimpleNamespace(stage="1", shortlist=None, limit=None, no_resume=False,
                                   stage1_re=50000, keep_pct=100.0, timeout=1.0, workers=1)
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=xfoil), \
                    patch.object(rank, "execute_polar", return_value=({0.0: (0.0, 1.0, 0.01)}, [], "")) as execute, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
                first_run = latest_run_dir(root)
                self.assertEqual(rank.main(), 0)
                second_run = latest_run_dir(root)

            self.assertNotEqual(first_run, second_run)
            self.assertTrue((first_run / rank.STAGE1_RANKING_NAME).is_file())
            self.assertTrue((second_run / rank.STAGE1_RANKING_NAME).is_file())
            self.assertTrue((root / rank.CACHE_DB_NAME).is_file())
            self.assertEqual(execute.call_count, 1)

    def test_combined_runs_reuse_stage1_stage2_and_export_polars(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"fake XFOIL")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "geometry")
            args = SimpleNamespace(stage="both", shortlist=None, limit=None, no_resume=False,
                                   stage1_re=50000, keep_pct=100.0, timeout=1.0, workers=2)
            records = {
                0.0: (0.0, 1.0, 0.02),
                3.0: (3.0, 0.8, 0.02),
                -3.0: (-3.0, 0.8, 0.02),
            }
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=xfoil), \
                    patch.object(rank, "RE_VALUES", (50000, 100000)), \
                    patch.object(rank, "SUM_RE_VALUES", (50000,)), \
                    patch.object(rank, "execute_polar", return_value=(records, [], "")) as execute, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
                first_run = latest_run_dir(root)
                self.assertEqual(rank.main(), 0)
                second_run = latest_run_dir(root)

            self.assertNotEqual(first_run, second_run)
            self.assertTrue((first_run / rank.RANKING_NAME).is_file())
            self.assertTrue((second_run / rank.RANKING_NAME).is_file())
            self.assertEqual(execute.call_count, 2)

    def test_subprocess_cleanup_failure_is_in_diagnostic(self):
        class FakeProcess:
            def communicate(self, *args, **kwargs):
                raise OSError("pipe failure")

            def kill(self):
                raise OSError("kill failure")

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(rank.subprocess, "Popen", return_value=FakeProcess()):
            _, flags, diagnostic = rank.execute_polar(Path("xfoil"), Path(directory), 10000, 1.0)
        self.assertIn("CRASH_RE_10000", flags)
        self.assertIn("pipe failure", diagnostic)
        self.assertIn("kill failure", diagnostic)

    def test_negative_sensitivity_values_are_capped_at_missing_point_drop(self):
        records = {
            0.0: (0.0, 1.0, 0.01),
            3.0: (3.0, -0.5, 0.01),
            -3.0: (-3.0, -0.2, 0.01),
        }
        result = rank.calculate_airfoil_metrics("foil.dat", {10000: records}, [])
        self.assertEqual(result["drop_plus3_pct"], 100.0)
        self.assertEqual(result["drop_minus3_pct"], 100.0)
        self.assertEqual(result["worst_drop_pm3deg_pct"], 100.0)
        self.assertNotIn("MISSING_SENS_PLUS3", result["flags"])

    def test_positive_and_missing_sensitivity_points_keep_their_behavior(self):
        records = {0.0: (0.0, 1.0, 0.01), 3.0: (3.0, 0.6, 0.01)}
        result = rank.calculate_airfoil_metrics("foil.dat", {10000: records}, [])
        self.assertAlmostEqual(result["drop_plus3_pct"], 40.0)
        self.assertEqual(result["drop_minus3_pct"], 100.0)
        self.assertIn("MISSING_SENS_MINUS3", result["flags"])

    def test_worker_preserves_flags_from_each_polar_and_on_exception(self):
        data = b"1 0\n0.5 0.1\n0 0\n0.5 -0.1\n1 0\n"
        def fake_polar(xfoil, temp_dir, reynolds, timeout):
            if reynolds == 10000:
                return {0.0: (0.0, 1.0, 0.01)}, ["UNPHYSICAL_VALUE_FILTERED"], ""
            if reynolds == 20000:
                return None, ["TIMEOUT_RE_20000"], "Re=20000 timed out"
            raise RuntimeError("failure")

        with patch.object(rank, "RE_VALUES", (10000, 20000, 30000)), \
                patch.object(rank, "execute_polar", side_effect=fake_polar):
            sweeps = list(rank.iter_airfoil_sweeps([("foil.dat", data)], Path("xfoil"), 1.0, 3))
        name, polars, flags, logs = sweeps[0]
        self.assertEqual(name, "foil.dat")
        self.assertEqual(set(polars), {10000})
        self.assertTrue({"UNPHYSICAL_VALUE_FILTERED", "TIMEOUT_RE_20000", "WORKER_EXCEPTION"} <= set(flags))
        self.assertTrue(any("WORKER_EXCEPTION" in line for line in logs))

    def test_worker_logs_diagnostic_reynolds_only_once(self):
        with patch.object(rank, "RE_VALUES", (10000,)), \
                patch.object(rank, "execute_polar", return_value=(
                    None, ["MISSING_POL_RE_10000"], "Re=10000 missing polar.pol")):
            _, _, _, logs = next(rank.iter_airfoil_sweeps([("foil.dat", b"data")], Path("xfoil"), 1.0, 1))
        self.assertEqual(logs, ["foil.dat Re=10000 missing polar.pol"])

    def test_worker_passes_unparsed_bytes_and_checkpoints_only_metrics(self):
        data = b"not a valid coordinate file\xff"

        def fake_polar(xfoil, temp_dir, reynolds, timeout):
            self.assertEqual((temp_dir / "foil.dat").read_bytes(), data)
            return {0.0: (0.0, 1.0, 0.01)}, [], ""

        with patch.object(rank, "execute_polar", side_effect=fake_polar):
            name, reynolds, records, flags, _ = rank.run_single_re_task("bad.dat", data, Path("xfoil"), 10000, 1.0)
        result = rank.calculate_airfoil_metrics(name, {reynolds: records}, flags)
        self.assertNotIn("BAD_DAT_FORMAT", result["flags"])
        self.assertNotIn("max_tc_pct", result)
        self.assertNotIn("polars", result)
        self.assertEqual(result["max_cl_cd"], 100.0)

    def test_zero_score_eligible_airfoils_rank_above_failed_foils(self):
        failed = rank.calculate_airfoil_metrics("failed.dat", {}, [])
        negative = rank.calculate_airfoil_metrics("negative.dat", {10000: {0.0: (0.0, -1.0, 0.01)}}, [])
        records = {0.0: (0.0, 1.0, 0.01)}
        complete = {re: records for re in rank.SUM_RE_VALUES}
        first = rank.calculate_airfoil_metrics("first.dat", complete, [])
        second = rank.calculate_airfoil_metrics("second.dat", complete, [])
        ranked = rank.normalize_and_rank([failed, negative, first, second])
        self.assertEqual([item["dat_filename"] for item in ranked],
                         ["first.dat", "second.dat", "failed.dat", "negative.dat"])
        self.assertTrue(all(item["total_score"] == 0.0 for item in ranked))

    def test_ranking_requires_every_10k_to_70k_sweep(self):
        records = {0.0: (0.0, 1.0, 0.04)}
        better = {0.0: (0.0, 1.0, 0.02)}
        low_only = rank.calculate_airfoil_metrics(
            "low_only.dat", {re: records for re in rank.SUM_RE_VALUES}, [])
        gap = rank.calculate_airfoil_metrics(
            "gap.dat", {re: better for re in rank.RE_VALUES if re != 30000}, [])
        ranked = rank.normalize_and_rank([gap, low_only])
        self.assertEqual([item["dat_filename"] for item in ranked], ["low_only.dat", "gap.dat"])
        self.assertIn("INELIGIBLE_MISSING_10K_70K", gap["flags"])
        self.assertNotIn("NO_CONVERGED_DATA", gap["flags"])
        self.assertEqual(gap["total_score"], 0.0)

    def test_one_unphysical_row_rejects_the_whole_polar(self):
        # At Re=10,000 the CD floor is about 0.0226.
        cases = (
            ("0 0.5 0.03\n1 0.6 0.04\n", False),
            ("0 0.5 0.01\n1 0.6 0.04\n", True),
            ("0 0.5 0.03\n1 0.6 0.0\n", True),
            ("0 4.0 0.025\n1 0.6 0.04\n", True),
        )
        for text, rejected in cases:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                def fake_popen(*args, **kwargs):
                    (Path(directory) / rank.POLAR_FILENAME).write_text(text, encoding="utf-8")
                    return SimpleNamespace(returncode=0, communicate=lambda *a, **k: ("", ""))

                with patch.object(rank.subprocess, "Popen", side_effect=fake_popen):
                    records, flags, _ = rank.execute_polar(Path("xfoil"), Path(directory), 10000, 1.0)
                self.assertEqual(records is None, rejected)
                self.assertEqual(flags, ["UNPHYSICAL_POL_RE_10000"] if rejected else [])

    def test_multiple_reynolds_run_concurrently_in_isolated_directories(self):
        barrier = threading.Barrier(3)
        directories = []
        lock = threading.Lock()

        def fake_polar(xfoil, temp_dir, reynolds, timeout):
            with lock:
                directories.append(temp_dir)
            barrier.wait(timeout=5.0)
            self.assertEqual((temp_dir / "foil.dat").read_bytes(), b"data")
            return {0.0: (0.0, 1.0, 0.01)}, [], ""

        with patch.object(rank, "RE_VALUES", (10000, 20000, 30000)), \
                patch.object(rank, "execute_polar", side_effect=fake_polar):
            sweeps = list(rank.iter_airfoil_sweeps([("foil.dat", b"data")], Path("xfoil"), 1.0, 3))
        self.assertEqual(len(set(directories)), 3)
        self.assertEqual(set(sweeps[0][1]), {10000, 20000, 30000})
        self.assertEqual(sweeps[0][2], [])


class ExportTests(unittest.TestCase):
    def test_top_ten_export_and_old_checkpoint_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "data.zip"
            ranked = []
            with zipfile.ZipFile(archive_path, "w") as archive:
                for i in range(12):
                    name = f"nested/foil{i}.dat"
                    archive.writestr(name, f"foil{i}")
                    ranked.append({
                        "rank": i + 1, "dat_filename": name,
                        "airfoil_name": "unsafe:name" if i == 1 else f"foil{i}",
                        "max_cl_cd": 0.0 if i == 0 else 50.0,
                        "converged_re_count": 11, "max_tc_pct": 12.0,
                    })
            checkpoint = root / "checkpoint.jsonl"
            checkpoint.write_text(json.dumps(ranked[1]) + "\n", encoding="utf-8")
            loaded = rank.read_checkpoint(checkpoint)
            self.assertEqual(loaded["nested/foil1.dat"]["max_tc_pct"], 12.0)
            ranking_path = root / "ranking.csv"
            rank.write_ranking_csv(ranking_path, list(loaded.values()))
            with ranking_path.open(newline="", encoding="utf-8") as handle:
                self.assertNotIn("max_tc_pct", next(csv.reader(handle)))

            polar_dir = root / "top10_polars"
            polar_dir.mkdir()
            (polar_dir / "stale.CSV").write_text("stale", encoding="utf-8")
            (polar_dir / "keep.txt").write_text("keep", encoding="utf-8")
            calls = []

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                calls.append(((temp_dir / "foil.dat").read_bytes(), reynolds, timeout))
                return {2.0: (2.0, 1.0, 0.02), -1.0: (-1.0, 0.2, 0.01)}, [], ""

            with patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(rank.export_top_polars(ranked, archive_path, root / "xfoil.exe", root, 5.0, 3))

            self.assertEqual(len(calls), 10 * len(rank.RE_VALUES))
            self.assertEqual({call[1] for call in calls}, set(rank.RE_VALUES))
            self.assertEqual({call[2] for call in calls}, {5.0})
            self.assertNotIn(b"foil0", {call[0] for call in calls})
            self.assertNotIn(b"foil11", {call[0] for call in calls})
            self.assertEqual(len(list(polar_dir.glob("*.csv"))), 10)
            self.assertFalse((polar_dir / "stale.CSV").exists())
            self.assertTrue((polar_dir / "keep.txt").exists())
            with (polar_dir / "rank_02_unsafe_name_polars.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ["reynolds", "alpha", "cl", "cd", "cl_cd"])
            self.assertEqual(rows[1], ["10000", "-1.0", "0.2", "0.01", "20.0"])
            self.assertEqual(rows[2], ["10000", "2.0", "1.0", "0.02", "50.0"])
            self.assertEqual(rows[3][0], "20000")

    def test_export_reports_missing_members_and_incomplete_sweeps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "data.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("present.dat", "data")
            ranked = [
                {"rank": 1, "dat_filename": "missing.dat", "airfoil_name": "missing",
                 "converged_re_count": 1, "max_cl_cd": 1.0},
                {"rank": 2, "dat_filename": "present.dat", "airfoil_name": "present",
                 "converged_re_count": 1, "max_cl_cd": 1.0},
            ]
            errors = io.StringIO()
            with patch.object(rank, "execute_polar", return_value=(None, ["TIMEOUT_RE_10000"], "timed out")), \
                    contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(rank.export_top_polars(ranked, archive_path, root / "xfoil.exe", root, 1.0, 1))
            self.assertIn("cannot export missing.dat", errors.getvalue())
            self.assertIn("TIMEOUT_RE_10000", errors.getvalue())
            error_log = (root / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
            self.assertIn("cannot export missing.dat", error_log)
            self.assertIn("TIMEOUT_RE_10000", error_log)
            self.assertIn("timed out", error_log)
            self.assertTrue((root / "top10_polars" / "rank_02_present_polars.csv").is_file())

    def test_partial_rerun_succeeds_only_when_checkpoint_metrics_match(self):
        records = {0.0: (0.0, 1.0, 0.01)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "data.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("foil.dat", "data")
            with patch.object(rank, "RE_VALUES", (10000, 20000)), \
                    patch.object(rank, "SUM_RE_VALUES", (10000,)):
                item = rank.calculate_airfoil_metrics("foil.dat", {10000: records}, [])
                item["rank"] = 1

                def fake_polar(xfoil, temp_dir, reynolds, timeout):
                    if reynolds == 10000:
                        return records, [], ""
                    return None, ["MISSING_POL_RE_20000"], "missing"

                errors = io.StringIO()
                with patch.object(rank, "execute_polar", side_effect=fake_polar), \
                        contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(rank.export_top_polars([item], archive_path, root / "xfoil.exe", root, 1.0, 1))
                    # A sweep recovered or lost on rerun is only a warning.
                    item["converged_re_count"] = 2
                    self.assertTrue(rank.export_top_polars([item], archive_path, root / "xfoil.exe", root, 1.0, 1))
                    self.assertIn("converged_re_count differed for foil.dat (2 -> 1)", errors.getvalue())
                    item["max_cl_cd"] = 200.0
                    self.assertFalse(rank.export_top_polars([item], archive_path, root / "xfoil.exe", root, 1.0, 1))
                self.assertIn("missing_Re=[20000]", errors.getvalue())
                self.assertIn("differs from ranking", errors.getvalue())
                error_log = (root / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
                self.assertIn("missing_Re=[20000]", error_log)
                self.assertIn("differs from ranking", error_log)


class MainTests(unittest.TestCase):
    def test_corrupt_checkpoint_line_is_logged_and_valid_lines_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / rank.CHECKPOINT_NAME
            checkpoint.write_text('{"dat_filename":"good.dat"}\n{bad json\n', encoding="utf-8")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                result = rank.read_checkpoint(checkpoint)
            self.assertIn("good.dat", result)
            self.assertIn("line 2", errors.getvalue())
            self.assertIn("line 2", (root / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))

    def test_error_flags_count_one_airfoil_and_ignore_warnings(self):
        for flag in ("CRASH_RE_10000", "TIMEOUT_RE_10000", "MALFORMED_POL_RE_10000",
                     "EMPTY_POL_RE_10000", "XFOIL_POLAR_CLEAN_ERROR", "WORKER_EXCEPTION",
                     "MISSING_POL_RE_10000", "UNPHYSICAL_POL_RE_10000"):
            with self.subTest(flag=flag):
                self.assertTrue(rank.has_airfoil_error({"flags": [flag]}))
        self.assertFalse(rank.has_airfoil_error({"flags": ["UNPHYSICAL_VALUE_FILTERED"]}))
        self.assertFalse(rank.has_airfoil_error({"flags": ["BAD_DAT_FORMAT"]}))
        self.assertFalse(rank.has_airfoil_error({"flags": []}))

    def test_cli_defaults_and_validation(self):
        with patch.object(sys, "argv", ["rank_aerofoil.py"]), patch.object(rank.os, "cpu_count", return_value=16):
            args = rank.parse_args()
        self.assertEqual((args.stage, args.timeout, args.workers, args.stage1_re, args.keep_pct),
                         ("both", 60.0, 16, 50000, 100.0))
        with patch.object(sys, "argv", ["rank_aerofoil.py"]), patch.object(rank.os, "cpu_count", return_value=None):
            self.assertEqual(rank.parse_args().workers, 4)
        with patch.object(sys, "argv", ["rank_aerofoil.py", "--timeout", "4"]):
            self.assertEqual(rank.parse_args().timeout, 4.0)
        with patch.object(sys, "argv", ["rank_aerofoil.py", "--stage1-re", "50000"]):
            self.assertEqual(rank.parse_args().stage1_re, 50000)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for value in ("0", "101", "nan", "not-a-number"):
                with self.subTest(value=value), patch.object(rank, "SCRIPT_DIR", root), \
                        patch.object(sys, "argv", ["rank_aerofoil.py", "--keep-pct", value]), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()
            error_logs = list((root / rank.RUNS_DIR_NAME).glob("*/" + rank.ERROR_LOG_NAME))
            self.assertTrue(error_logs)
            self.assertIn("error:", error_logs[-1].read_text(encoding="utf-8"))

    def test_argument_error_remains_visible_if_log_cannot_be_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            errors = io.StringIO()
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--timeout", "0"]), \
                    patch.object(rank, "append_log_message", side_effect=OSError("disk full")), \
                    contextlib.redirect_stderr(errors), self.assertRaises(SystemExit):
                rank.parse_args()
        self.assertIn("could not write argument error to log", errors.getvalue())
        self.assertIn("--timeout must be greater than 0", errors.getvalue())

    def test_default_shortlist_keeps_all_passing_stage1_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            members = [(f"foil{i:02}.dat", b"data") for i in range(13)]
            with (root / rank.STAGE1_CHECKPOINT_NAME).open("w", encoding="utf-8") as handle:
                for i in range(33):
                    name = f"foil{i:02}.dat" if i < 13 else f"stale{i:02}.dat"
                    converged = i < 11 or i >= 13
                    result = {
                        "dat_filename": name, "airfoil_name": Path(name).stem,
                        "stage1_re": 50000, "max_cl_cd_50k": float(100 - i) if converged else 0.0,
                        "opt_alpha_50k": 0.0, "converged_50k": converged, "flags": [],
                    }
                    handle.write(json.dumps(result) + "\n")
            with patch.object(sys, "argv", ["rank_aerofoil.py"]):
                args = rank.parse_args()
            with patch.object(rank, "execute_polar", side_effect=AssertionError("unexpected rerun")), \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            self.assertEqual((root / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(),
                             ["foil{:02}.dat".format(index) for index in range(11)])
            with (root / rank.STAGE1_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                first = next(csv.DictReader(handle))
            self.assertEqual((first["stage1_re"], first["max_cl_cd"]), ("50000", "100.0"))

            with patch.object(sys, "argv", ["rank_aerofoil.py", "--keep-pct", "15"]):
                args = rank.parse_args()
            with contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            self.assertEqual((root / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(),
                             ["foil00.dat", "foil01.dat"])

    def test_shortlist_handles_one_or_no_passing_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            members = [("good.dat", b"good"), ("negative.dat", b"negative"), ("failed.dat", b"failed")]
            args = SimpleNamespace(no_resume=True, stage1_re=50000, keep_pct=25.0, timeout=1.0, workers=3)

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                name = (temp_dir / "foil.dat").read_bytes()
                if name == b"failed":
                    return None, ["TIMEOUT_RE_50000"], "Re=50000 timeout"
                cl = 1.0 if name == b"good" else -1.0
                return {0.0: (0.0, cl, 0.01)}, [], ""

            with patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            shortlist = root / rank.STAGE1_SHORTLIST_NAME
            self.assertEqual(shortlist.read_text().splitlines(), ["good.dat"])
            with patch.object(rank, "execute_polar", return_value=(None, [], "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            self.assertEqual(shortlist.read_text(), "")

            inconsistent = {
                "dat_filename": "good.dat", "airfoil_name": "good", "stage1_re": 50000,
                "max_cl_cd_50k": 100.0, "opt_alpha_50k": 0.0, "converged_50k": False, "flags": [],
            }
            with (root / rank.STAGE1_CHECKPOINT_NAME).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(inconsistent) + "\n")
            args.no_resume = False
            with patch.object(rank, "execute_polar", side_effect=AssertionError("unexpected rerun")), \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            self.assertEqual(shortlist.read_text(), "")

    def test_stage1_resume_shortlist_and_changed_reynolds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            members = [("a.dat", b"a"), ("b.dat", b"b"), ("c.dat", b"c"), ("d.dat", b"d")]
            args = SimpleNamespace(no_resume=False, stage1_re=50000, keep_pct=75.0, timeout=1.0, workers=3)
            previous = {"dat_filename": "a.dat", "airfoil_name": "a", "stage1_re": 50000,
                        "max_cl_cd_50k": 100.0, "opt_alpha_50k": 0.0,
                        "converged_50k": True, "flags": []}
            other_re = dict(previous, dat_filename="b.dat", stage1_re=30000)
            stale = dict(previous, dat_filename="stale.dat")
            with (root / rank.STAGE1_CHECKPOINT_NAME).open("w", encoding="utf-8") as handle:
                for item in (previous, other_re, stale):
                    handle.write(json.dumps(item) + "\n")
            calls = []

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                name = (temp_dir / "foil.dat").read_bytes()
                calls.append((name, reynolds))
                if name == b"d":
                    return None, ["TIMEOUT_RE_50000"], "Re=50000 timeout"
                cl = 0.5 if name == b"b" else -0.5
                return {0.0: (0.0, cl, 0.01)}, [], ""

            output = io.StringIO()
            with patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(output), patch("builtins.print", wraps=print) as printer:
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            self.assertEqual({name for name, _ in calls}, {b"b", b"c", b"d"})
            self.assertEqual((root / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(), ["a.dat", "b.dat"])
            with (root / rank.STAGE1_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ["stage1_rank", "airfoil_name", "dat_filename",
                                                     "stage1_re", "max_cl_cd", "opt_alpha",
                                                     "converged", "flags"])
                rows = list(reader)
            self.assertEqual([row["dat_filename"] for row in rows], ["a.dat", "b.dat", "c.dat", "d.dat"])
            self.assertEqual(rows[0]["max_cl_cd"], "100.0")
            self.assertEqual(rows[2]["max_cl_cd"], "0.0")
            self.assertTrue(all(row["stage1_re"] == "50000" for row in rows))
            checkpoint = [json.loads(line) for line in
                          (root / rank.STAGE1_CHECKPOINT_NAME).read_text(encoding="utf-8").splitlines()]
            new_result = next(item for item in checkpoint if item["dat_filename"] == "c.dat")
            self.assertIn("max_cl_cd", new_result)
            self.assertNotIn("max_cl_cd_50k", new_result)
            self.assertIn("TIMEOUT_RE_50000", (root / rank.ERROR_LOG_NAME).read_text())
            progress = [call for call in printer.call_args_list if call.args[0].startswith("[Stage 1]") and "completed" in call.args[0]]
            self.assertEqual(len(progress), 3)
            self.assertTrue(all(call.kwargs.get("flush") for call in progress))
            self.assertTrue(all("Re=50000" in call.args[0] and "max_cl_cd=" in call.args[0]
                                and "max_cl_cd_50k" not in call.args[0] for call in progress))
            self.assertIn("Shortlisted 2", output.getvalue())

            with patch.object(rank, "execute_polar", side_effect=AssertionError("unexpected rerun")), \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            args.stage1_re = 60000
            with patch.object(rank, "execute_polar", return_value=(None, [], "")) as polar, \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage1_prefilter(members, root / "xfoil.exe", args, root)
            self.assertEqual(polar.call_count, 4)

    def test_stage2_uses_only_shortlisted_checkpoint_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(no_resume=False, timeout=1.0, workers=3)
            members = [("old.dat", b"old"), ("new.dat", b"new"), ("stale.dat", b"stale")]
            shortlist = root / "shortlist.txt"
            shortlist.write_text("old.dat\nnew.dat\n", encoding="utf-8")
            with patch.object(rank, "RE_VALUES", (10000, 20000, 30000)):
                old = rank.calculate_airfoil_metrics("old.dat", {10000: {0.0: (0.0, 1.0, 0.01)}}, [])
                stale = rank.calculate_airfoil_metrics("stale.dat", {10000: {0.0: (0.0, 2.0, 0.01)}}, [])
                with (root / rank.CHECKPOINT_NAME).open("w", encoding="utf-8") as handle:
                    for item in (old, stale):
                        handle.write(json.dumps(item) + "\n")
                calls = []

                def fake_polar(xfoil, temp_dir, reynolds, timeout):
                    calls.append(((temp_dir / "foil.dat").read_bytes(), reynolds))
                    if reynolds == 20000:
                        return None, ["TIMEOUT_RE_20000"], "Re=20000 timeout"
                    return {0.0: (0.0, 0.5, 0.01)}, [], ""

                output = io.StringIO()
                with patch.object(rank, "execute_polar", side_effect=fake_polar), \
                        patch.object(rank, "export_top_polars", return_value=True) as export, \
                        contextlib.redirect_stdout(output), patch("builtins.print", wraps=print) as printer:
                    self.assertTrue(rank.run_stage2_ranking(members, shortlist, root / "data.zip", root / "xfoil.exe", args, root))
                self.assertEqual(set(calls), {(b"new", 10000), (b"new", 20000), (b"new", 30000)})
                ranked = export.call_args.args[0]
                self.assertEqual({item["dat_filename"] for item in ranked}, {"old.dat", "new.dat"})
                self.assertIn("new.dat | 2/2 completed", output.getvalue())
                self.assertIn("timeouts=1 | errors=1", output.getvalue())
                progress = [call for call in printer.call_args_list if "Progress:" in call.args[0]]
                self.assertEqual(len(progress), 1)
                self.assertTrue(progress[0].kwargs.get("flush"))
                log = (root / rank.ERROR_LOG_NAME).read_text()
                self.assertIn("new.dat Re=20000 timeout", log)
                self.assertIn("new.dat METRIC_FLAGS:", log)
                self.assertNotIn("stale.dat", (root / rank.RANKING_NAME).read_text())

    def test_stage2_logs_execution_flags_without_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shortlist = root / "shortlist.txt"
            shortlist.write_text("foil.dat\n", encoding="utf-8")
            args = SimpleNamespace(no_resume=True, timeout=1.0, workers=1)
            sweeps = [("foil.dat", {}, ["CRASH_RE_10000"], [])]
            with patch.object(rank, "iter_airfoil_sweeps", return_value=iter(sweeps)), \
                    patch.object(rank, "export_top_polars", return_value=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(rank.run_stage2_ranking(
                    [("foil.dat", b"data")], shortlist, root / "data.zip", root / "xfoil.exe", args, root))
            log = (root / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
            self.assertIn("foil.dat EXECUTION_FLAGS: CRASH_RE_10000", log)

    def test_stage2_checkpoints_finished_airfoil_before_slow_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shortlist = root / "shortlist.txt"
            shortlist.write_text("fast.dat\nslow.dat\n", encoding="utf-8")
            args = SimpleNamespace(no_resume=True, timeout=1.0, workers=4)
            release_slow = threading.Event()
            fast_saved = threading.Event()
            outcomes = []
            original_append = rank.append_checkpoint

            def checkpoint_and_signal(handle, result):
                original_append(handle, result)
                if result["dat_filename"] == "fast.dat":
                    fast_saved.set()

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                if (temp_dir / "foil.dat").read_bytes() == b"slow":
                    if not release_slow.wait(timeout=10.0):
                        raise RuntimeError("slow task was not released")
                return {0.0: (0.0, 1.0, 0.01)}, [], ""

            def run():
                try:
                    outcomes.append(rank.run_stage2_ranking(
                        [("fast.dat", b"fast"), ("slow.dat", b"slow")],
                        shortlist, root / "data.zip", root / "xfoil.exe", args, root))
                except Exception as exc:
                    outcomes.append(exc)

            with patch.object(rank, "RE_VALUES", (10000, 20000)), \
                    patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    patch.object(rank, "append_checkpoint", side_effect=checkpoint_and_signal), \
                    patch.object(rank, "export_top_polars", return_value=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                thread = threading.Thread(target=run)
                thread.start()
                try:
                    self.assertTrue(fast_saved.wait(timeout=5.0))
                    lines = (root / rank.CHECKPOINT_NAME).read_text().splitlines()
                    self.assertEqual([json.loads(line)["dat_filename"] for line in lines], ["fast.dat"])
                finally:
                    release_slow.set()
                    thread.join(timeout=10.0)
                self.assertFalse(thread.is_alive())
            self.assertEqual(outcomes, [True])

    def test_main_modes_no_resume_and_missing_shortlist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a")
                archive.writestr("b.dat", "b")
            (root / rank.CHECKPOINT_NAME).write_text("preserve stage 2", encoding="utf-8")
            (root / rank.ERROR_LOG_NAME).write_text("old log", encoding="utf-8")
            args = SimpleNamespace(stage="1", shortlist=None, limit=1, no_resume=True,
                                   stage1_re=50000, keep_pct=10.0, timeout=1.0, workers=2)
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "execute_polar", return_value=({0.0: (0.0, 1.0, 0.01)}, [], "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            run_dir = latest_run_dir(root)
            self.assertEqual((run_dir / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertEqual((root / rank.CHECKPOINT_NAME).read_text(), "preserve stage 2")
            self.assertNotIn("old log", (run_dir / rank.ERROR_LOG_NAME).read_text())
            args.stage = "2"
            args.shortlist = root / "missing.txt"
            errors = io.StringIO()
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    contextlib.redirect_stderr(errors):
                self.assertEqual(rank.main(), 1)
            self.assertIn("shortlist not found", errors.getvalue())
            self.assertIn("shortlist not found", (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text())
            self.assertEqual((root / rank.CHECKPOINT_NAME).read_text(), "preserve stage 2")

    def test_bad_zip_member_is_logged_and_skipped_after_log_reset(self):
        for error_type in (OSError, zipfile.BadZipFile):
            with self.subTest(error_type=error_type), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                    archive.writestr("bad.dat", "bad")
                    archive.writestr("good1.dat", "one")
                    archive.writestr("good2.dat", "two")
                (root / rank.ERROR_LOG_NAME).write_text("old log\n", encoding="utf-8")
                args = SimpleNamespace(stage="1", shortlist=None, limit=2, no_resume=True,
                                       stage1_re=50000, keep_pct=10.0, timeout=1.0, workers=2)
                original_read = zipfile.ZipFile.read

                def selective_read(archive, info, *args, **kwargs):
                    if info.filename == "bad.dat":
                        raise error_type("corrupt member")
                    return original_read(archive, info, *args, **kwargs)

                errors = io.StringIO()
                with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                        patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                        patch.object(zipfile.ZipFile, "read", autospec=True, side_effect=selective_read), \
                        patch.object(rank, "run_stage1_prefilter") as stage1, contextlib.redirect_stderr(errors):
                    self.assertEqual(rank.main(), 0)
                self.assertEqual(stage1.call_args.args[0], [("good1.dat", b"one"), ("good2.dat", b"two")])
                self.assertIn("WARN", errors.getvalue())
                self.assertIn("bad.dat", errors.getvalue())
                log = (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
                self.assertNotIn("old log", log)
                self.assertIn("bad.dat", log)
                self.assertIn("corrupt member", log)

    def test_stage2_limit_warns_in_stderr_and_append_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("first.dat", "one")
                archive.writestr("shortlisted.dat", "two")
            (root / rank.STAGE1_SHORTLIST_NAME).write_text("shortlisted.dat\n", encoding="utf-8")
            (root / "xfoil.exe").write_bytes(b"fake XFOIL")
            args = SimpleNamespace(stage="2", shortlist=None, limit=1, no_resume=False,
                                   stage1_re=50000, keep_pct=10.0, timeout=1.0, workers=2)
            for no_resume in (False, True):
                with self.subTest(no_resume=no_resume):
                    (root / rank.ERROR_LOG_NAME).write_text("old log\n", encoding="utf-8")
                    args.no_resume = no_resume
                    errors = io.StringIO()
                    with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                            patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                            patch.object(rank, "run_stage2_ranking", return_value=True) as stage2, \
                            contextlib.redirect_stderr(errors):
                        self.assertEqual(rank.main(), 0)
                    self.assertEqual(stage2.call_args.args[0], [("first.dat", b"one")])
                    self.assertIn("before shortlist filtering", errors.getvalue())
                    self.assertIn("first 1", errors.getvalue())
                    log = (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
                    self.assertNotIn("old log", log)
                    self.assertIn("before shortlist filtering", log)

    def test_both_stages_and_export_use_shortlisted_airfoil(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a")
                archive.writestr("b.dat", "b")
            (root / rank.CHECKPOINT_NAME).write_text("stale stage 2\n", encoding="utf-8")
            (root / rank.STAGE1_CHECKPOINT_NAME).write_text("stale stage 1\n", encoding="utf-8")
            args = SimpleNamespace(stage="both", shortlist=None, limit=None, no_resume=True,
                                   stage1_re=50000, keep_pct=50.0, timeout=1.0, workers=3)
            calls = []

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                name = (temp_dir / "foil.dat").read_bytes()
                calls.append((name, reynolds))
                cl = 0.5 if name == b"a" else 1.0
                return {0.0: (0.0, cl, 0.01)}, [], ""

            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "RE_VALUES", (10000, 50000, 110000)), \
                    patch.object(rank, "SUM_RE_VALUES", (10000, 50000)), \
                    patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            first_run = latest_run_dir(root)
            self.assertEqual((first_run / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            self.assertEqual(len(calls), 8)
            self.assertEqual(sum(name == b"a" for name, _ in calls), 1)
            checkpoint = [json.loads(line) for line in (first_run / rank.CHECKPOINT_NAME).read_text().splitlines()]
            self.assertEqual([item["dat_filename"] for item in checkpoint], ["b.dat"])
            self.assertNotIn("polars", checkpoint[0])
            with (first_run / rank.RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                self.assertEqual([row["dat_filename"] for row in csv.DictReader(handle)], ["b.dat"])
            with next((first_run / "top10_polars").glob("*.csv")).open(newline="", encoding="utf-8") as handle:
                self.assertEqual([row["reynolds"] for row in csv.DictReader(handle)], ["10000", "50000", "110000"])

            custom = root / "custom.txt"
            custom.write_text("a.dat\n", encoding="utf-8")
            args.shortlist = custom
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "RE_VALUES", (10000, 50000, 110000)), \
                    patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            second_run = latest_run_dir(root)
            self.assertNotEqual(first_run, second_run)
            self.assertEqual((second_run / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            with (second_run / rank.RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                self.assertEqual([row["dat_filename"] for row in csv.DictReader(handle)], ["a.dat"])

    def test_stage2_no_resume_preserves_stage1_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a")
            (root / rank.STAGE1_CHECKPOINT_NAME).write_text("stage 1 state", encoding="utf-8")
            (root / rank.STAGE1_SHORTLIST_NAME).write_text("a.dat\n", encoding="utf-8")
            (root / rank.CHECKPOINT_NAME).write_text("stale", encoding="utf-8")
            args = SimpleNamespace(stage="2", shortlist=None, limit=None, no_resume=True,
                                   stage1_re=50000, keep_pct=10.0, timeout=1.0, workers=2)
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "RE_VALUES", (10000,)), \
                    patch.object(rank, "execute_polar", return_value=({0.0: (0.0, 1.0, 0.01)}, [], "")), \
                    patch.object(rank, "export_top_polars", return_value=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            run_dir = latest_run_dir(root)
            self.assertEqual((root / rank.STAGE1_CHECKPOINT_NAME).read_text(), "stage 1 state")
            self.assertEqual(json.loads((run_dir / rank.CHECKPOINT_NAME).read_text())["dat_filename"], "a.dat")

    def test_main_logs_startup_and_archive_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(stage="2", shortlist=None, limit=None, no_resume=True,
                                   stage1_re=50000, keep_pct=15.0, timeout=15.0, workers=1)
            log_path = root / rank.ERROR_LOG_NAME
            log_path.write_text("existing log\n", encoding="utf-8")
            errors = io.StringIO()
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    contextlib.redirect_stderr(errors):
                self.assertEqual(rank.main(), 1)
                first_log = latest_run_dir(root) / rank.ERROR_LOG_NAME
                self.assertIn("missing", first_log.read_text(encoding="utf-8"))
                with zipfile.ZipFile(root / rank.ZIP_NAME, "w"):
                    pass
                with patch.object(rank, "resolve_xfoil", return_value=None):
                    self.assertEqual(rank.main(), 1)
                self.assertIn("xfoil.exe was not found", (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text())
                self.assertEqual(rank.main(), 1)
                log = (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
                self.assertIn("Stage 2 shortlist not found", log)
                self.assertNotIn("existing log", log)
                (root / rank.STAGE1_SHORTLIST_NAME).write_text("", encoding="utf-8")
                (root / rank.ZIP_NAME).write_text("not a ZIP", encoding="utf-8")
                self.assertEqual(rank.main(), 1)
            self.assertIn("File is not a zip file", (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text())
            self.assertIn("File is not a zip file", errors.getvalue())

    def test_invalid_sqlite_cache_is_reported_in_the_run_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "rank_aerofoil.py"
            shutil.copy2(Path(rank.__file__), script)
            (root / "xfoil.exe").write_bytes(b"")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("foil.dat", "data")
            (root / rank.STAGE1_SHORTLIST_NAME).write_text("foil.dat\n", encoding="utf-8")
            (root / rank.CACHE_DB_NAME).write_bytes(b"not a SQLite database")
            proc = subprocess.run(
                [sys.executable, str(script), "--stage", "2"], cwd=root,
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("database", proc.stderr.lower())
            log = (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
            self.assertIn("database", log.lower())


if __name__ == "__main__":
    unittest.main()
