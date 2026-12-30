import contextlib
import csv
import io
import json
import os
import shutil
import sqlite3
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

    def test_combined_runs_reuse_stage1_and_stage_b_polar_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"fake XFOIL")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "1 0.1\n0 0.1\n0 -0.1\n1 -0.1\n")
            args = SimpleNamespace(stage="both", shortlist=None, limit=None, no_resume=False,
                                   stage1_re=50000, keep_pct=100.0, stage_b_keep_pct=50.0, stage_c_keep_pct=50.0,
                                   stage_d_keep_pct=50.0, stage_e_keep_pct=50.0, timeout=1.0, workers=2,
                                   tip_chord_mm=15.0, min_feature_mm=0.4)
            records = {0.0: (0.0, 1.0, 0.02), -3.0: (-3.0, 0.8, 0.02), 3.0: (3.0, 0.9, 0.02)}
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=xfoil), \
                    patch.object(rank, "execute_polar", return_value=(records, [], "")) as execute, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
                first_run = latest_run_dir(root)
                args.stage = "all"
                self.assertEqual(rank.main(), 0)
                second_run = latest_run_dir(root)

            self.assertNotEqual(first_run, second_run)
            self.assertTrue((first_run / rank.STAGE_B_RANKING_NAME).is_file())
            self.assertTrue((second_run / rank.STAGE_B_RANKING_NAME).is_file())
            self.assertTrue((first_run / rank.STAGE_C_RANKING_NAME).is_file())
            self.assertTrue((second_run / rank.STAGE_C_RANKING_NAME).is_file())
            self.assertEqual((first_run / rank.STAGE_D_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertEqual((second_run / rank.STAGE_D_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertEqual((first_run / rank.STAGE_E_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertEqual((second_run / rank.STAGE_E_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertEqual((first_run / rank.STAGE_F_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertEqual((second_run / rank.STAGE_F_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertFalse((first_run / rank.RANKING_NAME).exists())
            self.assertEqual(execute.call_count, 7)
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "score"]), \
                    patch.object(rank, "resolve_xfoil", side_effect=AssertionError("XFOIL not needed")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            score_run = latest_run_dir(root)
            self.assertEqual((score_run / rank.SCORE_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            self.assertIn(str(second_run), (score_run / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))
            with (score_run / rank.SCORE_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                self.assertEqual(float(next(csv.DictReader(handle))["total_score"]), 0.0)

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


class ScoreTests(unittest.TestCase):
    def make_combined_run(self, root, name):
        source = root / rank.RUNS_DIR_NAME / name
        source.mkdir(parents=True)
        for filename in (
            rank.STAGE1_CHECKPOINT_NAME, rank.STAGE1_RANKING_NAME, rank.STAGE1_SHORTLIST_NAME,
            rank.STAGE_B_CHECKPOINT_NAME, rank.STAGE_B_SHORTLIST_NAME,
            rank.STAGE_C_CHECKPOINT_NAME, rank.STAGE_C_SHORTLIST_NAME,
            rank.STAGE_D_CHECKPOINT_NAME, rank.STAGE_D_SHORTLIST_NAME,
            rank.STAGE_E_CHECKPOINT_NAME, rank.STAGE_F_CHECKPOINT_NAME,
        ):
            (source / filename).write_text("", encoding="utf-8")
        (source / rank.STAGE_E_SHORTLIST_NAME).write_text(
            "a.dat\nb.dat\nc.dat\ntie.dat\nmissing.dat\ninvalid.dat\n", encoding="utf-8"
        )
        (source / rank.STAGE_F_SHORTLIST_NAME).write_text("a.dat\ntie.dat\n", encoding="utf-8")
        with (source / rank.STAGE_F_RESULTS_NAME).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dat_filename", "passed", "flags", "diagnostic",
                             "leading_thickness_mm", "trailing_thickness_mm"])
            writer.writerow(["a.dat", "True", "", "", "0.5", "0.4"])
            writer.writerow(["b.dat", "False", "THIN_TRAILING", "trailing station below minimum", "0.6", "0.1"])
            writer.writerow(["c.dat", "False", "THIN_TRAILING", "trailing station below minimum", "0.7", "0.2"])
            writer.writerow(["tie.dat", "True", "", "", "0.6", "0.4"])
        for filename, field, status, values in (
            (rank.STAGE_B_RANKING_NAME, "best_cl_cd", "eligible", [10, 20, 30, 20, 10, 10]),
            (rank.STAGE_C_RANKING_NAME, "sum_cl_cd", None, [300, 200, 100, 200, 300, "nan"]),
            (rank.STAGE_D_RANKING_NAME, "worst_drop_pct", "passed", [10, 20, 30, 20, 10, 10]),
            (rank.STAGE_E_RANKING_NAME, "max_cl", "eligible", [1, 2, 3, 2, 1, 1]),
        ):
            with (source / filename).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["dat_filename", field] + ([status] if status else []))
                for foil, value in zip(
                    ("a.dat", "b.dat", "c.dat", "tie.dat", "missing.dat", "invalid.dat"), values
                ):
                    if foil == "missing.dat" and field == "max_cl":
                        continue
                    writer.writerow([foil, value] + (["True"] if status else []))
        return source

    def test_scoring_latest_combined_run_weights_ties_and_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_combined_run(root, "completed")
            incomplete = root / rank.RUNS_DIR_NAME / "newer-incomplete"
            incomplete.mkdir()
            (incomplete / rank.STAGE_F_SHORTLIST_NAME).write_text("wrong.dat\n", encoding="utf-8")
            errors = io.StringIO()
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "score"]), \
                    patch.object(rank, "resolve_xfoil", side_effect=AssertionError("XFOIL not needed")), \
                    contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            output = latest_run_dir(root)
            self.assertEqual(
                (output / rank.SCORE_SHORTLIST_NAME).read_text().splitlines(),
                ["c.dat", "b.dat", "tie.dat", "a.dat"],
            )
            with (output / rank.SCORE_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows], ["c.dat", "b.dat", "tie.dat", "a.dat"])
            self.assertEqual([row["stage_f_passed"] for row in rows], ["False", "False", "True", "True"])
            self.assertEqual(rows[0]["stage_f_flags"], "THIN_TRAILING")
            self.assertEqual(rows[0]["stage_f_diagnostic"], "trailing station below minimum")
            self.assertEqual(rows[0]["stage_f_trailing_thickness_mm"], "0.2")
            for row, expected in zip(rows, (0.7, 0.5, 0.5, 0.3)):
                self.assertAlmostEqual(float(row["total_score"]), expected)
            self.assertIn("missing.dat: Stage E has 0 matching rows", errors.getvalue())
            self.assertIn("invalid.dat: Stage C sum_cl_cd is invalid", errors.getvalue())
            self.assertIn(str(source), (output / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))
            self.assertIn("missing.dat", (output / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))

    def test_scoring_requires_combined_run_and_rejects_unsupported_options(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "score"]), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(rank.main(), 1)
            self.assertIn("no complete combined", (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text())
            for options in (["--stage", "2"], ["--stage", "score", "--limit", "1"],
                            ["--stage", "score", "--shortlist", "custom.txt"]):
                with self.subTest(options=options), patch.object(rank, "SCRIPT_DIR", root), \
                        patch.object(sys, "argv", ["rank_aerofoil.py"] + options), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()

    def test_scoring_excludes_duplicate_and_ineligible_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_combined_run(root, "completed")
            with (source / rank.STAGE_B_RANKING_NAME).open("a", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow(["a.dat", 10, "True"])
            path = source / rank.STAGE_D_RANKING_NAME
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            for row in rows:
                if row[0] == "c.dat":
                    row[2] = "False"
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(rows)
            output = root / "score"
            output.mkdir()
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                rank.run_score_stage(source, output)
            self.assertIn("a.dat: Stage B has 2 matching rows", errors.getvalue())
            self.assertIn("c.dat: Stage D passed is not True", errors.getvalue())
            self.assertEqual((output / rank.SCORE_SHORTLIST_NAME).read_text().splitlines(), ["b.dat", "tie.dat"])

    def test_scoring_retains_candidates_with_unknown_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_combined_run(root, "completed")
            path = source / rank.STAGE_F_RESULTS_NAME
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            rows = [row for row in rows if row[0] != "b.dat"]
            rows[1][1] = "invalid"
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(rows)
            output = root / "score"
            output.mkdir()
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                rank.run_score_stage(source, output)
            with (output / rank.SCORE_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                scored = {row["dat_filename"]: row for row in csv.DictReader(handle)}
            self.assertEqual(scored["a.dat"]["stage_f_passed"], "unknown")
            self.assertEqual(scored["b.dat"]["stage_f_passed"], "unknown")
            self.assertIn("b.dat: Stage F has 0 matching rows", errors.getvalue())
            self.assertIn("a.dat: invalid Stage F passed value", errors.getvalue())


class ScoreFTests(unittest.TestCase):
    def test_filters_latest_score_without_changing_scores_or_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / rank.RUNS_DIR_NAME
            for name in ("older", "newer"):
                source = runs / name
                source.mkdir(parents=True)
                (source / rank.SCORE_SHORTLIST_NAME).write_text("a.dat\n", encoding="utf-8")
                (source / rank.ERROR_LOG_NAME).write_text("score log\n", encoding="utf-8")
                with (source / rank.SCORE_RANKING_NAME).open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["rank", "dat_filename", "total_score", "stage_f_passed", "extra"])
                    if name == "older":
                        writer.writerow(["1", "old.dat", "1.0", "True", "old"])
                    else:
                        writer.writerows([
                            ["1", "a.dat", "0.99", "False", "failed"],
                            ["2", "b.dat", "0.75", "True", "keep"],
                            ["3", "c.dat", "0.6", "unknown", "unknown"],
                            ["4", "d.dat", "0.25", "True", "keep too"],
                            ["5", "e.dat", "0.1"],
                        ])
            os.utime(runs / "older" / rank.SCORE_SHORTLIST_NAME, (1, 1))
            source_csv = runs / "newer" / rank.SCORE_RANKING_NAME
            before = source_csv.read_bytes()
            errors = io.StringIO()
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "score-f"]), \
                    patch.object(rank, "resolve_xfoil", side_effect=AssertionError("XFOIL not needed")), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                self.assertEqual(rank.main(), 0)
            output = latest_run_dir(root)
            with (output / rank.SCORE_F_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(
                [(row["rank"], row["dat_filename"], row["total_score"], row["extra"]) for row in rows],
                [("2", "b.dat", "0.75", "keep"), ("4", "d.dat", "0.25", "keep too")],
            )
            self.assertEqual((output / rank.SCORE_F_SHORTLIST_NAME).read_text().splitlines(), ["b.dat", "d.dat"])
            self.assertIn("c.dat", errors.getvalue())
            self.assertIn("e.dat", errors.getvalue())
            self.assertIn(str(source_csv), (output / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))
            self.assertEqual(source_csv.read_bytes(), before)

    def test_requires_score_and_rejects_input_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "score-f"]), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(rank.main(), 1)
            self.assertIn("no complete score run", (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text())
            for option in (["--limit", "1"], ["--shortlist", "custom.txt"]):
                with self.subTest(option=option), patch.object(rank, "SCRIPT_DIR", root), \
                        patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "score-f"] + option), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()


class PlotTests(unittest.TestCase):
    def make_inputs(self, root):
        source = root / "source"
        source.mkdir()
        with (source / rank.STAGE_F_RESULTS_NAME).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dat_filename", "tip_chord_mm"])
            writer.writerows([["first.dat", "10"], ["second<script>.dat", "20"], ["missing.dat", "15"]])
        score_dir = root / rank.RUNS_DIR_NAME / "score"
        score_dir.mkdir(parents=True)
        with (score_dir / rank.SCORE_RANKING_NAME).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["rank", "dat_filename", "total_score", "stage_f_passed"])
            writer.writerows([["1", "first.dat", "0.9", "False"],
                              ["2", "second<script>.dat", "0.5", "True"]])
        (score_dir / rank.SCORE_SHORTLIST_NAME).write_text("first.dat\nsecond<script>.dat\n", encoding="utf-8")
        (score_dir / rank.ERROR_LOG_NAME).write_text("Scoring source: {}\n".format(source), encoding="utf-8")
        first = b"first\n2 0\n1 0.1\n0 0\n1 -0.1\n2 0\n"
        second = b"second\n1 0\n0.5 0.1\n0 0\n0.5 -0.1\n1 0\n"
        with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
            archive.writestr("first.dat", first)
            archive.writestr("second<script>.dat", second)
        return score_dir, first, second

    def test_plot_uses_latest_score_cache_and_stage_f_chords(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score_dir, first, second = self.make_inputs(root)
            with rank.GeometryCache(root / rank.CACHE_DB_NAME) as cache:
                cache.put(first, rank.normalize_geometry(first))
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "plot"]), \
                    patch.object(rank, "resolve_xfoil", side_effect=AssertionError("XFOIL not needed")), \
                    patch.object(rank, "normalize_geometry", wraps=rank.normalize_geometry) as normalize, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            self.assertEqual(normalize.call_count, 1)
            self.assertEqual(normalize.call_args.args[0], second)
            output = latest_run_dir(root)
            page = (output / rank.PLOT_NAME).read_text(encoding="utf-8")
            self.assertIn(str((score_dir / rank.SCORE_RANKING_NAME).resolve()), page)
            self.assertIn('points="10,-0 5,-0.5 0,-0 5,0.5 10,-0"', page)
            self.assertIn('points="20,-0 10,-2 0,-0 10,2 20,-0"', page)
            self.assertIn('data-target="foil-0" checked', page)
            self.assertIn('data-target="foil-1"', page)
            self.assertIn('id="foil-1" class="foil"', page)
            self.assertIn('second&lt;script&gt;.dat', page)
            self.assertIn('data-stage-f-passed="false"', page)
            self.assertIn('data-stage-f-passed="true"', page)
            self.assertIn('id="filter-stage-f"', page)
            self.assertIn("!box.checked || box.closest('li').hidden", page)
            self.assertIn("Stage F False", page)

    def test_plot_reports_missing_geometry_without_hiding_score_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score_dir, _, _ = self.make_inputs(root)
            with (score_dir / rank.SCORE_RANKING_NAME).open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(["3", "missing.dat", "0.1", "unknown"])
            output = root / "plot"
            output.mkdir()
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(rank.run_plot_stage(
                    score_dir / rank.SCORE_RANKING_NAME, root / rank.ZIP_NAME, output, None
                ))
            self.assertIn("cannot plot missing.dat: ZIP has 0 matching members", errors.getvalue())
            page = (output / rank.PLOT_NAME).read_text(encoding="utf-8")
            self.assertIn("missing.dat", page)
            self.assertIn('type="checkbox" disabled', page)

    def test_plot_requires_score_run(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(rank, "SCRIPT_DIR", Path(directory)), \
                patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "plot"]), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(rank.main(), 1)

    def test_plot_uses_scorex_shortlist_order_and_source_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score_dir, _, _ = self.make_inputs(root)
            scorex_dir = root / "scorex"
            scorex_dir.mkdir()
            shutil.copyfile(score_dir / rank.SCORE_RANKING_NAME, scorex_dir / "scorex_rankings.csv")
            (scorex_dir / "scorex_settings.json").write_text(
                json.dumps({"source_run": str(root / "source")}), encoding="utf-8"
            )
            shortlist = scorex_dir / "scorex_shortlist.txt"
            shortlist.write_text("second<script>.dat\nfirst.dat\n", encoding="utf-8")
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "plot", "--shortlist", str(shortlist)]), \
                    patch.object(rank, "resolve_xfoil", side_effect=AssertionError("XFOIL not needed")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            page = (latest_run_dir(root) / rank.PLOT_NAME).read_text(encoding="utf-8")
            self.assertIn(str((scorex_dir / "scorex_rankings.csv").resolve()), page)
            self.assertIn(str(shortlist.resolve()).replace("<", "&lt;").replace(">", "&gt;"), page)
            self.assertLess(page.index("#2 second&lt;script&gt;.dat"), page.index("#1 first.dat"))
            self.assertIn('points="20,-0 10,-2 0,-0 10,2 20,-0"', page)
            self.assertIn('data-stage-f-passed="true"', page)
            self.assertIn('data-stage-f-passed="false"', page)

    def test_scorex_plot_rejects_unmatched_names_and_reports_missing_stage_f(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            score_dir, _, _ = self.make_inputs(root)
            scorex_dir = root / "scorex"
            scorex_dir.mkdir()
            score_path = scorex_dir / "scorex_rankings.csv"
            shutil.copyfile(score_dir / rank.SCORE_RANKING_NAME, score_path)
            with score_path.open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow(["3", "no-stage-f.dat", "0.1", "unknown"])
            (scorex_dir / "scorex_settings.json").write_text(
                json.dumps({"source_run": str(root / "source")}), encoding="utf-8"
            )
            shortlist = scorex_dir / "scorex_shortlist.txt"
            output = root / "plot"
            output.mkdir()
            shortlist.write_text("not-scored.dat\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not-scored.dat"):
                rank.run_plot_stage(score_path, root / rank.ZIP_NAME, output, None, shortlist)
            shortlist.write_text("no-stage-f.dat\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(rank.run_plot_stage(score_path, root / rank.ZIP_NAME, output, None, shortlist))
            page = (output / rank.PLOT_NAME).read_text(encoding="utf-8")
            self.assertIn("no-stage-f.dat", page)
            self.assertIn("Stage F has 0 matching rows", page)
            self.assertIn('type="checkbox" disabled', page)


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
        self.assertEqual((args.stage, args.timeout, args.workers, args.stage1_re, args.keep_pct,
                          args.stage_b_keep_pct, args.stage_c_keep_pct, args.stage_d_keep_pct,
                          args.stage_e_keep_pct),
                         ("all", 60.0, 16, 50000, 50.0, 50.0, 50.0, 50.0, 50.0))
        with patch.object(sys, "argv", [
            "rank_aerofoil.py", "--stage", "B", "--keep-pct", "20", "--stage-b-keep-pct", "35",
        ]):
            stage_b_args = rank.parse_args()
        self.assertEqual(
            (stage_b_args.stage, stage_b_args.keep_pct, stage_b_args.stage_b_keep_pct),
            ("B", 20.0, 35.0),
        )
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
            for value in ("0", "101", "nan", "not-a-number"):
                with self.subTest(stage_b_keep_pct=value), patch.object(rank, "SCRIPT_DIR", root), \
                        patch.object(sys, "argv", ["rank_aerofoil.py", "--stage-b-keep-pct", value]), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()
            for value in ("0", "101", "nan", "not-a-number"):
                with self.subTest(stage_c_keep_pct=value), patch.object(rank, "SCRIPT_DIR", root), \
                        patch.object(sys, "argv", ["rank_aerofoil.py", "--stage-c-keep-pct", value]), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()
            for value in ("0", "101", "nan", "not-a-number"):
                with self.subTest(stage_d_keep_pct=value), patch.object(rank, "SCRIPT_DIR", root), \
                        patch.object(sys, "argv", ["rank_aerofoil.py", "--stage-d-keep-pct", value]), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()
            for value in ("0", "101", "nan", "not-a-number"):
                with self.subTest(stage_e_keep_pct=value), patch.object(rank, "SCRIPT_DIR", root), \
                        patch.object(sys, "argv", ["rank_aerofoil.py", "--stage-e-keep-pct", value]), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()
        with patch.object(sys, "argv", [
            "rank_aerofoil.py", "--stage", "C", "--stage-b-keep-pct", "20", "--stage-c-keep-pct", "35",
        ]):
            args = rank.parse_args()
        self.assertEqual((args.stage, args.stage_b_keep_pct, args.stage_c_keep_pct), ("C", 20.0, 35.0))
        with patch.object(sys, "argv", [
            "rank_aerofoil.py", "--stage", "E", "--stage-d-keep-pct", "20", "--stage-e-keep-pct", "35",
        ]):
            args = rank.parse_args()
        self.assertEqual((args.stage, args.stage_d_keep_pct, args.stage_e_keep_pct), ("E", 20.0, 35.0))
        with patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "both"]):
            self.assertEqual(rank.parse_args().stage, "both")

    def test_stage_f_cli_dimensions(self):
        with patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "F"]):
            args = rank.parse_args()
        self.assertEqual((args.stage, args.tip_chord_mm, args.min_feature_mm), ("F", 15.0, 0.4))
        with patch.object(sys, "argv", [
            "rank_aerofoil.py", "--stage", "F", "--tip-chord-mm", "10", "--min-feature-mm", "0.5",
        ]):
            args = rank.parse_args()
        self.assertEqual((args.tip_chord_mm, args.min_feature_mm), (10.0, 0.5))
        with tempfile.TemporaryDirectory() as directory:
            for arguments in (
                ["--tip-chord-mm", "0"], ["--tip-chord-mm", "nan"],
                ["--min-feature-mm", "-1"], ["--min-feature-mm", "inf"],
                ["--tip-chord-mm", "1", "--min-feature-mm", "1"],
                ["--tip-chord-mm", "1", "--min-feature-mm", "2"],
                ["--tip-chord-mm", "1", "--min-feature-mm", "1e-30"],
            ):
                with self.subTest(arguments=arguments), patch.object(rank, "SCRIPT_DIR", Path(directory)), \
                        patch.object(sys, "argv", ["rank_aerofoil.py"] + arguments), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()

    def test_stage_f_normalization_and_intersection_edge_cases(self):
        data = b"Shifted\n# description\n4 0.04\n3 0.04\n2 0.04\n2 -0.04\n3 -0.04\n4 -0.04\n"
        geometry = rank.normalize_geometry(data)
        self.assertEqual((geometry.original_x_min, geometry.original_x_max), (2.0, 4.0))
        self.assertEqual((min(x for x, _ in geometry.points), max(x for x, _ in geometry.points)), (0.0, 1.0))
        self.assertAlmostEqual(rank.thickness_at_station(geometry.points, 0.5), 0.04)
        diamond = [(1.0, 0.0), (0.5, 0.2), (0.0, 0.0), (0.5, -0.2), (1.0, 0.0)]
        self.assertAlmostEqual(rank.thickness_at_station(diamond, 0.25), 0.2)
        self.assertAlmostEqual(rank.thickness_at_station(diamond, 0.5), 0.4)
        for data in (
            b"title\n1 0\n0 bad\n0 -1\n",
            b"1 bad\n0 1\n0 -1\n1 0\n",
            b"title\n1 0\n0 nan\n0 -1\n",
            b"title\n1 0\n1 1\n1 -1\n",
            b"title\n1 0\n0 1\n\n0 -1\n1 0\n",
        ):
            with self.subTest(data=data), self.assertRaises(rank.GeometryError):
                rank.normalize_geometry(data)
        with self.assertRaises(rank.GeometryError):
            rank.thickness_at_station([(0.0, 0.0), (0.1, 0.5), (0.0, 1.0)], 0.5)
        with self.assertRaises(rank.GeometryError):
            rank.thickness_at_station([(0.5, 0.0), (0.5, 1.0), (1.0, 0.0)], 0.5)
        with self.assertRaises(rank.GeometryError):
            rank.thickness_at_station(
                [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0),
                 (1.0, 1.0), (0.0, 2.0), (1.0, 2.0)], 0.5
            )
        with self.assertRaises(rank.GeometryError):
            rank.thickness_at_station(
                [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0),
                 (1.0, 0.0), (1.0, 2.0), (0.0, 2.0)], 0.5
            )

    def test_stage_f_filters_in_input_order_at_configured_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shortlist = root / "input.txt"
            shortlist.write_text(
                "b.dat\na.dat\nthin.dat\nbad.dat\nambiguous.dat\nmissing.dat\nduplicate.dat\nb.dat\n",
                encoding="utf-8",
            )
            exact = b"Shifted\n4 0.04\n2 0.04\n2 -0.04\n4 -0.04\n"
            thin = b"1 0.019\n0 0.019\n0 -0.019\n1 -0.019\n"
            ambiguous = b"1 0.1\n0.04 0.1\n0.04 -0.1\n0 0\n1 -0.1\n"
            members = [
                ("a.dat", exact), ("thin.dat", thin), ("b.dat", exact), ("bad.dat", b"bad"),
                ("ambiguous.dat", ambiguous), ("duplicate.dat", exact), ("duplicate.dat", thin),
            ]
            args = SimpleNamespace(tip_chord_mm=10.0, min_feature_mm=0.4)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rank.run_stage_f_filter(members, shortlist, args, root)
            self.assertEqual((root / rank.STAGE_F_SHORTLIST_NAME).read_text().splitlines(), ["b.dat", "a.dat"])
            with (root / rank.STAGE_F_RESULTS_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows],
                             ["b.dat", "a.dat", "thin.dat", "bad.dat",
                              "ambiguous.dat", "missing.dat", "duplicate.dat"])
            self.assertEqual(rows[0]["original_normalized"], "False")
            self.assertAlmostEqual(float(rows[0]["leading_station_x"]), 0.04)
            self.assertAlmostEqual(float(rows[0]["trailing_station_x"]), 0.96)
            self.assertAlmostEqual(float(rows[0]["leading_thickness_mm"]), 0.4)
            self.assertAlmostEqual(float(rows[0]["trailing_thickness_mm"]), 0.4)
            self.assertEqual(rows[0]["passed"], "True")
            self.assertIn("THIN_LEADING", rows[2]["flags"])
            self.assertIn("THIN_TRAILING", rows[2]["flags"])
            self.assertEqual(rows[2]["original_normalized"], "True")
            self.assertIn("GEOMETRY_ERROR", rows[3]["flags"])
            self.assertIn("AMBIGUOUS_LEADING_INTERSECTION", rows[4]["flags"])
            self.assertIn("MISSING_ZIP_MEMBER", rows[5]["flags"])
            self.assertIn("AMBIGUOUS_ZIP_MEMBER", rows[6]["flags"])
            self.assertEqual(len((root / rank.STAGE_F_CHECKPOINT_NAME).read_text().splitlines()), 7)
            self.assertIn("missing.dat", (root / rank.ERROR_LOG_NAME).read_text())

    def test_stage_f_cache_is_keyed_by_original_bytes_and_normalization_version(self):
        data = b"1 0.1\n0 0.1\n0 -0.1\n1 -0.1\n"
        with tempfile.TemporaryDirectory() as directory:
            with rank.GeometryCache(Path(directory) / rank.CACHE_DB_NAME) as cache:
                geometry = rank.normalize_geometry(data)
                cache.put(data, geometry)
                self.assertEqual(cache.get(data), geometry)
                self.assertIsNone(cache.get(data + b"\n"))
                with patch.object(rank, "GEOMETRY_CACHE_VERSION", rank.GEOMETRY_CACHE_VERSION + 1):
                    self.assertIsNone(cache.get(data))

    def test_standalone_stage_f_reuses_geometry_cache_without_xfoil_and_no_resume_bypasses_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            geometry = "1 0.1\n0 0.1\n0 -0.1\n1 -0.1\n"
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", geometry)
                archive.writestr("b.dat", geometry)
            for folder, name, stamp in (("old", "a.dat", 1), ("new", "b.dat", 2)):
                source = root / rank.RUNS_DIR_NAME / folder
                source.mkdir(parents=True)
                shortlist = source / rank.STAGE_E_SHORTLIST_NAME
                shortlist.write_text(name + "\n", encoding="utf-8")
                os.utime(shortlist, (stamp, stamp))
                (source / rank.STAGE_E_CHECKPOINT_NAME).write_text("", encoding="utf-8")
                (source / rank.STAGE_E_RANKING_NAME).write_text("ranking\n", encoding="utf-8")
            incomplete = root / rank.RUNS_DIR_NAME / "incomplete"
            incomplete.mkdir()
            (incomplete / rank.STAGE_E_SHORTLIST_NAME).write_text("a.dat\n", encoding="utf-8")
            db = root / rank.CACHE_DB_NAME
            with contextlib.closing(sqlite3.connect(db)) as connection, connection:
                connection.execute("CREATE TABLE polar_cache (cache_key TEXT PRIMARY KEY, result_json TEXT NOT NULL)")
                connection.execute("INSERT INTO polar_cache VALUES ('existing', 'unchanged')")
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "F"]), \
                    patch.object(rank, "resolve_xfoil", side_effect=AssertionError("XFOIL should not be resolved")), \
                    patch.object(rank, "normalize_geometry", wraps=rank.normalize_geometry) as normalize, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
                first = latest_run_dir(root)
                self.assertEqual(rank.main(), 0)
                second = latest_run_dir(root)
                self.assertEqual(normalize.call_count, 1)
            self.assertNotEqual(first, second)
            self.assertEqual((second / rank.STAGE_F_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            with contextlib.closing(sqlite3.connect(db)) as connection, connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM normalized_geometry").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT * FROM polar_cache").fetchall(),
                                 [("existing", "unchanged")])
            with patch.object(rank, "SCRIPT_DIR", root), \
                    patch.object(sys, "argv", ["rank_aerofoil.py", "--stage", "F", "--no-resume"]), \
                    patch.object(rank, "GeometryCache", side_effect=AssertionError("cache should not open")), \
                    patch.object(rank, "normalize_geometry", wraps=rank.normalize_geometry) as normalize, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
                self.assertEqual(normalize.call_count, 1)
            with contextlib.closing(sqlite3.connect(db)) as connection, connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM normalized_geometry").fetchone()[0], 1)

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

    def test_default_shortlist_keeps_top_half_of_passing_stage1_results(self):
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
                             ["foil{:02}.dat".format(index) for index in range(6)])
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

    def test_stage_b_ranks_partial_sweeps_and_keeps_its_own_percentage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            members = [("a.dat", b"a"), ("b.dat", b"b"), ("not-shortlisted.dat", b"c")]
            shortlist = root / "stage1_shortlist.txt"
            shortlist.write_text("a.dat\nb.dat\nmissing.dat\n", encoding="utf-8")
            args = SimpleNamespace(no_resume=True, stage_b_keep_pct=50.0, timeout=1.0, workers=2)
            calls = []

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                name = (temp_dir / "foil.dat").read_bytes()
                calls.append((name, reynolds))
                if name == b"a" and reynolds == 20000:
                    return None, ["TIMEOUT_RE_20000"], "Re=20000 timeout"
                if name == b"b" and reynolds == 30000:
                    return None, ["TIMEOUT_RE_30000"], "Re=30000 timeout"
                if name == b"a":
                    ratio = 100.0 if reynolds == 10000 else 80.0 if reynolds == 30000 else 60.0
                else:
                    ratio = 50.0 if reynolds == 10000 else 200.0 if reynolds == 20000 else 120.0
                return {0.0: (0.0, ratio, 1.0)}, [], ""

            errors = io.StringIO()
            with patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                rank.run_stage_b_prefilter(members, shortlist, root / "xfoil.exe", args, root)

            self.assertEqual(set(calls), {
                (name, reynolds)
                for name in (b"a", b"b")
                for reynolds in (10000, 20000, 30000, 40000, 50000, 60000, 70000)
            })
            self.assertIn("missing.dat", errors.getvalue())
            self.assertEqual((root / rank.STAGE_B_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            with (root / rank.STAGE_B_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows], ["a.dat", "b.dat"])
            self.assertEqual([row["stage_b_rank"] for row in rows], ["2", "1"])
            self.assertEqual((rows[1]["best_cl_cd"], rows[1]["best_re"]), ("200.0", "20000"))
            self.assertEqual((rows[1]["max_cl_cd_10000"], rows[1]["max_cl_cd_20000"]), ("50.0", "200.0"))
            self.assertEqual(rows[1]["converged_30000"], "False")
            self.assertEqual(rows[0]["converged_20000"], "False")
            self.assertEqual(rows[1]["eligible"], "True")
            checkpoint = [
                json.loads(line)
                for line in (root / rank.STAGE_B_CHECKPOINT_NAME).read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual({item["dat_filename"] for item in checkpoint}, {"a.dat", "b.dat"})
            self.assertIn("TIMEOUT_RE_20000", (root / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))

    def test_stage_b_preserves_input_order_without_changing_tie_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            members = [(name + ".dat", name.encode("ascii")) for name in "abc"]
            shortlist = root / "input.txt"
            shortlist.write_text("c.dat\nb.dat\na.dat\nc.dat\nmissing.dat\n", encoding="utf-8")
            args = SimpleNamespace(no_resume=True, stage_b_keep_pct=50.0, timeout=1.0, workers=1)
            records = {0.0: (0.0, 1.0, 0.1)}
            with patch.object(rank, "STAGE_B_RE_VALUES", (50000,)), \
                    patch.object(rank, "execute_polar", return_value=(records, [], "")), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rank.run_stage_b_prefilter(members, shortlist, root / "xfoil.exe", args, root)
            with (root / rank.STAGE_B_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows], ["c.dat", "b.dat", "a.dat"])
            self.assertEqual([row["stage_b_rank"] for row in rows], ["3", "2", "1"])
            self.assertEqual((root / rank.STAGE_B_SHORTLIST_NAME).read_text().splitlines(), ["b.dat", "a.dat"])

    def test_stage_c_sums_at_stage_b_angle_and_ranks_partial_sweeps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            members = [("a.dat", b"a"), ("b.dat", b"b"), ("c.dat", b"c"), ("other.dat", b"other")]
            shortlist = root / rank.STAGE_B_SHORTLIST_NAME
            shortlist.write_text("c.dat\na.dat\nb.dat\n", encoding="utf-8")
            with (root / rank.STAGE_B_CHECKPOINT_NAME).open("w", encoding="utf-8") as handle:
                for name, alpha in (("a.dat", 2.0), ("b.dat", 1.0), ("c.dat", 3.0)):
                    handle.write(json.dumps({"dat_filename": name, "best_opt_alpha": alpha}) + "\n")
            args = SimpleNamespace(no_resume=True, stage_c_keep_pct=50.0, timeout=1.0, workers=3)
            calls = []

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                name = (temp_dir / "foil.dat").read_bytes()
                calls.append((name, reynolds))
                if name == b"a" and reynolds == 30000:
                    return None, ["TIMEOUT_RE_30000"], "Re=30000 timeout"
                if name == b"a" and reynolds == 40000:
                    return {0.0: (0.0, 1000.0, 1.0)}, [], ""
                alpha = {b"a": 2.0, b"b": 1.0, b"c": 3.0}[name]
                ratio = reynolds / 10000 if name == b"a" else 5.0 if name == b"b" else -1.0
                return {alpha: (alpha, ratio, 1.0), 0.0: (0.0, 1000.0, 1.0)}, [], ""

            with patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage_c_prefilter(members, shortlist, root / "xfoil.exe", args, root)
            self.assertEqual(set(calls), {
                (name, reynolds)
                for name in (b"a", b"b", b"c")
                for reynolds in (10000, 20000, 30000, 40000, 50000, 60000, 70000)
            })
            with (root / rank.STAGE_C_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows], ["c.dat", "a.dat", "b.dat"])
            self.assertEqual([row["stage_c_rank"] for row in rows], ["3", "2", "1"])
            self.assertEqual([float(row["sum_cl_cd"]) for row in rows], [-7.0, 21.0, 35.0])
            self.assertEqual((rows[1]["best_opt_alpha"], rows[1]["cl_cd_30000"], rows[1]["cl_cd_40000"]),
                             ("2.0", "0.0", "0.0"))
            self.assertIn("MISSING_ALPHA_RE_30000", rows[1]["flags"])
            self.assertIn("MISSING_ALPHA_RE_40000", rows[1]["flags"])
            self.assertIn("TIMEOUT_RE_30000", (root / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))
            self.assertEqual((root / rank.STAGE_C_SHORTLIST_NAME).read_text().splitlines(), ["a.dat", "b.dat"])
            self.assertEqual(len((root / rank.STAGE_C_CHECKPOINT_NAME).read_text().splitlines()), 3)

    def test_stage_c_reuses_cache_and_reruns_missing_polar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"xfoil")
            shortlist = root / rank.STAGE_B_SHORTLIST_NAME
            shortlist.write_text("a.dat\n", encoding="utf-8")
            (root / rank.STAGE_B_CHECKPOINT_NAME).write_text(
                json.dumps({"dat_filename": "a.dat", "best_opt_alpha": 1.0}) + "\n", encoding="utf-8"
            )
            args = SimpleNamespace(no_resume=False, stage_c_keep_pct=100.0, timeout=1.0, workers=2)
            cached = {1.0: (1.0, 2.0, 1.0)}
            with rank.PolarCache(root / rank.CACHE_DB_NAME, xfoil) as cache:
                for reynolds in (10000, 20000, 30000, 40000, 50000, 60000):
                    cache.put(b"geometry", reynolds, (cached, [], ""))
                with patch.object(rank, "execute_polar", return_value=(cached, [], "")) as execute, \
                        contextlib.redirect_stdout(io.StringIO()):
                    rank.run_stage_c_prefilter([("a.dat", b"geometry")], shortlist, xfoil, args, root, cache)
                self.assertEqual(execute.call_count, 1)
                self.assertIsNotNone(cache.get(b"geometry", 70000))
            result = json.loads((root / rank.STAGE_C_CHECKPOINT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(result["sum_cl_cd"], 14.0)

    def test_stage_c_uses_latest_complete_stage_b_and_validates_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "xfoil.exe").write_bytes(b"xfoil")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a")
            for name, alpha, timestamp in (("old", 1.0, 1), ("new", 2.0, 2)):
                run = root / rank.RUNS_DIR_NAME / name
                run.mkdir(parents=True)
                shortlist = run / rank.STAGE_B_SHORTLIST_NAME
                shortlist.write_text("a.dat\n", encoding="utf-8")
                os.utime(shortlist, (timestamp, timestamp))
                (run / rank.STAGE_B_CHECKPOINT_NAME).write_text(
                    json.dumps({"dat_filename": "a.dat", "best_opt_alpha": alpha,
                                "best_re": 50000, "best_cl_cd": 3.0}) + "\n", encoding="utf-8"
                )
                (run / rank.STAGE_B_RANKING_NAME).write_text("ranking\n", encoding="utf-8")
            incomplete = root / rank.RUNS_DIR_NAME / "incomplete"
            incomplete.mkdir()
            (incomplete / rank.STAGE_B_SHORTLIST_NAME).write_text("a.dat\n", encoding="utf-8")
            args = SimpleNamespace(stage="C", shortlist=None, limit=None, no_resume=True,
                                   stage_c_keep_pct=50.0, timeout=1.0, workers=1)
            records = {1.0: (1.0, 1.0, 1.0), 2.0: (2.0, 3.0, 1.0)}
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "execute_polar", return_value=(records, [], "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            result = json.loads((latest_run_dir(root) / rank.STAGE_C_CHECKPOINT_NAME).read_text())
            self.assertEqual(
                (result["best_opt_alpha"], result["best_re"], result["best_cl_cd"], result["sum_cl_cd"]),
                (2.0, 50000, 3.0, 21.0),
            )

            args.shortlist = root / rank.RUNS_DIR_NAME / "new" / rank.STAGE_B_SHORTLIST_NAME
            (args.shortlist.parent / rank.STAGE_B_CHECKPOINT_NAME).write_text(
                json.dumps({"dat_filename": "a.dat", "best_opt_alpha": None}) + "\n", encoding="utf-8"
            )
            errors = io.StringIO()
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    contextlib.redirect_stderr(errors):
                self.assertEqual(rank.main(), 1)
            self.assertIn("no valid best angle", errors.getvalue())

    def test_stage_d_ranks_worst_drop_retries_missing_points_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"xfoil")
            shortlist = source / rank.STAGE_C_SHORTLIST_NAME
            shortlist.write_text("d.dat\na.dat\nb.dat\nc.dat\n", encoding="utf-8")
            optima = {
                "a.dat": (70000, 11.0), "b.dat": (50000, 5.0),
                "c.dat": (30000, 0.0), "d.dat": (20000, 3.0),
            }
            with (source / rank.STAGE_C_CHECKPOINT_NAME).open("w", encoding="utf-8") as handle:
                for name, (reynolds, alpha) in optima.items():
                    handle.write(json.dumps({
                        "dat_filename": name, "best_re": reynolds,
                        "best_opt_alpha": alpha, "best_cl_cd": 100.0,
                    }) + "\n")
            polars = {
                b"a": {8.0: (8.0, 90.0, 1.0), 11.0: (11.0, 100.0, 1.0)},
                b"b": {2.0: (2.0, 80.0, 1.0), 5.0: (5.0, 100.0, 1.0), 8.0: (8.0, 90.0, 1.0)},
                b"c": {-3.0: (-3.0, -20.0, 1.0), 0.0: (0.0, 100.0, 1.0),
                        3.0: (3.0, 80.0, 1.0)},
                b"d": {0.0: (0.0, 80.0, 1.0), 3.0: (3.0, 100.0, 1.0)},
            }
            members = [(name, name[0].encode("ascii")) for name in optima]
            args = SimpleNamespace(no_resume=False, stage_d_keep_pct=50.0, timeout=1.0, workers=3)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            commands_seen = []

            def expanded(xfoil_path, temp_dir, reynolds, timeout, commands):
                name = (temp_dir / "foil.dat").read_bytes()
                commands_seen.append((name, reynolds, commands))
                if name == b"a":
                    return {14.0: (14.0, 70.0, 1.0)}, [], ""
                if name == b"d":
                    return {3.0: (3.0, 100.0, 1.0)}, [], ""
                raise AssertionError("Unexpected expanded polar")

            with rank.PolarCache(root / rank.CACHE_DB_NAME, xfoil) as cache:
                for name, (reynolds, _) in optima.items():
                    key = name[0].encode("ascii")
                    cache.put(key, reynolds, (polars[key], [], ""))
                with patch.object(rank, "execute_polar", side_effect=expanded) as execute, \
                        contextlib.redirect_stdout(io.StringIO()):
                    rank.run_stage_d_prefilter(members, shortlist, xfoil, args, first, cache)
                    rank.run_stage_d_prefilter(members, shortlist, xfoil, args, second, cache)
                self.assertEqual(execute.call_count, 2)
                self.assertEqual(cache.get(b"a", 70000)[0], polars[b"a"])
                self.assertIsNotNone(cache.get(b"a", 70000, rank.build_stage_d_commands(70000, 11.0)))

            a_commands = next(command for name, _, command in commands_seen if name == b"a")
            self.assertIn("ASEQ 0 14.00 0.5", a_commands)
            self.assertIn("ALFA 14.00", a_commands)
            negative_commands = rank.build_stage_d_commands(70000, -7.5)
            self.assertIn("ASEQ 0 -10.50 -0.5", negative_commands)
            self.assertIn("ALFA -10.50", negative_commands)
            self.assertEqual({(name, reynolds) for name, reynolds, _ in commands_seen},
                             {(b"a", 70000), (b"d", 20000)})
            with (first / rank.STAGE_D_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows], ["d.dat", "a.dat", "b.dat", "c.dat"])
            self.assertEqual([row["stage_d_rank"] for row in rows], ["4", "2", "1", "3"])
            self.assertEqual([float(row["worst_drop_pct"]) for row in rows[1:]], [30.0, 20.0, 120.0])
            self.assertEqual((rows[1]["best_re"], rows[1]["cl_cd_plus3"]), ("70000", "70.0"))
            self.assertEqual(rows[0]["passed"], "False")
            self.assertIn("MISSING_STAGE_D_PLUS3", rows[0]["flags"])
            self.assertIn("MISSING_STAGE_D_PLUS3", (first / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))
            self.assertEqual((first / rank.STAGE_D_SHORTLIST_NAME).read_text().splitlines(), ["a.dat", "b.dat"])
            self.assertEqual((second / rank.STAGE_D_SHORTLIST_NAME).read_text().splitlines(), ["a.dat", "b.dat"])

    def test_stage_d_retries_transient_failures_and_validates_legacy_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"xfoil")
            with rank.PolarCache(root / rank.CACHE_DB_NAME, xfoil) as cache:
                standard = {0.0: (0.0, 100.0, 1.0), -3.0: (-3.0, 80.0, 1.0)}
                cache.put(b"a", 50000, (standard, [], ""))
                with patch.object(rank, "execute_polar",
                                  return_value=(None, ["TIMEOUT_RE_50000"], "timed out")) as execute:
                    result, _ = rank.run_stage_d_task("a.dat", b"a", xfoil, 50000, 0.0, 100.0, 1.0, cache)
                self.assertFalse(result["passed"])
                self.assertIn("MISSING_STAGE_D_PLUS3", result["flags"])
                self.assertEqual(execute.call_count, 1)
                self.assertIsNone(cache.get(b"a", 50000, rank.build_stage_d_commands(50000, 0.0)))

            shortlist = root / rank.STAGE_C_SHORTLIST_NAME
            shortlist.write_text("a.dat\n", encoding="utf-8")
            (root / rank.STAGE_C_CHECKPOINT_NAME).write_text(
                json.dumps({"dat_filename": "a.dat", "best_opt_alpha": 0.0}) + "\n", encoding="utf-8"
            )
            (root / rank.STAGE_B_CHECKPOINT_NAME).write_text(
                json.dumps({"dat_filename": "a.dat", "best_opt_alpha": 0.0,
                            "best_re": 50000, "best_cl_cd": 100.0}) + "\n", encoding="utf-8"
            )
            args = SimpleNamespace(no_resume=True, stage_d_keep_pct=50.0, timeout=1.0, workers=1)
            full = {0.0: (0.0, 100.0, 1.0), -3.0: (-3.0, 80.0, 1.0), 3.0: (3.0, 90.0, 1.0)}
            with patch.object(rank, "execute_polar", return_value=(full, [], "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                rank.run_stage_d_prefilter([("a.dat", b"a")], shortlist, xfoil, args, root)
            self.assertEqual((root / rank.STAGE_D_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            (root / rank.STAGE_B_CHECKPOINT_NAME).unlink()
            with self.assertRaisesRegex(ValueError, "rerun Stage C"):
                rank.run_stage_d_prefilter([("a.dat", b"a")], shortlist, xfoil, args, root)

    def test_standalone_stage_d_uses_latest_completed_stage_c(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"xfoil")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a")
            for name, alpha, timestamp in (("old", 0.0, 1), ("new", 5.0, 2)):
                source = root / rank.RUNS_DIR_NAME / name
                source.mkdir(parents=True)
                shortlist = source / rank.STAGE_C_SHORTLIST_NAME
                shortlist.write_text("a.dat\n", encoding="utf-8")
                os.utime(shortlist, (timestamp, timestamp))
                (source / rank.STAGE_C_CHECKPOINT_NAME).write_text(json.dumps({
                    "dat_filename": "a.dat", "best_opt_alpha": alpha,
                    "best_re": 70000, "best_cl_cd": 100.0,
                }) + "\n", encoding="utf-8")
                (source / rank.STAGE_C_RANKING_NAME).write_text("ranking\n", encoding="utf-8")
            incomplete = root / rank.RUNS_DIR_NAME / "incomplete"
            incomplete.mkdir()
            (incomplete / rank.STAGE_C_SHORTLIST_NAME).write_text("a.dat\n", encoding="utf-8")
            args = SimpleNamespace(stage="D", shortlist=None, limit=None, no_resume=True,
                                   stage_d_keep_pct=50.0, timeout=1.0, workers=1)
            polar = {2.0: (2.0, 80.0, 1.0), 5.0: (5.0, 100.0, 1.0), 8.0: (8.0, 90.0, 1.0)}
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=xfoil), \
                    patch.object(rank, "execute_polar", return_value=(polar, [], "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            result = json.loads((latest_run_dir(root) / rank.STAGE_D_CHECKPOINT_NAME).read_text())
            self.assertEqual((result["best_re"], result["best_opt_alpha"], result["worst_drop_pct"]),
                             (70000, 5.0, 20.0))

    def test_stage_e_ranks_max_cl_partial_sweeps_and_retries_cache_misses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"xfoil")
            shortlist = root / rank.STAGE_D_SHORTLIST_NAME
            shortlist.write_text("c.dat\na.dat\nb.dat\nd.dat\ne.dat\nmissing.dat\n", encoding="utf-8")
            members = [(name + ".dat", name.encode("ascii")) for name in "abcde"]
            members.append(("not-shortlisted.dat", b"other"))
            args = SimpleNamespace(no_resume=False, stage_e_keep_pct=50.0, timeout=1.0, workers=3)
            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()

            def polar(name, reynolds):
                if name == b"e":
                    return None, ["EMPTY_POL_RE_{}".format(reynolds)], ""
                if name == b"b" and reynolds == 30000:
                    return None, ["EMPTY_POL_RE_30000"], ""
                if name == b"d":
                    return {0.0: (0.0, -0.5, 0.1)}, [], ""
                if name == b"a" and reynolds == 60000:
                    return {10.0: (10.0, 1.8, 0.1), 9.0: (9.0, 1.8, 0.1)}, [], ""
                if name == b"b" and reynolds in (20000, 70000):
                    return {6.0: (6.0, 2.1, 0.1)}, [], ""
                if name == b"c" and reynolds == 10000:
                    return {4.0: (4.0, 1.0, 0.1)}, [], ""
                return {0.0: (0.0, 0.5, 0.1)}, [], ""

            with rank.PolarCache(root / rank.CACHE_DB_NAME, xfoil) as cache:
                for name in b"abcde":
                    data = bytes([name])
                    for reynolds in (10000, 20000, 30000, 40000, 50000, 60000, 70000):
                        if data != b"b" or reynolds != 10000:
                            cache.put(data, reynolds, polar(data, reynolds))
                outcomes = [
                    (None, ["TIMEOUT_RE_10000"], "timed out"),
                    ({0.0: (0.0, 0.5, 0.1)}, [], ""),
                ]
                errors = io.StringIO()
                with patch.object(rank, "execute_polar", side_effect=outcomes) as execute, \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                    rank.run_stage_e_prefilter(members, shortlist, xfoil, args, first, cache)
                    self.assertIsNone(cache.get(b"b", 10000))
                    args.stage_e_keep_pct = 100.0
                    rank.run_stage_e_prefilter(members, shortlist, xfoil, args, second, cache)
                self.assertEqual(execute.call_count, 2)
                self.assertIsNotNone(cache.get(b"b", 10000))
                self.assertIn("missing.dat", errors.getvalue())

            with (first / rank.STAGE_E_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows], ["c.dat", "a.dat", "b.dat", "d.dat", "e.dat"])
            self.assertEqual([row["stage_e_rank"] for row in rows], ["3", "2", "1", "4", "5"])
            self.assertEqual((rows[2]["max_cl"], rows[2]["max_cl_re"], rows[2]["max_cl_alpha"]),
                             ("2.1", "20000", "6.0"))
            self.assertEqual((rows[1]["max_cl"], rows[1]["max_cl_re"], rows[1]["max_cl_alpha"]),
                             ("1.8", "60000", "9.0"))
            self.assertEqual((rows[1]["max_cl_60000"], rows[1]["max_cl_alpha_60000"],
                              rows[1]["converged_60000"]), ("1.8", "9.0", "True"))
            self.assertEqual((rows[2]["max_cl_30000"], rows[2]["converged_30000"]), ("", "False"))
            self.assertEqual((rows[3]["max_cl"], rows[3]["eligible"]), ("-0.5", "False"))
            self.assertEqual((rows[4]["max_cl"], rows[4]["eligible"]), ("", "False"))
            self.assertIn("TIMEOUT_RE_10000", rows[2]["flags"])
            self.assertIn("MISSING_RE_10000", rows[2]["flags"])
            self.assertIn("MISSING_RE_30000", rows[2]["flags"])
            self.assertEqual((first / rank.STAGE_E_SHORTLIST_NAME).read_text().splitlines(), ["a.dat", "b.dat"])
            self.assertEqual((second / rank.STAGE_E_SHORTLIST_NAME).read_text().splitlines(),
                             ["c.dat", "a.dat", "b.dat"])
            self.assertEqual(len((first / rank.STAGE_E_CHECKPOINT_NAME).read_text().splitlines()), 5)

    def test_standalone_stage_e_uses_latest_completed_stage_d(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xfoil = root / "xfoil.exe"
            xfoil.write_bytes(b"xfoil")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a")
                archive.writestr("b.dat", "b")
            for name, member, timestamp in (("old", "a.dat", 1), ("new", "b.dat", 2)):
                source = root / rank.RUNS_DIR_NAME / name
                source.mkdir(parents=True)
                shortlist = source / rank.STAGE_D_SHORTLIST_NAME
                shortlist.write_text(member + "\n", encoding="utf-8")
                os.utime(shortlist, (timestamp, timestamp))
                (source / rank.STAGE_D_CHECKPOINT_NAME).write_text("", encoding="utf-8")
                (source / rank.STAGE_D_RANKING_NAME).write_text("ranking\n", encoding="utf-8")
            incomplete = root / rank.RUNS_DIR_NAME / "incomplete"
            incomplete.mkdir()
            (incomplete / rank.STAGE_D_SHORTLIST_NAME).write_text("a.dat\n", encoding="utf-8")
            args = SimpleNamespace(stage="E", shortlist=None, limit=None, no_resume=True,
                                   stage_e_keep_pct=50.0, timeout=1.0, workers=1)
            records = {1.0: (1.0, 2.0, 0.1)}
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=xfoil), \
                    patch.object(rank, "execute_polar", return_value=(records, [], "")) as execute, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            run = latest_run_dir(root)
            self.assertEqual((run / rank.STAGE_E_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            self.assertEqual(execute.call_count, 7)

    def test_combined_stages_preserve_stage1_order_through_f(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                for name in "abcd":
                    archive.writestr(name + ".dat", name + "\n1 0.1\n0 0.1\n0 -0.1\n1 -0.1\n")

            def polar(xfoil, temp_dir, reynolds, timeout):
                name = (temp_dir / "foil.dat").read_text(encoding="utf-8")[0]
                score = ({"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0} if reynolds == 50000
                         else {"a": 5.0, "b": 6.0, "c": 7.0, "d": 8.0})[name]
                side = score * (0.9 if name == "d" else 0.5)
                return {0.0: (0.0, score, 1.0), -3.0: (-3.0, side, 1.0),
                        3.0: (3.0, side, 1.0)}, [], ""

            arguments = [
                "rank_aerofoil.py", "--stage", "all", "--keep-pct", "100",
                "--stage-c-keep-pct", "100", "--stage-d-keep-pct", "100",
                "--stage-e-keep-pct", "100", "--no-resume", "--workers", "2",
            ]
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(sys, "argv", arguments), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "execute_polar", side_effect=polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            output = latest_run_dir(root)
            self.assertEqual((output / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(),
                             ["a.dat", "b.dat", "c.dat", "d.dat"])
            for name in (rank.STAGE_B_SHORTLIST_NAME, rank.STAGE_C_SHORTLIST_NAME,
                         rank.STAGE_D_SHORTLIST_NAME, rank.STAGE_E_SHORTLIST_NAME, rank.STAGE_F_SHORTLIST_NAME):
                with self.subTest(stage=name):
                    self.assertEqual((output / name).read_text().splitlines(), ["c.dat", "d.dat"])
            for filename, column in (
                (rank.STAGE_C_RANKING_NAME, "stage_c_rank"),
                (rank.STAGE_D_RANKING_NAME, "stage_d_rank"),
                (rank.STAGE_E_RANKING_NAME, "stage_e_rank"),
            ):
                with self.subTest(csv=filename), (output / filename).open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([row["dat_filename"] for row in rows], ["c.dat", "d.dat"])
                self.assertEqual([row[column] for row in rows], ["2", "1"])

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
            args.stage = "B"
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

    def test_stage_b_limit_warns_in_stderr_and_append_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("first.dat", "one")
                archive.writestr("shortlisted.dat", "two")
            (root / rank.STAGE1_SHORTLIST_NAME).write_text("shortlisted.dat\n", encoding="utf-8")
            (root / "xfoil.exe").write_bytes(b"fake XFOIL")
            args = SimpleNamespace(stage="B", shortlist=None, limit=1, no_resume=False,
                                   stage1_re=50000, keep_pct=10.0, timeout=1.0, workers=2)
            for no_resume in (False, True):
                with self.subTest(no_resume=no_resume):
                    (root / rank.ERROR_LOG_NAME).write_text("old log\n", encoding="utf-8")
                    args.no_resume = no_resume
                    errors = io.StringIO()
                    with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                            patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                            patch.object(rank, "run_stage_b_prefilter") as stage_b, \
                            contextlib.redirect_stderr(errors):
                        self.assertEqual(rank.main(), 0)
                    self.assertEqual(stage_b.call_args.args[0], [("first.dat", b"one")])
                    self.assertIn("before shortlist filtering", errors.getvalue())
                    self.assertIn("first 1", errors.getvalue())
                    log = (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
                    self.assertNotIn("old log", log)
                    self.assertIn("before shortlist filtering", log)

    def test_both_runs_stage1_through_f_and_standalone_b_accepts_custom_shortlist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a\n1 0.1\n0 0.1\n0 -0.1\n1 -0.1\n")
                archive.writestr("b.dat", "b\n1 0.1\n0 0.1\n0 -0.1\n1 -0.1\n")
            (root / rank.CHECKPOINT_NAME).write_text("stale stage 2\n", encoding="utf-8")
            (root / rank.STAGE1_CHECKPOINT_NAME).write_text("stale stage 1\n", encoding="utf-8")
            args = SimpleNamespace(stage="both", shortlist=None, limit=None, no_resume=True,
                                   stage1_re=50000, keep_pct=50.0, stage_b_keep_pct=50.0, stage_c_keep_pct=50.0,
                                   stage_d_keep_pct=50.0, stage_e_keep_pct=50.0, timeout=1.0, workers=3,
                                   tip_chord_mm=15.0, min_feature_mm=0.4)
            calls = []

            def fake_polar(xfoil, temp_dir, reynolds, timeout):
                name = (temp_dir / "foil.dat").read_bytes()
                calls.append((name, reynolds))
                if name.startswith(b"a\n"):
                    cl = 0.5
                else:
                    cl = 1.0
                return {0.0: (0.0, cl, 0.01), -3.0: (-3.0, cl * 0.8, 0.01),
                        3.0: (3.0, cl * 0.9, 0.01)}, [], ""

            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "STAGE_B_RE_VALUES", (10000, 50000, 70000)), \
                    patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            first_run = latest_run_dir(root)
            self.assertEqual((first_run / rank.STAGE1_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            self.assertEqual(len(calls), 12)
            self.assertEqual(sum(name.startswith(b"a\n") for name, _ in calls), 1)
            checkpoint = [
                json.loads(line)
                for line in (first_run / rank.STAGE_B_CHECKPOINT_NAME).read_text().splitlines()
            ]
            self.assertEqual([item["dat_filename"] for item in checkpoint], ["b.dat"])
            self.assertEqual(checkpoint[0]["best_re"], 10000)
            with (first_run / rank.STAGE_B_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                self.assertEqual([row["dat_filename"] for row in csv.DictReader(handle)], ["b.dat"])
            self.assertEqual((first_run / rank.STAGE_C_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            self.assertEqual((first_run / rank.STAGE_D_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            self.assertEqual((first_run / rank.STAGE_E_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])
            self.assertEqual((first_run / rank.STAGE_F_SHORTLIST_NAME).read_text().splitlines(), ["b.dat"])

            custom = root / "custom.txt"
            custom.write_text("a.dat\n", encoding="utf-8")
            args.stage = "B"
            args.shortlist = custom
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "STAGE_B_RE_VALUES", (10000, 50000, 70000)), \
                    patch.object(rank, "execute_polar", side_effect=fake_polar), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            second_run = latest_run_dir(root)
            self.assertNotEqual(first_run, second_run)
            self.assertEqual((second_run / rank.STAGE_B_SHORTLIST_NAME).read_text().splitlines(), ["a.dat"])
            with (second_run / rank.STAGE_B_RANKING_NAME).open(newline="", encoding="utf-8") as handle:
                self.assertEqual([row["dat_filename"] for row in csv.DictReader(handle)], ["a.dat"])

    def test_stage_b_no_resume_preserves_stage1_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("a.dat", "a")
            (root / rank.STAGE1_CHECKPOINT_NAME).write_text("stage 1 state", encoding="utf-8")
            (root / rank.STAGE1_SHORTLIST_NAME).write_text("a.dat\n", encoding="utf-8")
            (root / rank.CHECKPOINT_NAME).write_text("stale", encoding="utf-8")
            args = SimpleNamespace(stage="B", shortlist=None, limit=None, no_resume=True,
                                   stage1_re=50000, keep_pct=10.0, stage_b_keep_pct=50.0,
                                   timeout=1.0, workers=2)
            with patch.object(rank, "SCRIPT_DIR", root), patch.object(rank, "parse_args", return_value=args), \
                    patch.object(rank, "resolve_xfoil", return_value=root / "xfoil.exe"), \
                    patch.object(rank, "STAGE_B_RE_VALUES", (10000,)), \
                    patch.object(rank, "execute_polar", return_value=({0.0: (0.0, 1.0, 0.01)}, [], "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(rank.main(), 0)
            run_dir = latest_run_dir(root)
            self.assertEqual((root / rank.STAGE1_CHECKPOINT_NAME).read_text(), "stage 1 state")
            self.assertEqual(json.loads((run_dir / rank.STAGE_B_CHECKPOINT_NAME).read_text())["dat_filename"], "a.dat")

    def test_main_logs_startup_and_archive_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(stage="B", shortlist=None, limit=None, no_resume=True,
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
                self.assertIn("Stage B shortlist not found", log)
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
                [sys.executable, str(script), "--stage", "B"], cwd=root,
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("database", proc.stderr.lower())
            log = (latest_run_dir(root) / rank.ERROR_LOG_NAME).read_text(encoding="utf-8")
            self.assertIn("database", log.lower())


if __name__ == "__main__":
    unittest.main()
