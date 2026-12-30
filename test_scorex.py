import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rank_aerofoil as rank
import scorex


class ScorexTests(unittest.TestCase):
    def test_scoring_cached_ranges_ranking_and_custom_geometry_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            output = root / "output"
            output.mkdir()
            shortlist = root / "custom.txt"
            shortlist.write_text("a.dat\nb.dat\nmissing.dat\n", encoding="utf-8")
            (source / rank.STAGE_F_RESULTS_NAME).write_text(
                "dat_filename,passed,flags,diagnostic,leading_thickness_mm,trailing_thickness_mm\n"
                "a.dat,False,THIN_TRAILING,,0.5,0.2\n", encoding="utf-8"
            )
            archive_path = root / rank.ZIP_NAME
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("a.dat", b"a")
                archive.writestr("b.dat", b"b")
            solver = root / "xfoil.exe"
            solver.write_bytes(b"solver")
            args = SimpleNamespace(scorex_weights=[40, 20, 20, 20], scorex_peak_re=[20000, 20000],
                                   scorex_sum_re=[20000, 30000], scorex_max_cl_re=[30000, 30000])
            with rank.PolarCache(root / "cache.sqlite", solver) as cache:
                cache.put(b"a", 20000, ({-1.: (-1., 1., .1), 2.: (2., 2., .1), 5.: (5., 1.5, .1)}, [], ""))
                cache.put(b"a", 30000, ({2.: (2., 1., .1), 4.: (4., 3., .1)}, [], ""))
                cache.put(b"b", 20000, ({-1.: (-1., 3.6, .1), 2.: (2., 4., .1)}, [], ""))
                cache.put(b"b", 20000, ({5.: (5., 3.2, .1)}, [], ""), rank.build_stage_d_commands(20000, 2.))
                cache.put(b"b", 30000, ({2.: (2., 2., .1)}, [], ""))
                errors = io.StringIO()
                with patch.object(rank, "execute_polar", side_effect=AssertionError("XFOIL must not run")), \
                        contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                    self.assertTrue(scorex.run(source, shortlist, archive_path, output, cache, args))
            with (output / "scorex_rankings.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["dat_filename"] for row in rows], ["b.dat", "a.dat"])
            self.assertAlmostEqual(float(rows[0]["total_score"]), .8)
            self.assertAlmostEqual(float(rows[1]["total_score"]), .2)
            self.assertAlmostEqual(float(rows[0]["sum_cl_cd"]), 60)
            self.assertAlmostEqual(float(rows[0]["worst_drop_pct"]), 20)
            self.assertEqual(rows[0]["best_re"], "20000")
            self.assertEqual(rows[0]["stage_f_passed"], "unknown")
            self.assertEqual(rows[1]["stage_f_passed"], "False")
            self.assertIn("missing.dat", errors.getvalue())
            self.assertEqual(json.loads((output / "scorex_settings.json").read_text())["sum_re_values"], [20000, 30000])
            self.assertEqual((output / "scorex_shortlist.txt").read_text().splitlines(), ["b.dat", "a.dat"])

    def test_missing_points_and_disabled_components(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            solver = root / "xfoil.exe"
            solver.write_bytes(b"solver")
            with rank.PolarCache(root / "cache.sqlite", solver) as cache:
                cache.put(b"a", 20000, ({2.: (2., 1., .1)}, [], ""))
                metrics, details, warnings = scorex.calculate_metrics(
                    b"a", cache, [0, 100, 0, 0], (20000,), (20000, 30000), ()
                )
                self.assertEqual(metrics, [None, 10.0, None, None])
                self.assertEqual(details["best_alpha"], 2.)
                self.assertTrue(any("counted as zero" in warning for warning in warnings))
                metrics, _, warnings = scorex.calculate_metrics(b"a", cache, [0, 0, 100, 0], (20000,), (), ())
                self.assertIsNone(metrics)
                self.assertTrue(any("sensitivity" in warning for warning in warnings))
                metrics, details, _ = scorex.calculate_metrics(b"a", cache, [0, 0, 0, 100], (), (), (20000,))
                self.assertEqual(metrics, [None, None, None, 1.0])
                self.assertNotIn("best_alpha", details)

    def test_cli_validation_and_custom_shortlist(self):
        base = ["rank_aerofoil.py", "--stage", "scorex", "--scorex-weights", "40", "20", "20", "20",
                "--scorex-peak-re", "20000", "20000", "--scorex-sum-re", "10000", "70000",
                "--scorex-max-cl-re", "10000", "70000", "--shortlist", "custom.txt"]
        with patch.object(sys, "argv", base):
            self.assertEqual(rank.parse_args().shortlist, Path("custom.txt"))
        with tempfile.TemporaryDirectory() as directory, patch.object(rank, "SCRIPT_DIR", Path(directory)):
            for arguments in (
                base + ["--no-resume"], base + ["--limit", "3"],
                base[:3] + ["--scorex-weights", "50", "50", "50", "0"],
                base[:3] + ["--scorex-weights", "100", "0", "0", "0"],
                base[:3] + ["--scorex-weights", "100", "0", "0", "0", "--scorex-peak-re", "21000", "29000"],
                ["rank_aerofoil.py", "--stage", "score", "--scorex-weights", "100", "0", "0", "0"],
            ):
                with self.subTest(arguments=arguments), patch.object(sys, "argv", arguments), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rank.parse_args()


if __name__ == "__main__":
    unittest.main()
