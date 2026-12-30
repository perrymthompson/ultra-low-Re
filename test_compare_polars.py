import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import compare_polars as compare
import rank_aerofoil as rank


class ComparePolarsTests(unittest.TestCase):
    def test_reads_matching_cached_polars_and_reports_missing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / rank.XFOIL_ENV_NAME).write_bytes(b"solver")
            foil = b"foil bytes"
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("foil.dat", foil)
            shortlist = root / "shortlist.txt"
            shortlist.write_text("foil.dat\nmissing.dat\n", encoding="utf-8")
            output = root / "output"
            output.mkdir()
            with rank.PolarCache(root / rank.CACHE_DB_NAME, root / rank.XFOIL_ENV_NAME) as cache:
                cache.put(foil, 50000, ({
                    0.0: (0.0, 0.5, 0.05), 1.0: (1.0, 1.0, 0.025),
                    3.0: (3.0, 1.5, 0.05),
                }, [], ""))
                cache.put(foil, 10000, (None, ["UNPHYSICAL_POL_RE_10000"], "rejected"))
            errors = io.StringIO()
            with patch.object(rank, "execute_polar", side_effect=AssertionError("XFOIL must not run")), \
                    contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(compare.create_comparison(shortlist, output, root))
            page = (output / "polar_comparison.html").read_text(encoding="utf-8")
            payload = page.split("const data = ", 1)[1].split(";\n", 1)[0]
            data = json.loads(payload)
            self.assertEqual(data["shortlist"], str(shortlist.resolve()))
            self.assertEqual([item["name"] for item in data["foils"]], ["foil.dat", "missing.dat"])
            polar = data["foils"][0]["polars"]["50000"]
            self.assertEqual((polar["peak_ratio"], polar["peak_alpha"], polar["peak_cl"], polar["max_cl"]),
                             (40.0, 1.0, 1.0, 1.5))
            self.assertEqual(data["foils"][0]["problems"]["20000"], "not in cache")
            self.assertIn("UNPHYSICAL_POL_RE_10000", data["foils"][0]["problems"]["10000"])
            self.assertIn("ZIP has 0 matching members", errors.getvalue())
            self.assertIn("foil.dat", (output / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))
            self.assertEqual(data["foils"][0]["geometry"], {
                "zip_member": "foil.dat", "cache_key": rank.GeometryCache._cache_key(foil),
            })
            self.assertIsNone(data["foils"][1]["geometry"])

    def test_missing_data_and_empty_shortlist_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / rank.XFOIL_ENV_NAME).write_bytes(b"solver")
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr("foil.dat", b"foil")
            with rank.PolarCache(root / rank.CACHE_DB_NAME, root / rank.XFOIL_ENV_NAME):
                pass
            shortlist = root / "shortlist.txt"
            shortlist.write_text("foil.dat\n", encoding="utf-8")
            output = root / "output"
            output.mkdir()
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(compare.create_comparison(shortlist, output, root))
            self.assertIn("no usable cached polars", (output / rank.ERROR_LOG_NAME).read_text(encoding="utf-8"))
            shortlist.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shortlist is empty"):
                compare.create_comparison(shortlist, output, root)

    def test_escapes_untrusted_names_in_embedded_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / rank.XFOIL_ENV_NAME).write_bytes(b"solver")
            name = "</script><script>alert(1)</script>.dat"
            with zipfile.ZipFile(root / rank.ZIP_NAME, "w") as archive:
                archive.writestr(name, b"foil")
            with rank.PolarCache(root / rank.CACHE_DB_NAME, root / rank.XFOIL_ENV_NAME) as cache:
                cache.put(b"foil", 50000, ({0.0: (0.0, 1.0, 0.1)}, [], ""))
            shortlist = root / "shortlist.txt"
            shortlist.write_text(name + "\n", encoding="utf-8")
            output = root / "output"
            output.mkdir()
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(compare.create_comparison(shortlist, output, root))
            page = (output / "polar_comparison.html").read_text(encoding="utf-8")
            self.assertNotIn(name, page)
            self.assertIn("\\u003c/script>", page)


if __name__ == "__main__":
    unittest.main()
