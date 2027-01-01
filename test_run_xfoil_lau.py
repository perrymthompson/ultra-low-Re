import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_xfoil_lau as workbook


class WorkbookTests(unittest.TestCase):
    def test_parser_keeps_first_zero_from_split_sweeps(self):
        polar = "alpha CL CD\n------------------\n0.000 0.2 0.01\n0.000 0.9 0.09\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "foil.pol"
            path.write_text(polar)
            self.assertEqual(workbook.parse_pol(path)[0.0], (0.2, 0.01))

    def test_run_one_does_not_append_to_existing_polar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            foil = root / "foil.dat"
            polar = root / "foil.pol"
            foil.write_text("foil\n")
            polar.write_text("existing data\n")
            with patch.object(workbook.subprocess, "run") as run:
                with self.assertRaises(FileExistsError):
                    workbook.run_one(foil, 50000, polar)
                run.assert_not_called()
            self.assertEqual(polar.read_text(), "existing data\n")

    def test_title_is_added_only_when_missing(self):
        coordinates = b"1.0 0.0\n0.0 0.0\n1.0 0.0\n"
        self.assertEqual(workbook.xfoil_input(b"# note\n" + coordinates), b"airfoil\n" + coordinates)
        titled = b"NACA 0012\n" + coordinates
        self.assertEqual(workbook.xfoil_input(titled), titled)

    def test_run_one_accepts_any_path_and_copies_the_polar_back(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            foil = root / "my foil.dat"
            polar = root / "my foil.dat_Re50000.pol"
            foil.write_text("my foil\n1 0\n0 0\n1 0\n")

            def fake_xfoil(command, **options):
                self.assertTrue((options["cwd"] / "foil.dat").is_file())
                (options["cwd"] / "polar.pol").write_text("result\n")

            with patch.object(workbook, "find_xfoil", return_value="xfoil"), \
                    patch.object(workbook.subprocess, "run", side_effect=fake_xfoil):
                workbook.run_one(foil, 50000, polar)
            self.assertEqual(polar.read_text(), "result\n")


if __name__ == "__main__":
    unittest.main()
