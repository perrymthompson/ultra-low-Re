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
            with patch.object(workbook, "AEROFOIL", str(foil)), \
                    patch.object(workbook.subprocess, "run") as run:
                with self.assertRaises(FileExistsError):
                    workbook.run_one(50000, polar)
                run.assert_not_called()
            self.assertEqual(polar.read_text(), "existing data\n")


if __name__ == "__main__":
    unittest.main()
