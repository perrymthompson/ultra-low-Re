import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import selig_circular


class CircularPlateTests(unittest.TestCase):
    def test_symmetric_plate_with_both_trailing_edge_options(self):
        with tempfile.TemporaryDirectory() as directory:
            for round_te in (False, True):
                with self.subTest(round_te=round_te), contextlib.redirect_stdout(io.StringIO()):
                    path = selig_circular.make_circular_arc_plate(
                        camber=0, thickness=0.2, round_te=round_te, out_dir=Path(directory)
                    )
                    coordinates = np.loadtxt(path, skiprows=1)
                    upper = coordinates[:80]
                    lower = coordinates[99:179][::-1]
                    np.testing.assert_allclose(upper[:, 0], lower[:, 0], atol=1e-6)
                    np.testing.assert_allclose(upper[:, 1], -lower[:, 1], atol=1e-6)
                    if round_te:
                        np.testing.assert_allclose(coordinates[0], coordinates[-1], atol=1e-6)

    def test_generated_grid_and_geometry_dimensions(self):
        script = Path(selig_circular.__file__).resolve()
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(script)], cwd=directory, text=True, capture_output=True, check=True
            )
            output = Path(directory) / "arc_plates"
            files = list(output.glob("*.dat"))
            self.assertEqual(len(files), 140)
            self.assertEqual(len(result.stdout.splitlines()), 140)
            for camber_pct in range(0, 13, 2):
                for thickness_pct in range(1, 21):
                    path = output / f"circarc_f{camber_pct:02d}_t{thickness_pct:02d}.dat"
                    points = np.loadtxt(path, skiprows=1)
                    self.assertEqual(points.shape, (179, 2), str(path))
                    self.assertTrue(np.isfinite(points).all(), str(path))
                    self.assertAlmostEqual(points[:, 0].min(), 0, places=6)
                    self.assertAlmostEqual(points[:, 0].max(), 1, places=6)
                    upper = points[:80]
                    lower = points[99:179][::-1]
                    actual_thickness = np.linalg.norm(upper[39] - lower[39])
                    thickness = thickness_pct / 100
                    chord = thickness / actual_thickness
                    self.assertGreaterEqual(chord, 0.999)
                    self.assertLessEqual(chord, 1 + thickness + 0.001)
                    camber = (upper[39, 1] + lower[39, 1]) / 2
                    self.assertAlmostEqual(camber, camber_pct / 100 / chord, delta=0.0001)


if __name__ == "__main__":
    unittest.main()
