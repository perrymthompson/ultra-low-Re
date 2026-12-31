"""Generate circular-arc plate airfoils as Selig .dat files (needs NumPy).

A plate is a circular-arc camber line given constant thickness, with a rounded
leading edge. Run it to write every camber/thickness combination to arc_plates.
"""

from pathlib import Path
import numpy as np


def make_circular_arc_plate(
    camber: float = 0.05,      # target max camber (fraction of chord, e.g. 0.05 = 5%)
    thickness: float = 0.03,   # target plate thickness (fraction of chord, e.g. 0.03 = 3%)
    n_arc: int = 80,           # points per surface
    n_cap: int = 21,           # points around each rounded edge
    round_te: bool = False,    # False = open blunt TE (often cleaner for XFOIL); True = rounded TE cap
    out_dir: Path = Path("arc_plates"),
) -> Path:
    # STEP 1: build the camber line and its normals.
    # Cosine spacing clusters panels near LE and TE
    beta = np.linspace(0.0, np.pi, n_arc)
    # Zero camber is a straight line (the arc radius would be infinite).
    if camber == 0.0:
        theta0 = 0.0
        xc = 0.5 + 0.5 * np.cos(beta)
        yc = np.zeros_like(beta)
        nx, ny = np.zeros_like(beta), np.ones_like(beta)
    else:
        # Radius of the arc through (0, 0) and (1, 0) with mid-chord height
        # `camber`; yc0 is the centre's height and theta0 the half-angle.
        R = (1.0 + 4.0 * camber**2) / (8.0 * camber)
        yc0 = camber - R
        theta0 = np.arcsin(0.5 / R)
        theta = theta0 * np.cos(beta)      # +theta0 (TE) -> -theta0 (LE)
        xc = 0.5 + R * np.sin(theta)
        yc = yc0 + R * np.cos(theta)
        nx, ny = np.sin(theta), np.cos(theta)  # outward unit normal toward upper surface

    # STEP 2: build the outline.
    # Each surface is the camber line offset by half the thickness along the
    # normal. Points are emitted in Selig order.
    # Upper surface: TE -> LE
    x_up = xc + 0.5 * thickness * nx
    y_up = yc + 0.5 * thickness * ny

    # Semicircular LE cap centered at (0, 0): upper LE -> lower LE
    # ([1:-1] drops the two end points, which the surfaces already contain.)
    phi_le = np.linspace(0.5 * np.pi + theta0, 1.5 * np.pi + theta0, n_cap)[1:-1]
    x_le = 0.5 * thickness * np.cos(phi_le)
    y_le = 0.5 * thickness * np.sin(phi_le)

    # Lower surface: LE -> TE
    x_lo = xc[::-1] - 0.5 * thickness * nx[::-1]
    y_lo = yc[::-1] - 0.5 * thickness * ny[::-1]

    # STEP 3: join the pieces, with or without a trailing-edge cap.
    if round_te:
        # Semicircular TE cap centered at (1, 0): lower TE -> upper TE
        phi_te = np.linspace(-0.5 * np.pi - theta0, 0.5 * np.pi - theta0, n_cap)[1:]
        x_te = 1.0 + 0.5 * thickness * np.cos(phi_te)
        y_te = 0.5 * thickness * np.sin(phi_te)
        x = np.concatenate([x_up, x_le, x_lo, x_te])
        y = np.concatenate([y_up, y_le, y_lo, y_te])
    else:
        x = np.concatenate([x_up, x_le, x_lo])
        y = np.concatenate([y_up, y_le, y_lo])

    # STEP 4: rescale.
    # Normalize to exact unit chord [0, 1] (caps slightly extend raw chord by ~t)
    xmin, xmax = x.min(), x.max()
    chord = xmax - xmin
    x = (x - xmin) / chord
    y = y / chord

    # STEP 5: write the .dat (name line, then "x y" pairs). F = camber %,
    # T = thickness %. An existing file of the same name is overwritten.
    name = f"CIRCARC_F{int(round(camber*100)):02d}_T{int(round(thickness*100)):02d}"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{name.lower()}.dat"

    with path.open("w", encoding="utf-8") as fh:
        fh.write(f"{name}\n")
        for xi, yi in zip(x, y):
            fh.write(f" {xi:10.6f} {yi:10.6f}\n")

    print(
        f"Wrote {path} | actual t/c ≈ {thickness/chord*100:.2f}%, "
        f"actual m/c ≈ {camber/chord*100:.2f}% | {len(x)} pts"
    )
    return path


if __name__ == "__main__":
    # Camber 0, 2 ... 12 % combined with thickness 1 ... 20 % (140 files).
    for camber_pct in range(0, 13, 2):
        for thickness_pct in range(1, 21):
            make_circular_arc_plate(camber=camber_pct / 100, thickness=thickness_pct / 100)