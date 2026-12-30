#!/usr/bin/env python3
"""Generate a polar library with XFoil and write the polar workbook.

Runs XFoil once per Reynolds number, parses the saved .pol files, and assembles
one sheet (alpha down the rows, Reynolds number across the columns) in the layout
the BEM spreadsheet reads. Requires openpyxl and XFOIL.

Usage: python run_xfoil_lau.py
"""
import subprocess
from pathlib import Path
import openpyxl

AEROFOIL = "ag14.dat"
RES = [10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 90_000, 100_000, 110_000]
A_LO, A_HI, A_STEP = -8.0, 12.0, 0.5
OUT = Path(f"ETB2-{AEROFOIL}-polars.xlsx")


def run_one(Re, polfile):
    """Drive XFoil through one viscous alpha-sweep and save a .pol file."""
    if not Path(AEROFOIL).is_file():
        raise FileNotFoundError(f"Airfoil coordinate file not found: {AEROFOIL}")
    if Path(polfile).exists():
        raise FileExistsError(f"Polar file already exists; move or rename it first: {polfile}")
    cmds = f"""LOAD {AEROFOIL}
PANE
OPER
VISC {Re}
ITER 200
PACC
{polfile}

ASEQ 0 {A_HI} {A_STEP}
INIT
ASEQ 0 {A_LO} {-A_STEP}
PACC

QUIT
"""
    subprocess.run(["xfoil"], input=cmds, text=True,
                   stdout=subprocess.DEVNULL, check=True, timeout=60)


def parse_pol(path):
    """Return {alpha: (Cl, Cd)} from an XFoil .pol file (data after the dashed rule)."""
    data, started = {}, False
    for line in Path(path).read_text().splitlines():
        if set(line.strip()) <= set("- ") and "-" in line:
            started = True
            continue
        if not started:
            continue
        p = line.split()
        if len(p) >= 3:
            try:
                alpha = round(float(p[0]), 2)
                data.setdefault(alpha, (float(p[1]), float(p[2])))
            except ValueError:
                pass
    return data


def main():
    alphas = [round(A_LO + i*A_STEP, 2)
              for i in range(int((A_HI-A_LO)/A_STEP)+1)]
    polars = {}
    for Re in RES:
        pol = Path(f"{AEROFOIL}_Re{Re}.pol")
        run_one(Re, pol.name)
        if not pol.is_file():
            raise RuntimeError(f"XFOIL produced no polar at Re={Re}")
        polars[Re] = parse_pol(pol)
        if not polars[Re]:
            raise RuntimeError(f"XFOIL produced no usable polar data at Re={Re}")

    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = f"{AEROFOIL}"
    ws["A3"] = "alpha (deg)"
    for j, Re in enumerate(RES):           # Cl block (B..), Cd block to the right
        ws.cell(3, 2+j, Re)
        ws.cell(3, 2+len(RES)+1+j, Re)
    for i, a in enumerate(alphas):
        ws.cell(4+i, 1, a)
        for j, Re in enumerate(RES):
            cl_cd = polars[Re].get(a)
            if cl_cd:
                ws.cell(4+i, 2+j, round(cl_cd[0], 4))
                ws.cell(4+i, 2+len(RES)+1+j, round(cl_cd[1], 5))
    wb.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
