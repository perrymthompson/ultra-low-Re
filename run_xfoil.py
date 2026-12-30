#!/usr/bin/env python3
"""Generate a NACA 0012 polar library with XFoil and write the polar workbook.

Runs XFoil once per Reynolds number, parses the saved .pol files, and assembles
one sheet (alpha down the rows, Reynolds number across the columns) in the layout
the BEM spreadsheet reads.  Requires xfoil on the PATH (free; `apt install xfoil`
or build from web.mit.edu/drela/Public/web/xfoil).

Usage:  python3 run_xfoil.py           # NACA 0012, Re = 50k..500k, alpha -8..12

On a desktop this just works.  On a headless machine XFoil needs an X display
for its plotting, so run it under a virtual one:  xvfb-run python3 run_xfoil.py
"""
import subprocess
from pathlib import Path
import openpyxl

AEROFOIL = "0012"                       # NACA 4-digit; or a .dat filename to LOAD
RES = [50_000, 100_000, 200_000, 500_000]
A_LO, A_HI, A_STEP = -8.0, 12.0, 0.5
OUT = Path("ETB2-aerofoil-polars.xlsx")


def run_one(Re, polfile):
    """Drive XFoil through one viscous alpha-sweep and save a .pol file."""
    cmds = f"""NACA {AEROFOIL}
PANE
OPER
VISC {Re}
ITER 200
PACC
{polfile}

ASEQ {A_LO} {A_HI} {A_STEP}
PACC

QUIT
"""
    subprocess.run(["xfoil"], input=cmds, text=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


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
                data[float(p[0])] = (float(p[1]), float(p[2]))
            except ValueError:
                pass
    return data


def main():
    alphas = [round(A_LO + i*A_STEP, 2)
              for i in range(int((A_HI-A_LO)/A_STEP)+1)]
    polars = {}
    for Re in RES:
        pol = Path(f"n{AEROFOIL}_Re{Re}.pol")
        run_one(Re, pol.name)
        polars[Re] = parse_pol(pol) if pol.exists() else {}

    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = f"NACA{AEROFOIL}"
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
