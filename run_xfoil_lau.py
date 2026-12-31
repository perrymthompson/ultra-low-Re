#!/usr/bin/env python3
"""Run XFoil for one airfoil and write the polar workbook for the BEM sheet.

Set AEROFOIL below, then run "python run_xfoil_lau.py" from the folder holding
the .dat file. Needs openpyxl and XFOIL reachable as "xfoil". See README.md.
"""
import subprocess
from pathlib import Path
import openpyxl

# Standalone helper, separate from rank_aerofoil.py: no cache, no validity checks.
# Its command script also differs (no VPAR block), so results are not guaranteed
# to match the pipeline. Edit AEROFOIL to choose the file.
AEROFOIL = "gemini-code-1798669496015.dat"
# Reynolds numbers, and the angle-of-attack range and step in degrees.
RES = [10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 90_000, 100_000, 110_000]
A_LO, A_HI, A_STEP = -8.0, 12.0, 0.5
OUT = Path(f"ETB2-{AEROFOIL}-polars.xlsx")


def run_one(Re, polfile):
    """Drive XFoil through one viscous alpha-sweep and save a .pol file."""
    # Step 1: stop early if the input is missing or a polar would be clobbered.
    if not Path(AEROFOIL).is_file():
        raise FileNotFoundError(f"Airfoil coordinate file not found: {AEROFOIL}")
    if Path(polfile).exists():
        raise FileExistsError(f"Polar file already exists; move or rename it first: {polfile}")
    # Step 2: the keystrokes typed into XFoil, one per line:
    #   LOAD + PANE        read the airfoil and redistribute its panels
    #   OPER, VISC, ITER   viscous mode at this Re, up to 200 iterations
    #   PACC, file, blank  start saving points to the .pol (no dump file)
    #   ASEQ 0 -> A_HI     sweep upwards from zero
    #   INIT               reset the boundary layer before the other half
    #   ASEQ 0 -> A_LO     sweep downwards from zero
    #   PACC, blank, QUIT  stop saving and exit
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
    # Step 3: run XFoil silently; a crash or more than 60 s raises an error.
    subprocess.run(["xfoil"], input=cmds, text=True,
                   stdout=subprocess.DEVNULL, check=True, timeout=60)


def parse_pol(path):
    """Return {alpha: (Cl, Cd)} from an XFoil .pol file (data after the dashed rule)."""
    data, started = {}, False
    for line in Path(path).read_text().splitlines():
        # The "------" rule under the column headings marks where data starts.
        if set(line.strip()) <= set("- ") and "-" in line:
            started = True
            continue
        if not started:
            continue
        # The first three columns are alpha, CL, CD.
        p = line.split()
        if len(p) >= 3:
            try:
                alpha = round(float(p[0]), 2)
                # alpha 0 appears in both sweeps; the first result is kept.
                data.setdefault(alpha, (float(p[1]), float(p[2])))
            except ValueError:
                pass
    return data


def main():
    # Step 1: list every angle that gets a spreadsheet row.
    alphas = [round(A_LO + i*A_STEP, 2)
              for i in range(int((A_HI-A_LO)/A_STEP)+1)]
    # Step 2: run and read one polar per Re. Any failure stops the script, so
    # no partial workbook is written.
    polars = {}
    for Re in RES:
        pol = Path(f"{AEROFOIL}_Re{Re}.pol")
        run_one(Re, pol.name)
        if not pol.is_file():
            raise RuntimeError(f"XFOIL produced no polar at Re={Re}")
        polars[Re] = parse_pol(pol)
        if not polars[Re]:
            raise RuntimeError(f"XFOIL produced no usable polar data at Re={Re}")

    # Step 3: build the sheet. Row 3 holds headings, data starts at row 4.
    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = f"{AEROFOIL}"
    ws["A3"] = "alpha (deg)"
    for j, Re in enumerate(RES):           # Cl block (B..), Cd block to the right
        ws.cell(3, 2+j, Re)
        ws.cell(3, 2+len(RES)+1+j, Re)
    # Fill in the values; angles XFoil did not converge are left blank.
    for i, a in enumerate(alphas):
        ws.cell(4+i, 1, a)
        for j, Re in enumerate(RES):
            cl_cd = polars[Re].get(a)
            if cl_cd:
                ws.cell(4+i, 2+j, round(cl_cd[0], 4))
                ws.cell(4+i, 2+len(RES)+1+j, round(cl_cd[1], 5))
    # Step 4: save (an existing workbook is overwritten).
    wb.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
