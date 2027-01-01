#!/usr/bin/env python3
"""Run XFoil for one airfoil and write the polar workbook for the BEM sheet.

Run "python run_xfoil_lau.py path\\to\\airfoil.dat". The .pol files and the
workbook are written to the current folder. Needs openpyxl, plus xfoil.exe
beside this script or on PATH. See README.md.
"""
import argparse
import codecs
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import openpyxl

# Standalone helper, separate from rank_aerofoil.py: no cache, no validity checks.
# Its command script also differs (no VPAR block), so results are not guaranteed
# to match the pipeline.
# Reynolds numbers, and the angle-of-attack range and step in degrees.
RES = [10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000, 90_000, 100_000, 110_000]
A_LO, A_HI, A_STEP = -8.0, 12.0, 0.5


def find_xfoil():
    """Return the full path of xfoil.exe beside this script, else from PATH."""
    local = Path(__file__).resolve().with_name("xfoil.exe")
    if local.is_file():
        return str(local)
    found = shutil.which("xfoil")
    if found is None:
        raise FileNotFoundError("xfoil.exe not found beside the script or on PATH")
    # Must be absolute because XFoil is started from a temporary folder.
    return str(Path(found).resolve())


def xfoil_input(data):
    """Return the .dat bytes, adding a title line if the file has none.

    Without a title XFoil stops to ask for a name, which would swallow the
    next command.
    """
    data = data.removeprefix(codecs.BOM_UTF8)
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        fields = line.split()
        if not fields or fields[0].startswith(b"#"):
            continue
        # Two numbers on the first real line means it is already a coordinate.
        try:
            if len(fields) != 2:
                return data
            float(fields[0]), float(fields[1])
        except ValueError:
            return data
        return b"airfoil\n" + b"".join(lines[index:])
    return data


def run_one(dat, Re, polfile):
    """Drive XFoil through one viscous alpha-sweep and save a .pol file."""
    # Step 1: stop early if the input is missing or a polar would be clobbered.
    if not Path(dat).is_file():
        raise FileNotFoundError(f"Airfoil coordinate file not found: {dat}")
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
    cmds = f"""LOAD foil.dat
PANE
OPER
VISC {Re}
ITER 200
PACC
polar.pol

ASEQ 0 {A_HI} {A_STEP}
INIT
ASEQ 0 {A_LO} {-A_STEP}
PACC

QUIT
"""
    # Step 3: work on copies with short fixed names, so long paths or spaces
    # cannot confuse XFoil. A crash or more than 60 s raises an error.
    with tempfile.TemporaryDirectory(prefix="xfoil_lau_") as tmp:
        work = Path(tmp)
        (work / "foil.dat").write_bytes(xfoil_input(Path(dat).read_bytes()))
        subprocess.run([find_xfoil()], input=cmds, text=True, cwd=work,
                       stdout=subprocess.DEVNULL, check=True, timeout=60)
        # Step 4: copy the polar out under its real name.
        if (work / "polar.pol").is_file():
            shutil.copyfile(work / "polar.pol", polfile)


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


def main(argv=None):
    # Step 0: read the airfoil path from the command line. Outputs are named
    # after the file and written to the current folder.
    parser = argparse.ArgumentParser(description="Write XFoil polars and a workbook for one airfoil.")
    parser.add_argument("dat", type=Path, help="airfoil coordinate (.dat) file")
    dat = parser.parse_args(argv).dat
    if not dat.is_file():
        parser.error(f"airfoil coordinate file not found: {dat}")
    out = Path(f"ETB2-{dat.name}-polars.xlsx")

    # Step 1: list every angle that gets a spreadsheet row.
    alphas = [round(A_LO + i*A_STEP, 2)
              for i in range(int((A_HI-A_LO)/A_STEP)+1)]
    # Step 2: run and read one polar per Re. Any failure stops the script, so
    # no partial workbook is written.
    polars = {}
    for Re in RES:
        pol = Path(f"{dat.name}_Re{Re}.pol")
        run_one(dat, Re, pol)
        if not pol.is_file():
            raise RuntimeError(f"XFOIL produced no polar at Re={Re}")
        polars[Re] = parse_pol(pol)
        if not polars[Re]:
            raise RuntimeError(f"XFOIL produced no usable polar data at Re={Re}")

    # Step 3: build the sheet. Row 3 holds headings, data starts at row 4.
    wb = openpyxl.Workbook()
    # Excel sheet names allow at most 31 characters and none of [ ] : * ? / \
    ws = wb.active; ws.title = re.sub(r"[\[\]:*?/\\]", "_", dat.name)[:31]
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
    wb.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
