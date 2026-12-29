# Aerofoil ranking

Ranks Selig-format airfoils by running XFOIL polars in two stages.

## Required runtime files

Keep these files together in this folder:

- `rank_aerofoil.py` — the ranking program.
- `xfoil.exe` — the XFOIL executable.
- `coord_seligFmt.zip` — the airfoil coordinate archive.

The program uses only the Python standard library; no packages need to be installed.

## Set up on Windows

Install Python 3.15.2 (the version used for the current development environment), then open this folder in VS Code and create a local environment:

```powershell
py -3.15 -m venv .venv
```

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m unittest test_rank_aerofoil.py
```

Run both ranking stages:

```powershell
.\.venv\Scripts\python.exe rank_aerofoil.py
```

Use `--help` for the available options. A fresh combined run creates its own
checkpoints and shortlist. A Stage 2-only run requires an existing
`stage1_shortlist.txt` or a path supplied with `--shortlist`.

## Generated files

Checkpoints, logs, rankings, and exported polar files are runtime outputs and
are excluded from Git. Keep the checkpoint files locally if you want a later
run to resume prior work. Use `--no-resume` to recalculate the selected stages.
