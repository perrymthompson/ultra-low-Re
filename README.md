# Aerofoil ranking

Ranks Selig-format airfoils by running XFOIL polars in two stages.

## Required runtime files

Keep these files together in this folder:

- `rank_aerofoil.py` — the ranking program.
- `xfoil.exe` — the XFOIL executable.
- `coord_seligFmt.zip` — the airfoil coordinate archive; it was modified by
  adding a few more `.dat` files.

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

Run both ranking stages. Stage 1 defaults to Re=50,000 and keeps 100% of
profiles that produce an accepted polar with positive peak CL/CD:

```powershell
.\.venv\Scripts\python.exe rank_aerofoil.py
```

Use `--help` for the available options. `--stage1-re` and `--keep-pct` override
the Stage 1 defaults.

## Run outputs and cache

Every invocation writes its logs, checkpoints, rankings, shortlist, and polar
exports to a unique timestamped directory under `runs/`. A Stage 2-only run
uses the latest generated Stage 1 shortlist; pass `--shortlist <path>` to
select a different one.

The local `polar_cache.sqlite3` database reuses completed XFOIL polars across
runs and stages when the airfoil bytes, XFOIL executable, Reynolds number, and
command protocol match. Timeouts and process crashes are retried rather than
cached. Use `--no-resume` to bypass the cache and run XFOIL again.

## Generated files

The SQLite cache and all per-run outputs are local runtime data and are
excluded from Git. The cache may be deleted to reclaim space; a later run will
recompute the missing polars.
