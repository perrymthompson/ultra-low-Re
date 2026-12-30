# Aerofoil ranking

Ranks Selig-format airfoils using Stage 1 followed by Stages B, C, D and E.
The earlier Stage 2 ranking/export workflow remains available explicitly.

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

Run Stage 1 followed by Stages B, C, D and E. Stage 1 defaults to Re=50,000 and keeps 100%
of profiles that produce an accepted polar with positive peak CL/CD. Stage B
tests the Stage 1 shortlist at Re=10,000 through 70,000, ranks by the highest
positive CL/CD from those runs, and keeps 50% by default. Stage C ranks the
Stage B shortlist by the sum of CL/CD across those seven Reynolds numbers,
evaluated at each airfoil's single Stage B best angle, and keeps 50% by default.
Stage D checks sensitivity at that Stage B optimum and keeps the best 50% of
passing airfoils. Stage E ranks the Stage D shortlist by maximum CL and keeps
the best 50% of passing airfoils:

```powershell
.\.venv\Scripts\python.exe rank_aerofoil.py
```

The default is `--stage all`; `--stage both` remains an alias for the same
Stage 1 → B → C → D → E workflow.

Use `--help` for the available options. `--stage1-re` and `--keep-pct` override
the Stage 1 defaults; `--stage-b-keep-pct`, `--stage-c-keep-pct`,
`--stage-d-keep-pct`, and `--stage-e-keep-pct` independently override the
later keep percentages.

Stage B allows partial sweeps: a foil is eligible if at least one of the seven
Re runs has an accepted polar and positive CL/CD. Failed or non-positive Re
values are still recorded in the Stage B results.

Stage C uses the same angle for all seven Re values of an airfoil. It uses
the exact angle in each polar without interpolation; a missing or nonconverged
point contributes zero and is flagged. A converged negative CL/CD contributes
its actual negative value. The keep percentage applies to the Stage B shortlist,
with the count rounded up.

Stage D measures CL/CD at the Stage B optimum and at its angle +/-3 degrees,
all at the Stage B optimum Reynolds number. It ranks passing airfoils by the
smaller worst percentage drop from the Stage B peak:
`max((peak - minus3) / peak, (peak - plus3) / peak) * 100`.
Negative converged CL/CD values retain their actual values, so a drop can
exceed 100%. The default shortlist keeps the best 50% of passing airfoils,
rounded up. An airfoil fails if any of the three points is still missing after
the retry, or if its recomputed optimum point is non-positive.

Stage E finds each airfoil's maximum CL across all accepted angles at
Re=10,000, 20,000, ..., 70,000. It records the maximum, Reynolds number and
angle, plus per-Re maxima and flags. Partial sweeps pass if at least one Re
has a positive maximum CL. The selected count is the top 50% of passing
airfoils, rounded up.

```powershell
# Run only Stage B using the latest Stage 1 shortlist (or pass --shortlist).
.\.venv\Scripts\python.exe rank_aerofoil.py --stage B

# Run only Stage C using the latest completed Stage B shortlist.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage C --stage-c-keep-pct 50

# Run only Stage D using the latest completed Stage C shortlist.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage D --stage-d-keep-pct 50

# Run only Stage E using the latest completed Stage D shortlist.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage E --stage-e-keep-pct 50

# Run the legacy Stage 2 ranking and polar exports explicitly.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage 2
```

## Run outputs and cache

Every invocation writes its logs, checkpoints, rankings, shortlist, and polar
exports to a unique timestamped directory under `runs/`. Standalone Stage B
and Stage 2 runs use the latest generated Stage 1 shortlist; pass
`--shortlist <path>` to select a different one. Standalone Stage C uses the
latest completed Stage B shortlist, or a path passed to `--shortlist`. The
corresponding `stage_b_checkpoint.jsonl` must be beside that shortlist because
it supplies each airfoil's best angle. `--stage all` passes each newly
generated shortlist to the next stage.
Standalone Stage D uses the latest completed Stage C shortlist, or a path
passed to `--shortlist`, and reads the Stage C checkpoint beside it. New Stage C
checkpoints preserve the Stage B peak and Reynolds number. For older Stage C
outputs, Stage D can use a Stage B checkpoint in the same folder; otherwise,
rerun Stage C with the appropriate Stage B shortlist to preserve that metadata.
Standalone Stage E uses the latest completed Stage D shortlist, or a path
passed to `--shortlist`.

The local `polar_cache.sqlite3` database reuses completed XFOIL polars across
runs and stages when the airfoil bytes, XFOIL executable, Reynolds number, and
command protocol match. Timeouts and process crashes are retried rather than
cached. Stage B's overlapping Re=50,000 polar can reuse Stage 1's cached run.
Stage C reuses the seven cached polars and reruns missing entries; failures or
missing angles contribute zero and are logged. Use `--no-resume` to bypass
the cache and run XFOIL again, including in Stage C.
Stage D first reuses the standard polar at the optimum Re. If any required
angle is missing, it runs an extended/retry polar, including angles beyond the
standard -8 to +12 degree sweep. Its distinct command protocol is cached
separately, without overwriting the standard polar. Timeouts and crashes are
not cached; nonconvergent points are flagged and the airfoil fails Stage D.
Stage E reuses the seven standard polars from SQLite, recomputing entries
missing from the cache. Nonconvergent Re results are flagged and do not
disqualify an airfoil that has another positive CL result. `--no-resume`
also bypasses the cache for Stage E.

Stage B writes `stage_b_prefilter.csv`, `stage_b_checkpoint.jsonl`, and
`stage_b_shortlist.txt` in the current run directory. SQLite stores the
individual polar results; the CSV/checkpoint store the derived per-Re and
best-overall metrics.
Stage C writes `stage_c_prefilter.csv`, `stage_c_checkpoint.jsonl`, and
`stage_c_shortlist.txt`; its per-Re values and sum are derived from the cached
or newly computed polars.
Stage D writes `stage_d_prefilter.csv`, `stage_d_checkpoint.jsonl`, and
`stage_d_shortlist.txt`. The ranking includes passing and failed airfoils;
only passing airfoils can enter the shortlist.
Stage E writes `stage_e_prefilter.csv`, `stage_e_checkpoint.jsonl`, and
`stage_e_shortlist.txt`; its per-Re and overall maxima are derived from the
cached or newly computed standard polars.

## Generated files

The SQLite cache and all per-run outputs are local runtime data and are
excluded from Git. The cache may be deleted to reclaim space; a later run will
recompute the missing polars.
