# Aerofoil ranking

Ranks Selig-format airfoils using Stage 1 followed by Stages B, C, D, E and F,
with independent scoring and geometry plotting stages.

## Required runtime files

Keep these files together in this folder:

- `rank_aerofoil.py` — the ranking program.
- `xfoil.exe` — the XFOIL executable (not needed for standalone Stage F).
- `coord_seligFmt.zip` — the airfoil coordinate archive; it was modified by
  adding a few more `.dat` files.

The program uses only the Python standard library; no packages need to be installed.

## Set up on Windows

Install Python 3.15.2 (the version used for the current development environment), then open this folder in VS Code and create a local environment:

```powershell
py -3.15 -m venv .venv
```

Run the tests (the `run_xfoil_lau` and `selig_circular` tests also need
`openpyxl` and NumPy):

```powershell
.\.venv\Scripts\python.exe -m unittest test_rank_aerofoil test_scorex test_compare_polars test_run_xfoil_lau test_selig_circular
```

On Windows, a few tests that pick the newest run folder can fail intermittently
when two folders get the same timestamp; rerun them if that happens.

Run Stage 1 followed by Stages B, C, D, E and F. Stage 1 defaults to Re=50,000 and keeps 50%
of profiles that produce an accepted polar with positive peak CL/CD. Stage B
tests the Stage 1 shortlist at Re=10,000 through 70,000, ranks by the highest
positive CL/CD from those runs, and keeps 50% by default. Stage C ranks the
Stage B shortlist by the sum of CL/CD across those seven Reynolds numbers,
evaluated at each airfoil's single Stage B best angle, and keeps 50% by default.
Stage D checks sensitivity at that Stage B optimum and keeps the best 50% of
passing airfoils. Stage E ranks the Stage D shortlist by maximum CL and keeps
the best 50% of passing airfoils. Stage F retains all airfoils that pass its
geometry checks:

```powershell
.\.venv\Scripts\python.exe rank_aerofoil.py
```

The default is `--stage all`; `--stage both` remains an alias for the same
Stage 1 → B → C → D → E → F workflow.

Use `--help` for the available options. `--stage1-re` and `--keep-pct` override
the Stage 1 defaults; `--stage-b-keep-pct`, `--stage-c-keep-pct`,
`--stage-d-keep-pct`, and `--stage-e-keep-pct` independently override the
later keep percentages.

Stage 1 orders its results by peak CL/CD at its configured Reynolds number.
Each later stage selects its survivors using that stage's own metric and keep
percentage, but writes both its CSV and shortlist in input-shortlist order.
Thus, combined runs preserve the Stage 1 order among surviving airfoils.
Stage-specific rank and metric columns still report each stage's own ranking,
and the CSVs include evaluated profiles that did not advance. Stage F is a
pass/fail filter and does not assign a performance rank.

Standalone stages preserve the order of the supplied or automatically selected
shortlist. Older or custom shortlists may not be in Stage 1 order. A ranking
tie continues to be resolved by ZIP member order, as before.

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

Stage F checks the Stage E shortlist in its existing order, without ranking or
applying a keep percentage. The default tip chord is 15.0 mm and the minimum
feature thickness is 0.4 mm; override these with `--tip-chord-mm` and
`--min-feature-mm`. Both must be finite and positive, and their ratio
`min_feature_mm / tip_chord_mm` must produce two representable stations
strictly between 0 and 1.

For each coordinate outline, Stage F reports whether its original minimum and
maximum x values were within 0.001 of 0 and 1, respectively. It shifts x by
the original minimum and divides both x and y by the x span; it does not rotate
the geometry or modify the source ZIP. Stage F also fails a shape as `BAD_CHORD`
when its chord (trailing-edge midpoint to farthest point, in original file units)
differs from 1 by more than 5%, which catches partial elements and wrongly scaled
files. It does not reject tilt alone.

At normalized x stations
`min_feature_mm / tip_chord_mm` and `1 - min_feature_mm / tip_chord_mm`, it
linearly interpolates the upper and lower intersections and compares their
difference, scaled by the tip chord, against the minimum thickness. Both must
be at least the minimum (allowing relative floating-point tolerance of
`1e-12` at equality). Malformed or interrupted outlines, missing or ambiguous
intersections, and missing ZIP members fail and are recorded with flags.
The CSV calls the first and second stations `leading` and `trailing`; those
positions reverse if the feature-to-chord ratio exceeds 0.5.

This is only a two-station printability heuristic, not a full manufacturing
check. X-extent normalization does not correct rotated geometry and may
misrepresent rotated or multi-element profiles.

```powershell
# Run only Stage B using the latest Stage 1 shortlist (or pass --shortlist).
.\.venv\Scripts\python.exe rank_aerofoil.py --stage B

# Run only Stage C using the latest completed Stage B shortlist.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage C --stage-c-keep-pct 50

# Run only Stage D using the latest completed Stage C shortlist.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage D --stage-d-keep-pct 50

# Run only Stage E using the latest completed Stage D shortlist.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage E --stage-e-keep-pct 50

# Run only Stage F using the latest completed Stage E shortlist.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage F --tip-chord-mm 15 --min-feature-mm 0.4

# Score the Stage E shortlist from the latest complete combined run.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage score

# Keep only scored airfoils that passed Stage F.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage score-f

# Plot geometries from the most recent complete score run.
.\.venv\Scripts\python.exe rank_aerofoil.py --stage plot
```

Scoring is separate from the combined run and needs neither XFOIL, the ZIP,
nor the cache. It reads the Stage E shortlist and the same run's Stage B, C,
D, E and F CSVs. It min-max normalizes each metric across valid Stage E candidates
and combines Stage B peak CL/CD (60%), Stage C fixed-angle CL/CD sum (20%),
Stage D worst percentage drop (10%, smaller is better), and Stage E maximum CL
(10%). A constant metric contributes zero, and ties retain Stage E shortlist order.
The ranked CSV includes the Stage F pass/fail status, flags, diagnostic and
measured thicknesses. Candidates flagged `BAD_CHORD` or `GEOMETRY_ERROR` by
Stage F are excluded before normalization, so they cannot affect other scores.
Other Stage F failures, such as thin features, do not affect the score or exclude
candidates; the score shortlist therefore includes both passing and failing
geometries and is not a list of profiles confirmed printable. `scorex` applies
the same exclusion.
Stage C's sum uses one fixed angle for each airfoil, not a separate peak at each
Reynolds number.

Candidates with missing, duplicated, invalid, or ineligible metric rows are
excluded with a warning naming the airfoil and reason. Stage C's documented
zero contribution for a missing angle remains a valid metric. Missing,
duplicate, or invalid Stage F results are reported as `unknown` with a warning;
the candidate remains in the ranking. The new run
contains `score_rankings.csv`, `score_shortlist.txt` in score order, and a
log identifying the source run and any exclusions. The most recent complete
combined run is selected by its Stage F shortlist's modification time.
`--stage score` does not accept `--shortlist` or `--limit`.

### Configurable cache-only scoring

`--stage scorex` independently ranks the latest complete combined run's Stage E
shortlist. For example:

```powershell
.\.venv\Scripts\python.exe rank_aerofoil.py --stage scorex --scorex-weights 60 20 10 10 --scorex-peak-re 20000 50000 --scorex-sum-re 10000 70000 --scorex-max-cl-re 20000 60000
```

The four percentages are for peak CL/CD, the fixed-angle CL/CD sum, sensitivity,
and maximum CL, respectively; they must total 100. A zero weight disables that
component. The peak range is still required if the sum or sensitivity is enabled,
because they use its best angle (and, for sensitivity, its best Re). The sum
and maximum CL ranges are required only when their components are enabled.
Use equal endpoints for a single Re. Ranges are inclusive and select only the
standard cached samples at 10,000, 20,000, ..., 70,000; no interpolation is
performed. Each range must contain at least one such sample.

Scores use the same min-max normalization, sensitivity direction, constant-value
handling and stable tie ordering as `--stage score`. Peak CL/CD and maximum CL
allow partial cached sweeps; missing fixed-angle points count as zero. Sensitivity
uses the optimum and its ±3° points, including a matching cached Stage D retry
if available; candidates without those points are excluded. Missing or rejected
polars and exclusions are warned about. No polars are computed or recomputed.
The ZIP, matching XFOIL executable (for its cache fingerprint), and SQLite cache
must be available. `--no-resume` and `--limit` are not supported for scorex.

Pass `--shortlist "path\to\shortlist.txt"` to override the default shortlist.
Stage F information always comes from the latest complete combined run. Shapes
it flags `BAD_CHORD` or `GEOMETRY_ERROR` are excluded before normalization;
other results do not affect scores, and absent or invalid results are reported
as unknown. Each scorex
run writes `scorex_rankings.csv`, `scorex_shortlist.txt`, and
`scorex_settings.json`, plus warnings in the run log. Existing `--stage score`
and `score-f` continue to use their existing inputs and outputs.

The optional `--stage score-f` filters the latest complete score run into
`score_f_rankings.csv` and `score_f_shortlist.txt` in a new run directory.
It retains original scores and ranks, including gaps, and logs the source.
Unknown or missing Stage F statuses are excluded with warnings. It does not
rerun any analysis or accept `--shortlist` or `--limit`.

The optional `--stage plot` writes `score_geometries.html` in a new run
directory. By default it uses the latest `--stage score` output. To plot a
specific scorex shortlist instead:

```powershell
.\.venv\Scripts\python.exe rank_aerofoil.py --stage plot --shortlist "runs\<scorex-run-id>\scorex_shortlist.txt"
```

The shortlist must be alongside that run's `scorex_rankings.csv` and
`scorex_settings.json`. Its order and membership determine what is listed;
missing or duplicate shortlist names are errors. The page identifies both
the shortlist and ranking with their SHA-256 digests.

Open the page locally to toggle scored airfoils on the same plot; the
options list scrolls independently, and only the first available geometry is
initially visible. The Stage F filter hides
non-passing and unknown results from both the list and the plot without
changing their individual selections. The page identifies the
exact score CSV and its SHA-256 digest, and shows each profile's score and
Stage F pass/fail status. Geometry is normalized as in Stage F and scaled by
the corresponding Stage F tip chord, in millimetres. It uses the geometry cache
when available and otherwise normalizes coordinates from the ZIP; no XFOIL
or internet connection is needed. The ZIP is required even for cached
geometries because its bytes identify cache entries. Existing runs did not
save source geometry hashes, so changes to the ZIP since screening cannot be
verified; use the original ZIP to reproduce the screened geometry.
Missing or invalid geometries remain listed but disabled, with warnings, and
cause a nonzero exit status. Airfoils without Stage F chord data remain disabled.
`--stage plot` does not accept `--limit`; `--no-resume` makes it normalize from
the ZIP without opening the geometry cache.

## Compare cached polars

Compare any newline-delimited shortlist of full ZIP member names:

```powershell
.\.venv\Scripts\python.exe compare_polars.py --shortlist "runs\<run-id>\stage_f_shortlist.txt"
```

Open the printed `polar_comparison.html` in a browser. Select airfoils and a
Reynolds number to compare CL/CD, CL and CD versus angle and CL versus CD.
The peak CL/CD and maximum CL graphs cover Re=10,000–70,000. The table shows
the sampled design point, maximum CL, angle coverage and flags. Curves do not
bridge missing points; limited coverage can hide the actual peak or stall.
The plots show sampled data, not interpolated values or structural conclusions.

The command never runs XFOIL: it reads standard polar cache entries matching
the current ZIP bytes, XFOIL binary and command protocol. The ZIP, solver
binary, SQLite cache, `rank_aerofoil.py`, and `compare_polars_template.html`
must be available. Missing or rejected polars and missing or ambiguous ZIP
members are listed in the page and run log; if none are usable, the command
returns a nonzero status. Geometry is not displayed; the embedded data retains
the ZIP member and geometry-cache key for future access.

## Run outputs and cache

Every invocation writes its outputs to a unique timestamped directory under
`runs/`. Standalone Stage B runs use the latest generated Stage 1 shortlist; pass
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
Standalone Stage F similarly uses the latest completed Stage E shortlist or an
explicit `--shortlist`; it does not run XFOIL. For standalone stages, `--limit`
limits ZIP entries before shortlist filtering.

The local `polar_cache.sqlite3` database reuses completed XFOIL polars across
runs and stages when the airfoil bytes, XFOIL executable, Reynolds number, and
command protocol match. Stage B's overlapping Re=50,000 polar can reuse Stage
1's cached run.

Failures are cached as well: nonconvergence, rejected (unphysical, empty or
malformed) polars, timeouts, XFOIL crashes, worker exceptions and coordinate
errors. Later runs report the same flags and log messages without recomputing.
A cached timeout stays in place even if you raise `--timeout`. Runs interrupted
with Ctrl+C are not recorded.

`--no-resume` ignores everything cached by earlier runs, recomputes, and
overwrites the matching entries with the new results or errors. Within that one
run, later stages still reuse what it has just computed. Entries it does not
recompute are left unchanged. Use it (with the stage you want to retry) after a
transient failure or when changing the timeout.

Stage C reuses the seven cached polars and runs those not yet cached; failures
or missing angles contribute zero and are logged.
Stage D first reuses the standard polar at the optimum Re. If any required
angle is missing, it runs an extended/retry polar, including angles beyond the
standard -8 to +12 degree sweep. Its distinct command protocol is cached
separately, without overwriting the standard polar. Nonconvergent points are
flagged and the airfoil fails Stage D.
Stage E reuses the seven standard polars from SQLite, computing entries
missing from the cache. Nonconvergent Re results are flagged and do not
disqualify an airfoil that has another positive CL result.
Stage F stores normalized geometry in a separate table of the same SQLite
database, keyed by the source bytes and normalization version; dimensions
can change without renormalizing.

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
Stage F writes `stage_f_results.csv`, `stage_f_checkpoint.jsonl`, and
`stage_f_shortlist.txt`. The results include every requested name, pass/fail
flags, original bounds, stations, and available thicknesses. The shortlist
contains only passing names, in Stage E order.

## Standalone XFOIL runner

`run_xfoil_lau.py` runs one airfoil through XFOIL and writes an Excel workbook
of CL and CD for the BEM spreadsheet. It is independent of the screening
pipeline.

Requirements: `openpyxl`, and `xfoil.exe` beside the script or on `PATH`.

Pass the `.dat` file on the command line. Any path works, including one with
spaces:

```powershell
.\.venv\Scripts\python.exe run_xfoil_lau.py path\to\airfoil.dat
```

Adjust `RES`, `A_LO`, `A_HI` and `A_STEP` in the script if needed. A file with
no title line is given one in a temporary copy; the original is not changed.
Chord length and shape validity are not checked.

It writes one `<file>.dat_Re<Re>.pol` per Reynolds number and
`ETB2-<file>.dat-polars.xlsx` to the current folder, with alpha down the rows,
the CL columns by Re and then the CD columns by Re. It stops if a `.pol` file
already exists, so move or rename old ones before rerunning. Each XFOIL run is
limited to 60 seconds. A nonconverged angle is left blank.

Its results may differ from the pipeline's: it sends a different XFOIL command
script (no `VPAR` settings), does not reject physically implausible polars and
does not use the cache.

## Circular-arc plates

`selig_circular.py` requires NumPy. Run it from the desired output directory:

```powershell
python.exe path\to\selig_circular.py
```

It writes 140 Selig-format files under `arc_plates`: target cambers from 0% to
12% in 2% increments, each combined with target thicknesses from 1% to 20% in
1% increments. These are proportions before the final unit-chord normalization,
so the resulting normalized values are slightly smaller. Existing files with
the same names are overwritten. The files are not automatically added to the
screening ZIP or evaluated for aerodynamic performance or printability.

## Generated files

The SQLite cache and all per-run outputs are local runtime data and are
excluded from Git. The cache may be deleted to reclaim space; a later run will
recompute the missing polars.
