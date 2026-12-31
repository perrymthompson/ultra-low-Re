# HOW TO RUN (PowerShell, from this folder)
#   .\.venv\Scripts\python.exe compare_polars.py --shortlist runs\<run>\score_f_shortlist.txt
#
# --shortlist is required (there is no default). Any shortlist from a stage,
# score, score-f or scorex run works: one .dat name per line.
#
# WHAT IT NEEDS
#   - coord_seligFmt.zip, xfoil.exe and the polar cache filled by
#     rank_aerofoil.py. XFOIL is never run: a polar that is not cached (at
#     10k to 70k) is reported as missing. xfoil.exe must be the same one that
#     filled the cache.
#
# WHAT YOU GET
#   - a new folder under runs\ containing polar_comparison.html (open it in a
#     browser) and a log of any missing or failed polars.
#   - exit code 1 if there is an error or no airfoil has a cached polar.
"""Compare cached standard XFOIL polars for a user-supplied shortlist."""

import argparse
import hashlib
import json
import math
import sqlite3
import sys
import zipfile
from pathlib import Path

import rank_aerofoil as rank


def load_comparison(shortlist_path, archive_path, cache):
    """Return shortlist-ordered cached polars and explicit per-Re failures."""
    # STEP 1: read which airfoils to compare.
    names = rank.read_ordered_shortlist(shortlist_path)
    if not names:
        raise ValueError("shortlist is empty: {}".format(shortlist_path))
    with zipfile.ZipFile(archive_path) as archive:
        # STEP 2: index the ZIP by name. Lists keep duplicate names visible.
        members = {}
        for info in archive.infolist():
            if not info.is_dir():
                members.setdefault(info.filename, []).append(info)
        foils = []
        # STEP 3: build one entry per airfoil. Every name yields an entry, even
        # on failure, so the page can say why.
        for name in names:
            # polars: results per Re; problems: reason per Re with no result.
            foil = {"name": name, "polars": {}, "problems": {}, "geometry": None}
            entries = members.get(name, [])
            # Missing or duplicated in the ZIP: mark every Re with the reason.
            if len(entries) != 1:
                reason = "ZIP has {} matching members".format(len(entries))
                foil["problems"] = {str(re): reason for re in rank.STAGE_B_RE_VALUES}
                foils.append(foil)
                continue
            try:
                data = archive.read(entries[0])
            except (OSError, zipfile.BadZipFile) as exc:
                foil["problems"] = {str(re): "ZIP read failed: {}".format(exc) for re in rank.STAGE_B_RE_VALUES}
                foils.append(foil)
                continue
            # Only an identifier for the shape is stored; it is not drawn.
            foil["geometry"] = {
                "zip_member": name,
                "cache_key": rank.GeometryCache._cache_key(data),
            }
            # STEP 4: fetch the cached polar for each Re (never run XFOIL).
            for reynolds in rank.STAGE_B_RE_VALUES:
                result = cache.get(data, reynolds)
                key = str(reynolds)  # JSON object keys must be text
                if result is None:
                    foil["problems"][key] = "not in cache"
                    continue
                records, flags, diagnostic = result
                # A cached failure has flags/diagnostic but no records.
                if not records:
                    foil["problems"][key] = "no accepted polar: {}".format(
                        "; ".join(flags) or diagnostic or "empty result"
                    )
                    continue
                # Rows are (alpha, CL, CD); order them by angle for plotting.
                ordered = sorted(records.values(), key=lambda row: row[0])
                # Bad numbers stop the whole report rather than being plotted.
                if any(not all(math.isfinite(value) for value in row) or row[2] <= 0 for row in ordered):
                    raise ValueError("invalid cached polar for {} at Re={}".format(name, reynolds))
                # STEP 5: the row with the highest CL/CD, used in the table.
                peak = max(ordered, key=lambda row: row[1] / row[2])
                foil["polars"][key] = {
                    "points": ordered,
                    "peak_ratio": peak[1] / peak[2],
                    "peak_alpha": peak[0],
                    "peak_cl": peak[1],
                    "max_cl": max(row[1] for row in ordered),
                    "flags": flags,
                }
            foils.append(foil)
    return foils


def create_comparison(shortlist_path, output_dir, script_dir=rank.SCRIPT_DIR):
    """Write a self-contained HTML comparison without running XFOIL."""
    # STEP 1: locate the inputs. xfoil.exe is not run, but its contents are
    # part of the cache key, so it must be the same binary.
    archive_path = script_dir / rank.ZIP_NAME
    cache_path = script_dir / rank.CACHE_DB_NAME
    xfoil_path = rank.resolve_xfoil(script_dir)
    if not cache_path.is_file():
        raise FileNotFoundError("polar cache not found: {}".format(cache_path))
    if xfoil_path is None:
        raise FileNotFoundError("xfoil.exe not found; the solver binary is needed to identify matching cache entries")
    # STEP 2: collect the polars from the cache.
    with rank.PolarCache(cache_path, xfoil_path) as cache:
        foils = load_comparison(shortlist_path, archive_path, cache)

    # STEP 3: log anything that is missing.
    for foil in foils:
        if foil["problems"]:
            issues = "; ".join("Re={}: {}".format(re, reason) for re, reason in foil["problems"].items())
            rank.report_issue(output_dir, "WARN: {}: {}".format(foil["name"], issues))
    # STEP 4: bundle everything the web page needs.
    data = {
        "shortlist": str(shortlist_path.resolve()),
        "shortlist_sha256": hashlib.sha256(shortlist_path.read_bytes()).hexdigest(),
        "archive": str(archive_path.resolve()),
        "reynolds": rank.STAGE_B_RE_VALUES,
        "foils": foils,
    }
    # STEP 5: paste the data into the HTML template, giving one stand-alone file.
    template = Path(__file__).with_name("compare_polars_template.html").read_text(encoding="utf-8")
    # The data is embedded in the page's script block; escaping "<" stops any
    # name from closing that block early.
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    output = output_dir / "polar_comparison.html"
    output.write_text(template.replace("__COMPARISON_DATA__", payload), encoding="utf-8")
    # STEP 6: report. Success means at least one airfoil has something to plot.
    rank.append_log_message(output_dir, "Comparison shortlist: {}".format(shortlist_path.resolve()))
    available = sum(bool(foil["polars"]) for foil in foils)
    print("[Compare] {} of {} airfoils have cached polars | {}".format(available, len(foils), output), flush=True)
    if not available:
        rank.report_issue(output_dir, "ERROR: no usable cached polars found for this shortlist")
    return available > 0


def main():
    # Read --shortlist, make a new runs/ folder, build the page, and turn any
    # expected error into a message plus exit code 1.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shortlist", type=Path, required=True, help="Path to a newline-delimited stage shortlist")
    args = parser.parse_args()
    output_dir = None
    try:
        output_dir = rank.create_run_output_dir(rank.SCRIPT_DIR)
        return 0 if create_comparison(args.shortlist, output_dir) else 1
    except (OSError, ValueError, UnicodeError, sqlite3.Error, zipfile.BadZipFile) as exc:
        if output_dir is None:
            print("ERROR: {}".format(exc), file=sys.stderr)
        else:
            rank.report_issue(output_dir, "ERROR: {}".format(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
