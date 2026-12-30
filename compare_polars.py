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
    names = rank.read_ordered_shortlist(shortlist_path)
    if not names:
        raise ValueError("shortlist is empty: {}".format(shortlist_path))
    with zipfile.ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            if not info.is_dir():
                members.setdefault(info.filename, []).append(info)
        foils = []
        for name in names:
            foil = {"name": name, "polars": {}, "problems": {}, "geometry": None}
            entries = members.get(name, [])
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
            foil["geometry"] = {
                "zip_member": name,
                "cache_key": rank.GeometryCache._cache_key(data),
            }
            for reynolds in rank.STAGE_B_RE_VALUES:
                result = cache.get(data, reynolds)
                key = str(reynolds)
                if result is None:
                    foil["problems"][key] = "not in cache"
                    continue
                records, flags, diagnostic = result
                if not records:
                    foil["problems"][key] = "no accepted polar: {}".format(
                        "; ".join(flags) or diagnostic or "empty result"
                    )
                    continue
                ordered = sorted(records.values(), key=lambda row: row[0])
                if any(not all(math.isfinite(value) for value in row) or row[2] <= 0 for row in ordered):
                    raise ValueError("invalid cached polar for {} at Re={}".format(name, reynolds))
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
    archive_path = script_dir / rank.ZIP_NAME
    cache_path = script_dir / rank.CACHE_DB_NAME
    xfoil_path = rank.resolve_xfoil(script_dir)
    if not cache_path.is_file():
        raise FileNotFoundError("polar cache not found: {}".format(cache_path))
    if xfoil_path is None:
        raise FileNotFoundError("xfoil.exe not found; the solver binary is needed to identify matching cache entries")
    with rank.PolarCache(cache_path, xfoil_path) as cache:
        foils = load_comparison(shortlist_path, archive_path, cache)

    for foil in foils:
        if foil["problems"]:
            issues = "; ".join("Re={}: {}".format(re, reason) for re, reason in foil["problems"].items())
            rank.report_issue(output_dir, "WARN: {}: {}".format(foil["name"], issues))
    data = {
        "shortlist": str(shortlist_path.resolve()),
        "shortlist_sha256": hashlib.sha256(shortlist_path.read_bytes()).hexdigest(),
        "archive": str(archive_path.resolve()),
        "reynolds": rank.STAGE_B_RE_VALUES,
        "foils": foils,
    }
    template = Path(__file__).with_name("compare_polars_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    output = output_dir / "polar_comparison.html"
    output.write_text(template.replace("__COMPARISON_DATA__", payload), encoding="utf-8")
    rank.append_log_message(output_dir, "Comparison shortlist: {}".format(shortlist_path.resolve()))
    available = sum(bool(foil["polars"]) for foil in foils)
    print("[Compare] {} of {} airfoils have cached polars | {}".format(available, len(foils), output), flush=True)
    if not available:
        rank.report_issue(output_dir, "ERROR: no usable cached polars found for this shortlist")
    return available > 0


def main():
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
