"""Re-rank airfoils from cached polars with your own weights and Re ranges.

Run through rank_aerofoil.py (never runs XFOIL); see README.md for details:

    python rank_aerofoil.py --stage scorex --scorex-weights 60 20 10 10 `
        --scorex-peak-re 20000 50000 --scorex-sum-re 10000 70000 `
        --scorex-max-cl-re 20000 60000

The flow is: run() loops over the shortlist, calculate_metrics() measures each
airfoil, then run() normalizes, weights, sorts and writes the results.
"""

import csv
import json
import math
import zipfile
from pathlib import Path

import rank_aerofoil as rank


def selected_re(bounds):
    """Return the standard Re samples inside the inclusive (min, max) bounds."""
    # Only the cached 10k, 20k ... 70k samples exist; nothing is interpolated.
    # Giving equal bounds selects a single Re.
    return tuple(re for re in rank.STAGE_B_RE_VALUES if bounds and bounds[0] <= re <= bounds[1])


def calculate_metrics(data, cache, weights, peak_res, sum_res, max_cl_res):
    """Return enabled metrics, their operating points, and cache warnings."""
    warnings = []
    polars = {}
    # STEP 1: load polars. "|" merges the three Re lists so that each needed
    # Re is loaded once. A polar maps angle -> (alpha, CL, CD). Unusable ones
    # are warned about and left out of `polars`.
    for re in sorted(set(peak_res) | set(sum_res) | set(max_cl_res)):
        # `data` (the .dat bytes) identifies the airfoil in the cache.
        cached = cache.get(data, re)
        if cached is None:
            # Never computed; scorex will not run XFOIL to fill the gap.
            warnings.append("Re={}: not in cache".format(re))
            continue
        records, flags, diagnostic = cached
        # Cached failures and caveats are passed on as warnings.
        if flags or diagnostic:
            warnings.append("Re={}: {}".format(re, "; ".join(flags) or diagnostic))
        if not records:
            warnings.append("Re={}: no accepted polar".format(re))
            continue
        # Reject the whole polar if any number is NaN/infinite or any CD (row[2])
        # is not positive, because CL/CD would be meaningless.
        if any(not all(math.isfinite(value) for value in (key, *row)) or row[2] <= 0
               for key, row in records.items()):
            warnings.append("Re={}: invalid cached polar".format(re))
            continue
        polars[re] = records

    # Slots follow the weight order: peak, sum, sensitivity, max CL.
    metrics = [None, None, None, None]
    details = {}
    # STEP 2: find the peak operating point (highest CL/CD over the peak Re
    # range). The sum and sensitivity are both measured at its angle, so it is
    # needed whenever any of the first three weights is non-zero.
    if any(weights[:3]):
        best = None  # (CL/CD, Re, alpha)
        for re in peak_res:
            for key, (alpha, cl, cd) in sorted(polars.get(re, {}).items()):
                ratio = cl / cd
                # Strictly greater: on a tie the lower Re / angle is kept.
                if ratio > 0 and (best is None or ratio > best[0]):
                    best = (ratio, re, alpha)
        if best is None:
            return None, details, warnings + ["no positive peak CL/CD in the selected range"]
        peak, best_re, alpha = best
        details.update(best_re=best_re, best_alpha=alpha, best_cl_cd=peak)
        # Metric 1: the peak CL/CD itself.
        if weights[0]:
            metrics[0] = peak
        # Metric 2: CL/CD at that same angle, added up over the sum Re range.
        # A missing point counts as zero, which penalizes the airfoil.
        if weights[1]:
            ratios = []
            for re in sum_res:
                ratio = rank.lookup_cl_cd(polars[re], alpha) if re in polars else None
                if ratio is None:
                    warnings.append("Re={}: missing fixed-angle point {}; counted as zero".format(re, alpha))
                    ratio = 0.0
                ratios.append(ratio)
            metrics[1] = math.fsum(ratios)
        # Metric 3: sensitivity, i.e. how much CL/CD is lost if the angle is off
        # by 3 degrees either way, at the peak's Re.
        if weights[2]:
            records = polars[best_re]
            angles = (alpha, alpha - 3.0, alpha + 3.0)
            values = [rank.lookup_cl_cd(records, angle) for angle in angles]
            # Fall back to the Stage D retry polar, if that run cached one.
            if any(value is None for value in values):
                extended = cache.get(data, best_re, rank.build_stage_d_commands(best_re, alpha))
                if extended is not None:
                    records, flags, diagnostic = extended
                    if flags or diagnostic:
                        warnings.append("extended Re={}: {}".format(best_re, "; ".join(flags) or diagnostic))
                    if records:
                        # Only fill the gaps; standard values are kept.
                        for index, angle in enumerate(angles):
                            if values[index] is None:
                                values[index] = rank.lookup_cl_cd(records, angle)
            # Without all three points the airfoil cannot be scored at all.
            if any(value is None or not math.isfinite(value) for value in values) or values[0] <= 0:
                return None, details, warnings + ["missing or invalid sensitivity points at Re={}".format(best_re)]
            # Percentage lost on each side; the metric is the worse of the two.
            minus_drop = (peak - values[1]) / peak * 100.0
            plus_drop = (peak - values[2]) / peak * 100.0
            metrics[2] = max(minus_drop, plus_drop)
            details.update(cl_cd_minus3=values[1], cl_cd_plus3=values[2],
                           drop_minus3_pct=minus_drop, drop_plus3_pct=plus_drop)
    # Metric 4: highest lift coefficient anywhere in the max-CL Re range.
    if weights[3]:
        best_cl = None  # (CL, Re, alpha)
        for re in max_cl_res:
            for key, (alpha, cl, cd) in sorted(polars.get(re, {}).items()):
                if cl > 0 and (best_cl is None or cl > best_cl[0]):
                    best_cl = (cl, re, alpha)
        if best_cl is None:
            return None, details, warnings + ["no positive maximum CL in the selected range"]
        metrics[3] = best_cl[0]
        details.update(max_cl_re=best_cl[1], max_cl_alpha=best_cl[2])
    # STEP 3: final sanity check. Disabled metrics stay None.
    if any(value is not None and not math.isfinite(value) for value in metrics):
        return None, details, warnings + ["non-finite scoring metric"]
    return metrics, details, warnings


def run(source_dir, shortlist_path, archive_path, output_dir, cache, args):
    """Score the shortlist and write results; return False if nothing qualified."""
    # STEP 1: read which airfoils to score, in shortlist order.
    names = rank.read_ordered_shortlist(shortlist_path)
    if not names:
        raise ValueError("scorex shortlist is empty: {}".format(shortlist_path))
    # STEP 2: turn the command-line ranges into Re lists. A disabled metric
    # needs none; the peak range also serves the sum and sensitivity.
    weights = args.scorex_weights
    peak_res = selected_re(args.scorex_peak_re) if any(weights[:3]) else ()
    sum_res = selected_re(args.scorex_sum_re) if weights[1] else ()
    max_cl_res = selected_re(args.scorex_max_cl_re) if weights[3] else ()
    # STEP 3: record the settings first, so every output folder says how it was made.
    settings = {
        "source_run": str(source_dir.resolve()), "shortlist": str(shortlist_path.resolve()),
        "weights_percent": weights, "peak_re_range": args.scorex_peak_re,
        "sum_re_range": args.scorex_sum_re, "max_cl_re_range": args.scorex_max_cl_re,
        "peak_re_values": peak_res, "sum_re_values": sum_res, "max_cl_re_values": max_cl_res,
    }
    (output_dir / "scorex_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    rank.append_log_message(output_dir, "Scorex settings: {}".format(json.dumps(settings)))

    # STEP 4: load Stage F geometry results, grouped by airfoil name. A list
    # per name lets duplicate rows be detected later.
    f_rows = {}
    with (source_dir / rank.STAGE_F_RESULTS_NAME).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            f_rows.setdefault(row.get("dat_filename"), []).append(row)

    # STEP 5: measure every airfoil; survivors go into `candidates`.
    candidates = []
    with zipfile.ZipFile(archive_path) as archive:
        # Index the ZIP by name, again keeping duplicates visible.
        members = {}
        for info in archive.infolist():
            if not info.is_dir():
                members.setdefault(info.filename, []).append(info)
        for name in names:
            # Broken shapes (BAD_CHORD / GEOMETRY_ERROR) are dropped here, before
            # normalization, so they cannot distort other airfoils' scores.
            # Other Stage F failures (e.g. too thin) are only reported.
            broken = rank.broken_geometry_flags(f_rows.get(name, []))
            if broken:
                rank.report_issue(output_dir, "WARN: scorex excluded {}: Stage F {}".format(name, broken))
                continue
            # The name must match exactly one file in the ZIP.
            entries = members.get(name, [])
            if len(entries) != 1:
                rank.report_issue(output_dir, "WARN: scorex excluded {}: ZIP has {} matching members".format(name, len(entries)))
                continue
            data = archive.read(entries[0])
            metrics, details, warnings = calculate_metrics(data, cache, weights, peak_res, sum_res, max_cl_res)
            for warning in warnings:
                rank.report_issue(output_dir, "WARN: scorex {}: {}".format(name, warning))
            if metrics is None:
                rank.report_issue(output_dir, "WARN: scorex excluded {}: required metric unavailable".format(name))
                continue
            candidates.append((name, metrics, details))

    if not candidates:
        rank.report_issue(output_dir, "ERROR: scorex found no eligible candidates")
        return False
    # STEP 6: min and max of each metric over the surviving candidates. Scores
    # are therefore relative to this particular set of airfoils.
    bounds = []
    for index, weight in enumerate(weights):
        values = [metrics[index] for _, metrics, _ in candidates] if weight else []
        low, high = (min(values), max(values)) if values else (0.0, 0.0)
        if not math.isfinite(high - low):
            raise ValueError("scorex metric range too large to normalize")
        bounds.append((low, high))
    # STEP 7: rescale each metric to 0..1 (1 = best in the set) and take the
    # weighted average.
    ranked = []
    for name, metrics, details in candidates:
        normalized = []
        for index, (value, weight) in enumerate(zip(metrics, weights)):
            low, high = bounds[index]
            if not weight:
                normalized.append(None)
            elif high - low <= 1e-15:
                # Everyone is equal on this metric; it cannot separate them.
                normalized.append(0.0)
            else:
                # Index 2 (sensitivity) is inverted: a smaller drop is better.
                normalized.append((high - value) / (high - low) if index == 2 else (value - low) / (high - low))
        # Weights are percentages, so the total lies between 0 and 1.
        total = sum(weight * (value if value is not None else 0.0) / 100 for weight, value in zip(weights, normalized))
        ranked.append((name, metrics, details, normalized, total))
    # STEP 8: best first. Python's sort is stable, so ties keep shortlist order.
    ranked.sort(key=lambda item: item[4], reverse=True)

    # STEP 9: write the ranking CSV, one row per airfoil.
    columns = ("rank", "airfoil_name", "dat_filename", "total_score", "best_cl_cd", "best_re", "best_alpha",
               "sum_cl_cd", "worst_drop_pct", "cl_cd_minus3", "cl_cd_plus3", "drop_minus3_pct",
               "drop_plus3_pct", "max_cl", "max_cl_re", "max_cl_alpha", "norm_best_cl_cd",
               "norm_sum_cl_cd", "norm_sensitivity", "norm_max_cl", "stage_f_passed", "stage_f_flags",
               "stage_f_diagnostic", "stage_f_leading_thickness_mm", "stage_f_trailing_thickness_mm")
    with (output_dir / "scorex_rankings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index, (name, metrics, details, normalized, total) in enumerate(ranked, 1):
            # Attach the Stage F result; anything odd is reported as "unknown".
            rows = f_rows.get(name, [])
            if len(rows) != 1 or rows[0].get("passed") not in ("True", "False"):
                reason = "Stage F result missing, duplicated, or invalid in {}".format(source_dir)
                rank.report_issue(output_dir, "WARN: scorex {}: {}".format(name, reason))
                f = {"passed": "unknown", "diagnostic": reason}
            else:
                f = rows[0]
            row = {
                "rank": index, "airfoil_name": Path(name).stem, "dat_filename": name, "total_score": total,
                "sum_cl_cd": metrics[1], "worst_drop_pct": metrics[2], "max_cl": metrics[3],
                "norm_best_cl_cd": normalized[0], "norm_sum_cl_cd": normalized[1],
                "norm_sensitivity": normalized[2], "norm_max_cl": normalized[3],
                "stage_f_passed": f.get("passed", ""), "stage_f_flags": f.get("flags", ""),
                "stage_f_diagnostic": f.get("diagnostic", ""),
                "stage_f_leading_thickness_mm": f.get("leading_thickness_mm", ""),
                "stage_f_trailing_thickness_mm": f.get("trailing_thickness_mm", ""),
            }
            # Add the operating points (best Re, angle, drops ...) to the row.
            row.update(details)
            writer.writerow(row)
    # STEP 10: write the names in score order; --stage plot can read this file.
    with (output_dir / "scorex_shortlist.txt").open("w", encoding="utf-8", newline="\n") as handle:
        for name, _, _, _, _ in ranked:
            handle.write(name + "\n")
    print("[Scorex] Scored {} of {} candidates | {}".format(len(ranked), len(names), output_dir / "scorex_rankings.csv"), flush=True)
    return True
