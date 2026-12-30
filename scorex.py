"""Independently rank airfoils using configurable, cached-polar metrics.

Run this module through rank_aerofoil.py, not directly. For example, in
PowerShell from the project directory:

    python.exe rank_aerofoil.py --stage scorex --scorex-weights 60 20 10 10 `
        --scorex-peak-re 20000 50000 --scorex-sum-re 10000 70000 `
        --scorex-max-cl-re 20000 60000

The four weights are percentages and must total 100. In order, they control:
  1. The highest positive CL/CD in the peak Re range, and its angle and Re.
  2. The sum of CL/CD in the sum Re range, at that single best angle.
  3. The worst percentage drop in CL/CD at the best angle +/- 3 degrees,
     evaluated at the best Re; a smaller drop scores better.
  4. The highest positive CL over all cached angles in the max-CL Re range.

Each enabled metric is min-max normalized across eligible candidates, then
combined using the requested weights. Constant metrics contribute zero, and
ties keep shortlist order. Scores are relative to the candidates being scored.
A zero weight disables its component, but the peak range is still needed when
the sum or sensitivity is enabled, since both depend on the peak operating point.
The sum and max-CL ranges are required only when their components are enabled.

Operational tips:
  - Ranges are inclusive and select standard samples at Re 10,000 through
    70,000 in steps of 10,000, without interpolation. Give equal endpoints
    to select one Re. Each range must contain at least one sample.
  - By default the shortlist is Stage E from the latest complete combined
    Stage 1 through F run. Use --shortlist PATH to choose another list of ZIP
    member names. Stage F results still come from the latest complete run.
  - The ZIP, SQLite cache, and matching XFOIL executable must be available.
    The executable identifies cache entries; scorex never runs XFOIL.
    --limit and --no-resume are not supported.
  - Partial peak and max-CL sweeps are allowed. A missing fixed-angle point
    contributes zero. Missing sensitivity points can use a matching cached
    Stage D retry; otherwise the candidate is excluded. Check warnings and
    run_errors.log for missing or rejected polars and excluded candidates.
  - Stage F pass/fail, flags, and thicknesses are reported, not used as a
    filter. Missing or invalid Stage F results are marked unknown.
  - A new runs directory contains scorex_rankings.csv, scorex_shortlist.txt,
    scorex_settings.json, and the log. To plot a scorex result, run
    rank_aerofoil.py --stage plot --shortlist PATH using that run's shortlist.
    Existing --stage score-f uses score output, not scorex output.
"""

import csv
import json
import math
import zipfile
from pathlib import Path

import rank_aerofoil as rank


def selected_re(bounds):
    return tuple(re for re in rank.STAGE_B_RE_VALUES if bounds and bounds[0] <= re <= bounds[1])


def calculate_metrics(data, cache, weights, peak_res, sum_res, max_cl_res):
    """Return enabled metrics, their operating points, and cache warnings."""
    warnings = []
    polars = {}
    for re in sorted(set(peak_res) | set(sum_res) | set(max_cl_res)):
        cached = cache.get(data, re)
        if cached is None:
            warnings.append("Re={}: not in cache".format(re))
            continue
        records, flags, diagnostic = cached
        if flags or diagnostic:
            warnings.append("Re={}: {}".format(re, "; ".join(flags) or diagnostic))
        if not records:
            warnings.append("Re={}: no accepted polar".format(re))
            continue
        if any(not all(math.isfinite(value) for value in (key, *row)) or row[2] <= 0
               for key, row in records.items()):
            warnings.append("Re={}: invalid cached polar".format(re))
            continue
        polars[re] = records

    metrics = [None, None, None, None]
    details = {}
    if any(weights[:3]):
        best = None
        for re in peak_res:
            for key, (alpha, cl, cd) in sorted(polars.get(re, {}).items()):
                ratio = cl / cd
                if ratio > 0 and (best is None or ratio > best[0]):
                    best = (ratio, re, alpha)
        if best is None:
            return None, details, warnings + ["no positive peak CL/CD in the selected range"]
        peak, best_re, alpha = best
        details.update(best_re=best_re, best_alpha=alpha, best_cl_cd=peak)
        if weights[0]:
            metrics[0] = peak
        if weights[1]:
            ratios = []
            for re in sum_res:
                ratio = rank.lookup_cl_cd(polars[re], alpha) if re in polars else None
                if ratio is None:
                    warnings.append("Re={}: missing fixed-angle point {}; counted as zero".format(re, alpha))
                    ratio = 0.0
                ratios.append(ratio)
            metrics[1] = math.fsum(ratios)
        if weights[2]:
            records = polars[best_re]
            angles = (alpha, alpha - 3.0, alpha + 3.0)
            values = [rank.lookup_cl_cd(records, angle) for angle in angles]
            if any(value is None for value in values):
                extended = cache.get(data, best_re, rank.build_stage_d_commands(best_re, alpha))
                if extended is not None:
                    records, flags, diagnostic = extended
                    if flags or diagnostic:
                        warnings.append("extended Re={}: {}".format(best_re, "; ".join(flags) or diagnostic))
                    if records:
                        for index, angle in enumerate(angles):
                            if values[index] is None:
                                values[index] = rank.lookup_cl_cd(records, angle)
            if any(value is None or not math.isfinite(value) for value in values) or values[0] <= 0:
                return None, details, warnings + ["missing or invalid sensitivity points at Re={}".format(best_re)]
            minus_drop = (peak - values[1]) / peak * 100.0
            plus_drop = (peak - values[2]) / peak * 100.0
            metrics[2] = max(minus_drop, plus_drop)
            details.update(cl_cd_minus3=values[1], cl_cd_plus3=values[2],
                           drop_minus3_pct=minus_drop, drop_plus3_pct=plus_drop)
    if weights[3]:
        best_cl = None
        for re in max_cl_res:
            for key, (alpha, cl, cd) in sorted(polars.get(re, {}).items()):
                if cl > 0 and (best_cl is None or cl > best_cl[0]):
                    best_cl = (cl, re, alpha)
        if best_cl is None:
            return None, details, warnings + ["no positive maximum CL in the selected range"]
        metrics[3] = best_cl[0]
        details.update(max_cl_re=best_cl[1], max_cl_alpha=best_cl[2])
    if any(value is not None and not math.isfinite(value) for value in metrics):
        return None, details, warnings + ["non-finite scoring metric"]
    return metrics, details, warnings


def run(source_dir, shortlist_path, archive_path, output_dir, cache, args):
    names = rank.read_ordered_shortlist(shortlist_path)
    if not names:
        raise ValueError("scorex shortlist is empty: {}".format(shortlist_path))
    weights = args.scorex_weights
    peak_res = selected_re(args.scorex_peak_re) if any(weights[:3]) else ()
    sum_res = selected_re(args.scorex_sum_re) if weights[1] else ()
    max_cl_res = selected_re(args.scorex_max_cl_re) if weights[3] else ()
    settings = {
        "source_run": str(source_dir.resolve()), "shortlist": str(shortlist_path.resolve()),
        "weights_percent": weights, "peak_re_range": args.scorex_peak_re,
        "sum_re_range": args.scorex_sum_re, "max_cl_re_range": args.scorex_max_cl_re,
        "peak_re_values": peak_res, "sum_re_values": sum_res, "max_cl_re_values": max_cl_res,
    }
    (output_dir / "scorex_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    rank.append_log_message(output_dir, "Scorex settings: {}".format(json.dumps(settings)))

    f_rows = {}
    with (source_dir / rank.STAGE_F_RESULTS_NAME).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            f_rows.setdefault(row.get("dat_filename"), []).append(row)

    candidates = []
    with zipfile.ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            if not info.is_dir():
                members.setdefault(info.filename, []).append(info)
        for name in names:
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
    bounds = []
    for index, weight in enumerate(weights):
        values = [metrics[index] for _, metrics, _ in candidates] if weight else []
        low, high = (min(values), max(values)) if values else (0.0, 0.0)
        if not math.isfinite(high - low):
            raise ValueError("scorex metric range too large to normalize")
        bounds.append((low, high))
    ranked = []
    for name, metrics, details in candidates:
        normalized = []
        for index, (value, weight) in enumerate(zip(metrics, weights)):
            low, high = bounds[index]
            if not weight:
                normalized.append(None)
            elif high - low <= 1e-15:
                normalized.append(0.0)
            else:
                normalized.append((high - value) / (high - low) if index == 2 else (value - low) / (high - low))
        total = sum(weight * (value if value is not None else 0.0) / 100 for weight, value in zip(weights, normalized))
        ranked.append((name, metrics, details, normalized, total))
    ranked.sort(key=lambda item: item[4], reverse=True)

    columns = ("rank", "airfoil_name", "dat_filename", "total_score", "best_cl_cd", "best_re", "best_alpha",
               "sum_cl_cd", "worst_drop_pct", "cl_cd_minus3", "cl_cd_plus3", "drop_minus3_pct",
               "drop_plus3_pct", "max_cl", "max_cl_re", "max_cl_alpha", "norm_best_cl_cd",
               "norm_sum_cl_cd", "norm_sensitivity", "norm_max_cl", "stage_f_passed", "stage_f_flags",
               "stage_f_diagnostic", "stage_f_leading_thickness_mm", "stage_f_trailing_thickness_mm")
    with (output_dir / "scorex_rankings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index, (name, metrics, details, normalized, total) in enumerate(ranked, 1):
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
            row.update(details)
            writer.writerow(row)
    with (output_dir / "scorex_shortlist.txt").open("w", encoding="utf-8", newline="\n") as handle:
        for name, _, _, _, _ in ranked:
            handle.write(name + "\n")
    print("[Scorex] Scored {} of {} candidates | {}".format(len(ranked), len(names), output_dir / "scorex_rankings.csv"), flush=True)
    return True
