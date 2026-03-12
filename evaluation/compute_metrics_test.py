"""
Compare two score files and analyze agreement.

Computes per-essay-set and overall metrics:
  - Quadratic Weighted Kappa (QWK)
  - RMSE and MAE (with normalized variants when scale is known)
  - Exact accuracy and within-1 accuracy
  - Jensen-Shannon Divergence of score distributions
  - Confusion matrix with sorted key

Overall metrics are computed as weighted averages of per-essay-set metrics
using two weighting schemes: equal weighting and proportional-to-set-size.

Both input files should be CSVs with columns: Id, EssaySet, Score
(matching the output format of produce_mini_datasets.py).

Score scale ranges can be specified via a CSV file (columns: EssaySet,
MinScore, MaxScore) or fall back to built-in ASAP-SAS defaults.

Provides both an importable function and a command-line interface.

Created by Ethan with assistance from Claude (Anthropic), February 2026.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error


# ── Configuration ──────────────────────────────────────────────────────────
MISSING_FRACTION_WARNING_THRESHOLD = 0.10  # warn if >10% of ids are unmatched

# Default ASAP-SAS score scale ranges (confirmed from dataset documentation).
DEFAULT_SCORE_SCALES = {
    1:  (0, 3),
    2:  (0, 3),
    3:  (0, 2),
    4:  (0, 2),
    5:  (0, 3),
    6:  (0, 3),
    7:  (0, 2),
    8:  (0, 2),
    9:  (0, 2),
    10: (0, 2),
}


# ── Helpers ────────────────────────────────────────────────────────────────

def _load_score_file(path):
    """Load a score CSV/TSV and normalize columns to Id, EssaySet, Score."""
    path = Path(path)
    sep = "\t" if path.suffix == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    col_map = {c.lower(): c for c in df.columns}
    df = df.rename(columns={
        col_map.get("id", "Id"): "Id",
        col_map.get("essayset", col_map.get("essay_set", "EssaySet")): "EssaySet",
        col_map.get("score", "Score"): "Score",
    })
    return df[["Id", "EssaySet", "Score"]].copy()


def _load_scale_file(path):
    """Load a scale CSV and return a dict of {essay_set: (min, max)}."""
    path = Path(path)
    df = pd.read_csv(path)
    col_map = {c.lower(): c for c in df.columns}
    df = df.rename(columns={
        col_map.get("essayset", col_map.get("essay_set", "EssaySet")): "EssaySet",
        col_map.get("minscore", "MinScore"): "MinScore",
        col_map.get("maxscore", "MaxScore"): "MaxScore",
    })
    return {int(row["EssaySet"]): (row["MinScore"], row["MaxScore"])
            for _, row in df.iterrows()}


def _compress_id_ranges(ids):
    """Compress a sorted list of ids into contiguous ranges for display."""
    if not ids:
        return []
    ids = sorted(ids)
    ranges = []
    start = prev = ids[0]
    for i in ids[1:]:
        if i == prev + 1:
            prev = i
        else:
            ranges.append((start, prev))
            start = prev = i
    ranges.append((start, prev))
    return ranges


def _format_ranges(ranges):
    """Format compressed id ranges as strings."""
    parts = []
    for start, end in ranges:
        if start == end:
            parts.append(f"{start}")
        else:
            parts.append(f"{start}-{end}")
    return ", ".join(parts)


def _check_essay_set_consistency(pred, ref):
    """
    Check that every Id maps to the same EssaySet in both files.

    Returns True if consistent, False if mismatches found (after printing them).
    """
    common_ids = set(pred["Id"]) & set(ref["Id"])
    if not common_ids:
        return True

    pred_map = pred[pred["Id"].isin(common_ids)].set_index("Id")["EssaySet"]
    ref_map = ref[ref["Id"].isin(common_ids)].set_index("Id")["EssaySet"]

    combined = pd.DataFrame({"pred_es": pred_map, "ref_es": ref_map}).dropna()
    mismatches = combined[combined["pred_es"] != combined["ref_es"]]

    if mismatches.empty:
        return True

    print("\n  ╔══════════════════════════════════════════════════════════════════╗")
    print("  ║  CRITICAL ERROR: EssaySet mismatch between files!              ║")
    print("  ║  One of the input files has corrupted EssaySet assignments.    ║")
    print("  ║  All output metrics are INVALID until this is corrected.       ║")
    print("  ╚══════════════════════════════════════════════════════════════════╝")
    print(f"\n  {len(mismatches)} id(s) with conflicting EssaySet values:\n")
    for id_val, row in mismatches.iterrows():
        print(f"    Id {id_val:>6}: prediction says EssaySet {int(row['pred_es'])}, "
              f"reference says EssaySet {int(row['ref_es'])}")

    return False


def _validate_scale(observed_scores, scale_min, scale_max, essay_set):
    """
    Validate observed scores against the declared scale range.

    Returns True if ok to proceed, False if scores exceed the scale
    (which requires the user to fix something).
    """
    obs_min = observed_scores.min()
    obs_max = observed_scores.max()

    ok = True

    # Check if declared range is never fully used
    if obs_min > scale_min:
        print(f"    ⚠ Note: EssaySet {essay_set} declared min={scale_min} "
              f"but observed min={obs_min}")
    if obs_max < scale_max:
        print(f"    ⚠ Note: EssaySet {essay_set} declared max={scale_max} "
              f"but observed max={obs_max}")

    # Check if scores exceed declared range — this is an error
    if obs_min < scale_min:
        print(f"    ✖ ERROR: EssaySet {essay_set} has score {obs_min} "
              f"below declared min={scale_min}")
        ok = False
    if obs_max > scale_max:
        print(f"    ✖ ERROR: EssaySet {essay_set} has score {obs_max} "
              f"above declared max={scale_max}")
        ok = False

    return ok


def _compute_confusion_matrix(ref_scores, pred_scores):
    """
    Build a confusion matrix with a sorted key of all unique score values.

    Returns (matrix, sorted_key) where matrix[i][j] is the count of
    items with ref=sorted_key[i] and pred=sorted_key[j].
    """
    all_vals = sorted(set(ref_scores) | set(pred_scores))
    val_to_idx = {v: i for i, v in enumerate(all_vals)}
    n = len(all_vals)
    matrix = np.zeros((n, n), dtype=int)
    for r, p in zip(ref_scores, pred_scores):
        matrix[val_to_idx[r]][val_to_idx[p]] += 1
    return matrix, all_vals


def _print_confusion_matrix(matrix, key, label):
    """Print a confusion matrix with row/column headers."""
    # Format score labels
    key_strs = [str(k) for k in key]
    col_width = max(max(len(s) for s in key_strs), max(len(str(v)) for v in matrix.flat), 4)

    print(f"  {label} confusion matrix (rows=reference, cols=prediction):\n")
    # Header row
    header = " " * (col_width + 4) + "".join(s.rjust(col_width + 1) for s in key_strs)
    print(f"    {header}")
    print(f"    {' ' * (col_width + 3)}{'─' * ((col_width + 1) * len(key))}")
    # Data rows
    for i, row_label in enumerate(key_strs):
        row_vals = "".join(str(v).rjust(col_width + 1) for v in matrix[i])
        print(f"    {row_label.rjust(col_width)} │{row_vals}")
    print()


def _compute_jsd(ref_scores, pred_scores, all_possible_values=None):
    """
    Compute Jensen-Shannon Divergence between the score distributions.

    Uses all_possible_values to ensure both distributions cover the same
    support, even if some values aren't observed in one of the files.
    """
    if all_possible_values is None:
        all_possible_values = sorted(set(ref_scores) | set(pred_scores))

    ref_counts = pd.Series(ref_scores).value_counts()
    pred_counts = pd.Series(pred_scores).value_counts()

    ref_dist = np.array([ref_counts.get(v, 0) for v in all_possible_values], dtype=float)
    pred_dist = np.array([pred_counts.get(v, 0) for v in all_possible_values], dtype=float)

    # Normalize to probability distributions
    ref_dist = ref_dist / ref_dist.sum() if ref_dist.sum() > 0 else ref_dist
    pred_dist = pred_dist / pred_dist.sum() if pred_dist.sum() > 0 else pred_dist

    return float(jensenshannon(ref_dist, pred_dist) ** 2)  # squared to get divergence


def _compute_metrics(ref_scores, pred_scores, scale_min=None, scale_max=None):
    """Compute agreement metrics for a pair of score arrays."""
    n = len(ref_scores)
    if n == 0:
        return None

    results = {"n": n}

    # Score scale range
    if scale_min is not None and scale_max is not None:
        results["scale_min"] = scale_min
        results["scale_max"] = scale_max
        scale_range = scale_max - scale_min
    else:
        scale_range = None

    # QWK
    try:
        results["qwk"] = cohen_kappa_score(ref_scores, pred_scores, weights="quadratic")
    except Exception:
        results["qwk"] = np.nan

    # RMSE / MAE
    results["rmse"] = np.sqrt(mean_squared_error(ref_scores, pred_scores))
    results["mae"] = mean_absolute_error(ref_scores, pred_scores)

    # Normalized RMSE / MAE
    if scale_range is not None and scale_range > 0:
        results["nrmse"] = results["rmse"] / scale_range
        results["nmae"] = results["mae"] / scale_range
    else:
        results["nrmse"] = np.nan
        results["nmae"] = np.nan

    # Exact accuracy / within-1
    diff = np.abs(np.array(ref_scores) - np.array(pred_scores))
    results["exact_accuracy"] = float(np.mean(diff == 0))
    results["within_1_accuracy"] = float(np.mean(diff <= 1))

    # JSD
    if scale_min is not None and scale_max is not None:
        # Use the full declared scale as the support
        all_vals = sorted(set(ref_scores) | set(pred_scores) |
                          {scale_min, scale_max})
    else:
        all_vals = None
    results["jsd"] = _compute_jsd(ref_scores, pred_scores, all_vals)

    # Confusion matrix
    matrix, key = _compute_confusion_matrix(ref_scores, pred_scores)
    results["confusion_matrix"] = matrix
    results["confusion_key"] = key

    return results


def _weighted_average(per_es_results, weight_fn):
    """Compute a weighted average of per-essay-set metrics."""
    metrics_to_average = ["qwk", "rmse", "mae", "nrmse", "nmae",
                          "exact_accuracy", "within_1_accuracy", "jsd"]
    valid = {es: m for es, m in per_es_results.items() if m is not None}
    if not valid:
        return None

    weights = {es: weight_fn(m) for es, m in valid.items()}
    total_weight = sum(weights.values())
    if total_weight == 0:
        return None

    result = {"n": sum(m["n"] for m in valid.values())}
    for metric in metrics_to_average:
        vals = [(weights[es], valid[es][metric]) for es in valid
                if not np.isnan(valid[es].get(metric, np.nan))]
        if vals:
            w_sum = sum(w for w, _ in vals)
            result[metric] = sum(w * v for w, v in vals) / w_sum if w_sum > 0 else np.nan
        else:
            result[metric] = np.nan

    return result


def _print_metrics(label, metrics, show_scale=True, show_confusion=True):
    """Print a formatted block of metrics."""
    if metrics is None:
        print(f"  {label}: no data")
        return

    scale_str = ""
    if show_scale and "scale_min" in metrics:
        scale_str = f"  [scale: {metrics['scale_min']}-{metrics['scale_max']}]"

    print(f"  {label} (n={metrics['n']}):{scale_str}")
    print(f"    QWK:              {metrics['qwk']:.4f}")
    print(f"    RMSE:             {metrics['rmse']:.4f}")
    print(f"    MAE:              {metrics['mae']:.4f}")
    if not np.isnan(metrics.get("nrmse", np.nan)):
        print(f"    Normalized RMSE:  {metrics['nrmse']:.4f}")
        print(f"    Normalized MAE:   {metrics['nmae']:.4f}")
    print(f"    Exact accuracy:   {metrics['exact_accuracy']:.4f}")
    print(f"    Within-1 acc:     {metrics['within_1_accuracy']:.4f}")
    print(f"    JSD:              {metrics['jsd']:.4f}")

    if show_confusion and "confusion_matrix" in metrics:
        print()
        _print_confusion_matrix(
            metrics["confusion_matrix"],
            metrics["confusion_key"],
            label,
        )


# ── Main function ──────────────────────────────────────────────────────────

def compare_scores(prediction_path, reference_path, scale_path=None):
    """
    Compare predicted scores against reference scores.

    Parameters
    ----------
    prediction_path : str or Path
        Path to the prediction score file (CSV with Id, EssaySet, Score).
    reference_path : str or Path
        Path to the reference score file (CSV with Id, EssaySet, Score).
    scale_path : str, Path, or None
        Optional path to a CSV defining score scales per essay set
        (columns: EssaySet, MinScore, MaxScore). If None, uses
        DEFAULT_SCORE_SCALES.

    Returns
    -------
    dict or None
        Returns None if a critical error is detected (EssaySet mismatch
        or scores exceeding declared scale).
        Otherwise returns a dictionary with keys:
          - "per_essay_set": dict mapping essay set number to metrics dict
          - "overall_equal": metrics averaged equally across essay sets
          - "overall_proportional": metrics averaged proportionally to set size
          - "matched_ids": number of ids compared
          - "pred_only_ids": list of ids only in prediction file
          - "ref_only_ids": list of ids only in reference file

        Each metrics dict contains: n, qwk, rmse, mae, nrmse, nmae,
        exact_accuracy, within_1_accuracy, jsd.
        Per-essay-set metrics also contain scale_min, scale_max,
        confusion_matrix, and confusion_key.
    """
    pred = _load_score_file(prediction_path)
    ref = _load_score_file(reference_path)

    # ── EssaySet consistency check ─────────────────────────────────────
    if not _check_essay_set_consistency(pred, ref):
        return None

    # ── Load score scales ──────────────────────────────────────────────
    if scale_path is not None:
        scales = _load_scale_file(scale_path)
        print(f"\n  Score scales loaded from: {scale_path}")
    else:
        scales = DEFAULT_SCORE_SCALES.copy()
        print("\n  Using default ASAP-SAS score scales.")

    pred_ids = set(pred["Id"])
    ref_ids = set(ref["Id"])
    common_ids = pred_ids & ref_ids
    pred_only = sorted(pred_ids - ref_ids)
    ref_only = sorted(ref_ids - pred_ids)

    # ── Missing id report ──────────────────────────────────────────────
    print("\n  === Id Coverage Report ===\n")
    print(f"  Prediction file: {len(pred_ids)} ids")
    print(f"  Reference file:  {len(ref_ids)} ids")
    print(f"  Matched:         {len(common_ids)} ids")

    if pred_only:
        frac = len(pred_only) / len(pred_ids)
        ranges = _compress_id_ranges(pred_only)
        print(f"\n  Ids in prediction but not reference ({len(pred_only)}, {frac:.1%} of prediction):")
        print(f"    {_format_ranges(ranges)}")
        if frac >= MISSING_FRACTION_WARNING_THRESHOLD:
            print(f"    ⚠ WARNING: {frac:.1%} of prediction ids have no reference — are these the right files?")

    if ref_only:
        frac = len(ref_only) / len(ref_ids)
        ranges = _compress_id_ranges(ref_only)
        print(f"\n  Ids in reference but not prediction ({len(ref_only)}, {frac:.1%} of reference):")
        print(f"    {_format_ranges(ranges)}")
        if frac >= MISSING_FRACTION_WARNING_THRESHOLD:
            print(f"    ⚠ WARNING: {frac:.1%} of reference ids have no prediction — are these the right files?")

    if not pred_only and not ref_only:
        print("\n  All ids match perfectly between files.")

    if not common_ids:
        print("\n  ERROR: No common ids found. Cannot compute metrics.")
        return {
            "per_essay_set": {},
            "overall_equal": None,
            "overall_proportional": None,
            "matched_ids": 0,
            "pred_only_ids": pred_only,
            "ref_only_ids": ref_only,
        }

    # ── Merge on common ids ────────────────────────────────────────────
    merged = pd.merge(
        ref[ref["Id"].isin(common_ids)],
        pred[pred["Id"].isin(common_ids)],
        on=["Id", "EssaySet"],
        suffixes=("_ref", "_pred"),
    )

    # ── Validate scales ────────────────────────────────────────────────
    essay_sets = sorted(merged["EssaySet"].unique())
    print("\n  === Scale Validation ===\n")
    scale_ok = True
    for es in essay_sets:
        subset = merged[merged["EssaySet"] == es]
        all_scores = pd.concat([subset["Score_ref"], subset["Score_pred"]])
        if es in scales:
            s_min, s_max = scales[es]
            if not _validate_scale(all_scores, s_min, s_max, es):
                scale_ok = False
        else:
            print(f"    ⚠ Note: No scale defined for EssaySet {es}; "
                  f"using observed range {all_scores.min()}-{all_scores.max()}")
            scales[es] = (all_scores.min(), all_scores.max())

    if not scale_ok:
        print("\n  ╔══════════════════════════════════════════════════════════════════╗")
        print("  ║  CRITICAL ERROR: Scores exceed declared scale range!           ║")
        print("  ║  Fix the input data or update the scale definitions.           ║")
        print("  ╚══════════════════════════════════════════════════════════════════╝")
        return None

    print("  Scale validation passed.\n")

    # ── Per essay set metrics ──────────────────────────────────────────
    per_es_results = {}

    print("  === Per Essay Set Metrics ===\n")
    for es in essay_sets:
        subset = merged[merged["EssaySet"] == es]
        s_min, s_max = scales[es]
        metrics = _compute_metrics(
            subset["Score_ref"].values,
            subset["Score_pred"].values,
            scale_min=s_min,
            scale_max=s_max,
        )
        per_es_results[es] = metrics
        _print_metrics(f"EssaySet {es}", metrics)

    # ── Overall metrics (weighted averages, not pooled) ────────────────
    print("  === Overall Metrics ===\n")

    overall_equal = _weighted_average(per_es_results, weight_fn=lambda m: 1)
    _print_metrics("Overall (equal weight per essay set)", overall_equal,
                   show_scale=False, show_confusion=False)
    print()

    overall_prop = _weighted_average(per_es_results, weight_fn=lambda m: m["n"])
    _print_metrics("Overall (proportional to set size)", overall_prop,
                   show_scale=False, show_confusion=False)
    print()

    return {
        "per_essay_set": per_es_results,
        "overall_equal": overall_equal,
        "overall_proportional": overall_prop,
        "matched_ids": len(common_ids),
        "pred_only_ids": pred_only,
        "ref_only_ids": ref_only,
    }


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compare two score files and compute agreement metrics.",
    )
    parser.add_argument(
        "prediction",
        type=str,
        help="Path to the prediction score file (CSV with Id, EssaySet, Score).",
    )
    parser.add_argument(
        "reference",
        type=str,
        help="Path to the reference score file (CSV with Id, EssaySet, Score).",
    )
    parser.add_argument(
        "--scale-file",
        type=str,
        default=None,
        help="Optional CSV defining score scales (columns: EssaySet, MinScore, MaxScore).",
    )
    args = parser.parse_args()

    prediction_path = Path(args.prediction)
    reference_path = Path(args.reference)

    if not prediction_path.exists():
        print(f"Error: prediction file not found: {prediction_path}", file=sys.stderr)
        sys.exit(1)
    if not reference_path.exists():
        print(f"Error: reference file not found: {reference_path}", file=sys.stderr)
        sys.exit(1)

    if args.scale_file and not Path(args.scale_file).exists():
        print(f"Error: scale file not found: {args.scale_file}", file=sys.stderr)
        sys.exit(1)

    result = compare_scores(prediction_path, reference_path, scale_path=args.scale_file)
    if result is None:
        sys.exit(1)


if __name__ == "__main__":
    main()