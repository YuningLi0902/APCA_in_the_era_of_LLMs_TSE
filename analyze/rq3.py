"""Reproduce the paper's RQ3 and Discussion feature comparisons."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

from .loader import load_merge_cross_validation, load_method_predictions
from .utils import canonical_patch_path, load_json


METHODS = (
    "Tian20", "ODS", "CACHE", "Quatrain", "PANTHER", "APPT", "Qamhaen",
    "RLSA", "LLM4PatchCorrect", "Peft",
)
SEPARATE = {"Tian20", "ODS", "CACHE", "PANTHER", "APPT", "RLSA"}
SC = {"ODS", "CACHE", "PANTHER", "RLSA"}
FEATURE_FILES = ("repair_patterns", "patch_complexity", "semantic_difference")


def feature_frame(paths):
    dimensions = []
    for path in paths:
        raw = {canonical_patch_path(key): value for key, value in load_json(path).items()}
        frame = pd.DataFrame.from_dict(
            {key: value for key, value in raw.items() if value is not None}, orient="index"
        ).astype(float)
        dimensions.append(frame.reindex(list(raw)))
    return pd.concat(dimensions, axis=1, verify_integrity=True)


def compare(error, target, other, min_samples):
    n_target, n_other = int(target.sum()), int(other.sum())
    if min(n_target, n_other) < min_samples:
        return None
    errors_target, errors_other = int(error[target].sum()), int(error[other].sum())
    a, b = errors_target / n_target, errors_other / n_other
    return dict(n_target=n_target, n_other=n_other, errors_target=errors_target,
                errors_other=errors_other, error_target=a, error_other=b, rd=a-b)


def clustered_test(error, target, other, defects, rd):
    """CR1 for the slope of error on feature presence, with an intercept."""
    y = error[target | other]
    flag = target[target | other]
    _, cluster = np.unique(defects[target | other], return_inverse=True)
    groups = len(set(cluster))
    if groups < 2 or len(y) <= 2:
        return np.nan, np.nan, np.nan
    n_target, n_other = flag.sum(), (~flag).sum()
    influence = np.where(flag, (y - y[flag].mean()) / n_target,
                         -(y - y[~flag].mean()) / n_other)
    scores = np.bincount(cluster, weights=influence)
    se = np.sqrt(scores @ scores * groups / (groups - 1) * (len(y)-1) / (len(y)-2))
    if se < 1e-10:
        return np.nan, np.nan, np.nan
    width = t.ppf(.975, groups-1) * se
    return 2*t.sf(abs(rd/se), groups-1), rd-width, rd+width


def defect_id(patch):
    _, project, bug, *_ = Path(patch).stem.lower().split("-")
    return f"{project}-{bug}"


def analyze(predictions, features, args):
    singles, pairs, conditional, direct, summary, categories = [], [], [], [], [], []
    for split, methods in predictions.items():
        weak = {}
        for method, preds in methods.items():
            labels, predicted = np.asarray(list(preds.values())).T
            error = labels != predicted
            defects = np.asarray([defect_id(patch) for patch in preds])
            flags = features.reindex(preds)
            present = {name: flags[name].gt(0).to_numpy() for name in flags}
            absent = {name: flags[name].le(0).to_numpy() for name in flags}
            key = dict(split=split, method=method)
            row_start = len(singles)
            eligible = {}
            for feature in flags:
                positive, negative = present[feature], absent[feature]
                row = compare(error, positive, negative, args.min_samples)
                if row is None:
                    continue
                row["p"], row["low"], row["high"] = clustered_test(
                    error, positive, negative, defects, row["rd"]
                )
                rd = round(row["rd"], 12)
                row["direction"] = "weakness" if rd >= args.rd else (
                    "strength" if rd <= -args.rd else "within_threshold")
                row["correct_patch_fraction"] = labels[positive].mean()
                row.update(key, feature=feature)
                singles.append(row)
                eligible[feature] = row
                if row["direction"] == "weakness":
                    weak.setdefault(feature, set()).add(method)
            family = [row for row in singles[row_start:] if np.isfinite(row["p"])]
            if family:
                for row, q in zip(family, multipletests([r["p"] for r in family], method="fdr_bh")[1]):
                    row["q_method"] = q
            summary.append(dict(**key, n_valid=len(preds), overall_aer=error.mean(),
                                eligible=len(eligible), tested=len(family),
                                rd_hits=sum(row["direction"] != "within_threshold" for row in eligible.values()),
                                rd_bh_hits=sum(row["direction"] != "within_threshold"
                                               and row.get("q_method", 1) < args.alpha for row in family)))
            if args.analysis in ("pairs", "all"):
                candidates = sorted(f for f, row in eligible.items()
                                    if row["direction"] != "weakness"
                                    and row["error_target"] <= args.single_aer_max)
                for first, second in combinations(candidates, 2):
                    joint = present[first] & present[second]
                    known = (present[first] | absent[first]) & (present[second] | absent[second])
                    row = compare(error, joint, known & ~joint, args.min_samples)
                    if row:
                        pairs.append(dict(**key, first=first, second=second, **row,
                                          aer_first=eligible[first]["error_target"],
                                          aer_second=eligible[second]["error_target"],
                                          hit=row["error_target"] > args.pair_aer
                                          and round(row["rd"], 12) >= args.rd))
            for first, second in args.compare:
                left = np.logical_or.reduce([present[f] for f in first.split(",")])
                right = np.logical_or.reduce([present[f] for f in second.split(",")])
                if (left & right).any():
                    raise ValueError(f"Direct comparison groups overlap: {first}, {second}")
                row = compare(error, left, right, args.min_samples)
                if row:
                    direct.append(dict(**key, first=first, second=second, **row))
        if args.analysis in ("conditional", "all"):
            for anchor, affected in weak.items():
                if len(affected) <= len(methods) / 2:
                    continue
                for method in sorted(affected):
                    preds = methods[method]
                    error = np.array([label != pred for label, pred in preds.values()])
                    flags = features.reindex(preds)
                    initial = flags[anchor].gt(0).to_numpy()
                    for feature in flags.columns.drop(anchor):
                        status = flags[feature]
                        row = compare(error, initial & status.gt(0).to_numpy(),
                                      initial & status.le(0).to_numpy(), args.min_samples)
                        if row:
                            conditional.append(dict(split=split, method=method, anchor=anchor,
                                                    feature=feature, **row))
        if args.analysis in ("categories", "all"):
            common = set.intersection(*(set(preds) for preds in methods.values()))
            for feature in features:
                for population in ("method_valid", "common_valid"):
                    for category, members in (("Separate", SEPARATE), ("Whole patch", set(METHODS)-SEPARATE),
                                              ("With SC", SC), ("Without SC", set(METHODS)-SC)):
                        counts = dict(strength=0, weakness=0, eligible=0)
                        for method in sorted(members & methods.keys()):
                            preds = methods[method]
                            if population == "common_valid":
                                preds = {patch: row for patch, row in preds.items() if patch in common}
                            labels = features[feature].reindex(preds)
                            error = np.array([label != pred for label, pred in preds.values()], dtype=bool)
                            row = compare(error, labels.gt(0).to_numpy(), labels.le(0).to_numpy(),
                                          args.min_samples)
                            if row:
                                counts["eligible"] += 1
                                rd = round(row["rd"], 12)
                                counts["strength"] += int(rd <= -args.rd)
                                counts["weakness"] += int(rd >= args.rd)
                        categories.append(dict(split=split, feature=feature, population=population,
                                               category=category, methods=len(members & methods.keys()), **counts))
    return dict(single=singles, summary=summary, pairs=pairs, conditional=conditional,
                categories=categories, direct=direct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--results-layout", choices=("merge_xl", "baseline"), default="merge_xl")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--protocol", choices=("fold", "group", "both"), default="both")
    parser.add_argument("--features", nargs="+", type=Path,
                        default=[Path(__file__).with_name("feature_collection") / f"{name}.json"
                                 for name in FEATURE_FILES])
    parser.add_argument("--select-feature", nargs="+", help="Filter output after computing the BH families")
    parser.add_argument("--compare", nargs=2, action="append", default=[],
                        metavar=("TARGET", "OTHER"), help="Direct comparison of features or comma-separated unions")
    parser.add_argument("--analysis", choices=("single", "pairs", "conditional", "categories", "all"), default="all")
    parser.add_argument("--min-samples", type=int, default=10, help="Minimum valid predictions per comparison group")
    parser.add_argument("--rd", type=float, default=.05)
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--single-aer-max", type=float, default=.40)
    parser.add_argument("--pair-aer", type=float, default=.50)
    parser.add_argument("--output", type=Path, required=True, help="Directory for CSV reports")
    args = parser.parse_args()
    if args.min_samples < 1 or not 0 < args.rd <= 1 or not 0 < args.alpha <= 1:
        parser.error("Require a positive sample minimum and RD/alpha in (0, 1]")
    if not 0 <= args.single_aer_max <= 1 or not 0 <= args.pair_aer <= 1:
        parser.error("AER thresholds must be in [0, 1]")
    features = feature_frame(args.features)
    selected = set(args.select_feature or ())
    requested = selected | {name for pair in args.compare for group in pair for name in group.split(",")}
    if requested - set(features):
        parser.error(f"Unknown feature(s): {', '.join(sorted(requested - set(features)))}")
    predictions = {}
    for split in ("fold", "group") if args.protocol == "both" else (args.protocol,):
        predictions[split] = {}
        for method in dict.fromkeys(args.methods):
            if args.results_layout == "merge_xl":
                disk_name = method
                if method == "Tian20" and not (args.results_root / method / f"{method}_10_{split}.xlsx").is_file():
                    disk_name = "LEOPARD"
                preds = load_merge_cross_validation(args.results_root, disk_name, f"10_{split}")
            else:
                preds = load_method_predictions(args.results_root, method, "Merge", split, require_all=True)
            if not preds:
                parser.error(f"No valid predictions for {method} under 10-{split}")
            unknown = preds.keys() - set(features.index)
            if unknown:
                parser.error(f"{method} under 10-{split}: prediction outside feature corpus: {min(unknown)}")
            predictions[split][method] = preds
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in analyze(predictions, features, args).items():
        if name not in ("summary", "direct") and selected:
            rows = [row for row in rows if selected.intersection(
                row[key] for key in ("feature", "first", "second", "anchor") if key in row)]
        pd.DataFrame(rows).to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
