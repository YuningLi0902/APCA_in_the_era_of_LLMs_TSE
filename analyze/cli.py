import argparse
import itertools
import os
from typing import Dict, List, Set, Tuple, Optional

try:
    from analyze.loader import load_method_predictions, load_merge_cross_validation
    from analyze.utils import (
        load_json,
        normalize_feature_dimension,
        top_k_features_by_support,
        safe_ratio,
        canonical_patch_path,
        extract_all_feature_keys,
    )
except Exception:
    from loader import load_method_predictions, load_merge_cross_validation
    from utils import (
        load_json,
        normalize_feature_dimension,
        top_k_features_by_support,
        safe_ratio,
        canonical_patch_path,
        extract_all_feature_keys,
    )


def build_arg_parser():
    p = argparse.ArgumentParser(description="APCA cross-validation result analyzer")
    p.add_argument("--results_root", type=str, required=True, help="Root dir for per-method outputs")
    p.add_argument("--methods", nargs='+', required=True, help="APCA methods to analyze")
    p.add_argument("--dataset", type=str, default="Merge", help="Dataset name for baseline layout")
    p.add_argument("--division_mode", type=str, choices=["fold", "group"], default="group")
    p.add_argument("--results_layout", type=str, choices=["baseline", "merge_xl"], default="merge_xl",
                   help="baseline: per-fold eval_result.xlsx; merge_xl: result/merge_cross_validation/<m>/<m>_<cv>.xlsx")
    p.add_argument("--cv_mode", type=str, choices=["10_fold", "10_group"], default="10_group",
                   help="When results_layout=merge_xl, choose which file to load")
    p.add_argument("--folds", nargs='*', type=int, default=None, help="Explicit folds/groups (default 0..9)")
    p.add_argument("--features", nargs='+', required=True, help="Feature JSON files (each a dimension; comma-separated supported)")
    p.add_argument("--output", type=str, required=True, help="Output txt report path")
    p.add_argument("--numeric_buckets", action='store_true', help="Treat numeric values as categorical buckets (adds '=N')")
    p.add_argument("--show_all_features", action='store_true', default=True,
                   help="Show all schema features even if total=0 (default True)")
    p.add_argument("--hide_zero_support", action='store_true', help="Hide features with total=0 (overrides --show_all_features)")
    p.add_argument("--min_samples", type=int, default=5, help="Min patches to include a feature in report")
    p.add_argument("--keep_extreme", action='store_true', help="Keep extremes regardless of support")
    p.add_argument("--extreme_low", type=float, default=0.3)
    p.add_argument("--extreme_high", type=float, default=0.7)
    p.add_argument("--max_joint", type=int, default=1, help="Max size for within-dimension joint features (1=disabled)")
    p.add_argument("--cross_dim_joint", action='store_true', help="Enable cross-dimension joint analysis (pairs)")
    p.add_argument("--max_features_per_dim", type=int, default=50, help="Cap features per dimension by support for joints")
    p.add_argument("--mix_all", action='store_true', help="Mix single and joint features together sorted by error rate")
    return p


def load_all_predictions(results_root: str, methods: List[str], dataset: str, division_mode: str,
                         folds: Optional[List[int]], results_layout: str, cv_mode: str):
    per_method: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for m in methods:
        if results_layout == "merge_xl":
            per_method[m] = load_merge_cross_validation(results_root, m, cv_mode)
        else:
            per_method[m] = load_method_predictions(results_root, m, dataset, division_mode, folds)
    return per_method


def evaluate_feature_set(patches_with_feat: Set[str], method_preds: Dict[str, Tuple[int, int]]):
    total = 0
    wrong = 0
    correct = 0
    tp = tn = fp = fn = 0
    for p in patches_with_feat:
        if p not in method_preds:
            continue
        lab, pred = method_preds[p]
        total += 1
        if lab == pred:
            correct += 1
            if lab == 1:
                tp += 1  # correct patch predicted as correct
            else:
                tn += 1  # overfitting predicted as overfitting
        else:
            wrong += 1
            if lab == 1 and pred == 0:
                fn += 1  # correct -> overfitting
            elif lab == 0 and pred == 1:
                fp += 1  # overfitting -> correct
    return total, wrong, correct, safe_ratio(wrong, total), tp, tn, fp, fn


def write_section_header(lines: List[str], title: str):
    lines.append("\n---")
    lines.append(title)
    lines.append("---\n")


def analyze_single_dimension(dim_name: str,
                             feat_to_patches: Dict[str, Set[str]],
                             per_method_preds: Dict[str, Dict[str, Tuple[int, int]]],
                             min_samples: int,
                             keep_extreme: bool,
                             extreme_low: float,
                             extreme_high: float,
                             schema_keys: Optional[Set[str]] = None,
                             show_all_features: bool = True) -> List[str]:
    methods = list(per_method_preds.keys())
    out: List[str] = []
    feat_universe = set(feat_to_patches.keys()) | (schema_keys or set())

    if len(methods) == 1:
        m = methods[0]
        preds = per_method_preds[m]
        rows: List[Tuple[str, float, int, Tuple[int, int, int, float, int, int, int, int]]] = []
        for feat in sorted(feat_universe):
            pset = feat_to_patches.get(feat, set())
            total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(pset, preds)
            if not show_all_features and total == 0:
                continue
            if show_all_features or total >= min_samples or (keep_extreme and (err <= extreme_low or err >= extreme_high)):
                rows.append((feat, err, total, (total, wrong, correct, err, tp, tn, fp, fn)))
        # Sort: error desc, total desc, feature name asc
        rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
        for feat, err, total, stats in rows:
            t, w, c, e, tp, tn, fp, fn = stats
            out.append(f"{feat}  Total:{t}  Correct:{c} (CC:{tp}, OO:{tn})  Wrong:{w} (CO:{fn}, OC:{fp})  Error Rate:{e*100:.1f}%")
        return out

    # multi-method compact summary
    rows_m: List[Tuple[str, float, int, Dict[str, Tuple[int, int, int, float]]]] = []
    for feat in sorted(feat_universe):
        pset = feat_to_patches.get(feat, set())
        mstats: Dict[str, Tuple[int, int, int, float]] = {}
        totals = []
        errs = []
        include_ext = False
        for m in methods:
            total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(pset, per_method_preds[m])
            mstats[m] = (total, wrong, correct, err)
            if total > 0:
                totals.append(total)
                errs.append(err)
            if keep_extreme and total > 0 and (err <= extreme_low or err >= extreme_high):
                include_ext = True
        avg_err = sum(errs) / len(errs) if errs else 0.0
        support = max(totals) if totals else 0
        if show_all_features or support >= min_samples or include_ext:
            rows_m.append((feat, avg_err, support, mstats))
    # Sort: avg_err desc, support desc, name asc
    rows_m.sort(key=lambda x: (-x[1], -x[2], x[0]))
    for feat, avg_err, support, mstats in rows_m:
        parts = []
        for m in methods:
            t, w, c, e = mstats[m]
            if t == 0:
                continue
            parts.append(f"{m}: Error Rate: {e*100:.1f}% Total: {t}")
        if parts:
            out.append(f"{feat}  |  " + ";  ".join(parts))
    return out


def analyze_within_dimension_joint(dim_name: str,
                                   feat_to_patches: Dict[str, Set[str]],
                                   per_method_preds: Dict[str, Dict[str, Tuple[int, int]]],
                                   joint_size: int,
                                   min_samples: int,
                                   keep_extreme: bool,
                                   extreme_low: float,
                                   extreme_high: float,
                                   max_features_per_dim: int) -> List[str]:
    # exact-size within-dimension joint analysis for a given joint_size
    if joint_size <= 1:
        return []
    methods = list(per_method_preds.keys())
    out: List[str] = []
    # Use all non-empty features to avoid missing valid pairs due to capping
    candidates = sorted([f for f, s in feat_to_patches.items() if len(s) > 0])
    # Generate only exact-size combos (no mixing smaller sizes)
    combos: List[Tuple[str, ...]] = list(itertools.combinations(candidates, joint_size))
    
    if len(methods) == 1:
        m = methods[0]
        preds = per_method_preds[m]
        rows: List[Tuple[str, float, int, Tuple[int, int, int, float, int, int, int, int]]] = []
        for combo in combos:
            inter = set.intersection(*(feat_to_patches[k] for k in combo)) if combo else set()
            total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
            if total == 0:
                continue
            if total >= min_samples or (keep_extreme and (err <= extreme_low or err >= extreme_high)):
                rows.append((" & ".join(combo), err, total, (total, wrong, correct, err, tp, tn, fp, fn)))
            # Sort: error desc, total desc, name asc
            rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
            for name, err, total, stats in rows:
                t, w, c, e, tp, tn, fp, fn = stats
                out.append(f"{name}  Total:{t}  Correct:{c} (CC:{tp}, OO:{tn})  Wrong:{w} (CO:{fn}, OC:{fp})  Error Rate:{e*100:.1f}%")
            return out

    rows_m: List[Tuple[Tuple[str, ...], float, int, Dict[str, Tuple[int, int, int, float]]]] = []
    for combo in combos:
        inter = set.intersection(*(feat_to_patches[k] for k in combo)) if combo else set()
        mstats = {}
        totals = []
        errs = []
        include_ext = False
        for m in methods:
            total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, per_method_preds[m])
            mstats[m] = (total, wrong, correct, err)
            if total > 0:
                totals.append(total)
                errs.append(err)
            if keep_extreme and total > 0 and (err <= extreme_low or err >= extreme_high):
                include_ext = True
        avg_err = sum(errs) / len(errs) if errs else 0.0
        support = max(totals) if totals else 0
        if support >= min_samples or include_ext:
            rows_m.append((combo, avg_err, support, mstats))
    # Sort: avg_err desc, support desc, combo-name asc
    rows_m.sort(key=lambda x: (-x[1], -x[2], " & ".join(x[0])))
    for combo, avg_err, support, mstats in rows_m:
        combo_name = " & ".join(combo)
        parts = []
        for m in methods:
            t, w, c, e = mstats[m]
            if t == 0:
                continue
            parts.append(f"{m}: Error Rate: {e*100:.1f}% Total: {t}")
        if parts:
            out.append(f"{combo_name}  |  " + ";  ".join(parts))
    return out


def analyze_cross_dim_pairs(dim_names: List[str],
                            dims_feat_to_patches: List[Dict[str, Set[str]]],
                            per_method_preds: Dict[str, Dict[str, Tuple[int, int]]],
                            min_samples: int,
                            keep_extreme: bool,
                            extreme_low: float,
                            extreme_high: float,
                            max_features_per_dim: int) -> List[str]:
    out: List[str] = []
    methods = list(per_method_preds.keys())
    # Use all non-empty features per dimension to avoid missing valid cross-dim pairs
    tops: List[List[str]] = []
    for feat_map in dims_feat_to_patches:
        tops.append(sorted([f for f, s in feat_map.items() if len(s) > 0]))

    if len(methods) == 1:
        m = methods[0]
        preds = per_method_preds[m]
        rows: List[Tuple[str, float, int, Tuple[int, int, int, float, int, int, int, int]]] = []
        for i in range(len(dim_names)):
            for j in range(i + 1, len(dim_names)):
                di, dj = dim_names[i], dim_names[j]
                fi_map = dims_feat_to_patches[i]
                fj_map = dims_feat_to_patches[j]
                for fi in tops[i]:
                    for fj in tops[j]:
                        inter = fi_map.get(fi, set()) & fj_map.get(fj, set())
                        total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                        if total == 0:
                            continue
                        if total >= min_samples or (keep_extreme and (err <= extreme_low or err >= extreme_high)):
                            cname = f"{di}:{fi} & {dj}:{fj}"
                            rows.append((cname, err, total, (total, wrong, correct, err, tp, tn, fp, fn)))
        # Sort: error desc, total desc, cname asc
        rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
        for cname, err, total, stats in rows:
            t, w, c, e, tp, tn, fp, fn = stats
            out.append(f"{cname}  Total:{t}  Correct:{c} (CC:{tp}, OO:{tn})  Wrong:{w} (CO:{fn}, OC:{fp})  Error Rate:{e*100:.1f}%")
        return out

    rows_m: List[Tuple[Tuple[Tuple[str, str], ...], float, int, Dict[str, Tuple[int, int, int, float]]]] = []
    for i in range(len(dim_names)):
        for j in range(i + 1, len(dim_names)):
            di, dj = dim_names[i], dim_names[j]
            fi_map = dims_feat_to_patches[i]
            fj_map = dims_feat_to_patches[j]
            for fi in tops[i]:
                for fj in tops[j]:
                    inter = fi_map.get(fi, set()) & fj_map.get(fj, set())
                    mstats = {}
                    totals = []
                    errs = []
                    include_ext = False
                    for m in methods:
                        total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, per_method_preds[m])
                        mstats[m] = (total, wrong, correct, err)
                        if total > 0:
                            totals.append(total)
                            errs.append(err)
                        if keep_extreme and total > 0 and (err <= extreme_low or err >= extreme_high):
                            include_ext = True
                    avg_err = sum(errs) / len(errs) if errs else 0.0
                    support = max(totals) if totals else 0
                    if support >= min_samples or include_ext:
                        rows_m.append((((di, fi), (dj, fj)), avg_err, support, mstats))
    # Sort: avg_err desc, support desc, cname asc
    rows_m.sort(key=lambda x: (-x[1], -x[2], f"{x[0][0][0]}:{x[0][0][1]} & {x[0][1][0]}:{x[0][1][1]}"))
    for pair, avg_err, support, mstats in rows_m:
        ((di, fi), (dj, fj)) = pair
        cname = f"{di}:{fi} & {dj}:{fj}"
        parts = []
        for m in methods:
            t, w, c, e = mstats[m]
            if t == 0:
                continue
            parts.append(f"{m}: Error Rate: {e*100:.1f}% Total: {t}")
        if parts:
            out.append(f"{cname}  |  " + ";  ".join(parts))
    return out


def main():
    args = build_arg_parser().parse_args()
    if getattr(args, 'hide_zero_support', False):
        args.show_all_features = False

    per_method_preds = load_all_predictions(
        args.results_root, args.methods, args.dataset, args.division_mode, args.folds,
        args.results_layout, args.cv_mode
    )

    # Load feature dimensions
    # Support both space-separated and comma-separated file lists
    dim_files: List[str] = []
    for tok in args.features:
        dim_files.extend([p.strip() for p in tok.split(',') if p.strip()])
    # Dimension names are derived from filenames (basename without extension)
    dim_names: List[str] = [os.path.splitext(os.path.basename(p))[0] for p in dim_files]
    dims_feat_to_patches: List[Dict[str, Set[str]]] = []
    dims_schema_keys: List[Set[str]] = []
    for name, f in zip(dim_names, dim_files):
        raw = load_json(f)
        dims_feat_to_patches.append(normalize_feature_dimension(raw, name, numeric_buckets=args.numeric_buckets))
        dims_schema_keys.append(extract_all_feature_keys(raw))

    report_lines: List[str] = []
    report_lines.append("APCA Methods Prediction Result Report")
    if args.results_layout == "merge_xl":
        report_lines.append(f"Method: {', '.join(args.methods)}  |  Cross Validation: {args.cv_mode}")
    else:
        report_lines.append(f"Method: {', '.join(args.methods)}  |  Dataset: {args.dataset}  |  Division: {args.division_mode}")

    # Cross-dimension unified analysis when enabled
    if args.cross_dim_joint and len(dim_names) >= 1:
        methods = list(per_method_preds.keys())
        if args.mix_all:
            # Mixed: singles + joints (within-dim and cross-dim) across all dimensions in one ranked list
            write_section_header(report_lines, f"Cross Dimension (Mixing Single Feature and Composite Feature, K={args.max_joint})")
            items = []  # (name, err, total, joint_k, render_line)
            if len(methods) == 1:
                m = methods[0]
                preds = per_method_preds[m]
                # Singles from all dimensions
                for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                    feat_universe = set(feat_map.keys()) | (dims_schema_keys[d_idx] or set())
                    for feat in sorted(feat_universe):
                        pset = feat_map.get(feat, set())
                        total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(pset, preds)
                        if not args.show_all_features and total == 0:
                            continue
                        if args.show_all_features or total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                            cname = f"{feat}"
                            line = f"{feat}  Total:{total}  Correct:{correct} (CC:{tp}, OO:{tn})  Wrong:{wrong} (CO:{fn}, OC:{fp})  Error Rate:{err*100:.1f}%"
                            items.append((cname, err, total, 1, line))
                # Joints for k=2..K (within and cross)
                if args.max_joint > 1:
                    # Build candidate features per dim by Top-K support to control explosion
                    per_dim_candidates = []
                    for feat_map in dims_feat_to_patches:
                        ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                        per_dim_candidates.append([f for f, _ in ranked])
                    # Within-dimension joints
                    for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                        cand = per_dim_candidates[d_idx]
                        for k in range(2, args.max_joint + 1):
                            for combo in itertools.combinations(cand, k):
                                inter = set.intersection(*(feat_map[c] for c in combo)) if combo else set()
                                total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                                if total == 0:
                                    continue
                                if total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                                    cname = " & ".join(combo)
                                    line = f"{cname}  Total:{total}  Correct:{correct} (CC:{tp}, OO:{tn})  Wrong:{wrong} (CO:{fn}, OC:{fp})  Error Rate:{err*100:.1f}%"
                                    items.append((cname, err, total, k, line))
                    # Cross-dimension pairs (k=2 across different dims)
                    if args.max_joint >= 2 and len(dim_names) >= 2:
                        for i in range(len(dim_names)):
                            for j in range(i + 1, len(dim_names)):
                                di, dj = dim_names[i], dim_names[j]
                                fi_map = dims_feat_to_patches[i]
                                fj_map = dims_feat_to_patches[j]
                                fi_cand = per_dim_candidates[i]
                                fj_cand = per_dim_candidates[j]
                                for fi in fi_cand:
                                    for fj in fj_cand:
                                        inter = fi_map.get(fi, set()) & fj_map.get(fj, set())
                                        total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                                        if total == 0:
                                            continue
                                        if total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                                            cname = f"{fi} & {fj}"
                                            line = f"{cname}  Total:{total}  Correct:{correct} (CC:{tp}, OO:{tn})  Wrong:{wrong} (CO:{fn}, OC:{fp})  Error Rate:{err*100:.1f}%"
                                            items.append((cname, err, total, 2, line))
                # Sort and output mixed
                items.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))
                report_lines.extend([it[4] for it in items])
            else:
                # Multi-method mixed across dimensions
                items = []
                # Singles across dims
                for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                    feat_universe = set(feat_map.keys()) | (dims_schema_keys[d_idx] or set())
                    for feat in sorted(feat_universe):
                        pset = feat_map.get(feat, set())
                        mstats = []
                        errs = []
                        for m in methods:
                            total, wrong, correct, err, *_ = evaluate_feature_set(pset, per_method_preds[m])
                            if total > 0:
                                errs.append(err)
                            mstats.append((m, total, err))
                        avg_err = sum(errs)/len(errs) if errs else 0.0
                        parts = [f"{m}: 错误率{e*100:.1f}% 总数{t}" for (m,t,e) in mstats if t>0]
                        if args.show_all_features or parts:
                            total_support = sum(t for (_,t,_) in mstats)
                            cname = f"{name}:{feat}"
                            items.append((cname, avg_err, total_support, 1, f"{cname}  |  " + ";  ".join(parts)))
                # Within-dimension joints k=2..K
                if args.max_joint > 1:
                    per_dim_candidates = []
                    for feat_map in dims_feat_to_patches:
                        ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                        per_dim_candidates.append([f for f, _ in ranked])
                    for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                        cand = per_dim_candidates[d_idx]
                        for k in range(2, args.max_joint + 1):
                            for combo in itertools.combinations(cand, k):
                                inter = set.intersection(*(feat_map[c] for c in combo)) if combo else set()
                                mstats = []
                                errs = []
                                for m in methods:
                                    total, wrong, correct, err, *_ = evaluate_feature_set(inter, per_method_preds[m])
                                    if total > 0:
                                        errs.append(err)
                                    mstats.append((m, total, err))
                                if not any(t>0 for (_,t,_) in mstats):
                                    continue
                                avg_err = sum(errs)/len(errs) if errs else 0.0
                                cname = f"{name}:" + " & ".join(combo)
                                parts = [f"{m}: Error Rate: {e*100:.1f}% Total: {t}" for (m,t,e) in mstats if t>0]
                                total_support = sum(t for (_,t,_) in mstats)
                                items.append((cname, avg_err, total_support, k, f"{cname}  |  " + ";  ".join(parts)))
                # Cross-dimension pairs (k=2 across different dims)
                if args.max_joint >= 2 and len(dim_names) >= 2:
                    per_dim_candidates = []
                    for feat_map in dims_feat_to_patches:
                        ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                        per_dim_candidates.append([f for f, _ in ranked])
                    for i in range(len(dim_names)):
                        for j in range(i + 1, len(dim_names)):
                            di, dj = dim_names[i], dim_names[j]
                            fi_map = dims_feat_to_patches[i]
                            fj_map = dims_feat_to_patches[j]
                            fi_cand = per_dim_candidates[i]
                            fj_cand = per_dim_candidates[j]
                            for fi in fi_cand:
                                for fj in fj_cand:
                                    inter = fi_map.get(fi, set()) & fj_map.get(fj, set())
                                    mstats = []
                                    errs = []
                                    for m in methods:
                                        total, wrong, correct, err, *_ = evaluate_feature_set(inter, per_method_preds[m])
                                        if total > 0:
                                            errs.append(err)
                                        mstats.append((m, total, err))
                                    if not any(t>0 for (_,t,_) in mstats):
                                        continue
                                    avg_err = sum(errs)/len(errs) if errs else 0.0
                                    cname = f"{fi} & {fj}"
                                    parts = [f"{m}: Error Rate: {e*100:.1f}% Total: {t}" for (m,t,e) in mstats if t>0]
                                    total_support = sum(t for (_,t,_) in mstats)
                                    items.append((cname, avg_err, total_support, 2, f"{cname}  |  " + ";  ".join(parts)))
                # Sort and output
                items.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))
                report_lines.extend([it[4] for it in items])

        else:
            # Non-mixed: output singles, then exact-k (k=2..K) across all dimensions
            if len(methods) == 1:
                m = methods[0]
                preds = per_method_preds[m]
                # Singles
                write_section_header(report_lines, "Cross Dimension (Single Feature)")
                rows_s: List[Tuple[str, float, int, Tuple[int,int,int,float,int,int,int,int]]] = []
                for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                    feat_universe = set(feat_map.keys()) | (dims_schema_keys[d_idx] or set())
                    for feat in sorted(feat_universe):
                        pset = feat_map.get(feat, set())
                        total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(pset, preds)
                        if not args.show_all_features and total == 0:
                            continue
                        if args.show_all_features or total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args_extreme_high)):
                            cname = f"{feat}"
                            rows_s.append((cname, err, total, (total, wrong, correct, err, tp, tn, fp, fn)))
                rows_s.sort(key=lambda x: (-x[1], -x[2], x[0]))
                for cname, err, total, stats in rows_s:
                    t, w, c, e, tp, tn, fp, fn = stats
                    report_lines.append(f"{cname}  Total:{t}  Correct:{c} (CC:{tp}, OO:{tn})  Wrong:{w} (CO:{fn}, OC:{fp})  Error Rate:{e*100:.1f}%")

                # exact-k joints (within and cross)
                if args.max_joint > 1:
                    # per-dim top-K candidates to bound combos
                    per_dim_candidates = []
                    for feat_map in dims_feat_to_patches:
                        ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                        per_dim_candidates.append([f for f, _ in ranked])
                    for k in range(2, args.max_joint + 1):
                        rows_k: List[Tuple[str, float, int, Tuple[int,int,int,float,int,int,int,int]]] = []
                        # within-dim
                        for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                            cand = per_dim_candidates[d_idx]
                            for combo in itertools.combinations(cand, k):
                                inter = set.intersection(*(feat_map[c] for c in combo)) if combo else set()
                                total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                                if total == 0:
                                    continue
                                if total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                                    cname = " & ".join(combo)
                                    rows_k.append((cname, err, total, (total, wrong, correct, err, tp, tn, fp, fn)))
                        # cross-dim pairs when k==2
                        if k == 2 and len(dim_names) >= 2:
                            for i in range(len(dim_names)):
                                for j in range(i + 1, len(dim_names)):
                                    di, dj = dim_names[i], dim_names[j]
                                    fi_map = dims_feat_to_patches[i]
                                    fj_map = dims_feat_to_patches[j]
                                    fi_cand = per_dim_candidates[i]
                                    fj_cand = per_dim_candidates[j]
                                    for fi in fi_cand:
                                        for fj in fj_cand:
                                            inter = fi_map.get(fi, set()) & fj_map.get(fj, set())
                                            total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                                            if total == 0:
                                                continue
                                            if total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                                                cname = f"{fi} & {fj}"
                                                rows_k.append((cname, err, total, (total, wrong, correct, err, tp, tn, fp, fn)))
                        if rows_k:
                            write_section_header(report_lines, f"Cross Dimension Composite(exact-{k})")
                            rows_k.sort(key=lambda x: (-x[1], -x[2], x[0]))
                            for cname, err, total, stats in rows_k:
                                t, w, c, e, tp, tn, fp, fn = stats
                                report_lines.append(f"{cname}  Total:{t}  Correct:{c} (CC:{tp}, OO:{tn})  Wrong:{w} (CO:{fn}, OC:{fp})  Error Rate:{e*100:.1f}%")
            else:
                # Multi-method non-mixed across dimensions
                # Singles
                write_section_header(report_lines, "Cross Dimension (Single Feature)")
                rows_s: List[Tuple[str, float, int, Dict[str, Tuple[int,int,int,float]]]] = []
                for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                    feat_universe = set(feat_map.keys()) | (dims_schema_keys[d_idx] or set())
                    for feat in sorted(feat_universe):
                        pset = feat_map.get(feat, set())
                        mstats = {}
                        totals = []
                        errs = []
                        include_ext = False
                        for m in methods:
                            total, wrong, correct, err, *_ = evaluate_feature_set(pset, per_method_preds[m])
                            mstats[m] = (total, wrong, correct, err)
                            if total > 0:
                                totals.append(total)
                                errs.append(err)
                            if args.keep_extreme and total > 0 and (err <= args.extreme_low or err >= args.extreme_high):
                                include_ext = True
                        support = max(totals) if totals else 0
                        if args.show_all_features or support >= args.min_samples or include_ext:
                            avg_err = sum(errs)/len(errs) if errs else 0.0
                            cname = f"{name}:{feat}"
                            rows_s.append((cname, avg_err, support, mstats))
                rows_s.sort(key=lambda x: (-x[1], -x[2], x[0]))
                for cname, avg_err, support, mstats in rows_s:
                    parts = []
                    for m in methods:
                        t, w, c, e = mstats[m]
                        if t == 0:
                            continue
                        parts.append(f"{m}: Error Rate: {e*100:.1f}% Total: {t}")
                    if parts:
                        report_lines.append(f"{cname}  |  " + ";  ".join(parts))

                # exact-k joints
                if args.max_joint > 1:
                    per_dim_candidates = []
                    for feat_map in dims_feat_to_patches:
                        ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                        per_dim_candidates.append([f for f, _ in ranked])
                    for k in range(2, args.max_joint + 1):
                        rows_k: List[Tuple[str, float, int, Dict[str, Tuple[int,int,int,float]]]] = []
                        # within-dim
                        for d_idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
                            cand = per_dim_candidates[d_idx]
                            for combo in itertools.combinations(cand, k):
                                inter = set.intersection(*(feat_map[c] for c in combo)) if combo else set()
                                mstats = {}
                                totals = []
                                errs = []
                                include_ext = False
                                for m in methods:
                                    total, wrong, correct, err, *_ = evaluate_feature_set(inter, per_method_preds[m])
                                    mstats[m] = (total, wrong, correct, err)
                                    if total > 0:
                                        totals.append(total)
                                        errs.append(err)
                                    if args.keep_extreme and total > 0 and (err <= args.extreme_low or err >= args.extreme_high):
                                        include_ext = True
                                support = max(totals) if totals else 0
                                if support >= args.min_samples or include_ext:
                                    avg_err = sum(errs)/len(errs) if errs else 0.0
                                    cname = f"{name}:" + " & ".join(combo)
                                    rows_k.append((cname, avg_err, support, mstats))
                        # cross-dim pairs when k==2
                        if k == 2 and len(dim_names) >= 2:
                            for i in range(len(dim_names)):
                                for j in range(i + 1, len(dim_names)):
                                    di, dj = dim_names[i], dim_names[j]
                                    fi_map = dims_feat_to_patches[i]
                                    fj_map = dims_feat_to_patches[j]
                                    fi_cand = per_dim_candidates[i]
                                    fj_cand = per_dim_candidates[j]
                                    for fi in fi_cand:
                                        for fj in fj_cand:
                                            inter = fi_map.get(fi, set()) & fj_map.get(fj, set())
                                            mstats = {}
                                            totals = []
                                            errs = []
                                            include_ext = False
                                            for m in methods:
                                                total, wrong, correct, err, *_ = evaluate_feature_set(inter, per_method_preds[m])
                                                mstats[m] = (total, wrong, correct, err)
                                                if total > 0:
                                                    totals.append(total)
                                                    errs.append(err)
                                                if args.keep_extreme and total > 0 and (err <= args.extreme_low or err >= args.extreme_high):
                                                    include_ext = True
                                            support = max(totals) if totals else 0
                                            if support >= args.min_samples or include_ext:
                                                avg_err = sum(errs)/len(errs) if errs else 0.0
                                                cname = f"{di}:{fi} & {dj}:{fj}"
                                                rows_k.append((cname, avg_err, support, mstats))
                        if rows_k:
                            write_section_header(report_lines, f"Cross Feature Composite (exact-{k})")
                            rows_k.sort(key=lambda x: (-x[1], -x[2], x[0]))
                            for cname, avg_err, support, mstats in rows_k:
                                parts = []
                                for m in methods:
                                    t, w, c, e = mstats[m]
                                    if t == 0:
                                        continue
                                    parts.append(f"{m}: Error Rate: {e*100:.1f}% Total: {t}")
                                if parts:
                                    report_lines.append(f"{cname}  |  " + ";  ".join(parts))

        # Finish cross-dimension unified analysis
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write("\n".join(report_lines))
        return

    # Single-dimension analysis (default path)
    for idx, (name, feat_map) in enumerate(zip(dim_names, dims_feat_to_patches)):
        methods = list(per_method_preds.keys())
        if args.mix_all:
            # Mixed output: single + exact-size joint, sorted by error rate with tie-breakers
            write_section_header(report_lines, f"Dimension: {name} (Mixing Single Feature and Composite Feature, K={args.max_joint})")
            feat_universe = set(feat_map.keys()) | (dims_schema_keys[idx] or set())
            items = []  # (name, err, total, joint_k, render_line)
            if len(methods) == 1:
                m = methods[0]
                preds = per_method_preds[m]
                # singles
                for feat in sorted(feat_universe):
                    pset = feat_map.get(feat, set())
                    total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(pset, preds)
                    if not args.show_all_features and total == 0:
                        continue
                    if args.show_all_features or total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                        line = f"{feat}  Total:{total}  Correct:{correct} (CC:{tp}, OO:{tn})  Wrong:{wrong} (CO:{fn}, OC:{fp})  Error Rate:{err*100:.1f}%"
                        items.append((feat, err, total, 1, line))
                # joints for k=2..K (within-dimension)
                if args.max_joint > 1:
                    ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                    candidates = [f for f, _ in ranked]
                    for k in range(2, args.max_joint + 1):
                        for combo in itertools.combinations(candidates, k):
                            inter = set.intersection(*(feat_map[kc] for kc in combo)) if combo else set()
                            total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                            if total == 0:
                                continue
                            if total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                                cname = " & ".join(combo)
                                line = f"{cname}  Total:{total}  Correct:{correct} (CC:{tp}, OO:{tn})  Wrong:{wrong} (CO:{fn}, OC:{fp})  Error Rate:{err*100:.1f}%"
                                items.append((cname, err, total, k, line))
                # cross-dimension pairs into mixed view
                if args.cross_dim_joint and len(dim_names) >= 2:
                    other_idxs = [j for j in range(len(dim_names)) if j != idx]
                    for j in other_idxs:
                        other_name = dim_names[j]
                        other_map = dims_feat_to_patches[j]
                        other_feats = sorted([f for f, s in other_map.items() if len(s) > 0])
                        for fi in sorted(feat_universe):
                            pset_i = feat_map.get(fi, set())
                            for fj in other_feats:
                                inter = pset_i & other_map.get(fj, set())
                                total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                                if total == 0:
                                    continue
                                if total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                                    cname = f"{name}:{fi} & {other_name}:{fj}"
                                    line = f"{cname}  Total:{total}  Correct:{correct} (CC:{tp}, OO:{tn})  Wrong:{wrong} (CO:{fn}, OC:{fp})  Error Rate:{err*100:.1f}%"
                                    items.append((cname, err, total, 2, line))
                # Sort: err desc, total desc, joint_k desc, name asc
                items.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))
                report_lines.extend([it[4] for it in items])
            else:
                # multi-method mixed view: list per-method compact stats on one line
                # singles
                for feat in sorted(feat_universe):
                    pset = feat_map.get(feat, set())
                    mstats = []
                    errs = []
                    for m in methods:
                        total, wrong, correct, err, *_ = evaluate_feature_set(pset, per_method_preds[m])
                        if total > 0:
                            errs.append(err)
                        mstats.append((m, total, err))
                    avg_err = sum(errs)/len(errs) if errs else 0.0
                    parts = [f"{m}: Error Rate: {e*100:.1f}% Total: {t}" for (m,t,e) in mstats if t>0]
                    if args.show_all_features or parts:
                        total_support = sum(t for (_,t,_) in mstats)
                        items.append((feat, avg_err, total_support, 1, f"{feat}  |  " + ";  ".join(parts)))
                # joints for k=2..K (within-dimension)
                if args.max_joint > 1:
                    ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                    candidates = [f for f, _ in ranked]
                    for k in range(2, args.max_joint + 1):
                        for combo in itertools.combinations(candidates, k):
                            inter = set.intersection(*(feat_map[kc] for kc in combo)) if combo else set()
                            mstats = []
                            errs = []
                            for m in methods:
                                total, wrong, correct, err, *_ = evaluate_feature_set(inter, per_method_preds[m])
                                if total > 0:
                                    errs.append(err)
                                mstats.append((m, total, err))
                            avg_err = sum(errs)/len(errs) if errs else 0.0
                            cname = " & ".join(combo)
                            parts = [f"{m}: Error Rate: {e*100:.1f}% Total: {t}" for (m,t,e) in mstats if t>0]
                            if parts:
                                total_support = sum(t for (_,t,_) in mstats)
                                items.append((cname, avg_err, total_support, k, f"{cname}  |  " + ";  ".join(parts)))
                # cross-dimension pairs into mixed view
                if args.cross_dim_joint and len(dim_names) >= 2:
                    other_idxs = [j for j in range(len(dim_names)) if j != idx]
                    for j in other_idxs:
                        other_name = dim_names[j]
                        other_map = dims_feat_to_patches[j]
                        other_feats = sorted([f for f, s in other_map.items() if len(s) > 0])
                        for fi in sorted(feat_universe):
                            pset_i = feat_map.get(fi, set())
                            for fj in other_feats:
                                inter = pset_i & other_map.get(fj, set())
                                per_m = []
                                per_err = []
                                for m in methods:
                                    total, wrong, correct, err, *_ = evaluate_feature_set(inter, per_method_preds[m])
                                    per_m.append((m, total, err))
                                    if total > 0:
                                        per_err.append(err)
                                if not any(t > 0 for (_, t, _) in per_m):
                                    continue
                                avg_err = sum(per_err) / len(per_err) if per_err else 0.0
                                cname = f"{name}:{fi} & {other_name}:{fj}"
                                parts = [f"{m}: Error Rate: {e*100:.1f}% Total: {t}" for (m, t, e) in per_m if t > 0]
                                total_support = sum(t for (_, t, _) in per_m)
                                items.append((cname, avg_err, total_support, 2, f"{cname}  |  " + ";  ".join(parts)))
                # Sort: avg_err desc, support desc, joint_k desc, name asc
                items.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))
                report_lines.extend([it[4] for it in items])
        else:
            # Non-mixed: output k=1..K separately (1=single features)
            write_section_header(report_lines, f"Dimension: {name} (Single Feature)")
            section = analyze_single_dimension(
                name, feat_map, per_method_preds,
                args.min_samples, args.keep_extreme, args.extreme_low, args.extreme_high,
                schema_keys=dims_schema_keys[idx], show_all_features=args.show_all_features
            )
            report_lines.extend(section)

            # Within-dimension joints for k=2..K (exact-size per k)
            for k in range(2, args.max_joint + 1):
                # Inline exact-k generation to align with mixed behavior for single-method
                methods_here = list(per_method_preds.keys())
                if len(methods_here) == 1:
                    m = methods_here[0]
                    preds = per_method_preds[m]
                    ranked = top_k_features_by_support(feat_map, args.max_features_per_dim)
                    candidates = [f for f, _ in ranked]
                    rows: List[Tuple[str, float, int, Tuple[int, int, int, float, int, int, int, int]]] = []
                    for combo in itertools.combinations(candidates, k):
                        inter = set.intersection(*(feat_map[c] for c in combo)) if combo else set()
                        total, wrong, correct, err, tp, tn, fp, fn = evaluate_feature_set(inter, preds)
                        if total == 0:
                            continue
                        if total >= args.min_samples or (args.keep_extreme and (err <= args.extreme_low or err >= args.extreme_high)):
                            rows.append((" & ".join(combo), err, total, (total, wrong, correct, err, tp, tn, fp, fn)))
                    # Sort: error desc, total desc, name asc
                    rows.sort(key=lambda x: (-x[1], -x[2], x[0]))
                    if rows:
                        write_section_header(report_lines, f"Dimension: {name} (Composite within Dimension, exact-{k})")
                        for cname, err, total, stats in rows:
                            t, w, c, e, tp, tn, fp, fn = stats
                            report_lines.append(f"{cname}  Total:{t}  Correct:{c} (CC:{tp}, OO:{tn})  Wrong:{w} (CO:{fn}, OC:{fp})  Error Rate:{e*100:.1f}%")
                else:
                    joint_k = analyze_within_dimension_joint(
                        name, feat_map, per_method_preds,
                        k, args.min_samples,
                        args.keep_extreme, args.extreme_low, args.extreme_high,
                        args.max_features_per_dim
                    )
                    if joint_k:
                        write_section_header(report_lines, f"Dimension: {name} (Composite within Dimension, exact-{k})")
                        report_lines.extend(joint_k)

    # Cross-dimension pairs
    if args.cross_dim_joint and len(dim_names) >= 2:
        write_section_header(report_lines, "Cross Dimension Composite (Paired)")
        cross = analyze_cross_dim_pairs(
            dim_names, dims_feat_to_patches, per_method_preds,
            args.min_samples, args.keep_extreme, args.extreme_low, args.extreme_high,
            args.max_features_per_dim
        )
        report_lines.extend(cross)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))


if __name__ == "__main__":
    main()
