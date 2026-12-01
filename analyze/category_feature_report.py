from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Set

try:
    from analyze.utils import (
        canonical_patch_path,
        load_json,
        normalize_feature_dimension,
    )
except Exception:  # pragma: no cover
    from utils import canonical_patch_path, load_json, normalize_feature_dimension


LLM_TOOLS: Set[str] = {"ChatRepair", "ReinFix", "ThinkRepair"}
CATEGORY_ORDER = ["llm", "dev", "other"]
CATEGORY_LABELS: Mapping[str, str] = {
    "llm": "LLM-based APR patch",
    "dev": "Developer patch",
    "other": "The rest APR patch",
}


DIMENSIONS: Sequence[Mapping[str, str]] = (
    {"file": "repair_patterns.json", "name": "Repair Pattern"},
    {"file": "patch_complexity.json", "name": "Patch Complexity"},
    {"file": "semantic_difference.json", "name": "Semantic Difference"},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Statistics for the number of patches from three different sources"
    )
    parser.add_argument(
        "--features-root",
        default=None,
        help="directory of collected features",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="output path of the report, default: reports/patch_category_feature_report.txt",
    )
    return parser.parse_args()


def detect_tool_from_patch(patch_path: str) -> str:
    filename = Path(patch_path).name
    if filename.endswith(".patch"):
        filename = filename[:-6]
    return filename.split("-")[-1]


def categorize_patch(patch_path: str) -> str:
    tool = detect_tool_from_patch(patch_path)
    if tool in LLM_TOOLS:
        return "llm"
    if tool == "dev":
        return "dev"
    return "other"


def count_features_for_dimension(
    raw_dimension: Mapping[str, object],
    dim_name: str,
) -> Dict[str, Dict[str, int]]:
    patch_categories: Dict[str, str] = {}
    category_totals: Dict[str, int] = {key: 0 for key in CATEGORY_ORDER}
    for patch_path in raw_dimension.keys():
        canonical = canonical_patch_path(patch_path)
        category = categorize_patch(patch_path)
        patch_categories[canonical] = category
        category_totals[category] += 1

    feature_to_patches = normalize_feature_dimension(raw_dimension, dim_name)
    feature_counts: Dict[str, MutableMapping[str, int]] = {
        key: defaultdict(int) for key in CATEGORY_ORDER
    }
    for feature, patches in feature_to_patches.items():
        for patch in patches:
            category = patch_categories.get(patch)
            if not category:
                continue
            feature_counts[category][feature] += 1

    return {
        category: {
            "__total__": category_totals[category],
            **{
                feature: count
                for feature, count in sorted(
                    feature_counts[category].items(),
                    key=lambda item: (-item[1], item[0]),
                )
            },
        }
        for category in CATEGORY_ORDER
    }


def build_report(
    features_root: Path,
    output_path: Path,
) -> None:
    lines: List[str] = []
    lines.append("Patch Feature Report")
    lines.append(f"Time：{datetime.now():%Y-%m-%d %H:%M:%S}")

    for dim in DIMENSIONS:
        dim_file = features_root / dim["file"]
        if not dim_file.is_file():
            raise FileNotFoundError(f"Fail to find feature file：{dim_file}")
        raw_dimension = load_json(str(dim_file))
        stats = count_features_for_dimension(raw_dimension, dim["name"])
        lines.append("")
        lines.append(f"维度：{dim['name']}（{dim_file.name}）")
        for category in CATEGORY_ORDER:
            label = CATEGORY_LABELS[category]
            cat_stats = stats[category]
            total = cat_stats.get("__total__", 0)
            lines.append(f"  Patch Category：{label}")
            lines.append(f"  Sample Number：{total}")
            feature_items = [
                (feature, count)
                for feature, count in cat_stats.items()
                if feature != "__total__"
            ]
            if not feature_items:
                lines.append("  Feature Statistics: None")
            else:
                lines.append("  Feature Statistics: ")
                for feature, count in feature_items:
                    ratio = (count / total * 100) if total else 0.0
                    lines.append(
                        f"    {feature}：{count}（{ratio:.2f}%）"
                    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    features_root = (
        Path(args.features_root)
        if args.features_root is not None
        else base_dir / "feature_collection"
    )
    output_path = (
        Path(args.output)
        if args.output is not None
        else base_dir / "reports" / "patch_category_feature_report.txt"
    )
    build_report(features_root, output_path)


if __name__ == "__main__":
    main()
