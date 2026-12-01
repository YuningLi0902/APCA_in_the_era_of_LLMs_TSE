import json
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple, Set, Any
import os


def load_json(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def normalize_feature_dimension(raw: Dict[str, Any], dim_name: str, numeric_buckets: bool = False) -> Dict[str, Set[str]]:
    """
    Normalize a feature dimension into mapping: feature_key -> set(patch_paths).

    Accepts per-patch values:
    - list of strings: ["feat_A", "feat_B"]
    - dict of booleans: {"feat_A": true, "feat_B": false}
    - dict of scalar/enums: {"k1": 3, "k2": "if"}
      * booleans: only True treated as presence of key
      * numerics: by default (>0) treated as presence of key; if numeric_buckets=True, also add bucket key "k1=3"
      * others: become categorical key "k2=if"
    - scalar: -> single categorical feature "{dim_name}={value}"
    """
    feat_to_patches: Dict[str, Set[str]] = defaultdict(set)
    for patch, val in raw.items():
        patch = canonical_patch_path(patch)
        if val is None:
            continue
        if isinstance(val, list):
            for feat in val:
                if feat is None:
                    continue
                feat_to_patches[str(feat)].add(patch)
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, bool):
                    if v:
                        feat_to_patches[str(k)].add(patch)
                elif isinstance(v, (int, float)):
                    # Numeric: presence if value > 0 (do not cast away fractional signals).
                    fv = float(v)
                    if fv > 0.0:
                        feat_to_patches[str(k)].add(patch)
                        if numeric_buckets:
                            iv = int(v)
                            feat_to_patches[f"{k}={iv}"].add(patch)
                else:
                    feat_to_patches[f"{k}={v}"].add(patch)
        else:
            feat_to_patches[f"{dim_name}={val}"].add(patch)
    return feat_to_patches


def top_k_features_by_support(feat_to_patches: Dict[str, Set[str]], k: int) -> List[Tuple[str, int]]:
    counts = [(feat, len(patches)) for feat, patches in feat_to_patches.items()]
    counts.sort(key=lambda x: x[1], reverse=True)
    return counts[:k]


def safe_ratio(numer: int, denom: int) -> float:
    return float(numer) / denom if denom > 0 else 0.0


def format_line(dim: str, feat_key: str, total: int, wrong: int, correct: int, error_rate: float) -> str:
    return (
        f"特征: [{dim}] {feat_key}；错误预测率：{error_rate*100:.1f}%；"
        f"正确预测率：{(1-error_rate)*100:.1f}%；错误预测补丁数：{wrong}个；"
        f"正确预测补丁数：{correct}个；包含该特征补丁总数：{total}"
    )


def canonical_patch_path(path: str) -> str:
    """
    Normalize a patch path to a canonical form for joining with feature keys/results.
    Rule: if contains 'datasets', keep from 'datasets/...' onward; else keep as-is.
    Always use forward slashes.
    """
    s = str(path).replace('\\', '/')
    parts = s.split('/')
    if 'datasets' in parts:
        idx = parts.index('datasets')
        s = '/'.join(parts[idx:])
    return s


def extract_all_feature_keys(raw: Dict[str, Any]) -> Set[str]:
    """
    Extract the union set of feature keys present in a dimension schema, independent of presence value.
    - For dict values: collect keys (ignore values), e.g., {"wrapsIf": 0} -> "wrapsIf".
    - For list values: collect items as keys.
    - For scalars: ignored (no generic key to collect).
    """
    keys: Set[str] = set()
    for _, val in raw.items():
        if val is None:
            continue
        if isinstance(val, dict):
            for k in val.keys():
                keys.add(str(k))
        elif isinstance(val, list):
            for item in val:
                if item is not None:
                    keys.add(str(item))
        else:
            # scalar: not collected
            pass
    return keys
