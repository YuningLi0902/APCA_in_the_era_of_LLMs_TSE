import os
import warnings
from typing import Dict, List, Tuple, Optional
try:
    from analyze.utils import canonical_patch_path
except Exception:
    from utils import canonical_patch_path

try:
    import openpyxl
except Exception:
    openpyxl = None


def _binary_label(value):
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("1", "true", "correct"):
            return 1
        if value in ("0", "false", "overfitting", "overfit", "incorrect", "wrong"):
            return 0
        return None
    return int(value) if value in (0, 1) else None


def _read_eval_xlsx(path: str) -> List[Tuple[str, int, int]]:
    """Read eval_result.xlsx -> list of (patch_path, label, prediction)."""
    if openpyxl is None:
        raise RuntimeError("openpyxl is required to read Excel files. Please install openpyxl.")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = []
    invalid_labels = invalid_predictions = 0
    try:
        for line, (patch, raw_label, raw_pred) in enumerate(
            wb.active.iter_rows(max_col=3, values_only=True), 1
        ):
            if not patch or (line == 1 and str(patch).lower().startswith("patch")
                             and "/" not in str(patch) and chr(92) not in str(patch)):
                continue
            label, pred = _binary_label(raw_label), _binary_label(raw_pred)
            invalid_labels += int(label is None)
            invalid_predictions += int(pred is None)
            if label is not None and pred is not None:
                rows.append((canonical_patch_path(patch), label, pred))
    finally:
        wb.close()
    if invalid_labels or invalid_predictions:
        warnings.warn(f"{path}: excluded rows with {invalid_labels} invalid labels and "
                      f"{invalid_predictions} invalid predictions", stacklevel=2)
    return rows


def load_method_predictions(results_root: str,
                            method: str,
                            dataset: str,
                            division_mode: str,
                            folds: Optional[List[int]] = None, *, require_all=False) -> Dict[str, Tuple[int, int]]:
    """
    Walk the standard output layout and merge predictions across folds/groups.
    Returns: { patch_path: (label, pred) }
    """
    if folds is None:
        folds = list(range(10))
    merged: Dict[str, Tuple[int, int]] = {}
    base = os.path.join(results_root, method, "output", f"train_on_{dataset}", division_mode)
    if method == "LLM4PatchCorrect" and os.path.isfile(os.path.join(base, "eval_result.xlsx")):
        return {patch: (label, pred) for patch, label, pred
                in _read_eval_xlsx(os.path.join(base, "eval_result.xlsx"))}
    for g in folds:
        eval_path = os.path.join(base, str(g), "eval_result", "eval_result.xlsx")
        if not os.path.isfile(eval_path):
            if require_all:
                raise FileNotFoundError(eval_path)
            continue
        for patch, label, pred in _read_eval_xlsx(eval_path):
            merged[patch] = (label, pred)
    return merged


def load_merge_cross_validation(results_root: str,
                                method: str,
                                cv_mode: str) -> Dict[str, Tuple[int, int]]:
    """
    Load predictions from result/merge_cross_validation layout:
      <results_root>/<method>/<method>_<cv_mode>.xlsx
    Expect at least 3 columns: patch_path, label, prediction. Detect headers if present.
    """
    merged: Dict[str, Tuple[int, int]] = {}
    xlsx_path = os.path.join(results_root, method, f"{method}_{cv_mode}.xlsx")
    rows = _read_eval_xlsx(xlsx_path)
    for patch, label, pred in rows:
        merged[patch] = (label, pred)
    return merged
