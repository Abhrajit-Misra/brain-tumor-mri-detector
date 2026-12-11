"""Metrics + result files for evaluation (Phase 2 skeleton; Phase 4 runs it).

Phase safety:
- Importing this module runs nothing. No test-set inference happens on
  import, on CLI run, or at module load.
- The full test-set inference loop is **Phase 4**; ``evaluate_test_set()``
  below is a clearly-marked stub raising NotImplementedError.
- The locked shipped ``Testing/`` set is used ONCE, at the end, on the
  frozen best checkpoint (saved by validation F1, seed 42). Never re-tune
  from test numbers.

Pure metrics (real + testable right now):
    metrics = compute_metrics(y_true, y_pred, CLASS_NAMES)
`y_true` / `y_pred`: lists of class indices (ints 0..3) — or canonical
    class-name strings, which are mapped through `class_names`.
Returned keys:
    accuracy        percent correct, 0–100 (NOT confidence %)
    macro_f1        macro F1 averaged per class, 0–1
    weighted_f1     F1 averaged per class weighted by support, 0–1
    per_class       {class_name: {precision, recall, f1}}
    confusion_matrix  list-of-lists ints; rows=true, cols=predicted;
                    diagonal=correct; order follows `class_names`.

`save_results(metrics, ...)` writes outputs/:
    results.json             accuracy, macro/weighted F1, per-class dict,
                             confusion matrix, class_names
    classification_report.txt  sklearn per-class + average table
    confusion_matrix.png       heatmap; rows=true, columns=predicted

Disclaimer: For education only — not a medical diagnosis tool.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from src.config import CLASS_NAMES, RESULTS_JSON_PATH

__all__ = [
    "CLASS_NAMES",
    "compute_metrics",
    "save_results",
    "evaluate_test_set",
    "classification_report_text",
    "plot_confusion_matrix",
]


# ---------------------------------------------------------------------------
# Pure metrics (no test-set access; no code runs on import)
# ---------------------------------------------------------------------------


def _sklearn_metrics() -> Any:
    """Import scikit-learn metrics on first use, with a clear error."""
    try:
        import sklearn.metrics as sk_metrics
    except ImportError as exc:  # scikit-learn still installing / missing
        raise ImportError(
            "scikit-learn is required for evaluation metrics. Install it "
            "with `pip install scikit-learn` (pip package name: "
            "scikit-learn; Python import name: sklearn). If it is already "
            f"installed, an underlying import failed: {exc}"
        ) from exc
    return sk_metrics


def _checked_class_names(class_names: Sequence[str] | None) -> list[str]:
    """Return canonical class-name list; validate simple mistakes early."""
    names = list(CLASS_NAMES if class_names is None else class_names)
    if not names:
        raise ValueError("class_names must contain at least one class name")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"class_names must be non-empty strings; got {names!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"class_names must be unique; got {names!r}")
    return names


def _labels_to_indices(
    values: Sequence[Any],
    class_names: list[str],
    arg_name: str,
) -> list[int]:
    """Validate class labels; accept ints 0..n-1 or class-name strings."""
    num_classes = len(class_names)
    name_to_idx = {name: idx for idx, name in enumerate(class_names)}
    out: list[int] = []

    for item in values:
        if isinstance(item, str):
            if item not in name_to_idx:
                raise ValueError(
                    f"{arg_name} contains unknown class name {item!r}; "
                    f"expected one of {class_names}"
                )
            out.append(name_to_idx[item])
            continue

        try:
            idx = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{arg_name} must contain integer class indices or class "
                f"names; got {item!r}"
            ) from exc

        if idx != item or isinstance(item, bool) or not 0 <= idx < num_classes:
            raise ValueError(
                f"{arg_name} contains invalid class index {item!r}; "
                f"expected integers in 0..{num_classes - 1} or names in "
                f"{class_names}"
            )
        out.append(idx)

    return out


def compute_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return accuracy %, F1 scores, per-class scores, confusion matrix.

    Pure metrics function (sklearn under the hood; no file or test-set I/O):
    - `y_true`, `y_pred`: equal-length lists. Items are integer class
      indices 0..n-1, or canonical class-name strings in `class_names`.
    - `class_names`: defaults to frozen CLASS_NAMES =
      ["glioma", "meningioma", "pituitary", "notumor"]. Order defines
      class indices and confusion-matrix row/column order.

    `accuracy` is in percent (0–100). F1 values are fractions (0–1).
    `confusion_matrix` rows = true class, columns = predicted class.
    `zero_division=0`: classes with no predictions/true samples score 0
    instead of raising or silently dropping.
    """
    names = _checked_class_names(class_names)
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    if len(y_true_list) != len(y_pred_list):
        raise ValueError(
            "y_true and y_pred must have equal length; got "
            f"{len(y_true_list)} vs {len(y_pred_list)}"
        )
    if not y_true_list:
        raise ValueError("y_true and y_pred must contain at least one sample")

    true_idx = _labels_to_indices(y_true_list, names, "y_true")
    pred_idx = _labels_to_indices(y_pred_list, names, "y_pred")

    sk = _sklearn_metrics()
    labels = list(range(len(names)))

    accuracy_pct = float(sk.accuracy_score(true_idx, pred_idx) * 100.0)
    macro_f1 = float(
        sk.f1_score(
            true_idx, pred_idx, labels=labels, average="macro", zero_division=0
        )
    )
    weighted_f1 = float(
        sk.f1_score(
            true_idx, pred_idx, labels=labels, average="weighted", zero_division=0
        )
    )

    precision_per_class = sk.precision_score(
        true_idx, pred_idx, labels=labels, average=None, zero_division=0
    )
    recall_per_class = sk.recall_score(
        true_idx, pred_idx, labels=labels, average=None, zero_division=0
    )
    f1_per_class = sk.f1_score(
        true_idx, pred_idx, labels=labels, average=None, zero_division=0
    )

    confusion = sk.confusion_matrix(true_idx, pred_idx, labels=labels)
    confusion_matrix: list[list[int]] = [
        [int(value) for value in row] for row in confusion.tolist()
    ]

    per_class: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(names):
        per_class[name] = {
            "precision": float(precision_per_class[idx]),
            "recall": float(recall_per_class[idx]),
            "f1": float(f1_per_class[idx]),
        }

    return {
        "accuracy": accuracy_pct,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix,
        "class_names": names,
    }


# ---------------------------------------------------------------------------
# Saving outputs/results.json + classification_report.txt + confusion_matrix.png
# ---------------------------------------------------------------------------


def _confusion_matrix_as_lists(confusion_matrix: Sequence[Sequence[Any]]) -> list[list[int]]:
    """Validate and convert confusion matrix to int list-of-lists."""
    matrix = [[int(value) for value in row] for row in confusion_matrix]
    if not matrix or any(len(row) != len(matrix) for row in matrix):
        raise ValueError("confusion_matrix must be a non-empty square matrix")
    n_classes = len(matrix)
    for row in matrix:
        for value in row:
            if value < 0:
                raise ValueError("confusion_matrix counts must be >= 0")
    if n_classes == 0:
        raise ValueError("confusion_matrix must not be empty")
    return matrix


def classification_report_text(
    metrics: dict[str, Any],
    class_names: Sequence[str] | None = None,
) -> str:
    """Return sklearn `classification_report` text from saved metrics.

    `metrics` must contain `confusion_matrix`. Rebuilds per-image counts
    from the matrix (rows=true, cols=predicted), which preserves every
    statistic in sklearn's per-class + macro + weighted report.
    """
    names = _checked_class_names(
        metrics.get("class_names") if class_names is None else class_names
    )
    matrix = _confusion_matrix_as_lists(metrics["confusion_matrix"])
    if len(matrix) != len(names):
        raise ValueError(
            f"confusion_matrix size {len(matrix)} != len(class_names) "
            f"{len(names)}"
        )

    sk = _sklearn_metrics()
    labels = list(range(len(names)))
    y_true_expanded: list[int] = []
    y_pred_expanded: list[int] = []

    for true_idx, row in enumerate(matrix):
        for pred_idx, count in enumerate(row):
            y_true_expanded.extend([true_idx] * count)
            y_pred_expanded.extend([pred_idx] * count)

    if not y_true_expanded:
        return "No samples in confusion matrix.\n"

    report = sk.classification_report(
        y_true_expanded,
        y_pred_expanded,
        labels=labels,
        target_names=names,
        digits=4,
        zero_division=0,
    )
    header = (
        "Classification report (per class + averages)\n"
        "Confusion matrix rows = true class; columns = predicted class.\n\n"
    )
    return header + report


def plot_confusion_matrix(
    confusion_matrix: Sequence[Sequence[Any]],
    class_names: Sequence[str],
    output_path: str | Path,
    title: str = "Confusion matrix (rows=true, cols=predicted)",
) -> Path:
    """Save a labelled confusion-matrix PNG (matplotlib); return its path."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to save confusion_matrix.png. Install "
            "it with `pip install matplotlib`."
        ) from exc

    names = _checked_class_names(class_names)
    matrix = _confusion_matrix_as_lists(confusion_matrix)
    if len(matrix) != len(names):
        raise ValueError(
            f"confusion_matrix size {len(matrix)} != len(class_names) "
            f"{len(names)}"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ticks = list(range(len(names)))
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted class",
        ylabel="True class",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    largest = max((value for row in matrix for value in row), default=0)
    threshold = largest / 2.0
    for row_idx, row in enumerate(matrix):
        for col_idx, value in enumerate(row):
            ax.text(
                col_idx,
                row_idx,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_results(
    metrics: dict[str, Any],
    class_names: Sequence[str] | None = None,
    outputs_dir: str | Path | None = None,
    results_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write results.json + classification_report.txt + confusion_matrix.png.

    `metrics`: output of ``compute_metrics(...)``.
    `class_names`: defaults to metrics["class_names"] or CLASS_NAMES.
    `outputs_dir`: defaults to outputs/ (RESULTS_JSON_PATH.parent).
    `results_path`: defaults to outputs_dir/results.json. Frozen project
        contract normally writes outputs/results.json
        (src.config.RESULTS_JSON_PATH).

    `results.json` shape:
      accuracy (%), macro_f1, weighted_f1, per_class
      {name: {precision, recall, f1}}, confusion_matrix rows=true /
      cols=predicted, class_names.

    Returns {"results_json": ..., "classification_report": ...,
             "confusion_matrix": ...}.
    """
    names = _checked_class_names(
        class_names
        if class_names is not None
        else metrics.get("class_names", list(CLASS_NAMES))
    )

    if outputs_dir is None:
        outputs_dir_path = Path(RESULTS_JSON_PATH).parent
    else:
        outputs_dir_path = Path(outputs_dir)
    outputs_dir_path.mkdir(parents=True, exist_ok=True)

    results_json_path = (
        Path(results_path) if results_path is not None else outputs_dir_path / "results.json"
    )
    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = outputs_dir_path / "classification_report.txt"
    confusion_path = outputs_dir_path / "confusion_matrix.png"

    results_to_write = dict(metrics)
    results_to_write["class_names"] = names
    results_to_write["confusion_matrix_note"] = "rows=true; cols=predicted"

    with results_json_path.open("w", encoding="utf-8") as fh:
        json.dump(results_to_write, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    report = classification_report_text(metrics, names)
    report_path.write_text(report, encoding="utf-8")

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        names,
        confusion_path,
    )

    return {
        "results_json": results_json_path,
        "classification_report": report_path,
        "confusion_matrix": confusion_path,
    }


# ---------------------------------------------------------------------------
# Phase 4 stub — full test-set inference loop is NOT implemented in Phase 2
# ---------------------------------------------------------------------------


def evaluate_test_set(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Phase 4 stub: run the SINGLE final evaluation on the locked test set.

    Phase 4 will (and only then):
      1. load ``models/best_model.pth`` with ``weights_only=True``
         (checkpoint keys in src.config.CHECKPOINT_KEYS; best checkpoint
         chosen by VALIDATION F1, never test);
      2. run inference over shipped locked ``Testing/`` / test set,
         no augmentation, preprocessing identical to validation;
      3. collect y_true / y_pred + per-image confidence;
      4. call ``compute_metrics(y_true, y_pred, CLASS_NAMES)``;
      5. call ``save_results(metrics, outputs_dir=outputs/)`` writing
         results.json + classification_report.txt + confusion_matrix.png;
      6. write worst-mistakes list (file, true, predicted, confidence)
         and Grad-CAM samples in Phase 5.

    Must never run on import. No test-set inference happens in Phase 2.
    Never re-tune from these numbers; test set is touched once at the end.
    """
    raise NotImplementedError(
        "Phase 4: full test-set inference loop is not implemented yet; "
        "test set remains locked. Use compute_metrics() on validation "
        "labels only during Phase 2, or implement Phase 4 explicitly."
    )
