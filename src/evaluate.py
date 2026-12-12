"""Metrics + result files for evaluation (Phase 4: single final test run).

Phase safety:
- Importing this module runs nothing. No test-set inference happens on
  import or at module load.
- ``evaluate_test_set()`` runs the full test-set inference loop exactly
  ONCE, on the frozen best checkpoint (saved by validation F1, seed 42),
  and refuses to run again over an existing results.json unless
  ``force=True`` is passed explicitly (the test-once guard).
- Never re-tune from test numbers. Tune on validation only.

Run the single final evaluation (Phase 4) with:
    python -m src.evaluate
Writes to outputs/: results.json, classification_report.txt,
confusion_matrix.png, test_predictions.csv (every image),
worst_mistakes.csv (most-confident wrong predictions first).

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

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from src.config import (
    BEST_CHECKPOINT_PATH,
    CLASS_NAMES,
    DEVICE,
    DISCLAIMER,
    IMAGE_SIZE,
    PROJECT_ROOT,
    RESULTS_JSON_PATH,
    SEED,
    USE_AMP,
)

__all__ = [
    "CLASS_NAMES",
    "compute_metrics",
    "save_results",
    "evaluate_test_set",
    "load_evaluation_model",
    "collect_predictions",
    "save_predictions_csv",
    "worst_mistakes",
    "save_worst_mistakes",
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
# Phase 4 — the SINGLE final evaluation on the locked test set
# ---------------------------------------------------------------------------

PREDICTIONS_FILENAME = "test_predictions.csv"
WORST_MISTAKES_FILENAME = "worst_mistakes.csv"
DEFAULT_WORST_MISTAKES_LIMIT = 20


def _relative_file(path: str | Path) -> str:
    """Project-relative path string when possible (portable CSVs/results).

    Lexical (unresolved) path first: ``data/`` may be a junction to a
    non-synced folder (architecture.md §5), and ``resolve()`` would follow
    it out of the project tree. The lexical path still opens correctly
    through the junction.
    """
    path = Path(path)
    absolute = path if path.is_absolute() else (PROJECT_ROOT / path)
    try:
        return str(absolute.relative_to(PROJECT_ROOT))
    except ValueError:
        pass
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def load_evaluation_model(
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load the frozen best checkpoint strictly; return (model, checkpoint).

    Uses ``src.gradcam.load_checkpoint`` (``weights_only=True``, exact
    CHECKPOINT_KEYS, canonical class order) and loads the state dict into a
    fresh EfficientNet-B0 (4-class head, pretrained=False — the trained
    weights fully define the model, so no download is needed). Loading
    happens BEFORE any test loader is built, so a bad checkpoint can never
    burn the single test-set use.
    """
    device_name = device or DEVICE
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else BEST_CHECKPOINT_PATH
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Phase 4 needs the frozen "
            "best checkpoint (models/best_model.pth) from Phase 3."
        )

    from src.gradcam import load_checkpoint
    from src.model import build_model

    model = build_model(num_classes=len(CLASS_NAMES), pretrained=False)
    checkpoint = load_checkpoint(ckpt_path, model=model, map_location=device_name)
    model.to(device_name)
    model.eval()
    return model, checkpoint


def collect_predictions(
    model: Any,
    loader: Any,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run inference over a (no-shuffle) loader; one record per image.

    Records carry: file (project-relative), filename, true/predicted index
    and label, confidence_pct (softmax % for the predicted class — NOT test
    accuracy %), correct flag, and per-class probabilities.

    The loader must iterate ``loader.dataset.samples`` in order with
    ``shuffle=False`` (both val and test loaders do); the alignment between
    batches and file paths is asserted sample-by-sample. Preprocessing is
    whatever transform the loader's dataset already carries — callers pass
    the eval transform (no augmentation), identical to validation.
    """
    import torch
    from torch.amp import autocast

    device_name = device or DEVICE
    dataset = getattr(loader, "dataset", None)
    samples = getattr(dataset, "samples", None)
    if samples is None:
        raise ValueError(
            "collect_predictions needs a BrainMRIDataset loader: file paths "
            "come from dataset.samples (in-order, shuffle=False)."
        )

    model.eval()
    records: list[dict[str, Any]] = []
    index = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device_name)
            with autocast(
                device_type="cuda", enabled=USE_AMP and device_name == "cuda"
            ):
                logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)
            confidences, predictions = probs.max(dim=1)
            prob_rows = probs.cpu().tolist()
            for true_idx, pred_idx, confidence, prob_row in zip(
                labels.tolist(),
                predictions.cpu().tolist(),
                confidences.cpu().tolist(),
                prob_rows,
            ):
                file_path, sample_label = samples[index]
                if int(sample_label) != int(true_idx):
                    raise RuntimeError(
                        "Loader order does not match dataset.samples at "
                        f"index {index}: sample label {sample_label} != "
                        f"batch label {true_idx}. Refusing to mislabel files."
                    )
                records.append(
                    {
                        "file": _relative_file(file_path),
                        "filename": Path(file_path).name,
                        "true_index": int(true_idx),
                        "true_label": CLASS_NAMES[int(true_idx)],
                        "predicted_index": int(pred_idx),
                        "predicted_label": CLASS_NAMES[int(pred_idx)],
                        "confidence_pct": float(confidence) * 100.0,
                        "correct": bool(int(pred_idx) == int(true_idx)),
                        "probabilities": {
                            name: float(prob_row[i])
                            for i, name in enumerate(CLASS_NAMES)
                        },
                    }
                )
                index += 1
            if index % 512 < len(labels):  # sparse progress for the log
                print(f"  ...{index}/{len(samples)} images scored")
    if index != len(samples):
        raise RuntimeError(f"Scored {index} images but dataset has {len(samples)}.")
    return records


def _record_csv_row(record: dict[str, Any]) -> dict[str, Any]:
    row = {
        "file": record["file"],
        "filename": record["filename"],
        "true_label": record["true_label"],
        "predicted_label": record["predicted_label"],
        "confidence_pct": round(float(record["confidence_pct"]), 4),
        "correct": bool(record["correct"]),
    }
    for name in CLASS_NAMES:
        row[f"prob_{name}"] = round(float(record["probabilities"][name]), 6)
    return row


def save_predictions_csv(
    records: Sequence[dict[str, Any]], output_path: str | Path
) -> Path:
    """Write every per-image prediction (lets anyone audit the metrics
    later without ever touching the test set again)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(_record_csv_row(records[0]).keys()) if records else [
        "file", "filename", "true_label", "predicted_label",
        "confidence_pct", "correct", *[f"prob_{n}" for n in CLASS_NAMES],
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(_record_csv_row(record))
    return output_path


def worst_mistakes(
    records: Sequence[dict[str, Any]], limit: int = DEFAULT_WORST_MISTAKES_LIMIT
) -> list[dict[str, Any]]:
    """Wrong predictions first, most confident (worst) first."""
    wrong = [r for r in records if not r["correct"]]
    wrong.sort(key=lambda r: float(r["confidence_pct"]), reverse=True)
    return wrong[:limit]


def save_worst_mistakes(
    records: Sequence[dict[str, Any]],
    output_path: str | Path,
    limit: int = DEFAULT_WORST_MISTAKES_LIMIT,
) -> Path:
    """Write the worst-mistakes list: rank, file, true, predicted, confidence."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank", "file", "filename", "true_label", "predicted_label",
        "confidence_pct", "correct",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rank, record in enumerate(
            worst_mistakes(records, limit=limit), start=1
        ):
            writer.writerow(
                {
                    "rank": rank,
                    "file": record["file"],
                    "filename": record["filename"],
                    "true_label": record["true_label"],
                    "predicted_label": record["predicted_label"],
                    "confidence_pct": round(float(record["confidence_pct"]), 4),
                    "correct": bool(record["correct"]),
                }
            )
    return output_path


def evaluate_test_set(
    checkpoint_path: str | Path | None = None,
    outputs_dir: str | Path | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    image_size: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run the SINGLE final evaluation on the locked test set (Phase 4).

    Steps: load frozen best checkpoint strictly (``weights_only=True``,
    best chosen by VALIDATION F1 in Phase 3) -> inference over the shipped
    Testing/ set (``data/processed/test``, no augmentation, image size from
    the checkpoint config so preprocessing matches training/validation
    exactly) -> ``compute_metrics`` -> write outputs/results.json,
    classification_report.txt, confusion_matrix.png (rows=true,
    cols=predicted), test_predictions.csv and worst_mistakes.csv.

    Test-once guard: if results.json already exists this raises
    FileExistsError unless ``force=True``. Never re-tune from these numbers.
    """
    import torch

    device_name = device or DEVICE
    outputs_dir_path = (
        Path(outputs_dir) if outputs_dir is not None else Path(RESULTS_JSON_PATH).parent
    )
    results_path = outputs_dir_path / "results.json"
    if results_path.is_file() and not force:
        raise FileExistsError(
            f"{results_path} already exists: the test set has already been "
            "evaluated once (Phase 4 rule: test touched once, at the end). "
            "Pass force=True only to deliberately overwrite that single run."
        )

    ckpt_path = (
        Path(checkpoint_path) if checkpoint_path is not None else BEST_CHECKPOINT_PATH
    )
    # Load + strictly check the checkpoint BEFORE building the test loader.
    model, checkpoint = load_evaluation_model(ckpt_path, device=device_name)
    ckpt_config = checkpoint.get("config", {}) or {}
    resolved_image_size = int(
        image_size or ckpt_config.get("image_size") or IMAGE_SIZE
    )
    resolved_batch_size = int(batch_size or ckpt_config.get("batch_size") or 32)

    from src.data import get_test_loader

    torch.manual_seed(SEED)
    test_loader = get_test_loader(
        batch_size=resolved_batch_size, image_size=resolved_image_size
    )
    print(
        f"Phase 4 final evaluation: checkpoint={_relative_file(ckpt_path)} "
        f"epoch={checkpoint.get('epoch')} val_f1={float(checkpoint.get('val_f1', 0)):.4f} "
        f"device={device_name} image_size={resolved_image_size} "
        f"batch_size={resolved_batch_size}"
    )
    print(f"Test images: {len(test_loader.dataset)} "
          f"class_counts={test_loader.dataset.class_counts} (no augmentation)")

    records = collect_predictions(model, test_loader, device=device_name)
    y_true = [r["true_index"] for r in records]
    y_pred = [r["predicted_index"] for r in records]
    metrics = compute_metrics(y_true, y_pred, CLASS_NAMES)

    support = {
        name: int(sum(row))
        for name, row in zip(CLASS_NAMES, metrics["confusion_matrix"])
    }
    enriched = dict(metrics)
    enriched.update(
        {
            "support": support,
            "num_test_images": len(records),
            "split": "test (shipped Testing/, evaluated once in Phase 4)",
            "checkpoint": _relative_file(ckpt_path),
            "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
            "checkpoint_val_macro_f1": float(checkpoint.get("val_f1", 0.0)),
            "image_size": resolved_image_size,
            "batch_size": resolved_batch_size,
            "device": device_name,
            "seed": SEED,
            "disclaimer": DISCLAIMER,
        }
    )

    paths = save_results(enriched, outputs_dir=outputs_dir_path)
    paths["predictions"] = save_predictions_csv(
        records, outputs_dir_path / PREDICTIONS_FILENAME
    )
    paths["worst_mistakes"] = save_worst_mistakes(
        records, outputs_dir_path / WORST_MISTAKES_FILENAME
    )

    print(
        f"TEST RESULTS (single final run): accuracy={metrics['accuracy']:.2f}% "
        f"macro_f1={metrics['macro_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f} "
        f"n={len(records)}"
    )
    for name in CLASS_NAMES:
        pc = metrics["per_class"][name]
        print(
            f"  {name}: precision={pc['precision']:.4f} recall={pc['recall']:.4f} "
            f"f1={pc['f1']:.4f} support={support[name]}"
        )
    for key, path in paths.items():
        print(f"Wrote {key}: {path}")
    return {"metrics": enriched, "records": records, "paths": paths}


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m src.evaluate`` runs the single Phase 4 evaluation."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="checkpoint path (default: models/best_model.pth)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing results.json (deliberate "
                             "second run only; default refuses — test once)")
    parser.add_argument("--device", type=str, default=None,
                        help="cuda/cpu (default: auto from src.config)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    args = parser.parse_args(argv)

    evaluate_test_set(
        checkpoint_path=args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        image_size=args.image_size,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
