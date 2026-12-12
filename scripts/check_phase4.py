"""Phase 4 verification WITHOUT touching the test set again.

The single final test inference already ran (``python -m src.evaluate``).
This script audits the saved artifacts only — it never builds a test
loader and never runs the model on test images:

1. Recomputes accuracy / macro + weighted F1 / per-class P-R-F1 /
   confusion matrix from ``outputs/test_predictions.csv`` and compares
   them to ``outputs/results.json``.
2. Checks every predictions row: probabilities sum to 1, predicted label
   is the argmax, confidence % is the max probability, correct flag is
   consistent.
3. Checks ``outputs/worst_mistakes.csv`` is exactly the top-20 most
   confident wrong predictions from the predictions file.
4. Checks the confusion-matrix diagonal gives the reported accuracy and
   row sums give the reported support; checks the PNG and the
   classification report exist and match.
5. Loads the checkpoint with ``weights_only=True`` (metadata only) and
   confirms epoch / val F1 / class order / image size match results.json.

Writes outputs/phase4_verification.json; exit 0 on PASS, 1 on FAIL.
Run:  python scripts/check_phase4.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch

from src.config import (
    BEST_CHECKPOINT_PATH,
    CHECKPOINT_KEYS,
    CLASS_NAMES,
    DISCLAIMER,
    OUTPUTS_DIR,
)
from src.evaluate import classification_report_text, compute_metrics

RESULTS_PATH = OUTPUTS_DIR / "results.json"
PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
WORST_PATH = OUTPUTS_DIR / "worst_mistakes.csv"
REPORT_PATH = OUTPUTS_DIR / "classification_report.txt"
CONFUSION_PNG = OUTPUTS_DIR / "confusion_matrix.png"


def main() -> int:
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("PASS  " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    # --- artifacts exist --------------------------------------------------
    for path in (RESULTS_PATH, PREDICTIONS_PATH, WORST_PATH, REPORT_PATH, CONFUSION_PNG):
        check(path.is_file() and path.stat().st_size > 0, f"exists & non-empty: {path.name}")

    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    pred_rows = list(csv.DictReader(PREDICTIONS_PATH.open(encoding="utf-8", newline="")))
    worst_rows = list(csv.DictReader(WORST_PATH.open(encoding="utf-8", newline="")))

    check(len(pred_rows) == 1600, f"predictions rows == 1600 (got {len(pred_rows)})")
    check(results.get("num_test_images") == len(pred_rows),
          "results.json num_test_images matches predictions rows")
    check(results.get("class_names") == CLASS_NAMES, "class_names canonical order")
    check(results.get("disclaimer") == DISCLAIMER, "disclaimer text matches src.config")

    # --- recompute metrics from the predictions CSV ------------------------
    y_true = [r["true_label"] for r in pred_rows]
    y_pred = [r["predicted_label"] for r in pred_rows]
    recomputed = compute_metrics(y_true, y_pred, CLASS_NAMES)
    tol = 1e-9
    check(abs(recomputed["accuracy"] - results["accuracy"]) <= tol,
          f"accuracy recomputed {recomputed['accuracy']:.4f} == results {results['accuracy']:.4f}")
    check(abs(recomputed["macro_f1"] - results["macro_f1"]) <= tol, "macro F1 matches")
    check(abs(recomputed["weighted_f1"] - results["weighted_f1"]) <= tol, "weighted F1 matches")
    check(recomputed["confusion_matrix"] == results["confusion_matrix"],
          "confusion matrix matches")
    for name in CLASS_NAMES:
        for key in ("precision", "recall", "f1"):
            check(abs(recomputed["per_class"][name][key] - results["per_class"][name][key]) <= tol,
                  f"per-class {name}.{key} matches")

    # --- per-row consistency ------------------------------------------------
    bad_rows = 0
    for r in pred_rows:
        probs = {name: float(r[f"prob_{name}"]) for name in CLASS_NAMES}
        if abs(sum(probs.values()) - 1.0) > 1e-4:
            bad_rows += 1
        elif max(probs, key=probs.get) != r["predicted_label"]:
            bad_rows += 1
        elif abs(float(r["confidence_pct"]) - max(probs.values()) * 100.0) > 0.01:
            bad_rows += 1
        elif (r["true_label"] == r["predicted_label"]) != (r["correct"] == "True"):
            bad_rows += 1
    check(bad_rows == 0, f"all {len(pred_rows)} prediction rows internally consistent (bad={bad_rows})")

    # --- confusion matrix arithmetic ----------------------------------------
    matrix = results["confusion_matrix"]
    row_sums = [sum(row) for row in matrix]
    diag = sum(matrix[i][i] for i in range(len(CLASS_NAMES)))
    check(row_sums == [results["support"][n] for n in CLASS_NAMES],
          f"confusion row sums == support {row_sums}")
    check(abs(diag / sum(row_sums) * 100.0 - results["accuracy"]) < 1e-9,
          f"diagonal {diag}/{sum(row_sums)} == accuracy {results['accuracy']:.4f}%")

    # --- worst mistakes ---------------------------------------------------------
    wrong = sorted(
        (r for r in pred_rows if r["correct"] != "True"),
        key=lambda r: float(r["confidence_pct"]), reverse=True,
    )[:20]
    check(len(worst_rows) == len(wrong) == 20, "worst_mistakes has top-20 wrong rows")
    same = all(
        w["file"] == r["file"] and w["true_label"] == r["true_label"]
        and w["predicted_label"] == r["predicted_label"]
        and abs(float(w["confidence_pct"]) - float(r["confidence_pct"])) < 1e-9
        for w, r in zip(worst_rows, wrong)
    )
    check(same, "worst_mistakes == 20 most-confident errors from predictions")
    check(all(r["correct"] != "True" for r in worst_rows), "worst_mistakes rows are all mistakes")

    # --- classification report --------------------------------------------------
    regenerated = classification_report_text(results, CLASS_NAMES)
    check(REPORT_PATH.read_text(encoding="utf-8") == regenerated,
          "classification_report.txt matches regenerated report from results.json")

    # --- checkpoint metadata (weights_only, no inference) -----------------------
    ckpt = torch.load(BEST_CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    check(tuple(ckpt.keys()) == CHECKPOINT_KEYS, "checkpoint keys == CHECKPOINT_KEYS")
    check(int(ckpt["epoch"]) == results["checkpoint_epoch"], "checkpoint epoch matches results.json")
    check(abs(float(ckpt["val_f1"]) - results["checkpoint_val_macro_f1"]) < 1e-12,
          "checkpoint val F1 matches results.json")
    check(list(ckpt["class_names"]) == CLASS_NAMES, "checkpoint class order canonical")
    check(int(ckpt["config"]["image_size"]) == results["image_size"],
          "image_size in results matches checkpoint config")

    summary = {
        "phase": 4,
        "accuracy_pct": results["accuracy"],
        "macro_f1": results["macro_f1"],
        "weighted_f1": results["weighted_f1"],
        "per_class": results["per_class"],
        "support": results["support"],
        "num_test_images": results["num_test_images"],
        "confusion_matrix": matrix,
        "checkpoint_epoch": results["checkpoint_epoch"],
        "checkpoint_val_macro_f1": results["checkpoint_val_macro_f1"],
        "total_errors": sum(row_sums) - diag,
        "worst_mistake_top_file": worst_rows[0]["file"] if worst_rows else None,
        "worst_mistake_top_confidence_pct": (
            float(worst_rows[0]["confidence_pct"]) if worst_rows else None
        ),
        "passed": not failures,
        "failures": failures,
    }
    out = OUTPUTS_DIR / "phase4_verification.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    if failures:
        print(f"FAIL ({len(failures)} checks):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PASS: Phase 4 artifacts are internally consistent; test set NOT re-run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
