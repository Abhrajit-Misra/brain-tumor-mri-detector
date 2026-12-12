"""Phase 5: generate the 3 Grad-CAM gallery figures (correct tumor /
correct no-tumor / wrong prediction) into outputs/gradcam_samples/.

Selection (deterministic, from the FROZEN Phase 4 outputs - this script
never recomputes test metrics and never re-runs the test set; it reads
``outputs/test_predictions.csv`` + ``outputs/worst_mistakes.csv`` and runs
the model only on the 3 selected images to draw their heatmaps, exactly
as Phase 5 prescribes):

- correct tumor: a correct ``glioma`` prediction whose confidence is
  closest to 90% (representative, not a saturated 99.99% cherry-pick)
- correct no-tumor: a correct ``notumor`` prediction closest to 90%
- wrong prediction: rank 1 of worst_mistakes.csv (most-confident error)

For each sample the fresh single-image prediction must agree with the
Phase 4 CSV record (same predicted label; confidence within 0.5pp -
single-image vs batch-32 GPU runs differ by tiny numeric jitter). Each
figure is the standard 3-panel Grad-CAM figure from ``src.gradcam``:
original | heatmap | overlay, titled true/predicted/confidence, where
the heatmap shows regions most influential to the prediction.

Also writes ``outputs/phase5_gradcam_samples.json`` (selection manifest
+ simple heatmap location stats for the eye-check: peak position,
mean heat, and mean heat in the outer 10% border frame vs the centre -
a high border/centre ratio would flag possible border-glow shortcut
behaviour worth noting by eye).

Run:  python scripts/generate_gradcam_samples.py
Disclaimer: For education only - not a medical diagnosis tool.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import OUTPUTS_DIR, PROJECT_ROOT
from src.predict import load_predictor, predict_with_gradcam

PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
WORST_PATH = OUTPUTS_DIR / "worst_mistakes.csv"
SAMPLES_DIR = OUTPUTS_DIR / "gradcam_samples"
MANIFEST_PATH = OUTPUTS_DIR / "phase5_gradcam_samples.json"
TARGET_CONFIDENCE_PCT = 90.0
CONFIDENCE_TOLERANCE_PP = 0.5

# Human eye-check of the figures this script generated (Phase 5 pitfall
# pass, architecture.md §7), recorded here so the committed code carries
# the observation, not just the script. Wording rule: regions most
# influential to the prediction - never a detected tumor area.
EYE_CHECK_NOTES = {
    "correct_tumor": (
        "Broad central glow over brain tissue, peak left of centre; it does "
        "NOT tightly outline one obvious visible lesion - the heatmap is "
        "coarse. No dominant border/corner glow (border-frame mean below "
        "centre mean). Distinct from the other two heatmaps."
    ),
    "correct_notumor": (
        "Glow centred on midline/deep-brain structures, fading toward the "
        "edges; no border glow. Shows where the model looked for the "
        "notumor call - not proof of correct reasoning."
    ),
    "wrong_prediction": (
        "Glow over the upper-central brain for the (wrong) meningioma call "
        "at 99.3% confidence: a confident error - high confidence is not "
        "correctness. No border/watermark glow dominance."
    ),
}


def _closest_to_target(rows: list[dict], true_label: str) -> dict:
    candidates = [
        r for r in rows
        if r["true_label"] == true_label and r["correct"] == "True"
    ]
    if not candidates:
        raise ValueError(f"no correct {true_label!r} predictions in {PREDICTIONS_PATH}")
    return min(
        candidates,
        key=lambda r: abs(float(r["confidence_pct"]) - TARGET_CONFIDENCE_PCT),
    )


def _heatmap_stats(heatmap: np.ndarray) -> dict:
    """Simple location stats for the eye-check (not a quality score)."""
    heat = np.asarray(heatmap, dtype=np.float32)
    peak_row, peak_col = np.unravel_index(int(np.argmax(heat)), heat.shape)
    h, w = heat.shape
    border = max(1, int(round(0.10 * min(h, w))))
    frame = np.concatenate([
        heat[:border].ravel(), heat[-border:].ravel(),
        heat[:, :border].ravel(), heat[:, -border:].ravel(),
    ])
    centre = heat[border:-border or None, border:-border or None] if border else heat
    return {
        "peak_row_frac": round(float(peak_row) / max(h - 1, 1), 4),
        "peak_col_frac": round(float(peak_col) / max(w - 1, 1), 4),
        "mean": round(float(heat.mean()), 4),
        "max": round(float(heat.max()), 4),
        "border_frame_mean": round(float(frame.mean()), 4),
        "centre_mean": round(float(centre.mean()), 4),
    }


def main() -> int:
    import matplotlib.pyplot as plt

    pred_rows = list(csv.DictReader(PREDICTIONS_PATH.open(encoding="utf-8", newline="")))
    worst_rows = list(csv.DictReader(WORST_PATH.open(encoding="utf-8", newline="")))
    if not worst_rows:
        raise ValueError(f"no rows in {WORST_PATH}; Phase 4 must run first")

    selected = [
        ("correct_tumor", _closest_to_target(pred_rows, "glioma")),
        ("correct_notumor", _closest_to_target(pred_rows, "notumor")),
        ("wrong_prediction", worst_rows[0]),  # rank 1: most-confident error
    ]

    predictor = load_predictor()
    print(
        f"checkpoint={predictor.checkpoint_path} epoch={predictor.checkpoint.get('epoch')} "
        f"device={predictor.device} image_size={predictor.image_size}"
    )

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest_samples = []
    failures: list[str] = []

    for kind, row in selected:
        image_path = PROJECT_ROOT / row["file"]
        stem = image_path.stem
        if kind == "wrong_prediction":
            name = f"wrong_prediction_{row['true_label']}-to-{row['predicted_label']}_{stem}.png"
        else:
            name = f"{kind}_{row['true_label']}_{stem}.png"
        out_path = SAMPLES_DIR / name

        result = predict_with_gradcam(
            predictor, image_path, true_label=row["true_label"]
        )
        result["figure"].savefig(out_path, dpi=150)
        plt.close(result["figure"])

        csv_conf = float(row["confidence_pct"])
        fresh_conf = float(result["confidence_pct"])
        agrees = (
            result["predicted_label"] == row["predicted_label"]
            and abs(fresh_conf - csv_conf) <= CONFIDENCE_TOLERANCE_PP
            and (result["predicted_label"] == row["true_label"])
            == (row["correct"] == "True")
        )
        stats = _heatmap_stats(result["heatmap"])
        entry = {
            "kind": kind,
            "image_file": row["file"],
            "figure_file": f"outputs/gradcam_samples/{name}",
            "true_label": row["true_label"],
            "predicted_label_csv_phase4": row["predicted_label"],
            "predicted_label_fresh": result["predicted_label"],
            "confidence_pct_csv_phase4": csv_conf,
            "confidence_pct_fresh": fresh_conf,
            "correct_csv_phase4": row["correct"] == "True",
            "selection_rule": (
                "worst_mistakes.csv rank 1 (most-confident error)"
                if kind == "wrong_prediction"
                else f"correct {row['true_label']} closest to {TARGET_CONFIDENCE_PCT:.0f}% confidence"
            ),
            "heatmap_stats": stats,
            "eye_check_note": EYE_CHECK_NOTES.get(kind, ""),
            "agrees_with_phase4_csv": agrees,
        }
        manifest_samples.append(entry)
        status = "PASS" if agrees else "FAIL"
        print(f"{status} {kind}: {row['file']} true={row['true_label']} "
              f"pred={result['predicted_label']} conf={fresh_conf:.2f}% "
              f"(csv {csv_conf:.2f}%) -> {out_path}")
        print(f"     heatmap peak at (row {stats['peak_row_frac']:.2f}, col "
              f"{stats['peak_col_frac']:.2f}), border-frame mean "
              f"{stats['border_frame_mean']:.3f} vs centre mean {stats['centre_mean']:.3f}")
        if not agrees:
            failures.append(f"{kind}: fresh prediction disagrees with Phase 4 CSV")

    manifest = {
        "phase": 5,
        "checkpoint": str(predictor.checkpoint_path.relative_to(PROJECT_ROOT)),
        "checkpoint_epoch": predictor.checkpoint.get("epoch"),
        "image_size": predictor.image_size,
        "device": predictor.device,
        "samples": manifest_samples,
        "note": (
            "Selected from frozen Phase 4 CSVs; fresh single-image predictions "
            "must match the CSV predicted label (confidence within 0.5pp). "
            "Heatmap = regions most influential to the prediction. "
            "For education only - not a medical diagnosis tool."
        ),
        "passed": not failures,
        "failures": failures,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH}")
    if failures:
        print("FAIL:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS: 3 Grad-CAM sample figures generated and consistent with Phase 4 CSVs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
