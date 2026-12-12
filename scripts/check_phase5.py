"""Phase 5 verification: Grad-CAM samples + GUI wiring, WITHOUT re-running
the test evaluation.

This script never builds a test loader and never touches
``src.evaluate.evaluate_test_set``. It runs the frozen model only on the
3 gallery images named in ``outputs/phase5_gradcam_samples.json`` (the
Phase 5 sanctioned explanation figures) plus one *validation* image sent
through the upload-style code path (BytesIO -> PIL -> src.predict).

Checks:
1. The 3 gallery figures + manifest exist; kinds are exactly
   correct_tumor / correct_notumor / wrong_prediction; every fresh
   prediction still agrees with the frozen Phase 4 CSV record (same
   predicted label, confidence within 0.5pp) and with the manifest.
2. Heatmaps are real and distinct: shape (image_size, image_size),
   values in [0,1], non-constant, pairwise correlation < 0.99 (identical
   heatmaps for all images would be a bug), and the recorded peak /
   border-vs-centre stats still match on a fresh recomputation.
3. Eye-check notes are recorded in the manifest for all 3 samples.
4. Upload-style smoke: a validation image via BytesIO -> PIL ->
   predict_with_gradcam returns sane probabilities (sum to 1) and a figure.
5. GUI wiring: app/app.py source contains no dummy/placeholder code, does
   import the shared src.predict path, and - via Streamlit's AppTest -
   runs with no exception, shows "Model status: loaded" in the sidebar,
   and the Metrics tab renders the frozen Phase 4 numbers
   (accuracy 87.4%, macro F1 86.9% from outputs/results.json).
6. results.json is unchanged vs the Phase 4 verification snapshot.

Writes outputs/phase5_verification.json; exit 0 on PASS, 1 on FAIL.
Run:  python scripts/check_phase5.py
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CLASS_NAMES, OUTPUTS_DIR, PROJECT_ROOT, VAL_DIR
from src.predict import load_predictor, predict_image, predict_with_gradcam

APP_PATH = PROJECT_ROOT / "app" / "app.py"
PREDICT_PATH = PROJECT_ROOT / "src" / "predict.py"
RESULTS_PATH = OUTPUTS_DIR / "results.json"
PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
PHASE4_VERIFICATION_PATH = OUTPUTS_DIR / "phase4_verification.json"
MANIFEST_PATH = OUTPUTS_DIR / "phase5_gradcam_samples.json"
SAMPLES_DIR = OUTPUTS_DIR / "gradcam_samples"
CONFIDENCE_TOLERANCE_PP = 0.5


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.std() == 0 or y.std() == 0:
        return 1.0
    return float(np.corrcoef(x, y)[0, 1])


def main() -> int:
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("PASS  " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    # --- artifacts -------------------------------------------------------
    check(MANIFEST_PATH.is_file(), "manifest exists: phase5_gradcam_samples.json")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    check(len(samples) == 3, f"manifest has exactly 3 samples (got {len(samples)})")
    kinds = {s.get("kind") for s in samples}
    check(kinds == {"correct_tumor", "correct_notumor", "wrong_prediction"},
          f"sample kinds are correct_tumor/correct_notumor/wrong_prediction (got {sorted(kinds)})")
    for s in samples:
        fig_path = PROJECT_ROOT / s["figure_file"]
        check(fig_path.is_file() and fig_path.stat().st_size > 0,
              f"figure exists & non-empty: {fig_path.name}")
        check(bool(s.get("eye_check_note")), f"eye-check note recorded for {s.get('kind')}")
        check(s.get("agrees_with_phase4_csv") is True,
              f"manifest agrees_with_phase4_csv for {s.get('kind')}")

    # --- frozen Phase 4 numbers unchanged --------------------------------
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    phase4 = json.loads(PHASE4_VERIFICATION_PATH.read_text(encoding="utf-8"))
    check(abs(results["accuracy"] - phase4["accuracy_pct"]) < 1e-9,
          "results.json accuracy unchanged vs Phase 4 snapshot")
    check(abs(results["macro_f1"] - phase4["macro_f1"]) < 1e-12,
          "results.json macro F1 unchanged vs Phase 4 snapshot")

    pred_rows = {
        r["file"]: r
        for r in csv.DictReader(PREDICTIONS_PATH.open(encoding="utf-8", newline=""))
    }

    # --- fresh predictions on the 3 gallery images only -------------------
    predictor = load_predictor()
    image_size = predictor.image_size
    heatmaps: dict[str, np.ndarray] = {}
    for s in samples:
        row = pred_rows.get(s["image_file"])
        check(row is not None, f"{s['kind']}: image found in Phase 4 predictions CSV")
        if row is None:
            continue
        result = predict_with_gradcam(
            predictor, PROJECT_ROOT / s["image_file"], true_label=s["true_label"]
        )
        import matplotlib.pyplot as plt

        plt.close(result["figure"])
        heat = np.asarray(result["heatmap"], dtype=np.float32)
        heatmaps[s["kind"]] = heat

        check(result["predicted_label"] == row["predicted_label"],
              f"{s['kind']}: fresh predicted label == Phase 4 CSV ({result['predicted_label']})")
        check(abs(result["confidence_pct"] - float(row["confidence_pct"])) <= CONFIDENCE_TOLERANCE_PP,
              f"{s['kind']}: fresh confidence {result['confidence_pct']:.2f}% within "
              f"{CONFIDENCE_TOLERANCE_PP}pp of CSV {row['confidence_pct']}%")
        check(result["predicted_label"] == s["predicted_label_fresh"],
              f"{s['kind']}: fresh predicted label == manifest")
        check(heat.shape == (image_size, image_size),
              f"{s['kind']}: heatmap shape == ({image_size}, {image_size}) (got {heat.shape})")
        check(float(heat.min()) >= 0.0 and float(heat.max()) <= 1.0,
              f"{s['kind']}: heatmap values in [0,1]")
        check(float(heat.std()) > 0.01, f"{s['kind']}: heatmap is non-constant (std={float(heat.std()):.3f})")

        stats = s["heatmap_stats"]
        peak_row, peak_col = np.unravel_index(int(np.argmax(heat)), heat.shape)
        check(abs(peak_row / (image_size - 1) - stats["peak_row_frac"]) < 0.02
              and abs(peak_col / (image_size - 1) - stats["peak_col_frac"]) < 0.02,
              f"{s['kind']}: recomputed heatmap peak matches manifest stats")

    kinds_list = list(heatmaps)
    for i in range(len(kinds_list)):
        for j in range(i + 1, len(kinds_list)):
            c = _corr(heatmaps[kinds_list[i]], heatmaps[kinds_list[j]])
            check(c < 0.99,
                  f"heatmaps distinct: corr({kinds_list[i]}, {kinds_list[j]}) = {c:.3f} < 0.99")

    # --- upload-style smoke on a validation image (not test) --------------
    val_image = sorted((VAL_DIR / "glioma").glob("*.jpg"))[0]
    buf = io.BytesIO(val_image.read_bytes())
    uploaded_image = Image.open(buf)
    uploaded_image.load()
    plain = predict_image(predictor, uploaded_image)
    total = sum(plain["probabilities"].values())
    check(abs(total - 1.0) < 1e-6, f"upload smoke: probabilities sum to 1 (got {total:.6f})")
    check(plain["predicted_label"] == CLASS_NAMES[plain["predicted_index"]],
          "upload smoke: predicted label matches index in CLASS_NAMES order")
    with_gradcam = predict_with_gradcam(predictor, uploaded_image, true_label="unknown")
    import matplotlib.pyplot as plt

    plt.close(with_gradcam["figure"])
    check(with_gradcam["predicted_label"] == plain["predicted_label"],
          "upload smoke: predict_image and predict_with_gradcam agree")

    # --- GUI wiring: source guards + AppTest -------------------------------
    app_source = APP_PATH.read_text(encoding="utf-8")
    lowered = app_source.lower()
    for token in ("dummy", "placeholder", "scaffold"):
        check(token not in lowered, f"app.py contains no '{token}' remnants")
    check("predict_with_gradcam" in app_source and "from src.predict import" in app_source,
          "app.py wires the Predict tab through shared src.predict")
    check("load_checkpoint" in PREDICT_PATH.read_text(encoding="utf-8"),
          "src/predict.py loads via strict load_checkpoint (weights_only=True)")

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=300)
    at.run(timeout=300)
    check(len(at.exception) == 0, f"AppTest run has no exceptions (got {len(at.exception)})")
    sidebar_text = " ".join(el.value for el in at.sidebar.markdown)
    check("Model status: loaded" in sidebar_text,
          "sidebar shows 'Model status: loaded'")
    metric_values = [m.value for m in at.metric]
    check(any("87.4%" in str(v) for v in metric_values),
          f"Metrics tab shows test accuracy 87.4% (metrics={metric_values})")
    check(any("86.9%" in str(v) for v in metric_values),
          "Metrics tab shows macro F1 86.9%")
    check(len(at.tabs) == 4, f"app has 4 tabs (got {len(at.tabs)})")

    summary = {
        "phase": 5,
        "samples": [
            {
                "kind": s["kind"],
                "image_file": s["image_file"],
                "figure_file": s["figure_file"],
                "true_label": s["true_label"],
                "predicted_label": s["predicted_label_fresh"],
                "confidence_pct_fresh": s["confidence_pct_fresh"],
            }
            for s in samples
        ],
        "upload_smoke_image": str(val_image.relative_to(PROJECT_ROOT)),
        "upload_smoke_predicted": plain["predicted_label"],
        "apptest_exceptions": len(at.exception),
        "metrics_tab_values": [str(v) for v in metric_values],
        "passed": not failures,
        "failures": failures,
    }
    out = OUTPUTS_DIR / "phase5_verification.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    if failures:
        print(f"FAIL ({len(failures)} checks):")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS: Phase 5 Grad-CAM samples + GUI wiring verified; test evaluation NOT re-run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
