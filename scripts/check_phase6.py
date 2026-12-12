"""Phase 6 verification: test & polish the Streamlit GUI end to end.

Fresh-session AppTest runs of ``app/app.py`` (the same code path the
``streamlit run app/app.py`` server executes) covering the Phase 6 spec:

1. Baseline (no upload): app runs with zero exceptions, 4 tabs, sidebar
   shows the loaded checkpoint (epoch 10, val macro F1 0.9325), Metrics
   tab shows the frozen Phase 4 numbers (accuracy 87.4%, macro/weighted
   F1 86.9%), the disclaimer is visible, and the confusion-matrix +
   gallery images render.
2. One correctly-predicted VALIDATION image per class
   (glioma / meningioma / pituitary / notumor; fixed Phase 6 probe picks,
   each asserted below by a fresh direct ``src.predict`` prediction):
   upload -> Predicted-class metric == true class, Confidence metric
   matches the direct prediction (display rounding only), no errors.
3. PNG-encoded upload of the notumor pick (jpg/jpeg/png support).
4. Known-wrong case (test ``Te-gl_205.jpg``, true glioma -> predicted
   meningioma at 99.3% in the frozen Phase 4 run): the GUI must show the
   same wrong answer with the same confidence - a confident error is
   reported honestly, never hidden.
5. Bad files: corrupt ``.jpg`` (text bytes) and truncated ``.jpg``
   (50% of a real file) -> friendly "could not be read as an image"
   error, zero exceptions, no prediction. Unsupported ``.gif`` ->
   Streamlit's own widget validation rejects it ("Invalid file
   extension") before app code runs; in a real browser the picker
   filters to jpg/jpeg/png, so this documents framework behaviour,
   not an app crash.
6. Huge file: valid >10 MB PNG (deterministic random noise) ->
   friendly "over the 10 MB size limit" error, zero exceptions, no
   prediction (size is checked before decoding).
7. Screenshots from the fresh-terminal server run exist and match the
   manifest ``outputs/phase6_screenshots.json`` (Predict overlay +
   Metrics/confusion matrix).
8. ``outputs/results.json`` unchanged vs the Phase 4 snapshot - this
   phase never re-runs the test evaluation; only single-image
   predictions on fixed picks (same sanctioned use as Phase 5).

Writes outputs/phase6_verification.json; exit 0 on PASS, 1 on FAIL.
Run:  python scripts/check_phase6.py
"""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: TkAgg crashes when figures are made/GC'd across AppTest threads

from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CLASS_NAMES, OUTPUTS_DIR, PROJECT_ROOT
from src.predict import load_predictor, predict_image

APP_PATH = PROJECT_ROOT / "app" / "app.py"
RESULTS_PATH = OUTPUTS_DIR / "results.json"
PHASE4_VERIFICATION_PATH = OUTPUTS_DIR / "phase4_verification.json"
SCREENSHOTS_PATH = OUTPUTS_DIR / "phase6_screenshots.json"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# Fixed Phase 6 probe picks: validation images (one per class) that the
# frozen best checkpoint predicts correctly. Frozen here so the GUI test
# is reproducible; each run re-asserts the fresh direct prediction.
VAL_CASES = [
    ("glioma", "data/processed/val/glioma/Tr-gl_1000.jpg"),
    ("meningioma", "data/processed/val/meningioma/Tr-me_1.jpg"),
    ("pituitary", "data/processed/val/pituitary/Tr-pi_1035.jpg"),
    ("notumor", "data/processed/val/notumor/Tr-no_10.jpg"),
]
WRONG_CASE = {
    "true_label": "glioma",
    "expected_predicted": "meningioma",
    "file": "data/processed/test/glioma/Te-gl_205.jpg",
    "csv_confidence_pct": 99.2688,  # frozen Phase 4 record (worst_mistakes rank 1)
}


def _fresh_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=300)
    at.run(timeout=300)
    return at


def _metrics(at) -> dict[str, str]:
    return {m.label: str(m.value) for m in at.metric}


def _errors(at) -> list[str]:
    return [str(e.value) for e in at.error]


def _parse_pct(text: str) -> float:
    return float(str(text).rstrip("%"))


def main() -> int:
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("PASS  " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    predictor = load_predictor()

    # --- frozen Phase 4 numbers unchanged --------------------------------
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    phase4 = json.loads(PHASE4_VERIFICATION_PATH.read_text(encoding="utf-8"))
    check(abs(results["accuracy"] - phase4["accuracy_pct"]) < 1e-9,
          "results.json accuracy unchanged vs Phase 4 snapshot")
    check(abs(results["macro_f1"] - phase4["macro_f1"]) < 1e-12,
          "results.json macro F1 unchanged vs Phase 4 snapshot")

    def expected_pct(value: float) -> str:
        return f"{value * 100:.1f}%" if 0.0 <= value <= 1.0 else f"{value:.1f}%"

    # --- 1. baseline run ---------------------------------------------------
    at = _fresh_app()
    check(len(at.exception) == 0, f"baseline: no exceptions (got {len(at.exception)})")
    tab_labels = [getattr(t, "label", None) for t in at.tabs]
    check(tab_labels == ["Predict", "Metrics", "Grad-CAM Gallery", "About"],
          f"baseline: 4 tabs Predict/Metrics/Gallery/About (got {tab_labels})")
    sidebar_text = " ".join(el.value for el in at.sidebar.markdown)
    check("Model status: loaded" in sidebar_text, "baseline: sidebar shows model loaded")
    check("best_model.pth" in sidebar_text and "epoch 10" in sidebar_text
          and "0.9325" in sidebar_text,
          "baseline: sidebar shows checkpoint epoch 10 / val F1 0.9325")
    metrics = _metrics(at)
    check(metrics.get("Test accuracy") == expected_pct(results["accuracy"]),
          f"baseline: Metrics test accuracy == results.json ({metrics.get('Test accuracy')})")
    check(metrics.get("Macro F1") == expected_pct(results["macro_f1"]),
          f"baseline: Metrics macro F1 == results.json ({metrics.get('Macro F1')})")
    check(metrics.get("Weighted F1") == expected_pct(results["weighted_f1"]),
          f"baseline: Metrics weighted F1 == results.json ({metrics.get('Weighted F1')})")
    check(len(at.dataframe) >= 1, "baseline: per-class metrics dataframe renders")
    check(len(at.image) >= 4,
          f"baseline: confusion matrix + 3 gallery images render (got {len(at.image)} images)")
    captions = " ".join(str(c.value) for c in at.caption)
    check("not a medical diagnosis tool" in captions, "baseline: disclaimer visible")
    check(any("Upload an image" in str(i.value) for i in at.info),
          "baseline: Predict tab prompts for an upload before any file is chosen")

    case_records: list[dict] = []

    def upload_case(kind: str, filename: str, data: bytes, mime: str) -> dict:
        at2 = _fresh_app()
        at2.file_uploader[0].set_value((filename, data, mime))
        at2.run(timeout=300)
        m = _metrics(at2)
        record = {
            "kind": kind,
            "filename": filename,
            "exceptions": len(at2.exception),
            "errors": _errors(at2),
            "predicted_metric": m.get("Predicted class (this image)"),
            "confidence_metric": m.get("Confidence (this image)"),
        }
        case_records.append(record)
        return record

    # --- 2. one validation image per class ---------------------------------
    for true_label, rel_file in VAL_CASES:
        path = PROJECT_ROOT / rel_file
        check(path.is_file(), f"{true_label}: probe pick exists ({rel_file})")
        if not path.is_file():
            continue
        direct = predict_image(predictor, path)
        check(direct["predicted_label"] == true_label,
              f"{true_label}: direct prediction == true class "
              f"({direct['predicted_label']} @ {direct['confidence_pct']:.1f}%)")
        rec = upload_case(f"val_{true_label}", path.name, path.read_bytes(),
                          "image/jpeg")
        check(rec["exceptions"] == 0, f"{true_label}: GUI upload runs with no exceptions")
        check(rec["predicted_metric"] == true_label,
              f"{true_label}: GUI predicted class == true class (got {rec['predicted_metric']})")
        if rec["confidence_metric"] is not None:
            shown = _parse_pct(rec["confidence_metric"])
            check(abs(shown - direct["confidence_pct"]) <= 0.15,
                  f"{true_label}: GUI confidence {shown}% matches direct "
                  f"{direct['confidence_pct']:.1f}% (display rounding)")
        check(rec["errors"] == [], f"{true_label}: GUI upload shows no errors")

    # --- 3. PNG-encoded upload ----------------------------------------------
    notumor_path = PROJECT_ROOT / VAL_CASES[-1][1]
    buf = io.BytesIO()
    Image.open(notumor_path).convert("RGB").save(buf, format="PNG")
    rec = upload_case("val_notumor_as_png", "Tr-no_10.png", buf.getvalue(),
                      "image/png")
    check(rec["exceptions"] == 0 and rec["predicted_metric"] == "notumor",
          f"png upload: predicts notumor with no exceptions (got {rec['predicted_metric']})")

    # --- 4. known-wrong case --------------------------------------------------
    wrong_path = PROJECT_ROOT / WRONG_CASE["file"]
    check(wrong_path.is_file(), "wrong case: known-wrong image exists")
    direct_wrong = predict_image(predictor, wrong_path)
    check(direct_wrong["predicted_label"] == WRONG_CASE["expected_predicted"],
          f"wrong case: direct prediction == meningioma (got {direct_wrong['predicted_label']})")
    rec = upload_case("known_wrong", wrong_path.name, wrong_path.read_bytes(),
                      "image/jpeg")
    check(rec["exceptions"] == 0, "wrong case: GUI upload runs with no exceptions")
    check(rec["predicted_metric"] == WRONG_CASE["expected_predicted"],
          f"wrong case: GUI honestly shows the WRONG label meningioma "
          f"(true glioma; got {rec['predicted_metric']})")
    if rec["confidence_metric"] is not None:
        shown = _parse_pct(rec["confidence_metric"])
        check(abs(shown - WRONG_CASE["csv_confidence_pct"]) <= 0.15,
              f"wrong case: GUI confidence {shown}% matches frozen Phase 4 CSV "
              f"{WRONG_CASE['csv_confidence_pct']}%")

    # --- 5. bad files ------------------------------------------------------------
    rec = upload_case("bad_corrupt_jpg", "bad.jpg", b"this is not an image",
                      "image/jpeg")
    check(rec["exceptions"] == 0, "bad corrupt jpg: no exceptions")
    check(any("could not be read as an image" in e for e in rec["errors"]),
          "bad corrupt jpg: friendly read-error shown")
    check(rec["predicted_metric"] is None, "bad corrupt jpg: no prediction shown")

    real_bytes = (PROJECT_ROOT / VAL_CASES[0][1]).read_bytes()
    truncated = real_bytes[: len(real_bytes) // 2]
    rec = upload_case("bad_truncated_jpg", "Tr-gl_1000.jpg", truncated,
                      "image/jpeg")
    check(rec["exceptions"] == 0, "bad truncated jpg: no exceptions")
    check(any("could not be read as an image" in e for e in rec["errors"]),
          "bad truncated jpg: friendly read-error shown")
    check(rec["predicted_metric"] is None, "bad truncated jpg: no prediction shown")

    at_gif = _fresh_app()
    at_gif.file_uploader[0].set_value(("x.gif", b"GIF89a......", "image/gif"))
    at_gif.run(timeout=300)
    gif_exc = " ".join(str(e.value) for e in at_gif.exception)
    check("Invalid file extension" in gif_exc,
          "unsupported .gif: Streamlit widget rejects it (Invalid file extension)")
    check(_metrics(at_gif).get("Predicted class (this image)") is None,
          "unsupported .gif: no prediction shown")
    case_records.append({
        "kind": "bad_unsupported_gif",
        "filename": "x.gif",
        "framework_exceptions": len(at_gif.exception),
        "framework_rejection": gif_exc,
        "note": "Streamlit validates the uploader type before app code runs; "
                "a real browser picker only offers jpg/jpeg/png.",
    })

    # --- 6. huge file ---------------------------------------------------------------
    rng = random.Random(42)
    huge_img = Image.frombytes("RGB", (1900, 1900), rng.randbytes(1900 * 1900 * 3))
    huge_buf = io.BytesIO()
    huge_img.save(huge_buf, format="PNG")
    huge_data = huge_buf.getvalue()
    check(len(huge_data) > MAX_UPLOAD_BYTES,
          f"huge fixture: valid PNG is {len(huge_data) / 1048576:.2f} MB (> 10 MB cap)")
    rec = upload_case("huge_png", "huge.png", huge_data, "image/png")
    check(rec["exceptions"] == 0, "huge file: no exceptions")
    check(any("over the 10 MB size limit" in e for e in rec["errors"]),
          "huge file: friendly size-limit error shown")
    check(rec["predicted_metric"] is None, "huge file: no prediction shown")

    # --- 7. screenshots from the fresh-terminal server run --------------------------
    check(SCREENSHOTS_PATH.is_file(), "screenshots manifest exists (phase6_screenshots.json)")
    screenshot_records = []
    if SCREENSHOTS_PATH.is_file():
        manifest = json.loads(SCREENSHOTS_PATH.read_text(encoding="utf-8"))
        screenshot_records = manifest.get("screenshots", [])
        kinds = {s.get("kind") for s in screenshot_records}
        check({"predict", "predict_overlay", "metrics", "metrics_confusion"} <= kinds,
              f"screenshots cover Predict overlay + Metrics/confusion (got {sorted(kinds)})")
        for s in screenshot_records:
            shot = PROJECT_ROOT / s["file"]
            check(shot.is_file() and shot.stat().st_size > 10_000,
                  f"screenshot exists & non-trivial: {s['file']}")
            if shot.is_file():
                with Image.open(shot) as opened:
                    check(opened.size == tuple(s["size"]),
                          f"screenshot size matches manifest: {s['file']} {opened.size}")

    # --- static guards ------------------------------------------------------------------
    app_source = APP_PATH.read_text(encoding="utf-8")
    check("MAX_UPLOAD_BYTES = 10 * 1024 * 1024" in app_source,
          "app.py enforces the 10 MB upload cap in code")
    config_path = PROJECT_ROOT / ".streamlit" / "config.toml"
    check(config_path.is_file()
          and "maxUploadSize = 10" in config_path.read_text(encoding="utf-8"),
          ".streamlit/config.toml caps server uploads at 10 MB (dropzone text agrees)")

    summary = {
        "phase": 6,
        "device": predictor.device,
        "image_size": predictor.image_size,
        "baseline": {
            "tabs": tab_labels,
            "metrics": metrics,
            "images_rendered": len(at.image),
            "sidebar_shows_loaded": "Model status: loaded" in sidebar_text,
        },
        "cases": case_records,
        "screenshots": screenshot_records,
        "passed": not failures,
        "failures": failures,
    }
    out = OUTPUTS_DIR / "phase6_verification.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    if failures:
        print(f"FAIL ({len(failures)} checks):")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS: Phase 6 GUI tests passed (fresh AppTest sessions; test evaluation NOT re-run).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
