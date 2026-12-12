"""Streamlit GUI for the brain-tumor MRI classifier (Phase 5: real model).

Run with:  streamlit run app/app.py

Predictions, confidences and Grad-CAM heatmaps come from the frozen best
checkpoint (models/best_model.pth) through the shared ``src.predict``
module - the same preprocessing as the Phase 4 test evaluation, so the
GUI can never drift from evaluation. Metrics come from
``outputs/results.json`` (the single Phase 4 test run); the Gallery tab
shows the saved figures in ``outputs/gradcam_samples/``.

Disclaimer: For education only - not a medical diagnosis tool.
"""

import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

# --- Shared constants (frozen in src/config.py) ---------------------------
# Add the project root to sys.path so `src.config` can be found when the
# app is started from anywhere. If that import fails (e.g. torch is still
# installing, since src/config.py imports torch), fall back to local
# copies of the same frozen values so the app still runs.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.config import BEST_CHECKPOINT_PATH, CLASS_NAMES, DISCLAIMER, RESULTS_JSON_PATH
    from src.predict import load_predictor, predict_with_gradcam

    PREDICT_IMPORT_ERROR = None
except ImportError as exc:  # torch/grad-cam not ready: Metrics/Gallery still work
    CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]
    DISCLAIMER = "For education only — not a medical diagnosis tool."
    RESULTS_JSON_PATH = PROJECT_ROOT / "outputs" / "results.json"
    BEST_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_model.pth"
    load_predictor = None
    predict_with_gradcam = None
    PREDICT_IMPORT_ERROR = str(exc)

OUTPUTS_DIR = RESULTS_JSON_PATH.parent
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB upload cap


@st.cache_resource(show_spinner="Loading the trained model (best_model.pth)...")
def load_cached_predictor():
    """Load models/best_model.pth once (strict, weights_only=True) and reuse.

    All images flow through src.predict, whose preprocessing (eval
    transform at the checkpoint's image size) is identical to Phase 4.
    """
    return load_predictor()


def _pct(value):
    """Format 0.92, 92 or 92.0 as a percent string; '—' if missing."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if 0.0 <= number <= 1.0:
        return f"{number * 100:.1f}%"
    return f"{number:.1f}%"


def _first_value(data, *keys):
    """Return the first present, non-None value among keys, else None."""
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def show_predict_tab(predictor, model_error=None):
    st.header("Predict — upload an MRI")
    st.write(
        "The prediction, confidence % and Grad-CAM heatmap below come from "
        "the trained model (best checkpoint by validation F1). The heatmap "
        "shows regions most influential to the prediction."
    )
    if predictor is None:
        st.error(
            "The trained model could not be loaded, so predictions are "
            "unavailable right now. "
            + (f"({model_error}) " if model_error else "")
            + "Diagnose from a terminal with: "
            ".venv\\Scripts\\python.exe -m src.predict <image>"
        )
        return

    uploaded = st.file_uploader(
        "Upload a brain MRI image (jpg / jpeg / png, max 10 MB)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is None:
        st.info("Upload an image to see the model's prediction, confidence % and heatmap.")
        return

    # Validate type and size before trying to open the file.
    suffix = Path(uploaded.name).suffix.lower().lstrip(".")
    if suffix not in ALLOWED_EXTENSIONS:
        st.error(
            f"Unsupported file type '.{suffix}'. Please upload a jpg, jpeg or png image."
        )
        return

    data = uploaded.getvalue()
    if len(data) > MAX_UPLOAD_BYTES:
        st.error("That file is over the 10 MB size limit. Please upload a smaller image.")
        return

    # A bad/corrupt file must show a friendly error, never crash the app.
    try:
        image = Image.open(BytesIO(data))
        image.load()  # force decoding now, inside the try block
        image = image.convert("RGB")
    except Exception:  # PIL raises several different errors for bad files
        st.error("Sorry, that file could not be read as an image. Please try another jpg/jpeg/png.")
        return

    st.image(image, caption="Uploaded MRI preview", width="stretch")

    # Real prediction + Grad-CAM via the shared src.predict module
    # (identical preprocessing to the Phase 4 evaluation).
    try:
        result = predict_with_gradcam(predictor, image, true_label="unknown")
    except Exception as exc:  # friendly error, never crash the app
        st.error(
            f"Sorry, prediction failed for that image "
            f"({type(exc).__name__}: {exc}). Please try another jpg/jpeg/png."
        )
        return

    col_label, col_conf = st.columns(2)
    with col_label:
        st.metric("Predicted class (this image)", result["predicted_label"])
    with col_conf:
        st.metric("Confidence (this image)", f"{result['confidence_pct']:.1f}%")

    st.write("All-class probabilities for this image (%):")
    st.bar_chart(
        {
            name: round(result["probabilities"][name] * 100, 1)
            for name in CLASS_NAMES
        }
    )

    fig = result["figure"]
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Grad-CAM: regions most influential to the prediction (coarse "
        "explanation aid - not a tumor outline, not a diagnosis)."
    )
    st.caption(
        "Confidence % above is for this one image only - it is NOT the "
        "test accuracy % (see the Metrics tab)."
    )
    st.caption(DISCLAIMER)


def show_metrics_tab():
    st.header("Metrics — final test-set results")

    if not RESULTS_JSON_PATH.exists():
        st.info(
            "No final test results yet. These numbers will appear here after "
            "Phase 4 runs the single final evaluation and writes "
            "outputs/results.json. Nothing is shown here until those real results exist."
        )
    else:
        try:
            with open(RESULTS_JSON_PATH, encoding="utf-8") as fh:
                results = json.load(fh)
        except Exception:
            st.error("Found outputs/results.json but could not read it. Please check the file.")
            return

        accuracy = _first_value(results, "accuracy", "accuracy_pct", "accuracy_percent")
        macro_f1 = _first_value(results, "macro_f1", "macro F1", "f1_macro")
        weighted_f1 = _first_value(results, "weighted_f1", "weighted F1", "f1_weighted")

        col_acc, col_macro, col_weighted = st.columns(3)
        with col_acc:
            st.metric("Test accuracy", _pct(accuracy))
        with col_macro:
            st.metric("Macro F1", _pct(macro_f1))
        with col_weighted:
            st.metric("Weighted F1", _pct(weighted_f1))

        # Per-class table: results.json schema is produced in Phase 4, so
        # accept a per-class dict under a few likely key names.
        per_class = _first_value(
            results, "per_class", "per-class", "classification_report"
        )
        if isinstance(per_class, dict) and per_class:
            rows = []
            for class_name, values in per_class.items():
                if class_name in ("accuracy", "macro avg", "weighted avg"):
                    continue  # summary rows are already shown as metrics above
                if isinstance(values, dict):
                    row = {"class": class_name}
                    for key, val in values.items():
                        row["f1" if key == "f1-score" else key] = val
                    rows.append(row)
                else:
                    rows.append({"class": class_name, "f1": values})
            if rows:
                st.subheader("Per-class metrics")
                st.dataframe(rows, width="stretch")
        else:
            st.info("No per-class table found in results.json yet.")
            st.json(results)

    confusion_path = OUTPUTS_DIR / "confusion_matrix.png"
    if confusion_path.exists():
        st.subheader("Confusion matrix")
        st.image(
            str(confusion_path),
            caption="Confusion matrix (rows = true class, columns = predicted class)",
            width="stretch",
        )


def show_gallery_tab():
    st.header("Grad-CAM Gallery")
    st.write(
        "Saved heatmap figures from the trained model: one correct tumor "
        "case, one correct no-tumor case, and one wrong prediction (the "
        "most-confident error from the final test run). Each figure: "
        "original | heatmap | overlay. The heatmap shows regions most "
        "influential to the prediction - it is not a tumor outline."
    )

    samples_dir = OUTPUTS_DIR / "gradcam_samples"
    sample_files = []
    if samples_dir.is_dir():
        sample_files = sorted(
            p for p in samples_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )

    def _caption(path):
        if path.name.startswith("correct_tumor"):
            return "Correct tumor prediction: " + path.name
        if path.name.startswith("correct_notumor"):
            return "Correct no-tumor prediction: " + path.name
        if path.name.startswith("wrong_prediction"):
            return (
                "Wrong prediction (most-confident test error): " + path.name
            )
        return path.name

    if sample_files:
        for path in sample_files:
            st.image(str(path), caption=_caption(path), width="stretch")
    else:
        st.info(
            "No sample figures found yet. Generate them with: "
            "python scripts/generate_gradcam_samples.py "
            "(writes outputs/gradcam_samples/)."
        )

    st.caption(DISCLAIMER)


def show_about_tab():
    st.header("About")
    st.write(
        "Dataset: [Brain Tumor MRI Dataset on Kaggle]"
        "(https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) "
        "(`masoudnickparvar/brain-tumor-mri-dataset`)."
    )

    st.subheader("Method (in 5 bullets)")
    st.write("- **Task:** image classification — one label per MRI (glioma, meningioma, pituitary, or notumor).")
    st.write("- **Transfer learning:** pretrained EfficientNet-B0 backbone with a new 4-class head trained on this dataset.")
    st.write("- **Honest split:** train / validation / test are separated first (test locked away), and augmentation is applied to training images only.")
    st.write("- **Checkpointing:** the model with the best validation F1 is kept (fixed seed 42), then the test set is used once for the final score.")
    st.write("- **Heatmaps:** Grad-CAM (Predict + Gallery tabs) shows the regions most influential to each prediction; confidence % for one image is shown separately from test accuracy %.")

    st.subheader("Limitations")
    st.write("- Education project only — not clinically validated and not for medical use.")
    st.write("- Trained and tested on one public 2D MRI dataset; scans from other hospitals/scanners may mislead it.")
    st.write("- Closed 4-class output: there is no 'unknown / other' option, and confidence % is not a calibrated probability.")
    st.write("- Possible near-duplicate images in the public dataset can make scores look optimistic.")

    st.caption(DISCLAIMER)


def main():
    st.set_page_config(page_title="Brain Tumor MRI Classifier", layout="wide")

    # Load the real model once (cached). A load failure must not kill the
    # Metrics/Gallery/About tabs - only Predict needs the model.
    predictor = None
    model_error = PREDICT_IMPORT_ERROR
    if load_predictor is not None:
        try:
            predictor = load_cached_predictor()
        except Exception as exc:  # missing/corrupt checkpoint, etc.
            model_error = f"{type(exc).__name__}: {exc}"

    st.sidebar.title("Brain Tumor MRI Classifier")
    if predictor is not None:
        ckpt = predictor.checkpoint
        st.sidebar.write(
            f"Model status: loaded ({BEST_CHECKPOINT_PATH.name}, "
            f"epoch {ckpt.get('epoch')}, val macro F1 "
            f"{float(ckpt.get('val_f1') or 0.0):.4f}, "
            f"device {predictor.device}, {predictor.image_size}px)"
        )
    else:
        st.sidebar.error(
            "Model status: NOT loaded - predictions unavailable. "
            + (f"({model_error})" if model_error else "")
        )
    st.sidebar.caption(DISCLAIMER)

    st.title("Brain Tumor MRI Classification")
    st.caption(DISCLAIMER)

    tab_predict, tab_metrics, tab_gallery, tab_about = st.tabs(
        ["Predict", "Metrics", "Grad-CAM Gallery", "About"]
    )
    with tab_predict:
        show_predict_tab(predictor, model_error)
    with tab_metrics:
        show_metrics_tab()
    with tab_gallery:
        show_gallery_tab()
    with tab_about:
        show_about_tab()


# Streamlit executes this file top-to-bottom, so call main() directly.
main()
