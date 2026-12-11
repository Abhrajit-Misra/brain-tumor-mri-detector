"""Streamlit GUI scaffold for the brain-tumor MRI classifier (Phase 2).

Run with:  streamlit run app/app.py

IMPORTANT (scaffold): there is no trained model yet. Every prediction,
probability and heatmap shown here is DUMMY / EXAMPLE ONLY data, clearly
labelled as such. Phase 5 wires in the real model, Grad-CAM and metrics.
"""

import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

# --- Shared constants (frozen in src/config.py) ---------------------------
# Add the project root to sys.path so `src.config` can be found when the
# app is started from anywhere. If that import fails (e.g. torch is still
# installing, since src/config.py imports torch), fall back to local
# copies of the same frozen values so this scaffold still runs.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.config import CLASS_NAMES, DISCLAIMER, RESULTS_JSON_PATH
except ImportError:  # torch (or src.config) not ready yet: use local defaults
    CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]
    DISCLAIMER = "For education only — not a medical diagnosis tool."
    RESULTS_JSON_PATH = PROJECT_ROOT / "outputs" / "results.json"

OUTPUTS_DIR = RESULTS_JSON_PATH.parent
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB upload cap

# Fixed dummy probabilities (sum to 1.0). EXAMPLE ONLY — not a real model.
DUMMY_PROBS = {
    "glioma": 0.62,
    "meningioma": 0.18,
    "pituitary": 0.12,
    "notumor": 0.08,
}


@st.cache_resource
def load_dummy_model_stub():
    """Phase 5 stub: replace this with real checkpoint loading.

    Loads nothing heavy. Phase 5 will load models/best_model.pth here
    (with weights_only=True) and cache it with @st.cache_resource.
    """
    return {"status": "scaffold (dummy predictions)", "checkpoint": None}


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


def make_placeholder_figure(image):
    """3-panel PLACEHOLDER figure: original | heatmap | overlay.

    Deterministic (a fixed centre 'blob', no randomness at all), so the
    scaffold looks the same every run. This is NOT Grad-CAM.
    """
    small = image.copy()
    small.thumbnail((256, 256))  # keep the placeholder figure light
    gray = np.asarray(small.convert("L"), dtype=float) / 255.0

    height, width = gray.shape
    yy, xx = np.mgrid[0:height, 0:width]
    sigma = max(height, width) * 0.25
    heat = np.exp(-((xx - width / 2) ** 2 + (yy - height / 2) ** 2) / (2 * sigma**2))

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Original (uploaded)")
    axes[1].imshow(heat, cmap="jet")
    axes[1].set_title("Placeholder heatmap")
    axes[2].imshow(gray, cmap="gray")
    axes[2].imshow(heat, cmap="jet", alpha=0.45)
    axes[2].set_title("Overlay (placeholder)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("PLACEHOLDER — dummy heatmap, not Grad-CAM (arrives Phase 5)")
    fig.tight_layout()
    return fig


def show_predict_tab():
    st.header("Predict — upload an MRI (scaffold / dummy mode)")
    st.warning(
        "Scaffold mode: predictions below are FIXED DUMMY values "
        "(EXAMPLE ONLY), not output from a trained model."
    )

    uploaded = st.file_uploader(
        "Upload a brain MRI image (jpg / jpeg / png, max 10 MB)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is None:
        st.info("Upload an image to see a preview and the dummy example output.")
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

    st.image(image, caption="Uploaded MRI preview", use_container_width=True)

    # Dummy prediction: fixed demo probabilities, clearly labelled.
    dummy_probs = {name: DUMMY_PROBS.get(name, 0.0) for name in CLASS_NAMES}
    predicted = max(dummy_probs, key=dummy_probs.get)
    confidence = dummy_probs[predicted]

    col_label, col_conf = st.columns(2)
    with col_label:
        st.metric("Dummy predicted class (EXAMPLE ONLY)", predicted)
    with col_conf:
        st.metric("Dummy confidence (EXAMPLE ONLY)", f"{confidence:.0%}")

    st.write("All-class probabilities (dummy demo values, EXAMPLE ONLY):")
    st.bar_chart({name: round(prob * 100, 1) for name, prob in dummy_probs.items()})

    fig = make_placeholder_figure(image)
    st.pyplot(fig)
    plt.close(fig)

    st.caption(DISCLAIMER)


def show_metrics_tab():
    st.header("Metrics — final test-set results")

    if not RESULTS_JSON_PATH.exists():
        st.info(
            "No final test results yet. These numbers will appear here after "
            "Phase 4 runs the single final evaluation and writes "
            "outputs/results.json. No dummy numbers are shown as if they were real."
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
                st.dataframe(rows, use_container_width=True)
        else:
            st.info("No per-class table found in results.json yet.")
            st.json(results)

    confusion_path = OUTPUTS_DIR / "confusion_matrix.png"
    if confusion_path.exists():
        st.subheader("Confusion matrix")
        st.image(
            str(confusion_path),
            caption="Confusion matrix (rows = true class, columns = predicted class)",
            use_container_width=True,
        )


def show_gallery_tab():
    st.header("Grad-CAM Gallery")
    st.info(
        "Real Grad-CAM sample figures arrive in Phase 5 (generated from the "
        "trained model). They will appear below — one correct tumor case, "
        "one correct no-tumor case, and one wrong prediction."
    )

    samples_dir = OUTPUTS_DIR / "gradcam_samples"
    sample_files = []
    if samples_dir.is_dir():
        sample_files = sorted(
            p for p in samples_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )

    if sample_files:
        for path in sample_files:
            st.image(str(path), caption=path.name, use_container_width=True)
    else:
        st.write("Waiting for Phase 5 sample figures:")
        st.write("- **Correct tumor** prediction — placeholder (Phase 5)")
        st.write("- **Correct no-tumor** prediction — placeholder (Phase 5)")
        st.write("- **Wrong** prediction — placeholder (Phase 5)")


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
    st.write("- **Heatmaps:** Grad-CAM shows the regions most influential to each prediction (Phase 5); confidence % is shown separately from test accuracy %.")

    st.subheader("Limitations")
    st.write("- Education project only — not clinically validated and not for medical use.")
    st.write("- Trained and tested on one public 2D MRI dataset; scans from other hospitals/scanners may mislead it.")
    st.write("- Closed 4-class output: there is no 'unknown / other' option, and confidence % is not a calibrated probability.")
    st.write("- Possible near-duplicate images in the public dataset can make scores look optimistic.")

    st.caption(DISCLAIMER)


def main():
    st.set_page_config(page_title="Brain Tumor MRI Classifier", layout="wide")
    load_dummy_model_stub()  # loads the cached dummy stub (Phase 5: real model)

    st.sidebar.title("Brain Tumor MRI Classifier")
    st.sidebar.write("Model status: scaffold (dummy predictions)")
    st.sidebar.caption(DISCLAIMER)

    st.title("Brain Tumor MRI Classification")
    st.caption(DISCLAIMER)

    tab_predict, tab_metrics, tab_gallery, tab_about = st.tabs(
        ["Predict", "Metrics", "Grad-CAM Gallery", "About"]
    )
    with tab_predict:
        show_predict_tab()
    with tab_metrics:
        show_metrics_tab()
    with tab_gallery:
        show_gallery_tab()
    with tab_about:
        show_about_tab()


# Streamlit executes this file top-to-bottom, so call main() directly.
main()
