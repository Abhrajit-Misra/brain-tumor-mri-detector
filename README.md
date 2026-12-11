# Brain Tumor MRI Detector

> **Status: BUILDING TONIGHT — deadline 12:00 (5-hour sprint).**
> Plan docs only so far; follow `phases.md` hour-by-hour.
> **For education only — not a medical diagnosis tool.**

## What it does (30 seconds)

Upload a brain MRI scan in the web GUI → get:

1. **Predicted type** — Glioma / Meningioma / Pituitary / No Tumor
2. **Confidence %** for that one image (e.g. "Glioma — 87%")
3. **Grad-CAM heatmap** — glow over the region the model relied on
4. **Metrics tab** — overall test accuracy %, F1 scores, confusion matrix

Dataset: [Kaggle "Brain Tumor MRI Dataset" by Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
(`Training/` + `Testing/`, classes `glioma / meningioma / pituitary / notumor`).

## Two percentages — never confuse them

| Percentage | Meaning | Example |
|---|---|---|
| Confidence % | For ONE uploaded image, how strongly the model believes its answer | Glioma — 87% |
| Test accuracy % | Over ALL unseen test images, fraction correct overall | 91% test accuracy |

## Method in 5 bullets

1. Verify ~7k images (corrupt/duplicate audit); keep shipped `Testing/`
   locked as the final test set; carve 10% validation from `Training/`.
2. Resize 224px (GPU) / 160px (CPU), normalise; augment training only.
3. Transfer learning: pretrained EfficientNet-B0, retrain head, then
   briefly fine-tune (CPU fallback: frozen features + head).
4. Evaluate **once** on the test set: accuracy %, macro F1,
   precision/recall per class, confusion matrix → `outputs/results.json`.
5. Grad-CAM heatmaps + Streamlit GUI (Predict / Metrics / Gallery / About):
   `streamlit run app/app.py`

## Results (fill from `outputs/results.json` — copy exactly, never invent)

| Metric | Value |
|---|---|
| Test accuracy | _TBD after final test run_ |
| Macro F1 | _TBD_ |
| Weighted F1 | _TBD_ |
| Per-class precision/recall/F1 | _see Metrics tab / classification report_ |

Screenshots (add tonight): GUI Predict view · Grad-CAM overlay ·
Metrics tab with confusion matrix.

## How to run (target state by 12:00)

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/app.py
```

## Limitations — read before quoting any number

- Educational demo, **not a medical device**; no clinical validity.
- Trained on one public 2D-slice dataset; other scanners/hospitals may
  fool it silently. It must pick one of the 4 classes — no "unknown".
- Confidence % is a softmax score, not a guaranteed probability.
- Grad-CAM shows where the model *looked*, not a tumor outline and not
  proof of correct reasoning. Full list: `AGENTS.md` §3 + `architecture.md`.

## Documents

`AGENTS.md` (master + subagent guide) · `architecture.md` (design) ·
`phases.md` (5-hour sprint) · this README (club-facing summary)
