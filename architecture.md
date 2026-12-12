# Architecture — System Design for the 5-Hour Sprint

## 1. Data flow

```
MRI image → resize (224 GPU / 160 CPU) → RGB → scale 0–1 → ImageNet normalise
          → CNN (EfficientNet-B0, pretrained) → 4 scores → softmax %
          ├─► label + confidence + per-class bars        (GUI Predict tab)
          └─► Grad-CAM: gradients of predicted class vs last conv block
                      → heatmap → jet overlay on original (GUI Predict/Gallery)
Offline once: same inference over locked Testing/ → accuracy %, macro F1,
precision/recall per class, confusion matrix → outputs/results.json
                      → shown in GUI Metrics tab + README table
```

Training: batches of `Training/` images (90%) → CrossEntropyLoss → Adam →
checkpoint by **validation** F1 (10% carved from Training, stratified,
seed 42). Augmentation (flip/rotate ±15°/brightness) applies to the
training transform **only**, after the split. Val/test/GUI share one
identical no-augmentation transform — mismatch there silently wrecks
predictions.

## 2. Model

**v1 (sprint default) — transfer learning:** torchvision EfficientNet-B0
with pretrained weights; replace classifier head with 4 outputs.
Stage A: freeze backbone, train head ~5 epochs (GPU) / head-on-frozen-
features (CPU). Stage B (GPU only, if time): unfreeze last block,
lr 1e-4, 3–5 epochs. Early-stop on val F1; checkpoint every epoch.

**Optional baseline CNN from scratch** (only after v1 works end-to-end):
Conv(3→32)→Pool→Conv(32→64)→Pool→Conv(64→128)→GAP→Dropout→Linear(→4).
With 5 hours left it is a luxury — skip honestly rather than half-finish.

Deliberately not used tonight: YOLO/detection (wrong task shape),
segmentation U-Net/SAM (no masks), huge from-scratch training,
Lightning/MLflow/Docker.

## 3. Dataset specifics

- Source: Kaggle `masoudnickparvar/brain-tumor-mri-dataset` — `Training/`
  (~5,712 commonly reported: glioma 1321, meningioma 1339, pituitary
  1457, notumor 1595) + `Testing/` (~1,311: 300/306/300/405) = 7,023.
  **Verify after unzip** (`kaggle.json` → `C:\Users\<you>\.kaggle\`,
  never commit; or Kaggle Notebook mount
  `/kaggle/input/brain-tumor-mri-dataset/`, zero-auth + free GPU).
- `Testing/` stays untouched until the single final evaluation.
  Validation = stratified 10% of `Training/` (seed 42, same class mix).
- Leakage guards: split before augment; audit exact duplicates across
  Training/Testing (drop Testing-side copies, document count); tune
  only on validation; fit any statistics on train only.
- Preprocessing: PIL → RGB (MRIs are grayscale, pretrained nets want
  3-channel) → resize → (train only: HFlip p.5, rotate ±15°, mild
  brightness/contrast) → tensor 0–1 → ImageNet mean/std normalise.
  No classical threshold/filter pipeline in v1.
- Imbalance: dataset is roughly balanced — verify counts first; if a
  class lags, sampler/loss weights computed from train only, and lean
  on macro F1 + per-class recall (see §4).

## 4. Metrics — formulas and outputs

For class X: TP = really X, called X · FP = not X, called X ·
FN = really X, called something else · TN = neither.
- **Accuracy** = correct / all ×100. Can lie alone (always-guess-majority).
- **Precision** = TP/(TP+FP) — "when it says X, how often right?"
- **Recall** = TP/(TP+FN) — "of real X, how many caught?" (misses matter most medically — never report accuracy alone)
- **F1** = 2·P·R/(P+R). **Macro F1** (headline) = plain average of
  per-class F1; also report weighted F1. Use sklearn
  `classification_report` + `f1_score(average="macro")`.
- **Confusion matrix:** rows = true, columns = predicted; diagonal =
  correct. Show it in GUI + README, mistakes included.
- **Confidence % ≠ accuracy %:** confidence is one image's softmax %;
  accuracy is the whole test set. GUI labels them distinctly.
- Outputs: `confusion_matrix.png`, `classification_report.txt`,
  `results.json` (accuracy, macro/weighted F1, per-class dict),
  `training_curves.png`, worst-mistakes list. Realistic expectation
  ~85–95% on GPU transfer learning — report whatever actually executes.

## 5. Compute plan (CPU or GPU, both free)

`device = cuda if available else cpu` — never hard-code `.cuda()`.

| Path | Settings | ~Time | Expect |
|---|---|---|---|
| GPU Kaggle T4/Colab | 224px, batch 32, 5 frozen + 3–5 fine-tune, AMP CUDA-only | 20–40 min | 85–95% |
| CPU | 160px, frozen-feature extraction + head, batch 32 | 15–40 min | 80–90% |
| CPU emergency | 128px, 3 epochs frozen | ~10 min | lower, honest |

Windows: `num_workers=0`; AMP only on CUDA; checkpoint every epoch;
pause OneDrive sync over `data/` (thousands of small reads) or move
data to a local non-synced folder.

## 6. Web GUI — Streamlit spec (`app/app.py`)

Run: `streamlit run app/app.py` (or `python -m streamlit run app/app.py`).
- **Sidebar:** title, model-loaded status, disclaimer line.
- **Predict tab:** uploader (jpg/jpeg/png) → preview → `st.metric`
  prediction + confidence → `st.bar_chart` all 4 probabilities →
  3-panel Grad-CAM figure → caption *"For education only — not a
  medical diagnosis tool."*
- **Metrics tab:** accuracy/macro F1/weighted F1 metrics, per-class
  `st.dataframe`, confusion-matrix `st.image` (all from `outputs/`).
- **Grad-CAM Gallery tab:** select correct-tumor / correct-no-tumor /
  wrong sample figures.
- **About tab:** dataset link, method (5 bullets), limitations, disclaimer.
`@st.cache_resource` model loading; validate upload type/size; friendly
errors. Scaffold in hour 1 with dummy predictions; wire real model hour 3.
Load checkpoints with `weights_only=True`.

## 7. Grad-CAM

In 5 steps: (1) forward pass, take predicted-class score; (2) gradient
of that score w.r.t. the **last conv block** feature maps; (3) average
gradients per channel = importance weights; (4) weighted sum + ReLU =
coarse heatmap; (5) resize, jet-colormap, overlay ~40% on the original.
Why last conv: deepest layer still spatial. Targets: EfficientNet-B0
`features[-1]`, ResNet `layer4[-1]`. Use `pytorch-grad-cam` tonight;
hand-rolling is a stretch goal. Output figure = 3 panels
(original | heatmap | overlay), titled true/predicted/confidence.
Pitfalls to check by eye: glow on corners/borders/watermarks = shortcut
learning (flag it); identical heatmaps for all images = bug; correct
answer but heatmap off-tumor = right-for-wrong-reasons (say so).
Wording rule: *"regions most influential to the prediction"* — never
"detected tumor area", never a diagnosis.

## 8. Folder structure

```
AGENTS.md README.md architecture.md phases.md
requirements.txt .gitignore
data/raw/  (Kaggle unzip: Training/ Testing/)   data/processed/{train,val,test}/<class>/
src/config.py data.py model.py train.py evaluate.py gradcam.py predict.py
scripts/audit_dataset.py prepare_data.py generate_gradcam_samples.py check_phase*.py
app/app.py
models/best_model.pth            (git-ignored)
outputs/results.json classification_report.txt confusion_matrix.png
        training_curves.png gradcam_samples/
```
Canonical classes: `["glioma","meningioma","pituitary","notumor"]`.
One writer per file (subagent rule, `AGENTS.md` §4).

## 9. Risks & limitations (merged)

Education-only; not clinically validated. Single public 2D dataset →
scanner/hospital shift will mislead it silently; closed 4-class output
(no "unknown"); softmax confidence is uncalibrated; possible residual
near-duplicates despite audit; no subgroup fairness data. Active
checks: >98% first-try accuracy ⇒ suspect leakage before celebrating;
heatmap sanity pass; GUI/train preprocessing identical. Honest-reporting
checklist lives in `phases.md` final QA.
