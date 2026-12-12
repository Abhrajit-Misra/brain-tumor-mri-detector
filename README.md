# Brain Tumor MRI Detector

> **For education only — not a medical diagnosis tool.**
>
> Image classification demo built in a 5-hour sprint for the AI/ML club:
> upload a brain MRI → predicted tumor type + confidence % + Grad-CAM
> heatmap, plus the honest final test scores in the GUI Metrics tab.
> Numbers below are copied from the single final test run
> (`outputs/results.json`, Phase 4) — nothing here is invented, and the
> test set was touched **once**, at the end, after the checkpoint was
> frozen by validation F1.

## What it does (30 seconds)

Upload a brain MRI scan in the web GUI → get:

1. **Predicted type** — Glioma / Meningioma / Pituitary / No Tumor
2. **Confidence %** for that one image (e.g. "glioma — 96.4%")
3. **Grad-CAM heatmap** — regions most influential to the prediction
   (a coarse explanation aid, not a tumor outline)
4. **Metrics tab** — test accuracy %, macro/weighted F1, per-class
   precision/recall/F1, and the confusion matrix

Run it: `streamlit run app/app.py` (see "How to run" below).

## Two percentages — never confuse them

| Percentage | Meaning | Real example from this project |
|---|---|---|
| Confidence % | For ONE uploaded image, how strongly the model believes its answer (softmax %) | Glioma upload in the Phase 6 GUI test (a validation image, `Tr-gl_1000.jpg`): **96.4% confidence** on that one image |
| Test accuracy % | Over ALL unseen test images, fraction correct overall | **87.4375%** on the 1,600-image final test set |

A high confidence % does **not** mean the answer is right — the most
confident test error was 99.27% confident and still wrong (see
"Typical mistakes" below).

## Results — single final test run (Phase 4)

Copied exactly from `outputs/results.json` (the one evaluation of the
locked shipped `Testing/` set, checkpoint epoch 10, chosen by
validation macro F1 **0.9325** — never by test scores; the validation
accuracy in the table is from `outputs/phase3_trials.json`):

| Metric | Value (from `results.json`) |
|---|---|
| Test accuracy | **87.4375%** (1,399 / 1,600 correct) |
| Macro F1 | **0.8691** (86.91%; GUI rounds to 86.9%) |
| Weighted F1 | **0.8691** (86.91%; identical here because every class has 400 test images) |
| Checkpoint selected on validation | Epoch 10, validation macro F1 0.9325, validation accuracy 93.21% |
| Test images | 1,600 (400 per class), evaluated once |

Per-class results (support = number of real test images of that class):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| glioma | 0.9612 | 0.6200 | 0.7538 | 400 |
| meningioma | 0.7552 | 0.9100 | 0.8254 | 400 |
| pituitary | 0.9558 | 0.9725 | 0.9641 | 400 |
| notumor | 0.8786 | 0.9950 | 0.9332 | 400 |

Confusion matrix (rows = true class, columns = predicted class;
order: glioma, meningioma, pituitary, notumor — same table as
`outputs/confusion_matrix.png`, shown in the GUI Metrics tab):

| true \ predicted | glioma | meningioma | pituitary | notumor |
|---|---|---|---|---|
| **glioma** | 248 | 107 | 12 | 33 |
| **meningioma** | 8 | 364 | 6 | 22 |
| **pituitary** | 2 | 9 | 389 | 0 |
| **notumor** | 0 | 2 | 0 | 398 |

Machine-readable copies (`outputs/results.json`,
`outputs/classification_report.txt`, `outputs/test_predictions.csv`,
`outputs/worst_mistakes.csv`) plus the confusion-matrix image are
generated locally by `python -m src.evaluate`. They are git-ignored
(see "How to run"), so they are not committed to this repo — re-run that
one command on a machine with the dataset + checkpoint to regenerate
them. The same goes for the Phase 6 GUI screenshots
(`outputs/phase6_predict.png`, `outputs/phase6_predict_overlay.png`,
`outputs/phase6_metrics.png`, `outputs/phase6_metrics_confusion.png`):
captured from a fresh-terminal run during the sprint, kept locally.

## Typical mistakes — read these before quoting any number

- **Glioma is the weak class.** Recall on glioma is only **0.6200**:
  of 400 real glioma test images, 107 were called meningioma, 33
  notumor and 12 pituitary. Glioma and meningioma look alike to this
  model; pituitary and notumor are far more reliable.
- **Confident errors exist.** The worst mistake was
  `Te-gl_205.jpg` — true glioma, predicted meningioma at **99.27%**
  confidence (Gallery tab, "wrong prediction" heatmap). Confidence %
  is not a guarantee.
- **Validation was higher than test** (macro F1 0.9325 validation vs
  0.8691 test). That gap is normal; the test number is the honest one
  to quote, and it is the one in the table above.
- Full per-image list: `outputs/worst_mistakes.csv` (generated locally).

## Dataset — link and real counts (verified on disk)

Source: [Kaggle "Brain Tumor MRI Dataset" by Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
(`masoudnickparvar/brain-tumor-mri-dataset`), classes
`glioma / meningioma / pituitary / notumor`.

Real counts on this machine after download (Phase 1 audit,
`outputs/dataset_audit.json`) — **these differ from the commonly
reported 5,712 Training / 1,311 Testing = 7,023 total in the plan
docs; the files on disk are the truth**:

| Folder | glioma | meningioma | pituitary | notumor | Total |
|---|---|---|---|---|---|
| Raw `Training/` | 1,400 | 1,400 | 1,400 | 1,400 | 5,600 |
| Raw `Testing/` (locked test set) | 400 | 400 | 400 | 400 | 1,600 |
| **Raw total** | | | | | **7,200** |
| Processed train (90% of `Training/`) | 1,260 | 1,260 | 1,260 | 1,260 | 5,040 |
| Processed val (stratified 10% of `Training/`, seed 42) | 140 | 140 | 140 | 140 | 560 |
| Processed test (shipped `Testing/`, copied unchanged) | 400 | 400 | 400 | 400 | 1,600 |

Audit results: all 7,200 images opened OK — **0 corrupt**; **0 exact
duplicates between Training and Testing** (nothing had to be removed
from the test side). Exact duplicates *inside* `Training/` were found
and handled group-aware so identical copies can never straddle the
train/val split (0 train/val shared hashes; per-class duplicate-group
counts are recorded in the locally generated
`outputs/data_split.json`).

## Method in 5 bullets

1. **Verify, then split first.** Audited all 7,200 images (0 corrupt,
   0 Training↔Testing duplicates); kept the shipped `Testing/` locked
   as the test set; carved a stratified, group-aware 10% validation set
   (seed 42) out of `Training/` → train 5,040 / val 560 / test 1,600.
2. **Preprocess identically everywhere.** PIL → RGB → resize 224px
   (the GPU run; `src/config.py` falls back to 160px on CPU) → scale
   0–1 → ImageNet normalise. Augmentation (horizontal flip p=0.5,
   rotation ±15°, mild brightness/contrast) applied to **training
   images only**, after the split.
3. **Transfer learning.** Pretrained EfficientNet-B0 (torchvision)
   with a new 4-class head: 5 frozen-backbone epochs (head lr 1e-3),
   then 5 fine-tune epochs (lr 1e-4), batch 32, seed 42, on an
   RTX 4050 Laptop GPU (CUDA). Best checkpoint (epoch 10) chosen by
   validation macro F1 only.
4. **Evaluate once.** Single final run over the locked test set →
   accuracy 87.4375%, macro F1 0.8691, per-class precision/recall/F1
   and confusion matrix in `outputs/results.json` (test-once guard in
   `src/evaluate.py` refuses accidental re-runs).
5. **Explain + GUI.** Grad-CAM (pytorch-grad-cam, target
   `features[-1]`, jet overlay) via the shared `src/predict.py` used by
   both the CLI and the Streamlit GUI (Predict / Metrics / Grad-CAM
   Gallery / About tabs), so GUI preprocessing can never drift from
   evaluation preprocessing.

## Trials — what was actually run (judged on validation only)

| Trial | Settings | Best epoch (by val) | Val macro F1 | Val accuracy |
|---|---|---|---|---|
| Baseline CNN from scratch | Optional stretch in `architecture.md` §2 (only after v1 works end-to-end; "skip honestly rather than half-finish") — **not run** (the transfer model occupied the whole sprint) | — | — | — |
| Trial 1 — transfer | EfficientNet-B0, 224px, batch 32, seed 42; 5 frozen epochs lr 1e-3 + 5 fine-tune epochs lr 1e-4 with *all* backbone features left in train mode (frozen-block BatchNorm stats drifted during fine-tuning) | 5 (frozen stage) | 0.9023 | 90.18% |
| Trial 2 — transfer (**selected**) | Single change vs Trial 1: during fine-tuning keep `features[:-1]` in `eval()` (`keep_prefix_frozen_eval` in `src/train.py`); frozen epochs reproduced Trial 1 exactly | 10 (fine-tune) | **0.9325** | **93.21%** |

Trial 2's epoch-10 checkpoint is `models/best_model.pth` (git-ignored;
validation macro F1 0.932465097397317 stored in the checkpoint and in
`results.json`). Trial 1's checkpoint was kept locally as
`models/trial1_best_epoch5.pth` for comparison. Full trial log:
locally generated `outputs/phase3_trials.json`.

## Grad-CAM samples (Gallery tab)

Generated locally into `outputs/gradcam_samples/` by
`python scripts/generate_gradcam_samples.py`, picked from the frozen
Phase 4 predictions (eye-checked in Phase 5):

- **Correct tumor:** `Te-gl_17.jpg` — true/predicted glioma, ≈90%
  confidence. Broad central glow; it does *not* tightly outline one
  obvious lesion — the heatmap is coarse.
- **Correct no-tumor:** `Te-no_290.jpg` — true/predicted notumor,
  ≈90% confidence. Glow centred midline, fading at the edges; none of
  the three samples showed dominant border/corner glow.
- **Wrong prediction:** `Te-gl_205.jpg` — true glioma, predicted
  meningioma at 99.27% confidence (the most-confident test error):
  a confident error, shown on purpose.

Wording rule everywhere: heatmaps show *regions most influential to
the prediction* — never a tumor outline, never a diagnosis.

## 60-second demo script

(Pre-open the GUI: `streamlit run app/app.py`. Keep these local files
ready: `data/processed/test/glioma/Te-gl_17.jpg`,
`data/processed/test/notumor/Te-no_290.jpg`.)

1. **0:00–0:15 — Tumor heatmap.** Predict tab → upload
   `Te-gl_17.jpg` → "Say: the model calls this glioma at about 90%
   confidence, and the heatmap shows where it looked. Heatmap = where
   the model looked, not a tumor outline."
2. **0:15–0:30 — No-tumor.** Upload `Te-no_290.jpg` → "Notumor, again
   about 90%. Same image type, opposite answer — and note this %
   is for *this one image*."
3. **0:30–0:45 — Honest scores.** Metrics tab → confusion matrix:
   "Over all 1,600 unseen test images: 87.4375% accuracy, macro F1
   0.8691. Glioma is the weak spot — 107 gliomas were called
   meningioma. We show the mistakes too."
4. **0:45–0:55 — Wrong-but-sure.** Gallery tab → wrong-prediction
   figure: "This one is glioma but the model said meningioma at 99.3%.
   High confidence ≠ correct."
5. **0:55–1:00 — Close.** "The test set was touched **once**, at the
   very end, after the model was frozen by validation — so these
   numbers are an honest exam score, not practice. Education only,
   not a medical tool."

## How to run

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# requirements.txt pins CUDA torch builds — see the comment at its top
# for the cu124 install line before installing on a fresh machine.
```

Get the data (never commit the token or the dataset):

1. Kaggle account → Create API Token → put `kaggle.json` in
   `C:\Users\<you>\.kaggle\kaggle.json`, then:
   `pip install kaggle` →
   `kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/raw --unzip`
   (or mount it in a Kaggle Notebook at
   `/kaggle/input/brain-tumor-mri-dataset/`).
2. Optional audit: `python scripts/audit_dataset.py`
   (writes `outputs/dataset_audit.json`).
3. Split (split first, augment second lives in `src/data.py`):
   `python scripts/prepare_data.py`
   (writes `data/processed/{train,val,test}/` + `outputs/data_split.json`).
4. Train (GPU path was used for the reported numbers; config picks
   224px on CUDA / 160px on CPU): `python -m src.train`
   → `models/best_model.pth` (best by validation F1) + every-epoch
   `models/last_model.pth` + `outputs/training_curves.png`.
5. **Final evaluation — run once, at the end only:**
   `python -m src.evaluate` → `outputs/results.json`,
   `outputs/classification_report.txt`, `outputs/confusion_matrix.png`,
   `outputs/test_predictions.csv`, `outputs/worst_mistakes.csv`.
   The test-once guard refuses to
   re-run over an existing `results.json` unless `--force` is passed;
   never re-tune from test numbers.
6. Gallery figures: `python scripts/generate_gradcam_samples.py`
   → `outputs/gradcam_samples/`.
7. GUI: `streamlit run app/app.py`
   (equivalently: `.venv\Scripts\python.exe -m streamlit run app/app.py`).

Note on a fresh clone: `data/`, `models/*.pth` and `outputs/` are
git-ignored by design, so the repo contains code + docs only. The
Predict tab needs a trained `models/best_model.pth`, and the Metrics /
Gallery tabs need the locally generated `outputs/` files above —
regenerate them with steps 4–6. Nothing in the repo is a committed
dataset, weight file or secret.

## Limitations — read before quoting any number

- Educational demo, **not a medical device**; no clinical validity,
  no diagnosis. **For education only — not a medical diagnosis tool.**
- Trained and tested on one public 2D-slice dataset (7,200 images on
  disk); scans from other scanners/hospitals may fool it silently.
  It must pick one of the 4 classes — there is no "unknown" option.
- Confidence % is an uncalibrated softmax score, not a guaranteed
  probability (see the 99.27%-confident error above).
- Glioma recall is weak (0.6200) — never quote accuracy alone;
  per-class precision/recall/F1 are in the table above.
- Grad-CAM shows where the model *looked* (regions most influential
  to the prediction), not a tumor outline and not proof of correct
  reasoning; a correct answer can still come with an off-tumor
  heatmap. Possible residual near-duplicates in the public dataset
  can make scores look optimistic; the exact-duplicate audit found
  0 Training↔Testing duplicates, but near-duplicates were not
  exhaustively removed beyond the train/val group-aware split.
- Full rules: `AGENTS.md` §3 (hard rules) and `architecture.md` §9
  (risks & limitations).

## Phase 8 — final QA (completed)

Final checks were executed (not just planned) with a dedicated,
re-runnable audit — `python scripts/check_phase8.py`, which writes
`outputs/phase8_verification.json` (locally generated, git-ignored
like every other `outputs/` file; the full written report is
`outputs/phase8_final_report.md`, also generated locally). The audit
never re-runs the test evaluation — it recomputes the frozen numbers
from the stored matrix/predictions, loads the frozen checkpoint, and
practises the demo above through the GUI:

| Phase 8 item | Result |
|---|---|
| Fresh app run; numbers match `outputs/` exactly | ✅ Fresh Streamlit session: 0 exceptions, 4 tabs, sidebar shows the loaded epoch-10 checkpoint (val F1 0.9325), Metrics shows 87.4% / 86.9% / 86.9% — exactly `results.json` |
| Test numbers from the single frozen-checkpoint run | ✅ Accuracy/F1/per-class recomputed from `confusion_matrix` and from all 1,600 rows of `test_predictions.csv` match `results.json`; checkpoint (`weights_only=True`, strict load) is epoch 10 with the stored validation F1; the test-once guard in `src/evaluate.py` refuses a second run |
| No `data/`, `*.pth`, `kaggle.json` in git; disclaimer in README + GUI | ✅ None tracked; `.gitignore` covers `data/`, `models/*.pth`, `outputs/`, `kaggle.json`, `.env`; disclaimer visible in this README, the GUI sidebar/title/tabs, and `results.json` |
| Confusion matrix + 3 heatmaps present; mistakes honest | ✅ `confusion_matrix.png` plus correct-tumor / correct-no-tumor / wrong Grad-CAM figures; glioma recall 0.6200 and the 99.27%-confident error are stated above, not hidden |
| Git commit; demo script practised once | ✅ Demo uploads through the GUI (tumor → no-tumor → known-wrong) returned the frozen labels/confidences; this phase is committed and pushed as its own commit |

**For education only — not a medical diagnosis tool.**

## Documents — the only 4 Markdown files

- `README.md` — this file (club-facing summary, real numbers)
- `AGENTS.md` — master context, hard rules and subagent guide (§3 hard
  rules, §4 agents, §7 success criteria)
- `architecture.md` — system design (§3 dataset specifics, §4 metrics,
  §5 compute plan, §6 GUI spec, §7 Grad-CAM)
- `phases.md` — the 5-hour sprint plan (Phase 7 = this docs pack;
  Phase 8 = final QA)

Every cross-link above points at one of these four files or at
`outputs/`/`models/` paths that the commands in "How to run" generate
locally. **For education only — not a medical diagnosis tool.**
