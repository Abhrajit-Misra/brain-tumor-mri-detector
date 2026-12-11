# Phases — 5-Hour Sprint to Tonight 12:00

**How to use this file:** do the phases **in number order, 1 → 8**.
Each phase has a time window (T+0 = start, so T+1:00 = 1 hour in) and a
"✅ Done when…" check at the end — don't move on until it passes.

| Phase | What happens (simple words) | Time |
|---|---|---|
| **Phase 1** | Setup, download dataset, agree the shared settings | T+0:00–0:30 |
| **Phase 2** | Prepare the images, write the model code, draft the GUI | T+0:30–1:15 |
| **Phase 3** | Train the model | T+1:15–2:15 |
| **Phase 4** | Test the trained model once, get the honest scores | T+2:15–2:45 |
| **Phase 5** | Make the heatmaps and connect them to the GUI | T+2:45–3:30 |
| **Phase 6** | Test and polish the GUI app | T+3:30–4:00 |
| **Phase 7** | Write the docs / README with the real numbers | T+4:00–4:40 |
| **Phase 8** | Final checks and finish | T+4:40–5:00 |

**Timebox rule:** training starts by T+1h · app usable by T+3h · final
numbers frozen by T+4h · docs done T+4:45. If behind: use best checkpoint
so far, cut Gallery tab, drop to CPU frozen-features — never cut the
honest test evaluation or disclaimer.
Golden rules: split before augment · test touched once · one writer per
file (`AGENTS.md` §4). Formulas, GUI spec, Grad-CAM detail: `architecture.md`.

## Phase 1 — Setup + dataset + freeze contracts (T+0:00–0:30 · Main agent; spawn T1/T3/T4)

1. Venv + install: `torch torchvision streamlit scikit-learn matplotlib
   pandas pillow tqdm pytorch-grad-cam kaggle` → pin `requirements.txt`.
   Print `torch.cuda.is_available()` → pick GPU/CPU row in
   `architecture.md` §5 (224px GPU / 160px CPU).
2. Get data: local `kaggle.json` flow **or** Kaggle Notebook GPU mount
   (`/kaggle/input/brain-tumor-mri-dataset/`). Unzip to `data/raw/`;
   confirm `Training/` + `Testing/` × `glioma/meningioma/pituitary/notumor`;
   record real counts vs the commonly-reported 5,712/1,311 table.
3. `.gitignore`: `data/ models/*.pth outputs/ .venv/ kaggle.json`. Git init.
4. Freeze contracts (15 min, `src/config.py`): class order, paths,
   image size, batch 32, seed 42, checkpoint keys. Spawn subagents
   **T1 Data, T3 GUI, T4 Grad-CAM/eval** (SubQ Savant verifies outputs).

✅ Done: GPU-or-CPU decided, dataset on disk + counted, config frozen.

## Phase 2 — Data pipeline + model skeleton + GUI scaffold (T+0:30–1:15 · T1 ∥ Main ∥ T3)

- **T1:** audit every file (open-all: corrupt count; hash duplicates
  across Training/Testing → drop Testing-side copies, note count).
  Stratified 10% val carve from `Training/` only → train ~90%.
  Copy into `data/processed/train` + `data/processed/val`; the test set
  is the shipped `Testing/` folder itself, copied unchanged to
  `data/processed/test` and locked until Phase 4. Transforms per
  `architecture.md` §3 (augment train only). DataLoaders batch 32,
  shuffle train only, **`num_workers=0` on Windows**. Print one batch:
  `([32,3,H,W], labels)` + plot decoded samples (still look like MRIs?).
- **Main/T2:** `src/model.py` EfficientNet-B0 pretrained head (4 out);
  `src/train.py` loop: `train()`→zero_grad→forward→loss→backward→step;
  per-epoch val (eval()+no_grad), log loss/val-F1, curves; checkpoint
  best-val-F1 + every epoch (`weights_only=True` load later).
- **T3:** `app/app.py` scaffold — sidebar, 4 tabs (Predict/Metrics/
  Gallery/About), dummy predictions + placeholder heatmap, run command works.
- **T4 (parallel):** `gradcam.py` (pytorch-grad-cam, target
  `features[-1]`) + `evaluate.py` skeletons.

✅ Done: batch shapes correct, app opens with dummy data, train script ready.

## Phase 3 — Train the model (T+1:15–2:15 · Main agent owns the run)

- GPU: 5 epochs frozen head → 3–5 epochs fine-tune last block lr 1e-4.
  CPU: frozen-feature extraction + head training at 160px.
- Watch val F1 per epoch; checkpoint best. One setting change at a time,
  judged on val only; log trials (settings → val F1) for the report.
- T3/T4 keep building meanwhile (no second training run — contention).

✅ Done: `models/best_model.pth` exists, val F1 known. **If behind at
the end of Phase 3: stop, keep best checkpoint.**

## Phase 4 — Evaluate ONCE on the locked test set (T+2:15–2:45 · T4 + Main)

Load best checkpoint; inference over shipped `Testing/` (no aug).
Save to `outputs/`: accuracy %, macro + weighted F1, per-class
precision/recall/F1 (`classification_report.txt`), confusion matrix
(rows=true, cols=predicted), `results.json`, worst-mistakes list
(file, true, predicted, confidence). Never re-tune from these numbers.

✅ Done: all output files exist; headline numbers written down once.

## Phase 5 — Grad-CAM heatmaps + wire the GUI (T+2:45–3:30 · T3 + T4 + Main)

- Generate 3-panel figures: correct tumor, correct no-tumor, ≥1 wrong
  (from mistake list) → `outputs/gradcam_samples/`. Eye-check pitfalls
  (`architecture.md` §7): glow on tumor? border-glow = shortcut, note it.
- Wire Predict tab via shared `src/predict.py`+`gradcam.py` (identical
  preprocessing to evaluation!): prediction, confidence %, 4-class bars,
  overlay. Wire Metrics tab to `outputs/results.json` + confusion matrix.
  Gallery tab = the 3 sample figures. Disclaimer on page.

✅ Done: upload→label+confidence+heatmap works; Metrics tab shows real numbers.

## Phase 6 — Test & polish the app (T+3:30–4:00 · Main)

Fresh terminal: `streamlit run app/app.py`. Test ≥4 images (each class
incl. `notumor`, plus one known-wrong case), bad-file upload error,
huge-file handling. Screenshots: Predict overlay, Metrics/confusion.
Fallback if broken: cut Gallery tab, keep Predict+Metrics perfect.

✅ Done: screenshots saved; app survives fresh-terminal run.

## Phase 7 — Docs pack (T+4:00–4:40 · T5 + Main; SubQ Savant verifies)

README results table copied **exactly** from `results.json`; dataset
link + real counts; method 5 bullets; limitations; disclaimer; "how to
run"; trials table (baseline-if-run vs transfer, val F1s); 60-second
demo script (tumor heatmap → no-tumor → confusion matrix → "test set
touched once at the end"). Fix every cross-link (only 4 md files now).

## Phase 8 — Final QA (T+4:40–5:00 · Main + SubQ Savant)

- [ ] Fresh run: app + numbers match `outputs/` exactly
- [ ] Test numbers came from the single frozen-checkpoint run
- [ ] No `data/`, `*.pth`, `kaggle.json` in git; disclaimer in README + GUI
- [ ] Confusion matrix + 3 heatmaps present, mistakes discussed honestly
- [ ] Git commit; demo script practised once

**Minimum acceptable at 12:00:** working GUI (Predict+Metrics) ·
accuracy/macro-F1/confusion matrix · 3 Grad-CAM images · disclaimer ·
README with true numbers. Everything beyond that is bonus.
