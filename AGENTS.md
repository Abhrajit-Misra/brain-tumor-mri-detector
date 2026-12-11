# AGENTS.md — Master Context + Build Instructions

> **Read this file first.** Single source of truth for every agent/human
> building this project. Only 4 docs exist now: this file, `README.md`
> (club-facing summary), `architecture.md` (system design), `phases.md`
> (5-hour sprint checklist). Everything important from the earlier
> 10-file set has been merged into these.

---

## 1. Project, user, deadline

- Beginner student applying to the university **AI/ML club**. Explain
  every step in **simple language**; define each new term once
  (see Glossary appendix, §10).
- **Deadline: tonight 12:00 — 5 hours total.** Work to the sprint plan
  in `phases.md`. Cut scope before cutting honesty: a working demo with
  true numbers beats a perfect plan with no model.
- Goal demo: upload a brain MRI → predicted tumor type + **confidence %**
  + **Grad-CAM heatmap**; plus test-set **accuracy % + F1 + confusion
  matrix** visible in the web GUI.
- This is **image classification** (one label per image) — not detection
  (boxes), not segmentation (pixel outlines).

## 2. Confirmed dataset

- **Kaggle: "Brain Tumor MRI Dataset" (Masoud Nickparvar)**
  https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- Expected layout after download/unzip — **verify on disk before
  training, do not block coding on this verification**:
  ```
  Training/{glioma, meningioma, pituitary, notumor}/   (~5,712 images commonly reported)
  Testing/{glioma, meningioma, pituitary, notumor}/    (~1,311 commonly reported; = 7,023 total)
  ```
  Canonical class names everywhere: `["glioma", "meningioma", "pituitary", "notumor"]`
  (note spelling **`notumor`**, no underscore). Commonly reported counts
  (Training: 1321/1339/1457/1595; Testing: 300/306/300/405) — **confirm
  after unzip** and record them; sources disagree, the files don't lie.
- Split plan (the actual one — no 80/10/10): shipped **`Testing/` = test
  set, untouched until the final evaluation**. Carve a stratified
  **10% validation** set out of `Training/` (seed 42); train on the rest.
- Download (local): Kaggle account → Create API Token → put `kaggle.json`
  in `C:\Users\<you>\.kaggle\kaggle.json` (never commit it), then:
  `pip install kaggle` →
  `kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/raw --unzip`
  Zero-auth alternative: a **Kaggle Notebook** (free GPU) mounts it at
  `/kaggle/input/brain-tumor-mri-dataset/`.

## 3. Hard rules

1. Verify dataset folders/counts/corrupt+duplicate files **before
   training** (Phases 1–2 in `phases.md`); coding may start in parallel.
2. **Test set once, at the end.** All tuning/checkpoint choices use
   validation. (Peeking at test repeatedly = practising with the exam paper.)
3. **Split first, augment second.** Augmentation only on train, only
   after splitting. Duplicates across Training/Testing: remove the
   Testing-side copy, document the count.
4. **No medical claims.** Disclaimer everywhere: *"For education only —
   not a medical diagnosis tool."*
5. Beginner-sized code: plain PyTorch, one file per job. No Lightning/
   MLflow/Docker in v1.
6. **Reproducibility:** seed 42 everywhere; pin `requirements.txt`; save
   best checkpoint by **validation** F1; also checkpoint every epoch so
   a timeout loses nothing.
7. **Git hygiene + commits (no exceptions):**
   - `.gitignore` → `data/`, `models/*.pth`, `outputs/`, `.venv/`,
     `kaggle.json`, `.env`. Never commit dataset/weights/token/secrets.
   - Before every commit: `git status` + review the staged diff
     (`git diff --staged`); commit only files belonging to this change —
     no unrelated edits, no generated junk.
   - **Commit at the end of every phase** (clear message, e.g.
     `Phase 2: data pipeline + model skeleton + GUI scaffold`), then
     **push**. Council fixes (§4) get their own follow-up commit + push.
     Only the main agent commits/pushes — subagents never commit.
8. Explain → implement → show how to check, phase by phase — then
   commit, run the T3 council **once**, implement its suggestions (§4).

## 4. Subagent guide — DeepSeek V4.1 Flash + Muse Ember 1.1 (main workhorses) + SubQ Savant (verifier)

### Available models

**Main workhorses (use by default):**

| Role | Model | ID | Job in this project |
|---|---|---|---|
| **Main workhorse** | **DeepSeek V4.1 Flash Free** | `opencode/deepseek-v4.1-flash-free` | Produces most of the work: data pipeline, model/train code, GUI, Grad-CAM/eval, docs drafts |
| **Main workhorse** | **Muse Ember 1.1 Free** | `opencode/muse-ember-1.1-free` | Co-main workhorse alongside DeepSeek: same production tasks (data, model/train, GUI, Grad-CAM/eval, docs), integration help, harder reasoning/debugging |

**Verifier:**

| Role | Model | ID | Job in this project |
|---|---|---|---|
| **Verifier** | **SubQ Savant 1.4 Free** | `opencode/subq-savant-1.4-free` | Verifies the workhorses' work — checks code runs, numbers match `outputs/`, docs/links consistent; reports ranked fixes |

**Other models, if needed:**

| Role | Model | ID | Use when |
|---|---|---|---|
| Extra subagent | **Seaglass Alpha Free** | `opencode/seaglass-alpha-free` | Parallel overflow work, an independent second attempt or second pair of eyes |
| Extra subagent | **Tidepool Alpha Free** | `opencode/tidepool-alpha-free` | Parallel overflow work, an alternative approach to a stuck task |

> **All subagents run at max thinking level — no exceptions.** Always
> spawn every subagent with the `#max` variant suffix:
> `opencode/deepseek-v4.1-flash-free#max`,
> `opencode/muse-ember-1.1-free#max`,
> `opencode/subq-savant-1.4-free#max`,
> `opencode/seaglass-alpha-free#max`,
> `opencode/tidepool-alpha-free#max`.

**Standard loop: DeepSeek / Muse Ember produce → SubQ Savant verifies
→ the workhorse fixes → SubQ Savant re-checks the critical items.** The
coordinating (main) agent integrates everything, owns the training
runs, final QA, and git commits; Seaglass Alpha / Tidepool Alpha are
spawned as subagents whenever extra hands or a second opinion help.

**Feel free to use these subagents as and when required. No limits on
them.** Spawn them in parallel whenever work can be split, especially
against the 5-hour deadline. Subagents run in the background; the main
agent keeps working on non-overlapping tasks and integrates results.

### T3 Council — once per phase, mandatory

Skill: **"council" from [t3dotgg/tstack](https://github.com/t3dotgg/tstack/blob/main/skills/council/SKILL.md)
on GitHub** (three delegates from different providers, parallel,
high reasoning; here every delegate runs at `#max`, per above).

- **When:** after **every phase** (1–8), once that phase's checks pass
  and its commit is pushed. **Exactly once per phase — one round
  only.** Do not re-run the council after fixes to chase a higher
  score (this deliberately overrides the skill's default "loop until
  they agree" — it prevents scope creep and burns no sprint time).
- **Members (spawn all three in parallel, read-only review):**
  - Muse Ember 1.1 Free — `opencode/muse-ember-1.1-free#max`
  - DeepSeek V4.1 Flash Free — `opencode/deepseek-v4.1-flash-free#max`
  - SubQ Savant 1.4 Free — `opencode/subq-savant-1.4-free#max`
  - If a named member is unavailable, report it — do not silently
    substitute a different model.
- **Brief each delegate with:** the phase goal, what was actually
  done, the relevant diff/files, and how it was checked (commands run,
  results/numbers from `outputs/` where relevant). Ask each for:
  findings ranked by severity, specific fix suggestions, and a
  **score out of 10** for the phase work (no score = say so, never
  invent one). Delegates must not re-run the final test evaluation
  or tune anything from test numbers — review only.
- **Then the main agent:** wait for all three (no edits while a
  delegate is still reviewing the same checkout), summarise where
  they agree/disagree, **implement their valid suggestions within
  the phase's scope**, re-run the phase checks, and commit + push
  the fixes as a separate commit (e.g. `Phase 2 council fixes: …`).
  Note any rejected/out-of-scope suggestion with its reason in the
  phase-completion reply. Optional nits must not grow the scope.
- **Record:** this project has no PR workflow, so put the council
  result (each delegate + score /10) in the phase-completion reply;
  the fixes themselves are recorded by their commit.

Suggested 5h task splits (default assignees; reassign freely —
every subagent at `#max` thinking):
- **T1 Data — DeepSeek / Muse Ember** — download/verify dataset,
  corrupt+duplicate audit, val carve, transforms/DataLoaders,
  one-batch shape test.
- **T2 Model/train — workhorses produce, main agent runs** —
  `config.py`, `model.py`, `train.py` written by DeepSeek and/or
  Muse Ember; the main agent owns the actual training run and
  checkpoint-by-val-F1.
- **T3 GUI — DeepSeek / Muse Ember** — Streamlit app scaffold (tabs
  below) with dummy outputs, then wire in the real model.
- **T4 Grad-CAM/eval — DeepSeek / Muse Ember** — `gradcam.py`,
  `evaluate.py`, confusion matrix, `results.json`, mistake list.
- **T5 Docs — DeepSeek / Muse Ember** — README results table (copied
  from outputs), limitations, cross-link fixes.
- **Verification — SubQ Savant (`#max`)** — verify the workhorses'
  deliverables (docs, code runs, metrics match outputs, GUI works)
  and report ranked fixes before the deadline.
- **Overflow/second opinions — Seaglass Alpha, Tidepool Alpha (both
  `#max`)** — spawn as needed for parallel tasks, stuck points, or
  independent checks.

Coordination rules (non-negotiable):
1. Freeze shared contracts in the first 15 min: class order above,
   paths (`data/raw`, `data/processed/{train,val,test}`, `models/`,
   `outputs/`), image size, checkpoint contents
   (`model_state_dict`, epoch, val_f1, class_names, config).
2. **One writer per file.** Never two agents editing the same file.
3. Every subagent delivers a runnable module + a one-line test command.
4. Never run two trainings at once (CPU/GPU contention).
5. Subagent reports within 30–45 min; escalate if blocked >10 min.
6. Only the final evaluation step touches the test set — subagents
   included.
7. Main agent reviews/merges; subagents don't edit each other's files.
8. **Verification gate:** nothing the workhorses (DeepSeek / Muse
   Ember) produce is final until SubQ Savant has verified the critical
   deliverables (code actually runs, reported numbers match
   `outputs/`, GUI works, no broken doc links). The producing workhorse
   fixes what SubQ Savant flags; re-verify before the deadline. Use
   Seaglass Alpha / Tidepool Alpha subagents for overflow or a second
   opinion whenever needed.
9. **Max thinking:** every subagent is spawned at max thinking level
   (`#max` suffix on the model ID) — DeepSeek, Muse Ember, SubQ
   Savant, Seaglass Alpha, and Tidepool Alpha alike. No low/medium
   variants for this project.
10. **Git:** only the main agent stages/commits/pushes (subagents
    never commit). Check `git status` + the staged diff before every
    commit; never commit dataset/weights/secrets. One phase = at
    least one commit, pushed in the same session (§3 rule 7).
11. **Council once per phase:** after each phase's checks pass and
    its commit is pushed, spawn the T3 council (Muse + DeepSeek +
    SubQ, all `#max`, parallel, read-only) **exactly once**; the
    main agent implements the valid suggestions, re-checks, then
    commits + pushes the fixes separately. Never re-run the council
    for the same phase (§4 "T3 Council").

## 5. Compute: CPU or GPU — both allowed, both free

Code must be device-agnostic: `device = cuda if torch.cuda.is_available() else cpu`.

| Path | Settings | Rough time | Notes |
|---|---|---|---|
| GPU (Kaggle T4 / Colab) | 224px, batch 32, 5 epochs frozen head + 3–5 fine-tune, AMP on CUDA only | ~20–40 min | Preferred if available |
| CPU laptop | 160px, **frozen backbone feature extraction** + train head only | ~15–40 min | Fast, honest fallback |
| CPU emergency | 128px, 3 epochs frozen | ~10 min | Only if everything else fails |

Windows gotchas: `num_workers=0` in DataLoaders (worker crashes),
AMP only on CUDA, pause OneDrive sync for `data/` or copy data to a
non-synced folder. Full detail in `architecture.md` §5.

## 6. Web GUI is a top-2 deliverable (not an afterthought)

Streamlit app `app/app.py`, scaffolded in **hour 1** with dummy data,
wired to the real model by hour 3. Run: `streamlit run app/app.py`.
Tabs:
1. **Predict** — uploader → MRI preview → predicted class + confidence %
   (`st.metric`) → all-4-class probability bars → 3-panel Grad-CAM
   figure → disclaimer caption.
2. **Metrics** — test accuracy %, macro/weighted F1 (`st.metric`),
   per-class table, confusion-matrix image from `outputs/`.
3. **Grad-CAM Gallery** — saved samples: correct tumor, correct
   no-tumor, one wrong prediction.
4. **About** — dataset source, method in 5 bullets, limitations, disclaimer.
Use `@st.cache_resource` to load the model once; validate uploads
(jpg/jpeg/png, size cap); friendly errors, never crash. Spec in
`architecture.md` §6 and `phases.md` Phase 5 (wiring step).

## 7. Success criteria (minimum acceptable by 12:00)

- [ ] App runs from a fresh terminal and shows Predict + Metrics views
- [ ] Test accuracy % and **macro F1** reported from the single final
      test run (`outputs/results.json`), copied exactly into README/GUI
- [ ] Confusion matrix saved and shown in the GUI
- [ ] 3 Grad-CAM figures: correct tumor / correct no-tumor / wrong case
- [ ] Disclaimer visible in README *and* GUI; accuracy/F1 tracked per
      class, never accuracy alone
- [ ] No dataset, weights, or `kaggle.json` committed to Git
- [ ] Every phase committed + pushed; T3 council run exactly once
      per phase (§4) with its valid suggestions implemented

## 8. Tech stack

Python 3.10+ · PyTorch + torchvision (pretrained EfficientNet-B0 —
see `architecture.md`) · Pillow · scikit-learn (metrics) · matplotlib ·
pytorch-grad-cam · Streamlit (GUI) · kaggle (dataset download) · tqdm ·
Git/GitHub. Optional baseline CNN from scratch only if time remains
after the transfer model works (see `phases.md`).

## 9. Provenance

Plan informed by 10 public GitHub agent skills (Anthropic skill-creator;
K-Dense pytorch-lightning + scikit-learn; ECC pytorch-patterns; two
senior-computer-vision skills; agent-skills-hub computer-vision-expert +
ml-engineer; Roboflow CV skills; ortizeg/whet) plus 2 domain references
(image-processing skills; a brain-MRI Grad-CAM project), and verified
by a SubQ Savant subagent pass against these requirements. Key lessons
applied: device-agnostic code, seed everything, split-before-augment,
fit preprocessing on train only, `weights_only=True` loading,
corrupt/duplicate dataset audit.

## 10. Glossary (plain English)

**Accuracy %** overall % correct on test · **Confidence %** per-image
belief (≠ accuracy) · **Precision** when it says X, how often right ·
**Recall** of all real X, how many caught · **F1** balance of precision
+ recall (macro = averaged per class) · **Confusion matrix** grid of
true-vs-predicted · **Leakage** test info sneaking into training →
fake scores · **Stratified split** same class mix in every pile ·
**Augmentation** altered training copies (flips/rotations) ·
**Transfer learning** reuse a pretrained model's vision, retrain its
head · **Fine-tuning** gentle retraining of top layers · **Epoch**
one pass over training data · **Checkpoint** saved best model ·
**Overfitting** memorises train, fails on new images ·
**Grad-CAM** heatmap of where the model looked ·
**Logits→softmax** raw scores→percentages · **Inference** using the
trained model · **EDA** looking at data before training ·
**Seed 42** fixed randomness so runs repeat.
