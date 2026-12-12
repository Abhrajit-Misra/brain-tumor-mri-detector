"""Phase 7 verification: docs pack — README numbers vs frozen outputs.

Phase 7 (docs) must not change any number. This check proves that
README.md matches the single frozen Phase 4 test run exactly:

1. Headline + per-class metrics and the confusion matrix in README.md
   equal ``outputs/results.json`` (accuracy 87.4375%, macro/weighted
   F1 0.8691, per-class precision/recall/F1 at 4dp, support 400/class,
   diagonal sum 1,399/1,600).
2. Dataset counts in README.md equal the real counts on disk
   (raw Training 1,400/class = 5,600; Testing 400/class = 1,600;
   train 5,040 / val 560 / test 1,600) and the Phase 1 audit
   (7,200 images, 0 corrupt, 0 Training<->Testing duplicates).
3. Trials table matches ``outputs/phase3_trials.json``
   (Trial 1 val macro F1 0.9023, Trial 2 selected 0.9325 @ epoch 10,
   baseline-from-scratch honestly marked not-run).
4. Required Phase 7 sections exist: results, dataset link + real
   counts, method in 5 bullets, limitations, disclaimer,
   "how to run", trials table, 60-second demo script
   (tumor heatmap -> no-tumor -> confusion matrix ->
   "test set touched once at the end").
5. No stale placeholders remain (no TBD / "target state" /
   "plan docs only" / "fill from").
6. Cross-links: only the 4 Markdown files exist as docs and every
   backticked ``*.md`` reference in them resolves to one of those 4;
   the Kaggle dataset URL is present.
7. Files the README names as locally generated actually exist locally
   (3 Grad-CAM gallery figures + Phase 6 screenshots), and the
   worst-mistake figure (Te-gl_205, 99.27% confident error) matches
   ``outputs/worst_mistakes.csv`` rank 1.
8. Git hygiene: no ``data/``, ``*.pth``, ``outputs/`` or
   ``kaggle.json`` is tracked; ``.gitignore`` covers all of them.

This script NEVER re-runs evaluation or training; counting files on
disk only reads directory listings. Writes
``outputs/phase7_verification.json``; exit 0 on PASS, 1 on FAIL.
Run:  python scripts/check_phase7.py
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CLASS_NAMES, OUTPUTS_DIR, PROJECT_ROOT

README_PATH = PROJECT_ROOT / "README.md"
RESULTS_PATH = OUTPUTS_DIR / "results.json"
AUDIT_PATH = OUTPUTS_DIR / "dataset_audit.json"
TRIALS_PATH = OUTPUTS_DIR / "phase3_trials.json"
GRADCAM_MANIFEST_PATH = OUTPUTS_DIR / "phase5_gradcam_samples.json"
WORST_MISTAKES_PATH = OUTPUTS_DIR / "worst_mistakes.csv"
MD_FILES = ["AGENTS.md", "architecture.md", "phases.md", "README.md"]
KAGGLE_URL = "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset"
DISCLAIMER = "For education only — not a medical diagnosis tool."


def _count_images(folder: Path) -> dict[str, int]:
    return {
        d.name: len([p for p in d.iterdir() if p.is_file()])
        for d in sorted(folder.iterdir())
        if d.is_dir()
    }


def main() -> int:
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("PASS  " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    readme = README_PATH.read_text(encoding="utf-8")
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    trials = json.loads(TRIALS_PATH.read_text(encoding="utf-8"))

    # --- 1. README numbers == results.json exactly -------------------------
    acc = results["accuracy"]  # percent, e.g. 87.4375
    check(f"{acc:.4f}%" in readme,
          f"README shows test accuracy {acc:.4f}% from results.json")
    diag = sum(results["confusion_matrix"][i][i] for i in range(4))
    check(diag == 1399 and f"{diag:,}" in readme and "1,600" in readme,
          f"README states {diag:,}/1,600 correct (confusion diagonal sum)")
    check(abs(diag / results["num_test_images"] * 100 - acc) < 1e-9,
          "confusion diagonal / num_test_images reproduces accuracy")
    for key, label in (("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1")):
        check(f"{results[key]:.4f}" in readme,
              f"README shows {label} {results[key]:.4f} from results.json")
    for cls in CLASS_NAMES:
        pc = results["per_class"][cls]
        for metric in ("precision", "recall", "f1"):
            check(f"{pc[metric]:.4f}" in readme,
                  f"README shows {cls} {metric} {pc[metric]:.4f}")
        check(results["support"][cls] == 400,
              f"results.json support[{cls}] == 400")
    for i, row in enumerate(results["confusion_matrix"]):
        row_text = "| " + " | ".join(str(v) for v in row) + " |"
        check(row_text in readme,
              f"README confusion row {CLASS_NAMES[i]} == {row_text.strip()}")
    check(f"{results['checkpoint_val_macro_f1']:.4f}" in readme
          and f"epoch {results['checkpoint_epoch']}" in readme.lower(),
          "README shows checkpoint epoch 10 / val F1 0.9325")

    # --- 2. real dataset counts on disk + audit ----------------------------
    raw_train = _count_images(PROJECT_ROOT / "data/raw/Training")
    raw_test = _count_images(PROJECT_ROOT / "data/raw/Testing")
    proc = {split: _count_images(PROJECT_ROOT / f"data/processed/{split}")
            for split in ("train", "val", "test")}
    check(raw_train == {c: 1400 for c in CLASS_NAMES}
          and sum(raw_train.values()) == 5600,
          f"disk raw Training == 1,400/class (5,600): {raw_train}")
    check(raw_test == {c: 400 for c in CLASS_NAMES}
          and sum(raw_test.values()) == 1600,
          f"disk raw Testing == 400/class (1,600): {raw_test}")
    check(proc["train"] == {c: 1260 for c in CLASS_NAMES}
          and proc["val"] == {c: 140 for c in CLASS_NAMES}
          and proc["test"] == raw_test,
          f"disk processed train/val/test == 5,040/560/1,600: "
          f"{ {k: sum(v.values()) for k, v in proc.items()} }")
    check(audit["image_integrity"]["images_checked"] == 7200
          and audit["image_integrity"]["corrupt_count"] == 0
          and audit["duplicates"]["cross_split_duplicate_hashes"] == 0,
          "audit: 7,200 images checked, 0 corrupt, 0 Training<->Testing dupes")
    for token in ("7,200", "5,600", "1,600", "5,040", "560", "1,400", "400"):
        check(token in readme, f"README states real count {token}")
    check("7,023" in readme and "differ" in readme.lower(),
          "README flags real counts vs commonly-reported 7,023 total")

    # --- 3. trials table vs phase3_trials.json -----------------------------
    t1, t2 = trials["trials"][0], trials["trials"][1]
    check(f"{t1['val_macro_f1']:.4f}" in readme,
          f"README Trial 1 val macro F1 {t1['val_macro_f1']:.4f}")
    # trials.json stores val F1s rounded to 4dp; results.json stores the
    # full-precision checkpoint val_f1. Compare at the stored precision.
    check(f"{t2['val_macro_f1']:.4f}" in readme
          and f"{results['checkpoint_val_macro_f1']:.4f}" == f"{t2['val_macro_f1']:.4f}",
          f"README Trial 2 (selected) val macro F1 {t2['val_macro_f1']:.4f} "
          "== checkpoint val_f1 in results.json (4dp)")
    check("not run" in readme.lower() and "Baseline CNN from scratch" in readme,
          "README trials table marks from-scratch baseline honestly as not run")

    # --- 4. required Phase 7 sections --------------------------------------
    for heading in ("## Results", "## Dataset", "## Method in 5 bullets",
                    "## Trials", "## 60-second demo script",
                    "## How to run", "## Limitations"):
        check(heading in readme, f"README has section {heading!r}")
    method_section = readme.split("## Method in 5 bullets", 1)[1].split("##", 1)[0]
    numbered = re.findall(r"^\d\.\s", method_section, re.M)
    check(len(numbered) == 5,
          f"Method section has exactly 5 numbered bullets (got {len(numbered)})")
    for needle in ("EfficientNet-B0", "224px", "seed 42", "batch 32"):
        check(needle in readme, f"README method states {needle!r}")
    check(readme.count(DISCLAIMER) >= 2,
          f"disclaimer {DISCLAIMER!r} appears >=2x in README "
          f"(got {readme.count(DISCLAIMER)})")
    demo = readme.split("## 60-second demo script", 1)[1].split("##", 1)[0]
    demo_lower = demo.lower()
    for needle in ("te-gl_17", "te-no_290", "confusion matrix",
                   "touched **once**"):
        check(needle in demo_lower, f"demo script covers {needle!r}")
    check(demo_lower.index("te-gl_17") < demo_lower.index("te-no_290")
          < demo_lower.index("confusion matrix"),
          "demo order: tumor heatmap -> no-tumor -> confusion matrix")
    for cmd in ("streamlit run app/app.py", "python -m src.train",
                "python -m src.evaluate", "scripts/prepare_data.py",
                "scripts/audit_dataset.py",
                "scripts/generate_gradcam_samples.py"):
        check(cmd in readme, f"README how-to-run includes {cmd!r}")

    # --- 5. no stale placeholders ------------------------------------------
    for stale in ("TBD", "target state by 12:00", "Plan docs only",
                  "fill from `outputs/results.json`"):
        check(stale.lower() not in readme.lower(),
              f"README has no stale placeholder {stale!r}")

    # --- 6. cross-links among the only 4 md files --------------------------
    for name in MD_FILES:
        check((PROJECT_ROOT / name).is_file(), f"doc exists: {name}")
    referenced: set[str] = set()
    for name in MD_FILES:
        text = (PROJECT_ROOT / name).read_text(encoding="utf-8")
        referenced.update(re.findall(r"`([A-Za-z]+\.md)`", text))
    check(referenced <= set(MD_FILES),
          f"backticked .md references resolve within the 4 docs "
          f"(extra: {sorted(referenced - set(MD_FILES))})")
    check(KAGGLE_URL in readme, "README carries the Kaggle dataset link")

    # --- 7. locally generated figures the README names ---------------------
    with open(WORST_MISTAKES_PATH, newline="", encoding="utf-8") as fh:
        worst_first = next(csv.DictReader(fh))
    conf = float(worst_first["confidence_pct"])
    check(worst_first["filename"] == "Te-gl_205.jpg"
          and f"{conf:.2f}%" in readme,
          f"README worst-mistake {worst_first['filename']} @ {conf:.2f}% "
          "matches worst_mistakes.csv rank 1")
    manifest = json.loads(GRADCAM_MANIFEST_PATH.read_text(encoding="utf-8"))
    for sample in manifest["samples"]:
        fig = PROJECT_ROOT / sample["figure_file"]
        check(fig.is_file() and fig.stat().st_size > 10_000,
              f"Grad-CAM gallery figure exists: {sample['figure_file']}")
    for shot in ("phase6_predict.png", "phase6_predict_overlay.png",
                 "phase6_metrics.png", "phase6_metrics_confusion.png"):
        check((OUTPUTS_DIR / shot).is_file(),
              f"Phase 6 screenshot exists locally: outputs/{shot}")
    check("git-ignored" in readme,
          "README honestly states outputs/models are git-ignored, not committed")

    # --- 8. git hygiene ------------------------------------------------------
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=PROJECT_ROOT, capture_output=True,
        text=True, check=True).stdout.splitlines()
    bad_tracked = [p for p in tracked
                   if p.startswith("data/") or p.endswith(".pth")
                   or p.startswith("outputs/") or p == "kaggle.json"]
    check(not bad_tracked,
          f"no data/*.pth/outputs/kaggle.json tracked in git (bad: {bad_tracked})")
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in ("data/", "models/*.pth", "outputs/", "kaggle.json"):
        check(pat in gitignore, f".gitignore covers {pat!r}")

    summary = {
        "phase": 7,
        "accuracy_pct": acc,
        "macro_f1": results["macro_f1"],
        "weighted_f1": results["weighted_f1"],
        "per_class": results["per_class"],
        "confusion_matrix": results["confusion_matrix"],
        "support": results["support"],
        "num_test_images": results["num_test_images"],
        "raw_counts": {"Training": raw_train, "Testing": raw_test},
        "processed_totals": {k: sum(v.values()) for k, v in proc.items()},
        "audit": {
            "images_checked": audit["image_integrity"]["images_checked"],
            "corrupt_count": audit["image_integrity"]["corrupt_count"],
            "cross_split_duplicate_hashes":
                audit["duplicates"]["cross_split_duplicate_hashes"],
        },
        "trials_val_macro_f1": [t1["val_macro_f1"], t2["val_macro_f1"]],
        "baseline_from_scratch": "not run (recorded honestly in README)",
        "disclaimer_count_in_readme": readme.count(DISCLAIMER),
        "md_files": MD_FILES,
        "passed": not failures,
        "failures": failures,
    }
    out = OUTPUTS_DIR / "phase7_verification.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    if failures:
        print(f"FAIL ({len(failures)} checks):")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS: Phase 7 docs verified against results.json/audit/trials "
          "(no test re-run).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
