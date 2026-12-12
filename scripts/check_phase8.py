"""Phase 8 verification: final QA — fresh app run + frozen numbers + hygiene.

Phase 8 must not change any number and must never re-run the test
evaluation. This check proves, with fresh evidence:

1. Frozen numbers are internally consistent: per-class precision /
   recall / F1, macro + weighted F1, accuracy and support recomputed
   from the confusion matrix in ``outputs/results.json`` match it.
2. The same numbers recompute from the stored per-image predictions
   (``outputs/test_predictions.csv``, 1,600 rows) — accuracy, confusion
   matrix (rows=true), per-class metrics; and ``worst_mistakes.csv``
   is exactly the 20 wrong predictions sorted by confidence desc.
   (Reading the CSVs is an audit of the frozen Phase 4 run, not a new
   test-set evaluation: no model inference over the test set happens.)
3. Checkpoint provenance: ``models/best_model.pth`` loads with
   ``weights_only=True``, has the frozen keys / canonical class order,
   epoch 10, val macro F1 equal to ``results.json``, and loads
   strictly into the model. SHA-256 of checkpoint + results recorded.
4. Test-once guard: ``evaluate_test_set()`` refuses (FileExistsError)
   while results.json exists — raised before any loader/inference.
5. README.md matches results.json (headline + per-class 4dp,
   confusion rows, counts, mistakes discussion, Phase 8 section) and
   classification_report.txt matches; disclaimer present in README,
   app code, src/config and results.json.
6. Artifacts present and readable: confusion matrix, training curves,
   3 Grad-CAM gallery figures (manifest kinds), Phase 6 screenshots;
   dataset counts on disk and the Phase 1 audit (7,200 / 0 corrupt /
   0 cross-split duplicates).
7. Git hygiene: nothing under data/, *.pth, outputs/ or kaggle.json
   is tracked; .gitignore covers them; no kaggle.json in the project
   tree; working tree clean except the Phase 8 files themselves.
8. Fresh app run: a fresh Streamlit AppTest session loads the real
   model with zero exceptions, 4 tabs, sidebar epoch/val F1, Metrics
   values exactly equal to results.json, per-class table, confusion
   matrix + gallery images, disclaimer visible.
9. Demo script practised once (single-image GUI predictions, the
   sanctioned Phase 5/6 use — not an evaluation): the three demo
   uploads (Te-gl_17 tumor, Te-no_290 no-tumor, Te-gl_205 known-wrong)
   return the frozen Phase 4/5 labels at the frozen confidences.
10. outputs/results.json is byte-identical before/after this check.

Writes outputs/phase8_verification.json; exit 0 on PASS, 1 on FAIL.
Run:  python scripts/check_phase8.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, as in check_phase6.py

from PIL import Image

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    BEST_CHECKPOINT_PATH,
    CHECKPOINT_KEYS,
    CLASS_NAMES,
    DISCLAIMER,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    RESULTS_JSON_PATH,
)
from src.evaluate import compute_metrics

APP_PATH = PROJECT_ROOT / "app" / "app.py"
README_PATH = PROJECT_ROOT / "README.md"
PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
WORST_PATH = OUTPUTS_DIR / "worst_mistakes.csv"
REPORT_PATH = OUTPUTS_DIR / "classification_report.txt"
AUDIT_PATH = OUTPUTS_DIR / "dataset_audit.json"
GRADCAM_MANIFEST_PATH = OUTPUTS_DIR / "phase5_gradcam_samples.json"
MD_FILES = ["AGENTS.md", "architecture.md", "phases.md", "README.md"]
# Working-tree changes expected while Phase 8 is being executed (the
# check script itself + the README Phase 8 section). Anything else
# dirty is a failure. outputs/ is git-ignored and never appears here.
EXPECTED_DIRTY = {"scripts/check_phase8.py", "README.md"}

# Demo-script picks from the frozen Phase 4/5 records (README demo).
DEMO_CASES = [
    ("correct_tumor", "data/processed/test/glioma/Te-gl_17.jpg", "glioma", 90.0399),
    ("correct_notumor", "data/processed/test/notumor/Te-no_290.jpg", "notumor", 89.9076),
    ("wrong_prediction", "data/processed/test/glioma/Te-gl_205.jpg", "meningioma", 99.2688),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _count_images(folder: Path) -> dict[str, int]:
    return {
        d.name: len([p for p in d.iterdir() if p.is_file()])
        for d in sorted(folder.iterdir())
        if d.is_dir()
    }


def _expected_pct(value: float) -> str:
    return f"{value * 100:.1f}%" if 0.0 <= value <= 1.0 else f"{value:.1f}%"


def _metrics_from_matrix(matrix: list[list[int]]) -> dict:
    """Per-class P/R/F1 recomputed by hand from a confusion matrix."""
    n = len(matrix)
    per_class = {}
    for i, name in enumerate(CLASS_NAMES[:n]):
        tp = matrix[i][i]
        col_sum = sum(matrix[r][i] for r in range(n))
        row_sum = sum(matrix[i])
        precision = tp / col_sum if col_sum else 0.0
        recall = tp / row_sum if row_sum else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1,
                           "support": row_sum}
    total = sum(sum(r) for r in matrix)
    correct = sum(matrix[i][i] for i in range(n))
    macro_f1 = sum(per_class[c]["f1"] for c in CLASS_NAMES) / n
    weighted_f1 = sum(per_class[c]["f1"] * per_class[c]["support"]
                      for c in CLASS_NAMES) / total
    return {
        "accuracy_pct": correct / total * 100.0,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "total": total,
        "correct": correct,
    }


def _fresh_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_PATH), default_timeout=300)
    at.run(timeout=300)
    return at


def main() -> int:
    failures: list[str] = []
    checks_run = 0

    def check(condition: bool, message: str) -> None:
        nonlocal checks_run
        checks_run += 1
        print(("PASS  " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    results_sha_before = _sha256(RESULTS_JSON_PATH)
    results = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")
    app_source = APP_PATH.read_text(encoding="utf-8")

    # --- 1. internal consistency from the confusion matrix ------------------
    from_matrix = _metrics_from_matrix(results["confusion_matrix"])
    check(abs(from_matrix["accuracy_pct"] - results["accuracy"]) < 1e-9,
          f"matrix-recomputed accuracy {from_matrix['accuracy_pct']:.4f}% "
          f"== results.json {results['accuracy']}%")
    check(abs(from_matrix["macro_f1"] - results["macro_f1"]) < 1e-12,
          f"matrix-recomputed macro F1 {from_matrix['macro_f1']:.6f} "
          f"== results.json {results['macro_f1']:.6f}")
    check(abs(from_matrix["weighted_f1"] - results["weighted_f1"]) < 1e-12,
          "matrix-recomputed weighted F1 == results.json")
    for cls in CLASS_NAMES:
        pc, mc = results["per_class"][cls], from_matrix["per_class"][cls]
        check(all(abs(pc[m] - mc[m]) < 1e-12 for m in ("precision", "recall", "f1")),
              f"{cls}: matrix-recomputed P/R/F1 == results.json "
              f"({pc['precision']:.4f}/{pc['recall']:.4f}/{pc['f1']:.4f})")
        check(mc["support"] == results["support"][cls] == 400,
              f"{cls}: support 400 in matrix row-sum and results.json")

    # --- 2. recompute from stored per-image predictions ---------------------
    with open(PREDICTIONS_PATH, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    check(len(rows) == results["num_test_images"] == 1600,
          f"test_predictions.csv rows == 1600 (got {len(rows)})")
    recomputed = compute_metrics([r["true_label"] for r in rows],
                                 [r["predicted_label"] for r in rows], CLASS_NAMES)
    check(abs(recomputed["accuracy"] - results["accuracy"]) < 1e-9,
          f"CSV-recomputed accuracy {recomputed['accuracy']:.4f}% == results.json")
    check(abs(recomputed["macro_f1"] - results["macro_f1"]) < 1e-12,
          "CSV-recomputed macro F1 == results.json")
    check(recomputed["confusion_matrix"] == results["confusion_matrix"],
          "CSV-recomputed confusion matrix == results.json")
    check(all(abs(recomputed["per_class"][c][m] - results["per_class"][c][m]) < 1e-12
              for c in CLASS_NAMES for m in ("precision", "recall", "f1")),
          "CSV-recomputed per-class P/R/F1 == results.json")
    files_on_disk = {p.relative_to(PROJECT_ROOT).as_posix()
                     for split in ("test",)
                     for p in (PROJECT_ROOT / "data/processed" / split).rglob("*") if p.is_file()}
    csv_files = {r["file"].replace("\\", "/") for r in rows}
    check(csv_files <= files_on_disk and len(csv_files) == 1600,
          "every CSV prediction file exists in data/processed/test (no phantom rows)")

    with open(WORST_PATH, newline="", encoding="utf-8") as fh:
        worst = list(csv.DictReader(fh))
    wrong_sorted = sorted((r for r in rows if r["correct"] == "False"),
                          key=lambda r: float(r["confidence_pct"]), reverse=True)
    check(len(worst) == 20 and len(wrong_sorted) == from_matrix["total"] - from_matrix["correct"] == 201,
          f"worst_mistakes.csv has 20 rows; total errors == 201 (got {len(wrong_sorted)})")
    check(all(w["filename"] == s["filename"] and w["true_label"] == s["true_label"]
              and w["predicted_label"] == s["predicted_label"]
              and abs(float(w["confidence_pct"]) - float(s["confidence_pct"])) < 1e-3
              for w, s in zip(worst, wrong_sorted[:20])),
          "worst_mistakes.csv == 20 most-confident errors recomputed from predictions CSV")
    check(worst[0]["filename"] == "Te-gl_205.jpg" and worst[0]["true_label"] == "glioma"
          and worst[0]["predicted_label"] == "meningioma"
          and worst[0]["confidence_pct"] == "99.2688",
          "worst mistake rank 1: Te-gl_205.jpg glioma->meningioma @ 99.2688%")

    # --- 3. checkpoint provenance -------------------------------------------
    import torch

    ckpt_sha = _sha256(BEST_CHECKPOINT_PATH)
    ckpt = torch.load(BEST_CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    check(tuple(sorted(ckpt.keys())) == tuple(sorted(CHECKPOINT_KEYS)),
          f"checkpoint keys == frozen CHECKPOINT_KEYS {CHECKPOINT_KEYS}")
    check(ckpt["class_names"] == CLASS_NAMES,
          f"checkpoint class_names == canonical {CLASS_NAMES}")
    check(int(ckpt["epoch"]) == results["checkpoint_epoch"] == 10,
          f"checkpoint epoch == results checkpoint_epoch == 10 (got {ckpt['epoch']})")
    check(abs(float(ckpt["val_f1"]) - results["checkpoint_val_macro_f1"]) < 1e-12,
          f"checkpoint val_f1 {float(ckpt['val_f1']):.6f} == results.json "
          f"{results['checkpoint_val_macro_f1']:.6f}")
    cfg = ckpt.get("config", {}) or {}
    check(int(cfg.get("image_size", 0)) == results["image_size"] == 224
          and int(results["batch_size"]) == 32 and int(results["seed"]) == 42,
          f"checkpoint config/results agree: image_size 224, batch 32, seed 42 "
          f"(cfg image_size={cfg.get('image_size')})")
    from src.model import build_model

    model = build_model(num_classes=len(CLASS_NAMES), pretrained=False)
    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        strict_ok = True
    except Exception as exc:  # noqa: BLE001 - record any strict-load failure
        strict_ok = False
        print(f"      strict load raised: {type(exc).__name__}: {exc}")
    check(strict_ok, "checkpoint state_dict loads STRICTLY into EfficientNet-B0 head model")
    del model, ckpt

    # --- 4. test-once guard (raises before any inference) --------------------
    from src.evaluate import evaluate_test_set

    guard_raised = False
    try:
        evaluate_test_set()  # results.json exists -> must refuse immediately
    except FileExistsError:
        guard_raised = True
    check(guard_raised, "test-once guard: evaluate_test_set() refuses while "
                        "results.json exists (no second test run possible by default)")

    # --- 5. README / report / disclaimer ------------------------------------
    acc = results["accuracy"]
    check(f"{acc:.4f}%" in readme, f"README shows accuracy {acc:.4f}% (results.json)")
    for key in ("macro_f1", "weighted_f1"):
        check(f"{results[key]:.4f}" in readme, f"README shows {key} {results[key]:.4f}")
    for cls in CLASS_NAMES:
        pc = results["per_class"][cls]
        check(all(f"{pc[m]:.4f}" in readme for m in ("precision", "recall", "f1")),
              f"README per-class {cls} P/R/F1 at 4dp match results.json")
    for i, row in enumerate(results["confusion_matrix"]):
        row_text = "| " + " | ".join(str(v) for v in row) + " |"
        check(row_text in readme, f"README confusion row {CLASS_NAMES[i]} matches")
    check("0.6200" in readme and "107" in readme and "Te-gl_205" in readme
          and "99.27%" in readme,
          "README discusses mistakes honestly (glioma recall 0.6200, 107->meningioma, "
          "Te-gl_205 @ 99.27%)")
    check("## Phase 8" in readme and "check_phase8" in readme,
          "README has the Phase 8 final-QA section pointing at this check")
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    check(all(f"{results['per_class'][c][m]:.4f}" in report_text
              for c in CLASS_NAMES for m in ("precision", "recall", "f1"))
          and f"{acc / 100:.4f}" in report_text,
          "classification_report.txt per-class values + accuracy match results.json")
    check(readme.count(DISCLAIMER) >= 2,
          f"disclaimer in README x{readme.count(DISCLAIMER)} (>=2)")
    check(DISCLAIMER in app_source and app_source.count("DISCLAIMER") >= 4,
          "disclaimer wired through app/app.py (sidebar/title/Predict/Gallery/About)")
    check(results.get("disclaimer") == DISCLAIMER,
          "disclaimer field in results.json == src/config DISCLAIMER")

    # --- 6. artifacts + dataset ---------------------------------------------
    artifact_sizes = {}
    for rel in ("outputs/confusion_matrix.png", "outputs/training_curves.png",
                "outputs/results.json", "outputs/classification_report.txt",
                "outputs/test_predictions.csv", "outputs/worst_mistakes.csv",
                "outputs/phase6_predict.png", "outputs/phase6_predict_overlay.png",
                "outputs/phase6_metrics.png", "outputs/phase6_metrics_confusion.png"):
        p = PROJECT_ROOT / rel
        # PNGs are tens-hundreds of KB; small text artifacts (results.json
        # ~1.5 KB) just need to be non-empty — content is parsed elsewhere.
        min_bytes = 5_000 if rel.endswith(".png") else 200
        ok = p.is_file() and p.stat().st_size > min_bytes
        check(ok, f"artifact exists ({rel}, {p.stat().st_size if p.is_file() else 0} bytes)")
        if p.is_file():
            artifact_sizes[rel] = p.stat().st_size
        if rel.endswith(".png") and p.is_file():
            with Image.open(p) as im:
                im.verify()
            check(True, f"artifact PNG opens/decodes: {rel}")
    manifest = json.loads(GRADCAM_MANIFEST_PATH.read_text(encoding="utf-8"))
    kinds = [s["kind"] for s in manifest["samples"]]
    check(kinds == ["correct_tumor", "correct_notumor", "wrong_prediction"],
          f"Grad-CAM manifest kinds == correct tumor/no-tumor/wrong (got {kinds})")
    for s in manifest["samples"]:
        fig = PROJECT_ROOT / s["figure_file"]
        with Image.open(fig) as im:
            size = im.size
        check(fig.is_file() and fig.stat().st_size > 10_000
              and s["agrees_with_phase4_csv"] is True,
              f"Grad-CAM figure {s['figure_file']} exists {size} "
              f"({fig.stat().st_size} bytes), fresh prediction agreed with Phase 4 CSV")
    gallery = sorted((OUTPUTS_DIR / "gradcam_samples").glob("*.png"))
    check(len(gallery) == 3, f"exactly 3 Grad-CAM gallery figures (got {len(gallery)})")

    raw_train = _count_images(PROJECT_ROOT / "data/raw/Training")
    raw_test = _count_images(PROJECT_ROOT / "data/raw/Testing")
    proc = {sp: _count_images(PROJECT_ROOT / f"data/processed/{sp}")
            for sp in ("train", "val", "test")}
    check(raw_train == {c: 1400 for c in CLASS_NAMES}
          and raw_test == {c: 400 for c in CLASS_NAMES}
          and proc["train"] == {c: 1260 for c in CLASS_NAMES}
          and proc["val"] == {c: 140 for c in CLASS_NAMES}
          and proc["test"] == raw_test,
          "disk counts: raw 5,600/1,600; processed train 5,040 / val 560 / test 1,600")
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    check(audit["image_integrity"]["images_checked"] == 7200
          and audit["image_integrity"]["corrupt_count"] == 0
          and audit["duplicates"]["cross_split_duplicate_hashes"] == 0,
          "Phase 1 audit: 7,200 checked, 0 corrupt, 0 Training<->Testing duplicates")
    for phase in (4, 5, 6, 7):
        v = json.loads((OUTPUTS_DIR / f"phase{phase}_verification.json").read_text(encoding="utf-8"))
        check(v.get("passed") is True,
              f"phase{phase}_verification.json records passed=True (failures={v.get('failures')})")
    req_lines = [ln.strip() for ln in
                 (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
    check(all("==" in ln for ln in req_lines),
          f"requirements.txt fully pinned ({len(req_lines)} packages, all ==)")
    for name in MD_FILES:
        check((PROJECT_ROOT / name).is_file(), f"doc exists: {name}")

    # --- 7. git hygiene --------------------------------------------------------
    def _git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                              text=True, check=True).stdout

    tracked = _git("ls-files").splitlines()
    bad_tracked = [p for p in tracked if p.startswith("data/")
                   or p.endswith((".pth", ".pt")) or p.startswith("outputs/")
                   or p == "kaggle.json" or p.endswith("/kaggle.json")]
    check(not bad_tracked,
          f"no data/*.pth/outputs/kaggle.json tracked ({len(tracked)} tracked files; bad={bad_tracked})")
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in ("data/", "models/*.pth", "outputs/", "kaggle.json", ".env"):
        check(pat in gitignore, f".gitignore covers {pat!r}")
    kaggle_hits = [str(p.relative_to(PROJECT_ROOT)) for p in PROJECT_ROOT.rglob("kaggle.json")
                   if ".venv" not in p.parts and ".git" not in p.parts]
    check(not kaggle_hits, f"no kaggle.json anywhere in project tree (hits={kaggle_hits})")
    status_lines = [ln for ln in _git("status", "--porcelain").splitlines() if ln.strip()]
    dirty = {ln[3:].strip().strip('"') for ln in status_lines}
    check(dirty <= EXPECTED_DIRTY,
          f"working tree clean except Phase 8 files (dirty={sorted(dirty)})")
    head_oid = _git("rev-parse", "HEAD").strip()
    check("scripts/check_phase8.py" in tracked or "scripts/check_phase8.py" in dirty,
          "Phase 8 check script is tracked-by-commit or the pending Phase 8 change")

    # --- 8. fresh app run -------------------------------------------------------
    print("Running fresh Streamlit AppTest session (baseline + demo uploads)...")
    at = _fresh_app()
    check(len(at.exception) == 0, f"fresh app: no exceptions (got {len(at.exception)})")
    tab_labels = [getattr(t, "label", None) for t in at.tabs]
    check(tab_labels == ["Predict", "Metrics", "Grad-CAM Gallery", "About"],
          f"fresh app: 4 tabs (got {tab_labels})")
    sidebar_text = " ".join(el.value for el in at.sidebar.markdown)
    check("Model status: loaded" in sidebar_text and "best_model.pth" in sidebar_text
          and "epoch 10" in sidebar_text and "0.9325" in sidebar_text,
          "fresh app: sidebar shows loaded epoch-10 checkpoint, val F1 0.9325")
    metrics = {m.label: str(m.value) for m in at.metric}
    check(metrics.get("Test accuracy") == _expected_pct(acc),
          f"fresh app Metrics accuracy == results.json ({metrics.get('Test accuracy')})")
    check(metrics.get("Macro F1") == _expected_pct(results["macro_f1"])
          and metrics.get("Weighted F1") == _expected_pct(results["weighted_f1"]),
          "fresh app Metrics macro/weighted F1 == results.json (86.9%/86.9%)")
    check(len(at.dataframe) >= 1, "fresh app: per-class metrics table renders")
    check(len(at.image) >= 4,
          f"fresh app: confusion matrix + 3 gallery images render (got {len(at.image)})")
    captions = " ".join(str(c.value) for c in at.caption)
    # AppTest exposes sidebar captions via at.sidebar.caption in current
    # Streamlit; fall back to scanning all caption/markdown elements.
    try:
        sidebar_captions = " ".join(str(c.value) for c in at.sidebar.caption)
    except Exception:  # noqa: BLE001 - defensive accessor only
        sidebar_captions = ""
    check("not a medical diagnosis tool" in captions
          and "not a medical diagnosis tool" in sidebar_captions,
          "fresh app: disclaimer visible (page captions + sidebar)")

    # --- 9. demo script practised once -----------------------------------------
    demo_records = []
    for kind, rel_file, expected_label, frozen_conf in DEMO_CASES:
        path = PROJECT_ROOT / rel_file
        check(path.is_file(), f"demo {kind}: image exists ({rel_file})")
        at2 = _fresh_app()
        at2.file_uploader[0].set_value((path.name, path.read_bytes(), "image/jpeg"))
        at2.run(timeout=300)
        m = {mm.label: str(mm.value) for mm in at2.metric}
        shown_conf = m.get("Confidence (this image)")
        shown_pct = float(shown_conf.rstrip("%")) if shown_conf else None
        rec = {"kind": kind, "file": rel_file, "exceptions": len(at2.exception),
               "errors": [str(e.value) for e in at2.error],
               "predicted": m.get("Predicted class (this image)"),
               "confidence_shown_pct": shown_pct,
               "confidence_frozen_phase4_pct": frozen_conf}
        demo_records.append(rec)
        check(rec["exceptions"] == 0 and rec["errors"] == [],
              f"demo {kind}: GUI upload runs clean (Predict tab)")
        check(rec["predicted"] == expected_label,
              f"demo {kind}: GUI shows {expected_label!r} (got {rec['predicted']!r})")
        check(shown_pct is not None and abs(shown_pct - frozen_conf) <= 0.5,
              f"demo {kind}: GUI confidence {shown_pct}% == frozen Phase 4 {frozen_conf}% (±0.5pp)")

    # --- 10. results.json untouched by this check ------------------------------
    check(_sha256(RESULTS_JSON_PATH) == results_sha_before,
          "results.json byte-identical before/after Phase 8 check (no re-evaluation)")

    summary = {
        "phase": 8,
        "passed": not failures,
        "failures": failures,
        "checks_run": checks_run,
        "failures_count": len(failures),
        "head_oid_at_run": head_oid,
        "tracked_files_count": len(tracked),
        "dirty_at_run": sorted(dirty),
        "accuracy_pct": acc,
        "macro_f1": results["macro_f1"],
        "weighted_f1": results["weighted_f1"],
        "per_class": results["per_class"],
        "support": results["support"],
        "confusion_matrix": results["confusion_matrix"],
        "num_test_images": results["num_test_images"],
        "recomputed_from_matrix": {
            "accuracy_pct": from_matrix["accuracy_pct"],
            "macro_f1": from_matrix["macro_f1"],
            "weighted_f1": from_matrix["weighted_f1"],
        },
        "recomputed_from_predictions_csv": {
            "accuracy_pct": recomputed["accuracy"],
            "macro_f1": recomputed["macro_f1"],
            "weighted_f1": recomputed["weighted_f1"],
            "confusion_matrix": recomputed["confusion_matrix"],
        },
        "total_errors": from_matrix["total"] - from_matrix["correct"],
        "worst_mistake_rank1": worst[0],
        "checkpoint": {
            "path": "models/best_model.pth",
            "sha256": ckpt_sha,
            "epoch": int(results["checkpoint_epoch"]),
            "val_macro_f1": results["checkpoint_val_macro_f1"],
            "strict_load_ok": strict_ok,
        },
        "results_json_sha256": results_sha_before,
        "test_once_guard_raises": guard_raised,
        "dataset_counts": {
            "raw_Training": raw_train, "raw_Testing": raw_test,
            "processed": {k: v for k, v in proc.items()},
        },
        "gradcam_kinds": kinds,
        "artifact_sizes": artifact_sizes,
        "disclaimer_count_in_readme": readme.count(DISCLAIMER),
        "fresh_app": {
            "tabs": tab_labels,
            "metrics": metrics,
            "images_rendered": len(at.image),
            "sidebar_shows_loaded_epoch10_val09325": (
                "epoch 10" in sidebar_text and "0.9325" in sidebar_text),
        },
        "demo_practised": demo_records,
        "note": "Phase 8 audit only: metrics recomputed from stored CSV/matrix, "
                "checkpoint loaded, single-image demo predictions via GUI. "
                "The locked test set was NOT re-evaluated; results.json unchanged.",
    }
    out = OUTPUTS_DIR / "phase8_verification.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    if failures:
        print(f"FAIL ({len(failures)}/{checks_run} checks):")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"PASS: Phase 8 final QA passed ({checks_run} checks, no test re-run).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
