"""Phase 2 verification in one command (does NOT train, does NOT touch test).

Checks, with plain PASS/FAIL lines:
1. Processed splits exist with the expected stratified counts.
2. One train/val batch has shape ([32,3,H,W], [32]).
3. Model skeleton: (2,3,64,64) -> (2,4) logits.
4. evaluate skeleton: compute_metrics on a known toy example.
5. gradcam skeleton: heatmap for one real MRI has shape (H,W) in [0,1]
   and is non-degenerate, and the 3-panel figure can be built.
6. No exact-duplicate content hash is shared between train/val/test
   (group-aware split guard — added after DeepSeek verification found
   duplicates straddling train/val in the naive split).
7. GUI scaffold via Streamlit AppTest: empty app AND a valid PNG upload
   both run with 0 exceptions (upload path exercises bar_chart/pandas —
   added after DeepSeek found pandas 3.1.2 crashed valid uploads).

Run:  python scripts/check_phase2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image  # noqa: E402

from src.config import CLASS_NAMES, DEVICE, IMAGE_SIZE, TEST_DIR, TRAIN_DIR, VAL_DIR  # noqa: E402
from src.data import get_dataloaders, get_eval_transform  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.model import build_model  # noqa: E402


def check(condition: bool, message: str) -> None:
    print(f"{'PASS' if condition else 'FAIL'}: {message}")
    if not condition:
        raise SystemExit(f"FAILED: {message}")


def main() -> int:
    print(f"device={DEVICE} image_size={IMAGE_SIZE} classes={CLASS_NAMES}")

    # 1. Split counts (1400/class raw -> 1260 train / 140 val / 400 test).
    for split_dir, expected_each in ((TRAIN_DIR, 1260), (VAL_DIR, 140), (TEST_DIR, 400)):
        for class_name in CLASS_NAMES:
            n = len(list((split_dir / class_name).glob("*")))
            check(n == expected_each, f"{split_dir.name}/{class_name} has {n} (expected {expected_each})")

    # 1b. No content hash shared across splits (duplicate-leakage guard).
    import hashlib

    def hash_set(split_dir, class_name):
        return {
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (split_dir / class_name).glob("*")
        }

    train_hashes = {c: hash_set(TRAIN_DIR, c) for c in CLASS_NAMES}
    val_hashes = {c: hash_set(VAL_DIR, c) for c in CLASS_NAMES}
    test_hashes = {c: hash_set(TEST_DIR, c) for c in CLASS_NAMES}
    all_train = set().union(*train_hashes.values())
    all_val = set().union(*val_hashes.values())
    all_test = set().union(*test_hashes.values())
    check(not (all_train & all_val), "no content hash shared between train and val")
    check(not (all_train & all_test), "no content hash shared between train and test")
    check(not (all_val & all_test), "no content hash shared between val and test")

    # 2. Batch shapes.
    loaders = get_dataloaders()
    for name in ("train", "val"):
        images, labels = next(iter(loaders[name]))
        check(tuple(images.shape) == (32, 3, IMAGE_SIZE, IMAGE_SIZE),
              f"{name} batch images {tuple(images.shape)}")
        check(tuple(labels.shape) == (32,), f"{name} batch labels {tuple(labels.shape)}")

    # 3. Model forward shape (random init: shape test only, no download needed).
    import torch

    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 64, 64))
    check(tuple(out.shape) == (2, 4), f"model logits {tuple(out.shape)}")

    # 4. Metrics on a known toy example: 3/4 correct, one glioma->notumor miss.
    metrics = compute_metrics([0, 1, 2, 3], [0, 1, 2, 0], CLASS_NAMES)
    check(metrics["accuracy"] == 75.0, f"toy accuracy {metrics['accuracy']} (expected 75.0)")
    check(metrics["confusion_matrix"][3][0] == 1 and metrics["confusion_matrix"][0][0] == 1,
          f"toy confusion matrix rows=true cols=predicted: {metrics['confusion_matrix']}")

    # 5. Grad-CAM skeleton on one real val MRI (random-init model: shape only).
    # Seed first so the random init is fixed; a ReLU-dead all-zero heatmap from
    # an unlucky random init would otherwise pass vacuously (verifier note).
    from src.gradcam import build_gradcam, heatmap_for_tensor, make_gradcam_figure

    torch.manual_seed(42)
    model = build_model(pretrained=False).eval()
    sample_path = sorted((VAL_DIR / "glioma").glob("*"))[0]
    pil_img = Image.open(sample_path).convert("RGB")
    tensor = get_eval_transform(64)(pil_img).unsqueeze(0)
    cam = build_gradcam(model)
    heatmap = heatmap_for_tensor(cam, tensor, target_class_idx=0)
    check(heatmap.shape == (64, 64), f"gradcam heatmap shape {heatmap.shape}")
    check(float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0,
          f"gradcam heatmap range [{float(heatmap.min()):.3f}, {float(heatmap.max()):.3f}]")
    check(float(heatmap.max()) > 0.0,
          f"gradcam heatmap is non-degenerate (max={float(heatmap.max()):.3f} > 0)")
    fig = make_gradcam_figure(pil_img, heatmap, "glioma", "glioma", 50.0)
    out_path = PROJECT_ROOT / "outputs" / "phase2_gradcam_check.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    import matplotlib.pyplot as plt

    plt.close(fig)
    check(out_path.exists(), f"gradcam 3-panel figure saved to {out_path}")

    # 6. GUI scaffold: empty app + valid upload must both run clean.
    from io import BytesIO

    import matplotlib

    # AppTest runs the app in a worker thread: force the headless backend
    # first, otherwise TkAgg shutdown noise makes the exit code 1 despite PASS.
    matplotlib.use("Agg", force=True)
    from streamlit.testing.v1 import AppTest

    app_path = PROJECT_ROOT / "app" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60).run()
    check(not at.exception, f"GUI empty state has 0 exceptions (got {[str(e.message)[:120] for e in at.exception]})")
    check([t.label for t in at.tabs] == ["Predict", "Metrics", "Grad-CAM Gallery", "About"],
          f"GUI tabs {[t.label for t in at.tabs]}")
    check(any("not a medical diagnosis" in (c.value or "") for c in at.caption),
          "GUI disclaimer caption present")
    buf = BytesIO()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(buf, format="PNG")
    at.file_uploader[0].upload("test_mri.png", buf.getvalue(), "image/png")
    at.run()
    check(not at.exception, f"GUI valid-upload state has 0 exceptions (got {[str(e.message)[:120] for e in at.exception]})")
    metric_labels = [m.label for m in at.metric]
    check(any("Dummy predicted" in label for label in metric_labels),
          f"GUI upload shows dummy prediction metrics {metric_labels}; no errors {[e.value for e in at.error]}")
    check(len(at.get("vega_lite_chart")) >= 1,
          f"GUI upload renders probability bar chart (vega_lite_chart count={len(at.get('vega_lite_chart'))})")
    check(len(at.get("image")) >= 2,
          f"GUI upload renders preview + placeholder figure (image count={len(at.get('image'))})")

    print("ALL PHASE 2 CHECKS PASSED (test set untouched, nothing trained).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
