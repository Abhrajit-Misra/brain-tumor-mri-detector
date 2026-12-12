"""Phase 3 verification: load best_model.pth safely and re-score VALIDATION.

Checks (test set is never touched here — it stays locked until Phase 4):
1. Checkpoint loads with ``weights_only=True``.
2. Top-level keys are exactly CHECKPOINT_KEYS from src/config.py.
3. ``class_names`` match the canonical order.
4. State dict loads STRICTLY into a fresh EfficientNet-B0 (4-class head).
5. A fresh validation-only inference pass (eval transform, no augmentation)
   reproduces the checkpoint's stored ``val_f1`` (tolerance 1e-3).

Writes outputs/phase3_verification.json and prints PASS/FAIL.
Exit code 0 on PASS, 1 on FAIL.

Run:  python scripts/check_phase3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from torch import nn

from src.config import (
    BEST_CHECKPOINT_PATH,
    CHECKPOINT_KEYS,
    CLASS_NAMES,
    DEVICE,
    OUTPUTS_DIR,
)
from src.data import get_val_loader
from src.model import build_model
from src.train import validate_one_epoch


def main() -> int:
    failures: list[str] = []

    ckpt = torch.load(BEST_CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    print(f"Loaded {BEST_CHECKPOINT_PATH} with weights_only=True")

    if tuple(ckpt.keys()) != CHECKPOINT_KEYS:
        failures.append(f"keys {tuple(ckpt.keys())} != {CHECKPOINT_KEYS}")
    if list(ckpt["class_names"]) != list(CLASS_NAMES):
        failures.append(f"class_names {ckpt['class_names']} != {CLASS_NAMES}")
    print(f"keys: {list(ckpt.keys())}")
    print(f"epoch={ckpt['epoch']} stored val_f1={ckpt['val_f1']:.4f}")
    print(f"config: {ckpt['config']}")

    model = build_model(num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(DEVICE)
    model.eval()
    print("state_dict loaded strictly into fresh EfficientNet-B0 (4-class head)")

    image_size = int(ckpt["config"]["image_size"])
    batch_size = int(ckpt["config"]["batch_size"])
    val_loader = get_val_loader(batch_size=batch_size, image_size=image_size)
    print(f"val images={len(val_loader.dataset)} (test loader NOT built)")
    _, metrics = validate_one_epoch(model, val_loader, nn.CrossEntropyLoss(), DEVICE)
    print(
        f"fresh val re-score: accuracy={metrics['accuracy']:.2f}% "
        f"macro_f1={metrics['macro_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f}"
    )

    diff = abs(metrics["macro_f1"] - float(ckpt["val_f1"]))
    print(f"|fresh - stored| val macro F1 = {diff:.6f}")
    if diff > 1e-3:
        failures.append(f"val F1 mismatch: fresh {metrics['macro_f1']:.4f} vs stored {ckpt['val_f1']:.4f}")

    summary = {
        "checkpoint": str(BEST_CHECKPOINT_PATH),
        "epoch": int(ckpt["epoch"]),
        "stored_val_f1": float(ckpt["val_f1"]),
        "fresh_val_macro_f1": float(metrics["macro_f1"]),
        "fresh_val_accuracy_pct": float(metrics["accuracy"]),
        "fresh_val_weighted_f1": float(metrics["weighted_f1"]),
        "fresh_val_per_class": metrics["per_class"],
        "config": ckpt["config"],
        "class_names": list(ckpt["class_names"]),
        "passed": not failures,
        "failures": failures,
    }
    out = OUTPUTS_DIR / "phase3_verification.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out}")

    if failures:
        print("FAIL: " + "; ".join(failures))
        return 1
    print("PASS: checkpoint contract + fresh validation re-score reproduce stored val F1.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
