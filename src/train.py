"""Training loop (Phase 2, T2 skeleton; Phase 3 owns the real run).

One epoch in plain English: ``train()`` mode -> zero grads -> forward ->
loss -> backward -> optimizer step. After each epoch we validate on the
10% val carve (``eval()`` + ``no_grad``, no augmentation) and log val F1.

Checkpoint rules (frozen in src/config.py):
- Every checkpoint has exactly CHECKPOINT_KEYS: model_state_dict, epoch,
  val_f1, class_names, config. Load with ``weights_only=True`` later.
- ``models/best_model.pth`` is saved only when VALIDATION macro F1 improves.
- ``models/last_model.pth`` is overwritten every epoch, so a timeout or
  crash during Phase 3 loses nothing.
- The test set is never touched here. Tuning happens on validation only.

Stages (architecture.md §2/§5): A) frozen backbone, train head;
B) unfreeze last block at low lr (fine-tune). CPU prints a hint to prefer
frozen-feature training, but the same loop works either way.

Run a one-batch sanity check (no full training, no checkpoint):
    python -m src.train --smoke-test
Run the real training (Phase 3):
    python -m src.train
(Both also work as ``python src/train.py ...`` thanks to the path fix below.)
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

# Allow `python src/train.py ...` as well as `python -m src.train ...`:
# add the project root (parent of src/) so `from src.config import ...` works.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from tqdm.auto import tqdm

from src.config import (
    BATCH_SIZE,
    BEST_CHECKPOINT_PATH,
    CHECKPOINT_KEYS,
    CLASS_NAMES,
    DEVICE,
    FINETUNE_EPOCHS,
    FINETUNE_LEARNING_RATE,
    FROZEN_HEAD_EPOCHS,
    HEAD_LEARNING_RATE,
    IMAGE_SIZE,
    MODELS_DIR,
    NUM_CLASSES,
    OUTPUTS_DIR,
    SEED,
    USE_AMP,
)
from src.data import get_dataloaders
from src.evaluate import compute_metrics
from src.model import build_model, freeze_backbone, unfreeze_last_block

LAST_CHECKPOINT_PATH = MODELS_DIR / "last_model.pth"
CURVES_PATH = OUTPUTS_DIR / "training_curves.png"


def set_seed(seed: int = SEED) -> None:
    """Seed 42 everywhere so runs repeat (AGENTS.md hard rule 6)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    epoch: int,
    val_f1: float,
    config: dict[str, Any],
) -> Path:
    """Save a checkpoint with exactly the frozen CHECKPOINT_KEYS."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "val_f1": float(val_f1),
        "class_names": list(CLASS_NAMES),
        "config": dict(config),
    }
    assert tuple(checkpoint.keys()) == CHECKPOINT_KEYS, checkpoint.keys()
    torch.save(checkpoint, path)
    return path


def _trainable(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    scaler: GradScaler | None = None,
    max_steps: int | None = None,
    desc: str = "train",
    keep_frozen_eval: bool = False,
    keep_prefix_frozen_eval: bool = False,
) -> float:
    """One training pass. Returns average loss over samples seen.

    ``keep_frozen_eval`` (Stage A): after ``model.train()``, put the frozen
    backbone back in eval() so its BatchNorm running stats stay frozen too
    (parameter freezing alone does not stop BN stat updates).
    ``keep_prefix_frozen_eval`` (Stage B): same idea for every backbone
    block EXCEPT the last one being fine-tuned (``features[:-1].eval()``),
    so still-frozen blocks do not drift their BN running stats.
    """
    model.train()
    if keep_frozen_eval:
        model.features.eval()
    elif keep_prefix_frozen_eval:
        model.features[:-1].eval()
    total_loss, total_seen = 0.0, 0
    for step, (images, labels) in enumerate(tqdm(loader, desc=desc, leave=False)):
        if max_steps is not None and step >= max_steps:
            break
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with autocast(device_type="cuda", enabled=USE_AMP and device == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler is not None and USE_AMP and device == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        total_seen += len(labels)
    return total_loss / max(total_seen, 1)


def validate_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: str,
    max_steps: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """Validation pass: eval() + no_grad. Returns (loss, metrics dict)."""
    model.eval()
    total_loss, total_seen = 0.0, 0
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for step, (images, labels) in enumerate(loader):
            if max_steps is not None and step >= max_steps:
                break
            images, labels = images.to(device), labels.to(device)
            with autocast(device_type="cuda", enabled=USE_AMP and device == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            total_loss += float(loss.item()) * len(labels)
            total_seen += len(labels)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    metrics = compute_metrics(y_true, y_pred, CLASS_NAMES)
    return total_loss / max(total_seen, 1), metrics


def plot_training_curves(history: list[dict[str, Any]], path: str | Path) -> Path:
    """Save loss + val-F1 curves (outputs/training_curves.png)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="train loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], marker="o", label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].legend()
    axes[0].set_title("Loss per epoch")
    axes[1].plot(epochs, [r["val_macro_f1"] for r in history], marker="o", label="val macro F1")
    axes[1].plot(epochs, [r["val_accuracy"] / 100.0 for r in history], marker="o", label="val accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score (0-1)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].set_title("Validation scores (checkpoint = best val F1)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _run_stage(
    stage_name: str,
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    criterion: nn.Module,
    epochs: int,
    learning_rate: float,
    device: str,
    config: dict[str, Any],
    history: list[dict[str, Any]],
    best_val_f1: float,
    start_epoch: int,
    scaler: GradScaler | None,
) -> tuple[float, int]:
    """Run one stage; returns (best_val_f1, next_epoch). Checkpoints saved."""
    if epochs <= 0:
        return best_val_f1, start_epoch
    if stage_name == "frozen":
        freeze_backbone(model)
    else:
        unfreeze_last_block(model)
    # Fresh optimizer per stage so the fine-tune lr applies to new params.
    optimizer = torch.optim.Adam(_trainable(model), lr=learning_rate)

    epoch = start_epoch
    for _ in range(epochs):
        epoch += 1
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            desc=f"{stage_name} epoch {epoch}",
            keep_frozen_eval=(stage_name == "frozen"),
            keep_prefix_frozen_eval=(stage_name != "frozen"),
        )
        val_loss, metrics = validate_one_epoch(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "stage": stage_name,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_weighted_f1": metrics["weighted_f1"],
        }
        history.append(row)
        print(
            f"[epoch {epoch} {stage_name}] train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_accuracy={metrics['accuracy']:.2f}% "
            f"val_macro_f1={metrics['macro_f1']:.4f}"
        )
        # Every epoch: last checkpoint (timeout-proof).
        save_checkpoint(LAST_CHECKPOINT_PATH, model, epoch, metrics["macro_f1"], config)
        # Best validation F1 only: best checkpoint (never chosen on test).
        if metrics["macro_f1"] > best_val_f1:
            best_val_f1 = metrics["macro_f1"]
            save_checkpoint(BEST_CHECKPOINT_PATH, model, epoch, best_val_f1, config)
            print(f"  -> new best val F1 {best_val_f1:.4f}; saved {BEST_CHECKPOINT_PATH}")
        plot_training_curves(history, CURVES_PATH)
    return best_val_f1, epoch


def smoke_test(args: argparse.Namespace) -> int:
    """One train step + one val forward. Proves the loop without training."""
    set_seed(args.seed)
    device = DEVICE
    print(f"device={device} image_size={args.image_size} batch={args.batch_size}")
    loaders = get_dataloaders(batch_size=args.batch_size, image_size=args.image_size)
    train_loader, val_loader = loaders["train"], loaders["val"]
    print(
        f"train images={len(train_loader.dataset)} val images={len(val_loader.dataset)} "
        f"(test loader NOT built — test stays locked until Phase 4)"
    )
    model = build_model(num_classes=NUM_CLASSES, pretrained=not args.no_pretrained)
    freeze_backbone(model)
    model.to(device)
    optimizer = torch.optim.Adam(_trainable(model), lr=args.head_lr)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda", enabled=USE_AMP and device == "cuda")

    images, labels = next(iter(train_loader))
    print(f"batch: images {tuple(images.shape)} labels {tuple(labels.shape)}")
    assert images.shape[0] == args.batch_size and images.shape[1] == 3

    loss = train_one_epoch(
        model, train_loader, criterion, optimizer, device, scaler,
        max_steps=1, keep_frozen_eval=True,  # smoke test runs the frozen stage
    )
    val_loss, partial_metrics = validate_one_epoch(
        model, val_loader, criterion, device, max_steps=1
    )
    print(f"1-step train_loss={loss:.4f}  1-batch val_loss={val_loss:.4f} (partial metrics only)")
    print(f"partial-batch val accuracy={partial_metrics['accuracy']:.2f}% "
          f"macro_f1={partial_metrics['macro_f1']:.4f} (NOT a real score — 1 batch only)")
    print("PASS: smoke test — forward/backward/step and validation ran; no test data touched.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frozen-epochs", type=int, default=FROZEN_HEAD_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=FINETUNE_EPOCHS)
    parser.add_argument("--head-lr", type=float, default=HEAD_LEARNING_RATE)
    parser.add_argument("--finetune-lr", type=float, default=FINETUNE_LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="random init (offline tests only; real run wants pretrained)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="one batch only; proves the loop, saves no checkpoint")
    args = parser.parse_args(argv)

    if args.smoke_test:
        return smoke_test(args)

    set_seed(args.seed)
    device = DEVICE
    print(f"device={device} image_size={args.image_size} batch_size={args.batch_size} seed={args.seed}")
    if device != "cuda":
        print("CPU path: same loop, frozen backbone recommended (see architecture.md §5).")

    loaders = get_dataloaders(batch_size=args.batch_size, image_size=args.image_size)
    train_loader, val_loader = loaders["train"], loaders["val"]
    model = build_model(
        num_classes=NUM_CLASSES, pretrained=not args.no_pretrained
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda", enabled=USE_AMP and device == "cuda")
    config = {
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": device,
        "pretrained": not args.no_pretrained,
        "head_lr": args.head_lr,
        "finetune_lr": args.finetune_lr,
        "frozen_epochs": args.frozen_epochs,
        "finetune_epochs": args.finetune_epochs,
        "class_names": list(CLASS_NAMES),
    }

    history: list[dict[str, Any]] = []
    best_val_f1, epoch = _run_stage(
        "frozen", model, train_loader, val_loader, criterion,
        args.frozen_epochs, args.head_lr, device, config, history,
        best_val_f1=float("-inf"), start_epoch=0, scaler=scaler,
    )
    best_val_f1, epoch = _run_stage(
        "finetune", model, train_loader, val_loader, criterion,
        args.finetune_epochs, args.finetune_lr, device, config, history,
        best_val_f1=best_val_f1, start_epoch=epoch, scaler=scaler,
    )
    print(f"Done. Best validation macro F1={best_val_f1:.4f}")
    print(f"Best checkpoint: {BEST_CHECKPOINT_PATH}")
    print(f"Training curves: {CURVES_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
