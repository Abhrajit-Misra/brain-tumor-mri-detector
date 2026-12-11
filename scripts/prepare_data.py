"""Phase 2 (T1): stratified split into data/processed/{train,val,test}.

What this does, in order (the order is the anti-leakage rule):
1. Reads ONLY the raw folders ``data/raw/Training`` and ``data/raw/Testing``.
   Phase 1 already audited them (outputs/dataset_audit.json): 7,200 images,
   0 corrupt, 0 exact cross-split duplicates, so no files are dropped here.
2. SPLIT FIRST: per class, shuffle ``Training/`` with seed 42 and carve a
   stratified 10% validation set. Same class mix in train and val.
3. Copies (never moves) train/val into ``data/processed/`` and copies the
   shipped ``Testing/`` folder UNCHANGED to ``data/processed/test``. That
   test copy stays locked until the single Phase 4 final evaluation.
4. Augmentation happens *later*, inside the training transform only
   (src/data.py) — never on files on disk, never on val/test.

Raw files are never modified or deleted. Re-running without ``--force``
after a split exists aborts, so an accidental rerun can't silently reshuffle.

Run:
    python scripts/prepare_data.py          # first build
    python scripts/prepare_data.py --force  # rebuild deterministic split
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

# Keep in sync with the frozen contract in src/config.py.
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]
SEED = 42
VAL_FRACTION = 0.10
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_REPORT_PATH = PROJECT_ROOT / "outputs" / "data_split.json"


def list_class_images(class_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_files(files: list[Path], dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        shutil.copy2(src, dest_dir / src.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="delete existing data/processed/{train,val,test} and rebuild",
    )
    args = parser.parse_args()

    training_root = RAW_DIR / "Training"
    testing_root = RAW_DIR / "Testing"
    for folder in (training_root, testing_root):
        if not folder.is_dir():
            print(f"[error] Missing {folder}. Download/unzip the dataset first.")
            return 1

    targets = [PROCESSED_DIR / name for name in ("train", "val", "test")]
    if any(p.is_dir() and any(p.iterdir()) for p in targets) and not args.force:
        print("[error] data/processed already contains a split.")
        print("        Nothing was changed. Rerun with --force to rebuild it.")
        return 1
    if args.force:
        for name in ("train", "val", "test"):
            folder = PROCESSED_DIR / name
            if folder.exists():
                shutil.rmtree(folder)

    rng = random.Random(SEED)
    report: dict = {
        "seed": SEED,
        "val_fraction": VAL_FRACTION,
        "rule": "split first, augment second (augment lives in src/data.py, train only)",
        "phase1_audit": "7200 images, 0 corrupt, 0 cross-split duplicates (outputs/dataset_audit.json)",
        "classes": {},
    }
    totals = {"train": 0, "val": 0, "test": 0}

    print(f"Seed={SEED}  val_fraction={VAL_FRACTION}")
    print(f"{'class':<12} {'train':>7} {'val':>6} {'test':>6}  (raw Training / Testing)")
    for class_name in CLASS_NAMES:
        train_files = list_class_images(training_root / class_name)
        test_files = list_class_images(testing_root / class_name)
        if not train_files or not test_files:
            print(f"[error] No images for class {class_name!r} in raw folders.")
            return 1

        shuffled = list(train_files)
        rng.shuffle(shuffled)
        n_val = int(round(len(shuffled) * VAL_FRACTION))
        val_files = shuffled[:n_val]
        new_train_files = shuffled[n_val:]

        copy_files(new_train_files, PROCESSED_DIR / "train" / class_name)
        copy_files(val_files, PROCESSED_DIR / "val" / class_name)
        copy_files(test_files, PROCESSED_DIR / "test" / class_name)  # unchanged

        report["classes"][class_name] = {
            "raw_training": len(train_files),
            "raw_testing": len(test_files),
            "train": len(new_train_files),
            "val": len(val_files),
            "test": len(test_files),
        }
        totals["train"] += len(new_train_files)
        totals["val"] += len(val_files)
        totals["test"] += len(test_files)
        print(
            f"{class_name:<12} {len(new_train_files):>7} {len(val_files):>6} "
            f"{len(test_files):>6}  ({len(train_files)} / {len(test_files)})"
        )

    report["totals"] = totals
    print(f"{'TOTAL':<12} {totals['train']:>7} {totals['val']:>6} {totals['test']:>6}")

    SPLIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {SPLIT_REPORT_PATH}")
    print("Raw data/raw was not modified. Test set is locked until Phase 4.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
