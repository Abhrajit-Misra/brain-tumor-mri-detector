"""Phase 2 (T1): stratified split into data/processed/{train,val,test}.

What this does, in order (the order is the anti-leakage rule):
1. Reads ONLY the raw folders ``data/raw/Training`` and ``data/raw/Testing``.
   Phase 1 already audited them (outputs/dataset_audit.json): 7,200 images,
   0 corrupt, 0 exact Training<->Testing duplicates. NOTE: a later audit
   (Phase 2 DeepSeek verification) found exact duplicates *inside*
   ``Training/`` itself (byte-identical augmented copies), so step 2 is
   duplicate-aware — see below.
2. SPLIT FIRST, GROUP-AWARE: per class, group ``Training/`` files by exact
   content hash (sha256), shuffle the GROUPS with seed 42, and assign whole
   groups to validation until it reaches ~10% of the class. Identical images
   can therefore never straddle train/val (that would leak validation and
   inflate the F1 used for checkpoint selection). No files are dropped:
   train+val still partition all of raw ``Training/`` exactly.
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
import hashlib
import json
import os
import random
import shutil
import stat
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402  (single source of truth, no drift)
    CLASS_NAMES,
    DATA_PROCESSED_DIR as PROCESSED_DIR,
    DATA_RAW_DIR as RAW_DIR,
    OUTPUTS_DIR,
    SEED,
    VAL_FRACTION,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLIT_REPORT_PATH = OUTPUTS_DIR / "data_split.json"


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_by_content(files: list[Path]) -> list[tuple[str, list[Path]]]:
    """Group byte-identical files; (hash, files) sorted by first filename."""
    by_hash: dict[str, list[Path]] = {}
    for path in files:  # files arrive sorted, so groups stay sorted
        by_hash.setdefault(sha256_file(path), []).append(path)
    return sorted(by_hash.items(), key=lambda item: item[1][0].name)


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
        def _chmod_retry(func, path, _exc):  # Windows: clear R/O attr, retry once
            os.chmod(path, stat.S_IRWXU)
            func(path)

        # rmtree(onerror=...) pre-3.12 vs rmtree(onexc=...) 3.12+; the handler
        # signature (func, path, exc) works for both, so pick by inspection.
        import inspect

        _rmtree_kwarg = (
            "onexc"
            if "onexc" in inspect.signature(shutil.rmtree).parameters
            else "onerror"
        )
        for name in ("train", "val", "test"):
            folder = PROCESSED_DIR / name
            if folder.exists():
                shutil.rmtree(folder, **{_rmtree_kwarg: _chmod_retry})

    rng = random.Random(SEED)
    report: dict = {
        "seed": SEED,
        "val_fraction": VAL_FRACTION,
        "rule": "split first, augment second (augment lives in src/data.py, train only)",
        "phase1_audit": "7200 images, 0 corrupt, 0 Training<->Testing duplicates (outputs/dataset_audit.json); duplicates INSIDE Training are handled group-aware below",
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

        # Group-aware split: identical-content groups go wholly to one side.
        groups = group_by_content(train_files)  # list[(sha256, [files])]
        rng.shuffle(groups)
        target_val = int(round(len(train_files) * VAL_FRACTION))
        val_groups: list[tuple[str, list[Path]]] = []
        n_val_so_far = 0
        for group in groups:
            if n_val_so_far >= target_val:
                break
            val_groups.append(group)
            n_val_so_far += len(group[1])
        val_hash_set = {digest for digest, _ in val_groups}
        val_files = [p for _, group in val_groups for p in group]
        new_train_files = [
            p for digest, group in groups if digest not in val_hash_set for p in group
        ]
        # Invariants: exact partition of raw Training, zero hash overlap.
        assert len(new_train_files) + len(val_files) == len(train_files)
        train_hash_set = {digest for digest, _ in groups} - val_hash_set
        assert not (train_hash_set & val_hash_set), "duplicate straddles train/val!"
        redundant = len(train_files) - len(groups)

        copy_files(new_train_files, PROCESSED_DIR / "train" / class_name)
        copy_files(val_files, PROCESSED_DIR / "val" / class_name)
        copy_files(test_files, PROCESSED_DIR / "test" / class_name)  # unchanged

        report["classes"][class_name] = {
            "raw_training": len(train_files),
            "raw_testing": len(test_files),
            "train": len(new_train_files),
            "val": len(val_files),
            "test": len(test_files),
            "duplicate_groups_in_raw_training": sum(1 for _, g in groups if len(g) > 1),
            "redundant_duplicate_files": redundant,
            "train_val_shared_hashes": 0,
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
