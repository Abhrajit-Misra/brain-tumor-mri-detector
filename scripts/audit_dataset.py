"""Read-only audit of data/raw for the brain-tumor MRI project.

Checks the folder layout, compares image counts with the commonly
reported Kaggle numbers, opens every image to find corrupt files, and
hashes images to list exact duplicates between Training/ and Testing/.

This script NEVER deletes, moves, or modifies dataset files. It only
writes a JSON report (default: outputs/dataset_audit.json). The test
split is counted and hashed only - no model evaluation happens here.

Run:
    python scripts/audit_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# Optional: the audit still works (counts + duplicates) without Pillow.
try:
    from PIL import Image
except ImportError:
    Image = None

# Keep in sync with the frozen contract in src/config.py.
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]

# Commonly reported counts from the Kaggle dataset page (verify them).
EXPECTED_COUNTS = {
    "Training": {
        "glioma": 1321,
        "meningioma": 1339,
        "pituitary": 1457,
        "notumor": 1595,
    },
    "Testing": {
        "glioma": 300,
        "meningioma": 306,
        "pituitary": 300,
        "notumor": 405,
    },
}

SPLITS = ("Training", "Testing")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif", ".webp"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "dataset_audit.json"
HASH_CHUNK_SIZE = 1024 * 1024  # 1 MB


def relative_path(path: Path) -> str:
    """Show paths relative to the project when possible (stable in JSON)."""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def list_images(class_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return (image files, other files) directly inside one class folder."""
    images: list[Path] = []
    other_files: list[Path] = []
    if not class_dir.is_dir():
        return images, other_files

    for path in sorted(class_dir.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
        else:
            other_files.append(path)
    return images, other_files


def sha256_file(path: Path) -> str:
    """Hash a file in chunks so large files do not fill memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_is_ok(path: Path) -> bool:
    """Open an image with Pillow and verify its header/data.

    Different Pillow versions raise different exception types for bad
    files, so a broad catch is intentional here.
    """
    if Image is None:
        return True
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only audit of the brain-tumor MRI dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="dataset root containing Training/ and Testing/ (default: data/raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="JSON report path (default: outputs/dataset_audit.json)",
    )
    args = parser.parse_args()

    # Keep the logical project path (data/raw may be a junction to a local
    # non-OneDrive folder); do not follow it just for display/JSON paths.
    data_dir = args.data_dir.absolute()
    output_path = args.output.resolve()

    print("=== Brain Tumor MRI dataset audit (READ-ONLY) ===")
    print(f"Data folder: {data_dir}")
    print(f"Classes    : {', '.join(CLASS_NAMES)}")
    print(f"Pillow     : {'available (corrupt check ON)' if Image else 'not installed (corrupt check SKIPPED)'}")

    if not data_dir.is_dir():
        print()
        print("[!] Dataset folder not found.")
        print("    Download and unzip the Kaggle dataset first (see AGENTS.md section 2):")
        print("      kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset -p data/raw --unzip")
        print("    Then rerun: python scripts/audit_dataset.py")
        print("    Nothing was changed. Exiting without error.")
        return 0

    # data/raw can exist as an empty folder (or a junction) before unzip.
    any_class_folder = any(
        (data_dir / split / class_name).is_dir()
        for split in SPLITS
        for class_name in CLASS_NAMES
    )
    if not any_class_folder:
        print()
        print("[!] Dataset folders are not ready yet:")
        print(f"    no Training/ or Testing/ class folders inside {data_dir}")
        print("    Finish downloading/unzipping the Kaggle dataset, then rerun:")
        print("      python scripts/audit_dataset.py")
        print("    Nothing was changed. Exiting without error.")
        return 0

    print()
    split_reports: dict[str, dict] = {}
    images_by_split: dict[str, list[Path]] = {split: [] for split in SPLITS}
    non_image_files: list[str] = []
    missing_class_folders: list[str] = []

    for split in SPLITS:
        expected = EXPECTED_COUNTS[split]
        expected_total = sum(expected.values())
        per_class: dict[str, int] = {}
        split_images: list[Path] = []
        split_missing: list[str] = []

        for class_name in CLASS_NAMES:
            class_dir = data_dir / split / class_name
            if not class_dir.is_dir():
                split_missing.append(relative_path(class_dir))
                missing_class_folders.append(relative_path(class_dir))
                per_class[class_name] = 0
                continue
            images, other_files = list_images(class_dir)
            per_class[class_name] = len(images)
            split_images.extend(images)
            non_image_files.extend(relative_path(path) for path in other_files)

        total = sum(per_class.values())
        split_reports[split] = {
            "folder_exists": (data_dir / split).is_dir(),
            "per_class_counts": per_class,
            "expected_per_class": expected,
            "total": total,
            "expected_total": expected_total,
            "counts_match_expected": per_class == expected,
            "missing_class_folders": split_missing,
        }
        images_by_split[split] = split_images

        print(f"{split} (expected total {expected_total})")
        for class_name in CLASS_NAMES:
            actual = per_class[class_name]
            expected_class = expected[class_name]
            if relative_path(data_dir / split / class_name) in split_missing:
                status = "[MISSING FOLDER]"
            elif actual == expected_class:
                status = "OK"
            else:
                status = f"MISMATCH ({actual - expected_class:+d})"
            print(
                f"  {class_name:<12} actual {actual:>7} | "
                f"expected {expected_class:>5} | {status}"
            )
        if total == expected_total:
            total_status = "OK"
        else:
            total_status = f"MISMATCH ({total - expected_total:+d})"
        print(
            f"  {'TOTAL':<12} actual {total:>7} | "
            f"expected {expected_total:>5} | {total_status}"
        )
        print()

    if non_image_files:
        print(f"[!] Non-image files found (ignored for counts/hashes): {len(non_image_files)}")
        for path_text in non_image_files[:10]:
            print(f"    {path_text}")
        if len(non_image_files) > 10:
            print(f"    ... and {len(non_image_files) - 10} more (see JSON report)")
        print()

    # Corrupt-image check: open every image.
    corrupt_files: list[str] = []
    if Image is None:
        print("Image integrity: SKIPPED (Pillow not installed; corrupt check unavailable)")
    else:
        print("Image integrity: opening every image with PIL.Image.verify()...")
        for split in SPLITS:
            for path in images_by_split[split]:
                if not image_is_ok(path):
                    corrupt_files.append(relative_path(path))
        print(f"  Corrupt images: {len(corrupt_files)}")
        for path_text in corrupt_files:
            print(f"    {path_text}")
    print()

    # Hash every image, then find hashes present in both splits.
    print("Hashing images with sha256 (read-only)...")
    hash_index: dict[str, dict[str, list[str]]] = {split: {} for split in SPLITS}
    unreadable_files: list[str] = []
    hashed_images = 0

    for split in SPLITS:
        for path in images_by_split[split]:
            try:
                digest = sha256_file(path)
            except OSError:
                unreadable_files.append(relative_path(path))
                continue
            hash_index[split].setdefault(digest, []).append(relative_path(path))
            hashed_images += 1

    training_hashes = hash_index["Training"]
    testing_hashes = hash_index["Testing"]
    duplicate_groups: list[dict] = []
    testing_side_copies = 0

    for digest in sorted(training_hashes):
        if digest not in testing_hashes:
            continue
        training_files = sorted(training_hashes[digest])
        testing_files = sorted(testing_hashes[digest])
        duplicate_groups.append(
            {
                "sha256": digest,
                "training_files": training_files,
                "testing_files": testing_files,
            }
        )
        testing_side_copies += len(testing_files)

    duplicate_groups.sort(key=lambda group: (group["testing_files"][0], group["sha256"]))

    print(
        "Cross-split exact duplicates (Training vs Testing): "
        f"{len(duplicate_groups)} duplicate hash(es), "
        f"{testing_side_copies} Testing-side copy/copies"
    )
    for group in duplicate_groups:
        for test_file in group["testing_files"]:
            print(f"  Testing copy: {test_file}")
            for train_file in group["training_files"]:
                print(f"    matches Training: {train_file}")
    if duplicate_groups:
        print("  NOTE: no files were deleted; Phase 2 decides whether to remove Testing-side copies.")
    if unreadable_files:
        print(f"  Unreadable files (could not hash): {len(unreadable_files)}")
        for path_text in unreadable_files:
            print(f"    {path_text}")
    print()

    images_checked = sum(len(paths) for paths in images_by_split.values()) if Image else 0
    report = {
        "data_root": relative_path(data_dir),
        "class_names": CLASS_NAMES,
        "expected_counts": EXPECTED_COUNTS,
        "splits": split_reports,
        "missing_class_folders": sorted(missing_class_folders),
        "non_image_files": sorted(non_image_files),
        "image_integrity": {
            "checked_with_pil": Image is not None,
            "method": "PIL.Image.verify" if Image else "skipped: Pillow not installed",
            "images_checked": images_checked,
            "corrupt_count": len(corrupt_files),
            "corrupt_files": sorted(corrupt_files),
        },
        "duplicates": {
            "images_hashed": hashed_images,
            "unreadable_files": sorted(unreadable_files),
            "cross_split_duplicate_hashes": len(duplicate_groups),
            "testing_side_copies": testing_side_copies,
            "cross_split_duplicates": duplicate_groups,
        },
    }

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2)
            report_file.write("\n")
    except OSError as error:
        print(f"[!] Could not write JSON report: {error}")
        return 1

    print(f"JSON report written to: {output_path}")
    print("Nothing in data/raw was changed. Test images were counted/hashed only, never evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
