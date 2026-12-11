"""Data pipeline (Phase 2): dataset, transforms, DataLoaders.

Plain-English summary:
- The shuffled 10% validation carve and the train/val/test folders are made
  by ``scripts/prepare_data.py`` (split first, augment second).
- This module only *reads* those folders. It never touches the raw download
  and training code never builds a test loader.
- Labels always use the frozen canonical order in ``src/config.py``:
  ``["glioma", "meningioma", "pituitary", "notumor"]``. We deliberately do
  NOT use torchvision's ``ImageFolder`` here because it sorts folder names
  alphabetically (``notumor`` would come before ``pituitary``) and would
  silently scramble the label indices used everywhere else.

Transform rule (architecture.md §1/§3): augmentation (flip / rotate ±15° /
mild brightness+contrast) applies to TRAIN only, and only because the split
already happened in ``prepare_data.py``. Val, test and the GUI share the one
identical no-augmentation eval transform.

Run a one-batch shape check with:
    python -m src.data
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DEVICE,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    NUM_WORKERS,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

__all__ = [
    "BrainMRIDataset",
    "get_train_transform",
    "get_eval_transform",
    "get_train_loader",
    "get_val_loader",
    "get_test_loader",
    "get_dataloaders",
    "denormalize",
    "main",
]


class BrainMRIDataset(Dataset):
    """Images in ``<split_dir>/<class_name>/`` with canonical label indices.

    ``split_dir`` is one of TRAIN_DIR / VAL_DIR / TEST_DIR from config.
    Files are listed in CLASS_NAMES order (never alphabetical folder order).
    """

    def __init__(self, split_dir: str | Path, transform: Any | None = None):
        self.root = Path(split_dir)
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        self.class_counts: dict[str, int] = {}
        for label, class_name in enumerate(CLASS_NAMES):
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing class folder {class_dir}. "
                    "Run `python scripts/prepare_data.py` first."
                )
            files = sorted(
                p
                for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            self.class_counts[class_name] = len(files)
            self.samples.extend((path, label) for path in files)
        if not self.samples:
            raise ValueError(f"No images found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        path, label = self.samples[index]
        # MRIs are grayscale; the pretrained network wants 3-channel RGB.
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def get_train_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Training transform: resize + augment (train only) + ImageNet norm."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),  # scales pixels to 0-1
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


def get_eval_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Eval transform shared by val, test and GUI: NO augmentation."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )


def _loader(
    dataset: BrainMRIDataset, batch_size: int, shuffle: bool, image_size: int
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        # Windows rule from AGENTS.md: num_workers=0 (worker crashes).
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),  # faster host->GPU copies; CUDA only
    )


def get_train_loader(
    batch_size: int = BATCH_SIZE, image_size: int = IMAGE_SIZE
) -> DataLoader:
    """Train loader: augmented, shuffled (the only shuffled loader)."""
    dataset = BrainMRIDataset(TRAIN_DIR, transform=get_train_transform(image_size))
    return _loader(dataset, batch_size=batch_size, shuffle=True, image_size=image_size)


def get_val_loader(
    batch_size: int = BATCH_SIZE, image_size: int = IMAGE_SIZE
) -> DataLoader:
    """Validation loader: no augmentation, no shuffle.

    Note: samples are stored class-by-class, so the FIRST val batch is all
    glioma. That is expected and harmless (a full val pass still covers all
    560 images); never judge anything from one val batch.
    """
    dataset = BrainMRIDataset(VAL_DIR, transform=get_eval_transform(image_size))
    return _loader(dataset, batch_size=batch_size, shuffle=False, image_size=image_size)


def get_test_loader(
    batch_size: int = BATCH_SIZE, image_size: int = IMAGE_SIZE
) -> DataLoader:
    """Test loader: no augmentation, no shuffle. Phase 4 final eval ONLY."""
    dataset = BrainMRIDataset(TEST_DIR, transform=get_eval_transform(image_size))
    return _loader(dataset, batch_size=batch_size, shuffle=False, image_size=image_size)


def get_dataloaders(
    batch_size: int = BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    include_test: bool = False,
) -> dict[str, DataLoader]:
    """Return {'train': ..., 'val': ...} (+ 'test' only if explicitly asked)."""
    loaders = {
        "train": get_train_loader(batch_size=batch_size, image_size=image_size),
        "val": get_val_loader(batch_size=batch_size, image_size=image_size),
    }
    if include_test:
        loaders["test"] = get_test_loader(
            batch_size=batch_size, image_size=image_size
        )
    return loaders


def denormalize(tensor: Any) -> Any:
    """Undo ImageNet normalisation for display (tensor -> [0,1] image)."""
    import torch

    mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0.0, 1.0)


def main() -> int:
    """Print one batch per split and save a decoded-sample grid to view.

    Test command:  python -m src.data
    """
    import torch

    loaders = get_dataloaders()
    for name in ("train", "val"):
        loader = loaders[name]
        dataset = loader.dataset
        images, labels = next(iter(loader))
        print(
            f"{name}: dataset_size={len(dataset)} "
            f"class_counts={dataset.class_counts}"
        )
        print(f"{name} batch: images {tuple(images.shape)}, labels {tuple(labels.shape)}")
        print(f"{name} batch labels: {labels.tolist()}")
        assert images.ndim == 4 and images.shape[1] == 3, images.shape
        assert labels.shape == (images.shape[0],), labels.shape
        assert images.shape[0] == BATCH_SIZE, images.shape

    # Save 8 decoded training samples so a human can eyeball "still an MRI?".
    train_loader = loaders["train"]
    images, labels = next(iter(train_loader))
    sample = denormalize(images[:8]).permute(0, 2, 3, 1).numpy()  # NCHW -> NHWC

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, img, label in zip(axes.ravel(), sample, labels[:8].tolist()):
        ax.imshow(img)
        ax.set_title(CLASS_NAMES[int(label)])
        ax.axis("off")
    fig.suptitle("Phase 2 check: decoded training samples (denormalised)")
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "outputs" / "phase2_samples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Saved decoded samples to: {out}")
    print("PASS: one-batch shapes correct for train and val.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
