"""Frozen shared contracts for the brain-tumor MRI project (Phase 1).

Every other module imports these constants instead of hard-coding values,
so the class order, paths, image size, and seed can never drift between
training, evaluation, Grad-CAM, and the GUI.
"""

from pathlib import Path

import torch

# Canonical class order everywhere (note spelling: "notumor", no underscore).
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]
NUM_CLASSES = len(CLASS_NAMES)

SEED = 42

# Paths relative to the project root (one level above this file's folder).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_DIR = DATA_PROCESSED_DIR / "train"
VAL_DIR = DATA_PROCESSED_DIR / "val"
TEST_DIR = DATA_PROCESSED_DIR / "test"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BEST_CHECKPOINT_PATH = MODELS_DIR / "best_model.pth"
RESULTS_JSON_PATH = OUTPUTS_DIR / "results.json"

# Device-agnostic: GPU row (224px) vs CPU row (160px) from architecture.md §5.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_IMAGE_SIZE = 224
CPU_IMAGE_SIZE = 160
IMAGE_SIZE = GPU_IMAGE_SIZE if DEVICE == "cuda" else CPU_IMAGE_SIZE
USE_AMP = DEVICE == "cuda"  # AMP is enabled on CUDA only (Windows-safe).

BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows: worker processes crash DataLoaders, keep 0.
VAL_FRACTION = 0.10  # Stratified 10% of Training/ carved out as validation.
IMAGE_MEAN = [0.485, 0.456, 0.406]  # ImageNet mean (pretrained EfficientNet-B0).
IMAGE_STD = [0.229, 0.224, 0.225]  # ImageNet std.

# Training-stage defaults (tune on validation only, never on test).
FROZEN_HEAD_EPOCHS = 5
FINETUNE_EPOCHS = 5
HEAD_LEARNING_RATE = 1e-3
FINETUNE_LEARNING_RATE = 1e-4

# Every checkpoint must contain exactly these top-level keys.
CHECKPOINT_KEYS = ("model_state_dict", "epoch", "val_f1", "class_names", "config")

DISCLAIMER = "For education only — not a medical diagnosis tool."
