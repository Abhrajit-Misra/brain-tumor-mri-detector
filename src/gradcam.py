"""Grad-CAM heatmaps for EfficientNet-B0 (Phase 2 skeleton; wired in Phase 5).

Plain-English summary:
- Grad-CAM ("gradient-weighted class activation mapping") makes a heatmap
  of the regions most influential to the prediction. It is an explanation
  aid, not proof and not a medical diagnosis.
- The 3-panel figure shows: original | heatmap | overlay.
- EfficientNet-B0 target layer: ``model.features[-1]`` (the last conv
  block — the deepest layer that still has spatial information).

Dependency safety:
- Every ``pytorch_grad_cam`` import is lazy/guarded inside functions, so
  ``import src.gradcam`` works even if the library is not installed
  yet. (PyPI package name: ``grad-cam``; import name:
  ``pytorch_grad_cam``.)

Checkpoint loading:
- ``load_checkpoint()`` reads ``.pth`` checkpoints with
  ``weights_only=True``. This is the safe loader: it only reads tensors
  and plain data (no pickled code execution). Checkpoint top-level keys
  (frozen in src.config.CHECKPOINT_KEYS):
  ``model_state_dict``, ``epoch``, ``val_f1``, ``class_names``, ``config``.

Disclaimer: For education only — not a medical diagnosis tool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.config import CHECKPOINT_KEYS, CLASS_NAMES, DEVICE, DISCLAIMER

# Caption wording rule (architecture.md §7): say
# "regions most influential to the prediction". Never claim anything is
# detected, found, or diagnosed.
INFLUENCE_WORDING = "regions most influential to the prediction"
DISCLAIMER_TEXT = DISCLAIMER

__all__ = [
    "INFLUENCE_WORDING",
    "build_gradcam",
    "heatmap_for_tensor",
    "make_gradcam_figure",
    "load_checkpoint",
    "CLASS_NAMES",
]


def _grad_cam_imports() -> tuple[Any, Any]:
    """Import pytorch-grad-cam pieces on first use, with a clear error."""
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError as exc:  # package still installing / not installed
        raise ImportError(
            "pytorch-grad-cam is required for Grad-CAM. Install it with "
            "`pip install grad-cam` (PyPI package: grad-cam; Python import: "
            "pytorch_grad_cam). If it is already installed, an underlying "
            f"import failed: {exc}"
        ) from exc
    return GradCAM, ClassifierOutputTarget


def build_gradcam(model: Any) -> Any:
    """Return a ``pytorch_grad_cam.GradCAM`` explainer for EfficientNet-B0.

    `model` is a torchvision EfficientNet-B0 whose classifier head outputs
    our 4 classes (CLASS_NAMES order). Keep preprocessing identical to
    evaluation: PIL→RGB→resize→tensor 0–1→ImageNet normalise.

    target layer: ``model.features[-1]`` — last conv block.
    The model should be in eval mode; Grad-CAM needs gradients for its
    backward pass even when model weights themselves are frozen.
    """
    GradCAM, _ = _grad_cam_imports()
    target_layers = [model.features[-1]]
    model.eval()
    return GradCAM(model=model, target_layers=target_layers)


def heatmap_for_tensor(
    cam: Any,
    input_tensor: Any,
    target_class_idx: int,
) -> np.ndarray:
    """Return the Grad-CAM heatmap for ONE image and ONE target class.

    `cam`: explainer from ``build_gradcam()``.
    `input_tensor`: torch.Tensor already preprocessed, shape (1,3,H,W)
        [or (3,H,W); we add the batch dim]. It is moved to the model's
        device automatically. Values: tensor 0–1 + ImageNet normalisation,
        same as evaluation. No augmentation.
    `target_class_idx`: integer class index into CLASS_NAMES
        (0=glioma, 1=meningioma, 2=pituitary, 3=notumor).

    Returns: float32 numpy array shape (H,W), values in [0,1], where
        brighter = regions most influential to the prediction.
    """
    import torch

    _, ClassifierOutputTarget = _grad_cam_imports()

    if not isinstance(input_tensor, torch.Tensor):
        raise TypeError("input_tensor must be a torch.Tensor")
    if input_tensor.ndim == 3:  # (3,H,W) -> (1,3,H,W)
        input_tensor = input_tensor.unsqueeze(0)
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError(
            "input_tensor must contain exactly one image: shape (1,3,H,W) "
            f"or (3,H,W); got {tuple(input_tensor.shape)}"
        )
    if input_tensor.shape[1] != 3:
        raise ValueError(
            "input_tensor must have 3 channels (RGB); "
            f"got {input_tensor.shape[1]}"
        )

    num_classes = len(CLASS_NAMES)
    if (
        isinstance(target_class_idx, bool)
        or not isinstance(target_class_idx, (int, np.integer))
        or not 0 <= int(target_class_idx) < num_classes
    ):
        raise ValueError(
            f"target_class_idx must be an integer in 0..{num_classes - 1}; "
            f"got {target_class_idx!r}"
        )
    class_idx = int(target_class_idx)

    # Grad-CAM needs a backward pass; make sure activations can require grad
    # even if the caller used torch.no_grad() or frozen model weights.
    # Also match the model's device (CPU or GPU) so GUI wiring cannot crash.
    model = getattr(cam, "model", None)
    if model is not None:
        try:
            input_tensor = input_tensor.to(next(model.parameters()).device)
        except StopIteration:  # parameter-free stand-in model (tests)
            pass

    input_tensor = input_tensor.detach().requires_grad_(True)
    targets = [ClassifierOutputTarget(class_idx)]

    with torch.enable_grad():
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    heatmap = np.asarray(grayscale_cam[0, :], dtype=np.float32)
    heatmap = np.clip(heatmap, 0.0, 1.0)
    return heatmap


def _image_to_rgb_float(image: Any) -> np.ndarray:
    """Convert PIL image / numpy array to float32 RGB in [0,1]."""
    if isinstance(image, np.ndarray):
        arr = image
    else:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Pillow is required for image conversion.") from exc
        if isinstance(image, Image.Image):
            arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        else:
            raise TypeError(
                "original_image must be a PIL.Image or numpy.ndarray; "
                f"got {type(image).__name__}"
            )

    arr = np.asarray(arr)
    if arr.ndim == 2:  # grayscale -> RGB
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:  # H,W,1 -> RGB
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:  # drop alpha
        arr = arr[..., :3]

    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected an RGB image; got shape {arr.shape}")

    arr = arr.astype(np.float32)
    if arr.size and float(arr.max()) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _resize_heatmap(heat: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a [0,1] heatmap to (height, width) using PIL (lazy import)."""
    if heat.shape == (height, width):
        return heat
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Pillow is required to resize the heatmap.") from exc
    heat_image = Image.fromarray(np.uint8(np.clip(heat, 0.0, 1.0) * 255.0))
    heat_image = heat_image.resize((width, height), Image.BILINEAR)
    return np.asarray(heat_image, dtype=np.float32) / 255.0


def make_gradcam_figure(
    original_image: Any,
    heatmap: np.ndarray,
    true_label: str,
    predicted_label: str,
    confidence_pct: float,
    *,
    disclaimer: str = DISCLAIMER_TEXT,
) -> Any:
    """Make the 3-panel Grad-CAM figure: original | heatmap | overlay.

    `original_image`: PIL RGB image or numpy image; pass the full-size
        upload for a nice figure (the heatmap is resized to match it).
    `heatmap`: float array shape (H,W) in [0,1] from ``heatmap_for_tensor``.
    `true_label`: correct class name, e.g. "glioma" or "notumor".
    `predicted_label`: predicted class name.
    `confidence_pct`: model confidence in percent, e.g. 87.5 for 87.5%.

    Figure title: True: <...> | Predicted: <...> | Confidence: <...%>
    Heatmap wording: regions most influential to the prediction.
    Returns a matplotlib Figure; caller saves it / passes it to Streamlit.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for Grad-CAM figures. Install it with "
            "`pip install matplotlib`."
        ) from exc

    rgb_img = _image_to_rgb_float(original_image)

    heat = np.asarray(heatmap, dtype=np.float32)
    if heat.ndim == 3 and heat.shape[0] == 1:  # (1,H,W) -> (H,W)
        heat = heat[0, :, :]
    if heat.ndim == 1 and heat.size == rgb_img.shape[0] * rgb_img.shape[1]:
        heat = heat.reshape(rgb_img.shape[0], rgb_img.shape[1])
    if heat.ndim != 2:
        raise ValueError(f"heatmap must be a 2-D array; got shape {heat.shape}")
    heat = np.clip(heat, 0.0, 1.0)
    heat = _resize_heatmap(heat, rgb_img.shape[0], rgb_img.shape[1])

    # Build overlay. Prefer pytorch-grad-cam's standard helper; keep import
    # lazy/guarded. If it is unavailable, fail with a clear message.
    try:
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError as exc:
        raise ImportError(
            "pytorch-grad-cam is required to render the overlay. Install it "
            "with `pip install grad-cam`."
        ) from exc

    overlay = show_cam_on_image(
        rgb_img.astype(np.float32),
        heat.astype(np.float32),
        use_rgb=True,
    )
    overlay = _image_to_rgb_float(overlay)

    confidence_value = float(confidence_pct)
    title = (
        f"True: {true_label} | Predicted: {predicted_label} | "
        f"Confidence: {confidence_value:.1f}%"
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    ax_original, ax_heatmap, ax_overlay = axes

    ax_original.imshow(rgb_img)
    ax_original.set_title("Original")
    ax_heatmap.imshow(heat, cmap="jet", vmin=0.0, vmax=1.0)
    ax_heatmap.set_title(
        "Grad-CAM heatmap:\n" + INFLUENCE_WORDING
    )
    ax_overlay.imshow(overlay)
    ax_overlay.set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title)
    if disclaimer:
        fig.text(0.5, 0.01, disclaimer, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    return fig


def load_checkpoint(
    checkpoint_path: str | Path,
    model: Any | None = None,
    map_location: Any = None,
) -> dict[str, Any]:
    """Load a checkpoint saved by training; returns the checkpoint dict.

    Uses ``weights_only=True`` (documented requirement): ``torch.load``
    only reads tensors + plain Python data, not arbitrary pickled code.

    Checkpoint must contain (frozen in src.config.CHECKPOINT_KEYS):
      - ``model_state_dict``: model weights
      - ``epoch``: int, epoch number
      - ``val_f1``: float, validation macro F1 (checkpoint selection;
        never chosen from test numbers)
      - ``class_names``: list, canonical class order (CLASS_NAMES)
      - ``config``: dict, training/preprocessing settings

    If `model` is given, ``checkpoint["model_state_dict"]`` is loaded into
    it and ``model.eval()`` is called. `map_location` defaults to the
    project DEVICE ("cpu" when no GPU), so a checkpoint trained on a GPU
    still loads on a CPU-only laptop.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to load checkpoints.") from exc

    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location=map_location if map_location is not None else DEVICE,
        weights_only=True,  # safe load; only tensors + plain data
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"checkpoint must be a dict; got {type(checkpoint).__name__}"
        )

    missing = [key for key in CHECKPOINT_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(
            f"checkpoint missing required keys {missing}; expected keys: "
            f"{list(CHECKPOINT_KEYS)}"
        )
    unexpected = sorted(set(checkpoint) - set(CHECKPOINT_KEYS))
    if unexpected:
        raise ValueError(
            f"checkpoint has unexpected keys {unexpected}; expected exactly: "
            f"{list(CHECKPOINT_KEYS)}"
        )
    if list(checkpoint["class_names"]) != list(CLASS_NAMES):
        raise ValueError(
            f"checkpoint class_names {list(checkpoint['class_names'])} do not "
            f"match canonical order {list(CLASS_NAMES)}; refusing to load"
        )

    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

    return checkpoint
