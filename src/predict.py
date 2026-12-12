"""Shared prediction + Grad-CAM inference (Phase 5).

One place does "image -> predicted class + confidence % + heatmap" so the
GUI Predict tab, the Grad-CAM gallery samples and command-line checks all
use the *identical* preprocessing as the Phase 4 test evaluation:

    PIL -> RGB -> resize to the checkpoint's image_size (224 for the
    frozen best checkpoint) -> tensor 0-1 -> ImageNet normalise
    (``src.data.get_eval_transform`` - NO augmentation)

Checkpoint loading is strict and safe: ``src.gradcam.load_checkpoint``
reads it with ``weights_only=True``, checks the frozen checkpoint keys and
canonical class order, and loads the weights into a fresh EfficientNet-B0
(``pretrained=False`` - the trained weights fully define the model).

Outputs per image:
- ``predicted_label`` / ``predicted_index``: argmax class (CLASS_NAMES order)
- ``probabilities``: {class_name: fraction 0-1} for all 4 classes (softmax)
- ``confidence_pct``: softmax % for the predicted class ONLY. This is one
  image's belief - it is NOT the test accuracy % (see outputs/results.json).
- with Grad-CAM: ``heatmap`` (2-D float array 0-1, brighter = regions most
  influential to the prediction) and a 3-panel matplotlib ``figure``
  (original | heatmap | overlay). Callers own the figure: close it with
  ``plt.close(fig)`` when done.

Disclaimer: For education only - not a medical diagnosis tool.

Test command:
    .venv\\Scripts\\python.exe -m src.predict data\\processed\\test\\glioma\\Te-gl_205.jpg
    .venv\\Scripts\\python.exe -m src.predict <image> --gradcam-out outputs/predict_check.png
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import BEST_CHECKPOINT_PATH, CLASS_NAMES, DEVICE, IMAGE_SIZE
from src.data import get_eval_transform
from src.gradcam import build_gradcam, heatmap_for_tensor, load_checkpoint, make_gradcam_figure
from src.model import build_model

__all__ = [
    "Predictor",
    "load_predictor",
    "preprocess_image",
    "predict_image",
    "predict_with_gradcam",
    "predict_file",
    "main",
]


@dataclass
class Predictor:
    """Everything one prediction needs, loaded once and reused (GUI cache)."""

    model: Any
    cam: Any
    checkpoint: dict[str, Any]
    checkpoint_path: Path
    device: str
    image_size: int
    transform: Any


def load_predictor(
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
) -> Predictor:
    """Load the frozen best checkpoint strictly; return a ready Predictor.

    ``image_size`` comes from the checkpoint's own config (224 for the
    Phase 3 best model) so GUI preprocessing can never drift from the
    training/validation/evaluation preprocessing.
    """
    device_name = device or DEVICE
    ckpt_path = (
        Path(checkpoint_path) if checkpoint_path is not None else BEST_CHECKPOINT_PATH
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Phase 5 needs the frozen "
            "best checkpoint (models/best_model.pth) from Phase 3."
        )

    model = build_model(num_classes=len(CLASS_NAMES), pretrained=False)
    checkpoint = load_checkpoint(ckpt_path, model=model, map_location=device_name)
    model.to(device_name)
    model.eval()

    ckpt_config = checkpoint.get("config", {}) or {}
    image_size = int(ckpt_config.get("image_size") or IMAGE_SIZE)

    return Predictor(
        model=model,
        cam=build_gradcam(model),
        checkpoint=checkpoint,
        checkpoint_path=ckpt_path,
        device=device_name,
        image_size=image_size,
        transform=get_eval_transform(image_size),
    )


def _as_rgb_image(image: str | Path | Image.Image) -> Image.Image:
    """Accept a file path or an already-open PIL image; return RGB PIL."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return opened.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise TypeError(
        "image must be a file path or a PIL.Image; "
        f"got {type(image).__name__}"
    )


def preprocess_image(predictor: Predictor, image: str | Path | Image.Image) -> Any:
    """Eval preprocessing for ONE image -> tensor of shape (1, 3, H, W)."""
    rgb = _as_rgb_image(image)
    tensor = predictor.transform(rgb).unsqueeze(0)
    return tensor.to(predictor.device)


def _predict_tensor(predictor: Predictor, tensor: Any) -> dict[str, Any]:
    import torch

    with torch.no_grad():
        logits = predictor.model(tensor)
    probs = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
    predicted_index = int(max(range(len(probs)), key=probs.__getitem__))
    return {
        "predicted_index": predicted_index,
        "predicted_label": CLASS_NAMES[predicted_index],
        "confidence_pct": float(probs[predicted_index]) * 100.0,
        "probabilities": {
            name: float(probs[i]) for i, name in enumerate(CLASS_NAMES)
        },
    }


def predict_image(
    predictor: Predictor, image: str | Path | Image.Image
) -> dict[str, Any]:
    """Predict one image (no heatmap). Returns the dict described above."""
    return _predict_tensor(predictor, preprocess_image(predictor, image))


def predict_with_gradcam(
    predictor: Predictor,
    image: str | Path | Image.Image,
    true_label: str = "unknown",
) -> dict[str, Any]:
    """Predict one image AND build its 3-panel Grad-CAM figure.

    ``true_label`` is only used for the figure title (pass the real label
    for dataset images; GUI uploads have no known label, so "unknown").
    The heatmap targets the *predicted* class. The returned ``figure``
    is a matplotlib Figure the caller must close/save.
    """
    rgb = _as_rgb_image(image)
    tensor = preprocess_image(predictor, rgb)
    result = _predict_tensor(predictor, tensor)

    heatmap = heatmap_for_tensor(predictor.cam, tensor, result["predicted_index"])
    figure = make_gradcam_figure(
        rgb,
        heatmap,
        true_label=true_label,
        predicted_label=result["predicted_label"],
        confidence_pct=result["confidence_pct"],
    )
    return {
        **result,
        "true_label": true_label,
        "heatmap": heatmap,
        "figure": figure,
    }


def predict_file(
    predictor: Predictor,
    path: str | Path,
    true_label: str = "unknown",
    with_gradcam: bool = False,
) -> dict[str, Any]:
    """Convenience wrapper for predicting one saved image file."""
    if with_gradcam:
        return predict_with_gradcam(predictor, path, true_label=true_label)
    return predict_image(predictor, path)


def main(argv: list[str] | None = None) -> int:
    """CLI smoke test: ``python -m src.predict <image> [--gradcam-out PATH]``."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=str, help="path to one MRI image (jpg/png)")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="checkpoint path (default: models/best_model.pth)")
    parser.add_argument("--device", type=str, default=None, help="cuda/cpu (default: auto)")
    parser.add_argument("--true-label", type=str, default="unknown",
                        help="only used in the Grad-CAM figure title")
    parser.add_argument("--gradcam-out", type=str, default=None,
                        help="if given, save the 3-panel Grad-CAM figure to this PNG")
    args = parser.parse_args(argv)

    predictor = load_predictor(args.checkpoint, device=args.device)
    print(
        f"checkpoint={predictor.checkpoint_path} epoch={predictor.checkpoint.get('epoch')} "
        f"device={predictor.device} image_size={predictor.image_size}"
    )

    try:
        if args.gradcam_out:
            import matplotlib.pyplot as plt

            result = predict_with_gradcam(predictor, args.image, true_label=args.true_label)
            out = Path(args.gradcam_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            result["figure"].savefig(out, dpi=150)
            plt.close(result["figure"])
            print(f"saved Grad-CAM figure: {out}")
        else:
            result = predict_image(predictor, args.image)
    except OSError as exc:  # missing/corrupt image file: friendly CLI error
        print(f"error: could not read image {args.image!r} ({exc})", file=sys.stderr)
        return 2

    print(f"image={args.image}")
    print(f"predicted={result['predicted_label']} confidence={result['confidence_pct']:.2f}%")
    for name in CLASS_NAMES:
        print(f"  {name}: {result['probabilities'][name] * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
