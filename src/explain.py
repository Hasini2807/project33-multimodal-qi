"""Explainability helpers used by the demo.

* ``GradCAM`` produces a class-activation heatmap for the ResNet-18 vision
  branch, so a reviewer can see *where* the CNN looked.
* ``text_contributions`` ranks the TF-IDF features that pushed the text branch
  towards a class, so the note side is explainable too.

Both are deliberately dependency-light (no torchcam / captum) so the demo runs
in the same environment as the rest of the project.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Minimal Grad-CAM for a torchvision ResNet."""

    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer or model.layer4[-1]
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._capture = False
        self._handles = []
        self._register()

    def _register(self) -> None:
        def forward_hook(_module, _inputs, output):
            if not self._capture or not output.requires_grad:
                return
            self.activations = output
            output.register_hook(self._save_gradient)

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def generate(
        self, image_tensor: torch.Tensor, class_idx: Optional[int] = None
    ) -> Tuple[np.ndarray, int]:
        """Return (cam in [0,1] at input resolution, class index used)."""
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)
        self.activations = None
        self.gradients = None
        self._capture = True
        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(image_tensor)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, class_idx]
            score.backward()
        finally:
            self._capture = False

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not fire; is the target layer part of the forward pass?")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy()
        cam -= cam.min()
        denom = cam.max()
        if denom > 1e-8:
            cam /= denom
        return cam, int(class_idx)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def _jet(cam: np.ndarray) -> np.ndarray:
    """Small dependency-free jet-like colour map."""
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay_cam(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a Grad-CAM heatmap over the original image."""
    base = np.asarray(image.convert("RGB").resize((cam.shape[1], cam.shape[0])), dtype=np.float32)
    if base.shape[:2] != cam.shape[:2]:
        return image
    heat = _jet(cam).astype(np.float32)
    mask = np.clip(cam ** 0.85, 0.0, 1.0)[..., None] * alpha
    blended = base * (1.0 - mask) + heat * mask
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def text_contributions(vectorizer, clf, text: str, class_idx: int, top_k: int = 8) -> List[dict]:
    """Top TF-IDF features pushing ``text`` towards ``class_idx``."""
    X = vectorizer.transform([text])
    row = X.toarray()[0]
    coef = clf.coef_[class_idx]
    contrib = row * coef
    if not np.any(contrib > 0):
        # Fall back to signed contributions so the UI always has something.
        idx = np.argsort(np.abs(contrib))[-top_k:][::-1]
    else:
        idx = np.argsort(contrib)[-top_k:][::-1]
    names = vectorizer.get_feature_names_out()
    out = []
    seen = set()
    for i in idx:
        if abs(contrib[i]) < 1e-9:
            continue
        name = str(names[i])
        for prefix in ("word__", "char__"):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if name in seen:
            continue
        seen.add(name)
        out.append({"feature": name, "contribution": round(float(contrib[i]), 4)})
    return out
