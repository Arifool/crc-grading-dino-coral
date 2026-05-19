"""
gradcam.py — Grad-CAM for Vision Transformer (ViT-DINO + CORAL)

Adapts standard Grad-CAM to work with transformer attention blocks by
reshaping the (B, N_tokens, C) sequence output into (B, C, H, W) spatial maps.

Usage:
    cam = GradCAM(model, target_layer=model.backbone.blocks[-1].norm1)
    heatmap = cam(image_tensor)  # (H, W) in [0, 1]
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import Optional, Callable

from src.losses import coral_rank_score

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def vit_reshape_transform(t: torch.Tensor) -> torch.Tensor:
    """
    Reshape ViT token sequence to spatial feature map for Grad-CAM.

    Args:
        t: (B, N, C) — token sequence including CLS token
    Returns:
        (B, C, H, W) spatial feature map (CLS token removed)
    """
    if t.dim() != 3:
        return t
    B, N, C = t.shape
    t = t[:, 1:, :]  # Remove CLS token → (B, N-1, C)
    H = W = int(math.sqrt(t.shape[1]))
    return t.permute(0, 2, 1).contiguous().view(B, C, H, W)


class GradCAM:
    """
    Gradient-weighted Class Activation Maps for ViT-DINO + CORAL.

    Uses the CORAL rank score (sum of cumulative sigmoid activations) as the
    scalar target for gradient computation, producing a single saliency map
    reflecting the model's ordinal severity prediction.

    Args:
        model: ViT_DINO_CORAL model in eval mode.
        target_layer: The transformer block to hook (default: last block norm1).
        reshape_transform: Function to convert sequence tokens to spatial maps.

    Example:
        cam = GradCAM(model, model.backbone.blocks[-1].norm1)
        heatmap = cam(x)  # x: (1, 3, 224, 224)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module,
        reshape_transform: Optional[Callable] = vit_reshape_transform,
    ):
        self.model = model
        self.target_layer = target_layer
        self.reshape_transform = reshape_transform
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove(self):
        """Clean up registered hooks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Grad-CAM heatmap for a single image.

        Args:
            x: (1, 3, H, W) — preprocessed image tensor, on correct device
        Returns:
            cam: (H, W) float tensor in [0, 1]
        """
        self.model.zero_grad(set_to_none=True)

        logits = self.model(x)                    # (1, K-1)
        score = coral_rank_score(logits).sum()    # scalar ordinal severity
        score.backward(retain_graph=True)

        A = self.activations                      # token sequence
        G = self.gradients

        if self.reshape_transform is not None:
            A = self.reshape_transform(A)         # (1, C, H, W)
            G = self.reshape_transform(G)

        weights = G.mean(dim=(2, 3), keepdim=True)
        cam = (weights * A).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)

        cam = cam[0, 0].detach().cpu()
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam


def unnormalize(x: torch.Tensor) -> np.ndarray:
    """Convert a normalized image tensor to displayable HxWx3 numpy array."""
    x = x.clone().detach().cpu()
    for c in range(3):
        x[c] = x[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c]
    return x.clamp(0, 1).permute(1, 2, 0).numpy()


def overlay_heatmap(img_np: np.ndarray, cam_np: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend Jet colormap heatmap onto original image."""
    heat = plt.cm.jet(cam_np)[..., :3]
    return np.clip((1 - alpha) * img_np + alpha * heat, 0, 1)


def show_gradcam_grid(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    class_names: list,
    n: int = 6,
    alpha: float = 0.45,
):
    """
    Display a grid of n original images alongside their Grad-CAM overlays.

    Args:
        model: Trained ViT_DINO_CORAL model.
        loader: DataLoader to sample from (first batch used).
        device: torch device.
        class_names: List of class name strings.
        n: Number of samples to display.
        alpha: Heatmap blend strength (0=image only, 1=heatmap only).
    """
    from src.models import coral_logits_to_probs

    model.eval()
    target_layer = model.backbone.blocks[-1].norm1
    cam = GradCAM(model, target_layer)

    x_batch, y_batch = next(iter(loader))
    x_batch = x_batch[:n].to(device)
    y_true = y_batch[:n].numpy()

    with torch.no_grad():
        logits = model(x_batch)
        probs = coral_logits_to_probs(logits)
        y_pred = probs.argmax(dim=1).cpu().numpy()

    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))

    for i in range(n):
        img = unnormalize(x_batch[i])

        with torch.enable_grad():
            cam_map = cam(x_batch[i:i+1])

        overlay = overlay_heatmap(img, cam_map.numpy(), alpha)

        axes[0, i].imshow(img)
        axes[0, i].set_title(f"True: {class_names[y_true[i]]}", fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f"Pred: {class_names[y_pred[i]]}", fontsize=8)
        axes[1, i].axis("off")

    plt.suptitle("Grad-CAM Visualization — ViT-DINO + CORAL", fontsize=13)
    plt.tight_layout()
    plt.show()
    cam.remove()
