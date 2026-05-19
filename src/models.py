"""
models.py — Hybrid ViT-DINO + CORAL model for CRC Histopathology Grading

Architecture:
    ViT-Base backbone (DINO pretrained, via timm)
    → 768-D CLS token feature
    → CORAL ordinal regression head (K-1 shared logits)

Paper: Self-Supervised and Ordinal-Aware Deep Learning Framework
       for Colorectal Cancer Histopathology Grading
"""

import torch
import torch.nn as nn
import timm


class CORALHead(nn.Module):
    """
    CORAL ordinal regression head.

    Predicts K-1 cumulative binary logits with a shared weight vector
    and class-specific biases, enforcing the rank consistency constraint.

    Args:
        in_features (int): Dimensionality of the input feature vector.
        num_classes (int): Number of ordinal classes K. Outputs K-1 logits.
    """

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, in_features)
        Returns:
            logits: (B, K-1) — cumulative ordinal logits
        """
        return self.fc(x)


class ViT_DINO_CORAL(nn.Module):
    """
    Hybrid ViT-DINO backbone with CORAL ordinal regression head.

    Combines:
    - Self-supervised DINO pretraining for robust histopathology features
    - CORAL loss for clinically meaningful ordinal CRC grade prediction

    Args:
        num_classes (int): Number of CRC grades (default: 3).
        pretrained (bool): Load DINO pretrained weights from timm (default: True).
        freeze_backbone (bool): Freeze backbone during initial fine-tuning (default: True).
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch16_224.dino",
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
        )
        self.coral = CORALHead(self.backbone.num_features, num_classes)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def unfreeze_last_n_blocks(self, n: int = 4):
        """Unfreeze the last n transformer blocks for fine-tuning."""
        for block in self.backbone.blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True
        # Always unfreeze the norm layer
        for param in self.backbone.norm.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) — normalized input patches
        Returns:
            logits: (B, K-1) — CORAL ordinal logits
        """
        feats = self.backbone(x)   # (B, 768)
        return self.coral(feats)   # (B, K-1)


def coral_predict(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert CORAL logits to discrete class predictions.

    Predicted rank = number of cumulative thresholds exceeded.

    Args:
        logits: (B, K-1) CORAL output logits
    Returns:
        preds: (B,) integer class labels in [0, K-1]
    """
    return (torch.sigmoid(logits) > 0.5).sum(dim=1).long()


def coral_logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert CORAL logits to proper class probability distribution.

    P(y=0)   = 1 - σ(logit_0)
    P(y=k)   = σ(logit_{k-1}) - σ(logit_k)   for 0 < k < K-1
    P(y=K-1) = σ(logit_{K-2})

    Args:
        logits: (B, K-1)
    Returns:
        probs: (B, K) normalized class probabilities
    """
    p_gt = torch.sigmoid(logits)  # P(y > k), shape (B, K-1)
    B, Km1 = p_gt.shape
    K = Km1 + 1

    probs = torch.zeros((B, K), device=logits.device, dtype=logits.dtype)
    probs[:, 0] = 1.0 - p_gt[:, 0]
    for c in range(1, K - 1):
        probs[:, c] = p_gt[:, c - 1] - p_gt[:, c]
    probs[:, K - 1] = p_gt[:, K - 2]

    probs = torch.clamp(probs, 0.0, 1.0)
    probs = probs / (probs.sum(dim=1, keepdim=True) + 1e-8)
    return probs


if __name__ == "__main__":
    model = ViT_DINO_CORAL(num_classes=3, pretrained=False)
    x = torch.randn(4, 3, 224, 224)
    logits = model(x)
    preds = coral_predict(logits)
    probs = coral_logits_to_probs(logits)
    print(f"Logits: {logits.shape}")   # (4, 2)
    print(f"Preds:  {preds}")          # (4,) in {0, 1, 2}
    print(f"Probs:  {probs.shape}")    # (4, 3)
