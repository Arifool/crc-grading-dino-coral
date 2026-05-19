"""
losses.py — CORAL Ordinal Regression Loss

The CORAL loss decomposes K-class ordinal classification into K-1
binary tasks (cumulative threshold crossings), penalizing each with
binary cross-entropy. This explicitly encodes the ordinal grade
structure of colorectal cancer (Grade 1 < Grade 2 < Grade 3).

Reference:
    Cao, W., Mirjalili, V., & Raschka, S. (2020).
    Rank consistent ordinal regression for neural networks with
    application to age estimation. Pattern Recognition Letters.
"""

import torch
import torch.nn.functional as F


def coral_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute the CORAL ordinal regression loss.

    Converts integer class targets into K-1 binary cumulative targets,
    then computes binary cross-entropy for each threshold.

    Args:
        logits:  (B, K-1) — raw CORAL output logits (before sigmoid)
        targets: (B,)     — integer class labels in [0, K-1]

    Returns:
        loss: scalar tensor — mean CORAL loss over the batch

    Example:
        >>> logits = torch.randn(8, 2)       # K=3 → 2 binary tasks
        >>> targets = torch.tensor([0, 1, 2, 0, 1, 2, 1, 0])
        >>> loss = coral_loss(logits, targets)
    """
    B, Km1 = logits.shape
    K = Km1 + 1

    # Build binary cumulative targets: t_k = 1 if y > k, else 0
    # Shape: (B, K-1)
    targets_binary = torch.zeros(B, Km1, device=logits.device, dtype=logits.dtype)
    for k in range(Km1):
        targets_binary[:, k] = (targets > k).float()

    # Binary cross-entropy for each of the K-1 thresholds, summed across tasks
    loss = F.binary_cross_entropy_with_logits(
        logits, targets_binary, reduction="mean"
    )
    return loss


def coral_rank_score(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute a continuous ordinal rank score from CORAL logits.

    Score = sum of P(y > k) for k in {0, ..., K-2}.
    Range: [0, K-1]. Used for Grad-CAM backpropagation and ranking.

    Args:
        logits: (B, K-1)
    Returns:
        score: (B,) float tensor in [0, K-1]
    """
    return torch.sigmoid(logits).sum(dim=1)
