"""Contrastive losses for paired cross-view features."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def symmetric_info_nce(
    query: Tensor, gallery: Tensor, scale: Tensor, label_smoothing: float = 0.1
) -> Tensor:
    """Symmetric InfoNCE for aligned query-gallery pairs in a batch."""

    query = F.normalize(query, dim=-1)
    gallery = F.normalize(gallery, dim=-1)
    logits = (scale * query) @ gallery.t()
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
        + F.cross_entropy(logits.t(), labels, label_smoothing=label_smoothing)
    )


def cosine_alignment_loss(query: Tensor, gallery: Tensor) -> Tensor:
    """Pairwise cosine distance on flattened spatial feature maps."""

    query = F.normalize(query.flatten(1).float(), dim=1)
    gallery = F.normalize(gallery.flatten(1).float(), dim=1)
    return 1.0 - (query * gallery).sum(dim=1).mean()
