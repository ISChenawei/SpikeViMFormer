"""Cross-view retrieval evaluation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tqdm import tqdm


_QUERY_BLOCK_SIZE = 128


@torch.inference_mode()
def extract_features(
    model: nn.Module, loader, device: torch.device
) -> tuple[Tensor, list[str | int]]:
    model.eval()
    features: list[Tensor] = []
    identities: list[str | int] = []
    scatter_inputs = isinstance(model, nn.DataParallel) and len(model.device_ids) > 1
    for images, batch_identities in tqdm(loader, desc="features", leave=False):
        if not scatter_inputs:
            images = images.to(device, non_blocking=True)
        output = model(images)
        features.append(output.descriptor.float().cpu())
        if isinstance(batch_identities, Tensor):
            batch_identities = batch_identities.tolist()
        identities.extend(batch_identities)
    if not features:
        raise RuntimeError("evaluation loader yielded no images")
    return F.normalize(torch.cat(features), dim=-1), identities


def _average_precision(positive_ranks: np.ndarray) -> float:
    """Integrate precision using the original benchmark's trapezoidal rule."""
    hits = np.arange(1, len(positive_ranks) + 1, dtype=np.float64)
    precision = hits / (positive_ranks + 1)
    previous_precision = np.divide(
        hits - 1,
        positive_ranks,
        out=np.ones_like(hits),
        where=positive_ranks != 0,
    )
    return float((previous_precision + precision).mean() / 2)


@torch.inference_mode()
def evaluate_retrieval(
    model: nn.Module,
    query_loader,
    gallery_loader,
    device: torch.device,
    recall_at: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Evaluate with the original benchmark's junk exclusion and AP convention."""
    query_features, query_ids = extract_features(model, query_loader, device)
    gallery_features, gallery_ids = extract_features(model, gallery_loader, device)
    identity_codes = {identity: index for index, identity in enumerate(set(query_ids))}
    gallery_codes = np.array([identity_codes.get(identity, -1) for identity in gallery_ids])
    recalls = {k: 0 for k in recall_at}
    total_ap = 0.0

    # Both U1652 views can contain tens of thousands of images. Rank a small
    # block at a time instead of materializing the whole query-by-gallery matrix.
    for start in range(0, len(query_ids), _QUERY_BLOCK_SIZE):
        end = start + _QUERY_BLOCK_SIZE
        scores = (query_features[start:end] @ gallery_features.t()).numpy()
        # Match the original NumPy ordering, including ties. Remove gallery
        # junk after ranking because filtering first can change tie ordering.
        rankings = np.argsort(scores, axis=1)[:, ::-1]
        for query_id, ranking in zip(query_ids[start:end], rankings):
            ordered = gallery_codes[ranking]
            positive_ranks = np.flatnonzero(ordered[ordered != -1] == identity_codes[query_id])
            if positive_ranks.size == 0:
                continue  # Missing matches contribute zero over all queries.
            total_ap += _average_precision(positive_ranks)
            for k in recall_at:
                recalls[k] += int(positive_ranks[0] < k)

    count = max(1, len(query_ids))
    result = {f"R@{k}": 100.0 * value / count for k, value in recalls.items()}
    result["AP"] = 100.0 * total_ap / count
    return result
