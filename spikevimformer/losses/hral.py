"""Hierarchical re-ranking and alignment on the original sample relations."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _reciprocal_neighbors(rank: list[list[int]], width: int) -> list[set[int]]:
    neighborhoods = [set(row[:width]) for row in rank]
    return [
        {neighbor for neighbor in neighbors if index in neighborhoods[neighbor]}
        for index, neighbors in enumerate(neighborhoods)
    ]


@torch.no_grad()
def rerank_features(
    query: Tensor,
    gallery: Tensor,
    top_k: int = 20,
    query_expansion: int = 6,
    alpha: float = 0.7,
) -> tuple[Tensor, Tensor]:
    """Refine raw descriptors using the original masked reciprocal ranking.

    Gallery columns are masked only when ranking neighbors. Affinity weights
    use the original squared distances, normalized per row after transposition.
    As in the original implementation, expansion averages all retained neighbors
    whenever ``query_expansion != 1``. Computing affinity times features first
    gives the same expansion without allocating another dense affinity matrix.
    """
    features = torch.cat((query, gallery), dim=0).float()
    query_count = query.shape[0]
    count = features.shape[0]
    if count < 2:
        normalized = F.normalize(features, dim=-1)
        return normalized[:query_count], normalized[query_count:]

    top_k = min(max(1, top_k), count)
    with torch.autocast(device_type=features.device.type, enabled=False):
        norms = features.square().sum(dim=1, keepdim=True)
        distance = torch.addmm(norms + norms.t(), features, features.t(), alpha=-2)
        row_max = distance.max(dim=0).values.clamp_min(1e-12)
        ranked_distance = distance.clone()
        ranked_distance[:, query_count:] = distance.max()
        rank = ranked_distance.topk(top_k, largest=False).indices
        del ranked_distance

        # One CPU transfer for compact neighbor lists, rather than synchronizing
        # the GPU for every row and candidate in the reciprocal expansion loop.
        rank_lists = rank.tolist()
        reciprocal = _reciprocal_neighbors(rank_lists, top_k)
        half_reciprocal = _reciprocal_neighbors(rank_lists, top_k // 2 + 1)
        edge_rows, edge_columns = [], []
        for index, neighbors in enumerate(reciprocal):
            expanded = set(neighbors)
            for candidate in neighbors:
                smaller = half_reciprocal[candidate]
                if 3 * len(smaller & neighbors) > 2 * len(smaller):
                    expanded.update(smaller)
            edge_rows.extend([index] * len(expanded))
            edge_columns.extend(sorted(expanded))

        neighbor_features = torch.zeros_like(features)
        if edge_rows:
            rows = rank.new_tensor(edge_rows)
            columns = rank.new_tensor(edge_columns)
            weights = torch.exp(-distance[columns, rows] / row_max[rows])
            row_totals = weights.new_zeros(count).index_add_(0, rows, weights)
            weights = weights / (row_totals[rows] + 1e-6)
            neighbor_features.index_add_(0, rows, features[columns] * weights[:, None])

        if query_expansion != 1:
            expanded_features = torch.zeros_like(features)
            for neighbors in rank.unbind(dim=1):
                expanded_features.add_(neighbor_features[neighbors])
            neighbor_features = expanded_features / top_k

        refined = F.normalize(alpha * features + (1.0 - alpha) * neighbor_features, dim=-1)
    return refined[:query_count], refined[query_count:]


def _alignment(original: Tensor, refined: Tensor) -> Tensor:
    original = F.normalize(original.float(), dim=-1)
    refined = F.normalize(refined.detach().float(), dim=-1)
    cosine = 1.0 - F.cosine_similarity(original, refined, dim=-1).mean()
    log_prob = F.log_softmax(original @ refined.t(), dim=1)
    target_prob = F.softmax(refined @ refined.t(), dim=1)
    divergence = F.kl_div(log_prob, target_prob, reduction="batchmean")
    return cosine + divergence


def hral_alignment_loss(
    query: Tensor,
    gallery: Tensor,
    *,
    top_k: int = 20,
    query_expansion: int = 6,
    alpha: float = 0.7,
) -> Tensor:
    """Return unweighted live HRAL; the original training weight is two."""
    refined_query, refined_gallery = rerank_features(query, gallery, top_k, query_expansion, alpha)
    with torch.autocast(device_type=query.device.type, enabled=False):
        return 0.5 * (_alignment(query, refined_query) + _alignment(gallery, refined_gallery))


def hral_alignment_loss_with_history(
    query: Tensor,
    gallery: Tensor,
    historical_query: Tensor | None,
    historical_gallery: Tensor | None,
    *,
    top_k: int = 20,
    query_expansion: int = 6,
    alpha: float = 0.7,
) -> Tensor:
    """Add the original detached queue term to the live, differentiable loss."""
    loss = hral_alignment_loss(
        query, gallery, top_k=top_k, query_expansion=query_expansion, alpha=alpha
    )
    if historical_query is not None and historical_gallery is not None:
        with torch.no_grad():
            history_loss = hral_alignment_loss(
                F.normalize(historical_query.float(), dim=-1),
                F.normalize(historical_gallery.float(), dim=-1),
                top_k=top_k,
                query_expansion=query_expansion,
                alpha=alpha,
            )
        loss = loss + history_loss
    return loss


class FeatureQueue:
    """Fixed-size FIFO of detached descriptors for optional HRAL diagnostics."""

    def __init__(self, capacity: int = 4096) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._features: Tensor | None = None

    def __len__(self) -> int:
        return 0 if self._features is None else self._features.shape[0]

    @torch.no_grad()
    def enqueue(self, features: Tensor) -> None:
        features = features.detach()
        if self._features is None:
            self._features = features[-self.capacity :]
        else:
            self._features = torch.cat((self._features, features), dim=0)[-self.capacity :]

    def get(self, max_features: int | None = None) -> Tensor | None:
        if self._features is None or max_features is None or max_features >= len(self):
            return self._features
        indices = torch.randperm(len(self), device=self._features.device)[:max_features]
        return self._features[indices]
