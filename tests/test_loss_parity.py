"""Compare the released learning objectives with the original equations."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from spikevimformer.engine.trainer import LossWeights, _compute_loss
from spikevimformer.losses import (
    hral_alignment_loss,
    hral_alignment_loss_with_history,
    rerank_features,
)


def _original_rerank(query, gallery, top_k):
    features = torch.cat((query, gallery))
    norm = features.square().sum(dim=1, keepdim=True)
    distance = torch.addmm(norm + norm.t(), features, features.t(), alpha=-2)
    original = (distance / distance.max(dim=0).values).t().numpy()
    distance[:, len(query) :] = distance.max()
    rank = distance.topk(top_k, largest=False).indices.numpy()

    def reciprocal(index, k):
        forward = rank[index, : k + 1]
        backward = rank[forward, : k + 1]
        return forward[np.where(backward == index)[0]]

    affinity = np.zeros((len(features), len(features)), dtype=np.float32)
    for index in range(len(features)):
        neighbors = reciprocal(index, top_k)
        expanded = neighbors
        for candidate in neighbors:
            smaller = reciprocal(candidate, top_k // 2)
            if len(np.intersect1d(smaller, neighbors)) > (2 / 3) * len(smaller):
                expanded = np.append(expanded, smaller)
        expanded = np.unique(expanded)
        weights = np.exp(-original[index, expanded])
        affinity[index, expanded] = weights / (weights.sum() + 1e-6)
    smoothed = np.stack([affinity[row].mean(axis=0) for row in rank])
    refined = 0.7 * features.numpy() + 0.3 * smoothed @ features.numpy()
    return F.normalize(torch.from_numpy(refined), dim=1)


def test_sparse_diffusion_matches_original_dense_reranking():
    generator = torch.Generator().manual_seed(27)
    query = torch.randn(11, 8, generator=generator)
    gallery = torch.randn(12, 8, generator=generator) * 3
    actual = torch.cat(rerank_features(query, gallery, top_k=9))
    expected = _original_rerank(query, gallery, top_k=9)
    torch.testing.assert_close(actual, expected)


def test_history_loss_is_a_diagnostic_with_no_gradient():
    query = torch.randn(3, 8, requires_grad=True)
    gallery = torch.randn(3, 8, requires_grad=True)
    history = torch.randn(6, 8, requires_grad=True)
    live = hral_alignment_loss(query, gallery, top_k=3)
    with_history = hral_alignment_loss_with_history(query, gallery, history, history, top_k=3)
    assert with_history > live
    live_grads = torch.autograd.grad(live, (query, gallery), retain_graph=True)
    history_grads = torch.autograd.grad(with_history, (query, gallery, history), allow_unused=True)
    torch.testing.assert_close(live_grads, history_grads[:2])
    assert history_grads[2] is None


def test_training_uses_spatial_maps_two_heads_and_smoothed_unclamped_infonce():
    generator = torch.Generator().manual_seed(12)

    def output():
        return SimpleNamespace(
            descriptor=torch.randn(3, 8, generator=generator),
            ssa_descriptor=torch.ones(3, 5),
            ssa_features=torch.randn(3, 5, 7, generator=generator),
            shs_logits=torch.randn(3, 4, generator=generator),
            backbone_logits=torch.randn(3, 4, generator=generator),
        )

    query, gallery = output(), output()

    class Model:
        logit_scale = torch.tensor(140.0).log()

        def __call__(self, *inputs):
            return query, gallery

    labels = torch.arange(3)
    total, actual, _, _ = _compute_loss(Model(), None, None, labels, LossWeights(), 3)
    logits = (140 * F.normalize(query.descriptor)) @ F.normalize(gallery.descriptor).t()
    info = sum(F.cross_entropy(scores, labels, label_smoothing=0.1)
               for scores in (logits, logits.t())) / 2
    ssa = 2 * (1 - F.cosine_similarity(query.ssa_features.flatten(1),
                                       gallery.ssa_features.flatten(1)).mean())
    shs = sum(F.cross_entropy(scores, labels) for scores in (
        query.shs_logits, query.backbone_logits, gallery.shs_logits, gallery.backbone_logits
    )) / 2
    torch.testing.assert_close(actual["info_nce"], info)
    torch.testing.assert_close(actual["ssa"], ssa)
    torch.testing.assert_close(actual["shs"], shs)
    torch.testing.assert_close(total, info + 0.6 * ssa + 0.54 * shs + 2 * actual["hral"])
