"""Regression tests for the original retrieval scoring protocol."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from spikevimformer.engine import evaluator


class _DescriptorModel(nn.Module):
    def forward(self, images):
        return SimpleNamespace(descriptor=images)


def _metrics(query, gallery, recall_at=(1, 2, 5)):
    return evaluator.evaluate_retrieval(
        _DescriptorModel(), [query], [gallery], torch.device("cpu"), recall_at=recall_at
    )


@pytest.mark.parametrize("numeric_ids", [False, True])
def test_retrieval_excludes_junk_and_uses_original_ap(monkeypatch, numeric_ids):
    monkeypatch.setattr(evaluator, "_QUERY_BLOCK_SIZE", 2)
    query_ids = torch.tensor([7, 8, 9]) if numeric_ids else ["a", "b", "missing"]
    gallery_ids = torch.tensor([-1, 7, 8, 7]) if numeric_ids else ["junk", "a", "b", "a"]
    query = (torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), query_ids)
    gallery = (
        torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.6, 0.8], [0.3, math.sqrt(0.91)]]),
        gallery_ids,
    )

    # Once junk is removed, a has positives at ranks 1 and 3 (AP 19/24),
    # b at rank 2 (AP 1/4), and the missing query contributes zero.
    assert _metrics(query, gallery) == pytest.approx(
        {"R@1": 100 / 3, "R@2": 200 / 3, "R@5": 200 / 3, "AP": 100 * 25 / 72}
    )


def test_retrieval_ties_keep_original_numpy_rank_order():
    gallery_ids = ["a", "junk", "b"] * 12
    query_ids = ["a", "a", "b"]
    query = (torch.ones((len(query_ids), 1)), query_ids)
    gallery = (torch.ones((len(gallery_ids), 1)), gallery_ids)

    order = np.argsort(np.ones(len(gallery_ids)))[::-1]
    expected_top = next(gallery_ids[index] for index in order if gallery_ids[index] != "junk")
    result = _metrics(query, gallery, recall_at=(1,))
    assert result["R@1"] == 100 * query_ids.count(expected_top) / len(query_ids)

    # Removing one query makes its entire gallery class junk. The remaining
    # class still has all positives at the top, including when scores tie.
    single_query = (torch.ones((1, 1)), [expected_top])
    assert _metrics(single_query, gallery, recall_at=(1,)) == {"R@1": 100.0, "AP": 100.0}
