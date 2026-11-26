"""Regression checks for cross-view contrastive batch sampling."""

import pytest
import torch

from spikevimformer.data.sampler import UniqueIdentityBatchSampler


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize(
    ("labels", "batch_size"),
    [
        ([], 4),
        ([0], 1),
        ([0, 0, 1], 4),
        ([0] * 9 + [1] * 2 + [2] + [3], 3),
        ([0, 0, 1, 1, 2, 2, 3, 3], 3),
        ([0] * 20 + [1] * 20 + [2] * 5 + [3] * 4, 2),
        ([0, 0, 1, 1, 2], 1),
    ],
)
def test_batches_have_unique_identities_and_correct_length(labels, batch_size, drop_last):
    sampler = UniqueIdentityBatchSampler(labels, batch_size, drop_last)
    for seed in range(4):
        torch.manual_seed(seed)
        batches = list(sampler)
        assert len(batches) == len(sampler)
        visited = [index for batch in batches for index in batch]
        assert len(visited) == len(set(visited))
        for batch in batches:
            assert 0 < len(batch) <= batch_size
            assert len({labels[index] for index in batch}) == len(batch)
            if drop_last:
                assert len(batch) == batch_size
        if not drop_last:
            assert sorted(visited) == list(range(len(labels)))


def test_largest_groups_are_retained_until_complete_batches_are_used():
    labels = [0] * 6 + [1] * 3 + [2] * 3
    sampler = UniqueIdentityBatchSampler(labels, batch_size=2, drop_last=True)
    batches = list(sampler)
    assert len(batches) == 6
    assert sorted(index for batch in batches for index in batch) == list(range(12))


def test_sampler_respects_torch_seed_and_reshuffles_each_iteration():
    sampler = UniqueIdentityBatchSampler([0] * 8 + [1] * 8 + [2] * 8, batch_size=3)
    torch.manual_seed(71)
    first = list(sampler)
    second = list(sampler)
    assert first != second
    torch.manual_seed(71)
    assert list(sampler) == first


def test_epoch_batch_order_does_not_put_frequent_identities_first():
    labels = [0] * 6 + list(range(1, 19))
    sampler = UniqueIdentityBatchSampler(labels, batch_size=2, drop_last=True)
    first_batch_labels = []
    for seed in range(8):
        torch.manual_seed(seed)
        first_batch_labels.append([labels[index] for index in next(iter(sampler))])
    assert any(0 not in batch_labels for batch_labels in first_batch_labels)
    assert any(0 in batch_labels for batch_labels in first_batch_labels)


def test_balanced_identity_groups_mix_across_batches():
    labels = [label for label in range(32) for _ in range(20)]
    sampler = UniqueIdentityBatchSampler(labels, batch_size=8, drop_last=True)
    torch.manual_seed(1)
    negative_ids = [set() for _ in range(32)]
    for batch in sampler:
        identities = {labels[index] for index in batch}
        for label in identities:
            negative_ids[label].update(identities - {label})

    # A fixed tie order keeps each identity with the same seven negatives.
    assert all(len(neighbors) >= 25 for neighbors in negative_ids)


def test_constructing_and_measuring_sampler_does_not_consume_rng():
    torch.manual_seed(13)
    state = torch.get_rng_state().clone()
    sampler = UniqueIdentityBatchSampler([0] * 7 + [1] * 3 + [2] * 2, batch_size=3)
    assert len(sampler) == 7
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_invalid_batch_size_is_rejected(batch_size):
    with pytest.raises(ValueError, match="positive integer"):
        UniqueIdentityBatchSampler([0, 1], batch_size)


def test_non_boolean_drop_last_is_rejected():
    with pytest.raises(ValueError, match="boolean"):
        UniqueIdentityBatchSampler([0, 1], 2, drop_last=1)
