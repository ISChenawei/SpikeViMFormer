"""Batch paired images without treating the same location as a negative."""

from __future__ import annotations

import heapq
import random
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Sampler


class UniqueIdentityBatchSampler(Sampler[list[int]]):
    """Visit paired samples with at most one sample per identity in each batch.

    The largest remaining identity groups are selected first to avoid exhausting
    small groups too early. Ties are randomized each time a group is reinserted,
    so identities with equal remaining sample counts mix across batches. Samples,
    complete batch order, and within-batch positions also follow PyTorch's seed.
    With ``drop_last`` disabled, every sample is visited exactly once, including
    smaller final batches when fewer distinct identities remain.
    """

    def __init__(
        self, labels: Sequence[int], batch_size: int, drop_last: bool = False
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(drop_last, bool):
            raise ValueError("drop_last must be a boolean")
        self.batch_size = batch_size
        self.drop_last = drop_last

        groups: dict[int, list[int]] = {}
        for index, label in enumerate(labels):
            groups.setdefault(label, []).append(index)
        self._groups = tuple(tuple(indices) for indices in groups.values())
        self._length = self._count_batches()

    def _count_batches(self) -> int:
        # Equal-size groups are interchangeable, so counting needs no random ties
        # and must not alter the RNG state used for the next training epoch.
        remaining = [-len(group) for group in self._groups]
        heapq.heapify(remaining)
        count = 0
        while remaining:
            if self.drop_last and len(remaining) < self.batch_size:
                break
            selected = [heapq.heappop(remaining) for _ in range(min(self.batch_size, len(remaining)))]
            for size in selected:
                if size < -1:
                    heapq.heappush(remaining, size + 1)
            count += 1
        return count

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[list[int]]:
        tie_rng = random.Random(int(torch.randint(0, 2**63 - 1, ()).item()))
        groups = [
            [indices[i] for i in torch.randperm(len(indices)).tolist()]
            for indices in self._groups
        ]
        remaining = [(-len(indices), tie_rng.random(), i) for i, indices in enumerate(groups)]
        heapq.heapify(remaining)

        batches = []
        while remaining:
            if self.drop_last and len(remaining) < self.batch_size:
                break
            selected = [heapq.heappop(remaining) for _ in range(min(self.batch_size, len(remaining)))]
            batch = [groups[group_id].pop() for _, _, group_id in selected]
            # Reinsert only after choosing the whole batch: an identity can never
            # be selected a second time within that batch.
            for size, _, group_id in selected:
                if size < -1:
                    heapq.heappush(remaining, (size + 1, tie_rng.random(), group_id))
            batches.append(batch)

        # Greedy construction favors larger groups early. Randomize the order
        # used for training and the positions scattered to each GPU, while
        # retaining any incomplete batches at the end.
        complete_batches = sum(len(batch) == self.batch_size for batch in batches)
        order = torch.randperm(complete_batches).tolist()
        order.extend(range(complete_batches, len(batches)))
        for batch_index in order:
            batch = batches[batch_index]
            yield [batch[index] for index in torch.randperm(len(batch)).tolist()]
