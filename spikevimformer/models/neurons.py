"""Spiking neurons used by SpikeViMFormer."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class _RoundWithStraightThroughGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, lower: float, upper: float) -> Tensor:
        ctx.lower = lower
        ctx.upper = upper
        ctx.save_for_backward(x)
        return torch.round(torch.clamp(x, min=lower, max=upper))

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        (x,) = ctx.saved_tensors
        grad = grad_output.clone()
        grad[(x < ctx.lower) | (x > ctx.upper)] = 0
        return grad, None, None


class NormalizedIntegerSpike(nn.Module):
    """Original E-SpikeFormer normalized integer spike operator.

    QTrick rounds activations clipped to [0, 4] and divides by four.
    The straight-through gradient passes inside that interval.
    """

    def __init__(self, max_spikes: int = 4) -> None:
        super().__init__()
        if max_spikes < 1:
            raise ValueError("max_spikes must be positive")
        self.max_spikes = int(max_spikes)

    def forward(self, x: Tensor) -> Tensor:
        spikes = _RoundWithStraightThroughGradient.apply(x, 0.0, float(self.max_spikes))
        return spikes / self.max_spikes


# Existing auxiliary blocks used this name before the quantizer was restored.
NormalizedIntegerLIF = NormalizedIntegerSpike
