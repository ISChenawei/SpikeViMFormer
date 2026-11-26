"""The pretrained backbone must use the original single-pass QTrick activation."""

import torch

from spikevimformer.models.neurons import NormalizedIntegerSpike


def test_qtrick_quantization_and_straight_through_gradient():
    inputs = torch.tensor(
        [-1.0, 0.0, 0.5, 0.78, 1.5, 2.5, 3.5, 4.0, 4.1],
        requires_grad=True,
    )
    spikes = NormalizedIntegerSpike()(inputs)
    torch.testing.assert_close(
        spikes, torch.tensor([0.0, 0.0, 0.0, 0.25, 0.5, 0.5, 1.0, 1.0, 1.0]),
    )
    spikes.sum().backward()
    torch.testing.assert_close(
        inputs.grad, torch.tensor([0.0, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.0]),
    )
