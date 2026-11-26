"""HRAL ranking must stay float32 inside mixed-precision training."""

import pytest
import torch

from spikevimformer.losses.hral import hral_alignment_loss_with_history, rerank_features


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("with_history", [False, True])
def test_hral_autocast_has_finite_outputs_and_gradients(device, with_history):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    query = torch.randn(4, 16, device=device, dtype=dtype, requires_grad=True)
    gallery = torch.randn(4, 16, device=device, dtype=dtype, requires_grad=True)
    history = torch.randn(2, 16, device=device, dtype=dtype) if with_history else None
    reference = rerank_features(query, gallery, top_k=3)
    with torch.autocast(device_type=device, dtype=dtype):
        refined = rerank_features(query, gallery, top_k=3)
        loss = hral_alignment_loss_with_history(query, gallery, history, history, top_k=3)
    for actual, expected in zip(refined, reference):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected)
    assert torch.isfinite(loss)
    loss.backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
    assert gallery.grad is not None and torch.isfinite(gallery.grad).all()
