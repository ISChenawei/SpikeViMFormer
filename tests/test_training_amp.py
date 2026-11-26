"""Skipped AMP optimizer steps must not advance the learning-rate scheduler."""

from unittest.mock import Mock

import torch

from spikevimformer.engine import trainer


class _SkippingScaler:
    def __init__(self):
        self.scale_value = 8.0
        self.steps = 0

    def get_scale(self):
        return self.scale_value

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def step(self, optimizer):
        self.steps += 1
        if self.steps > 1:
            optimizer.step()

    def update(self):
        if self.steps == 1:
            self.scale_value /= 2


def test_scheduler_only_advances_when_amp_optimizer_steps(monkeypatch):
    model = torch.nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer_step = Mock(wraps=optimizer.step)
    monkeypatch.setattr(optimizer, "step", optimizer_step)
    scheduler = Mock()

    def loss_fn(model, query, gallery, *args):
        output = model(query)
        loss = output.square().mean()
        losses = {name: loss for name in ("info_nce", "ssa", "shs", "hral")}
        return loss, losses, output.detach(), output.detach()

    monkeypatch.setattr(trainer, "_compute_loss", loss_fn)
    images = torch.ones(2, 2)
    batch = (images, images, torch.tensor([0, 1]), ["a", "b"])
    trainer.train_one_epoch(model, [batch, batch], optimizer, torch.device("cpu"),
                            scaler=_SkippingScaler(), scheduler=scheduler)
    assert optimizer_step.call_count == 1
    assert scheduler.step.call_count == 1
