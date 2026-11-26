"""Checkpoint I/O with DataParallel prefix compatibility."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def _strip_module_prefix(state_dict: dict) -> dict:
    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }


_ORIGINAL_PREFIXES = {
    "model_1.convnext.": "backbone.",
    "model_1.mlla_block.": "ssa.",
    "model_1.tri_layer.": "shs.",
    "model_1.classifier1.": "backbone_classifier.",
    "model_1.classifier_mcb1.": "classifier.",
}
_UNUSED_ORIGINAL_PARAMETERS = {"logit_scale_blocks", "w_blocks1", "w_blocks2", "w_blocks3"}


def checkpoint_model_state(checkpoint: dict) -> dict:
    """Translate the original published checkpoint layout for strict loading."""
    state = _strip_module_prefix(checkpoint.get("model", checkpoint.get("state_dict", checkpoint)))
    if not any(key.startswith("model_1.convnext.") for key in state):
        return state

    converted = {}
    for key, tensor in state.items():
        if key in _UNUSED_ORIGINAL_PARAMETERS:
            continue
        for original, public in _ORIGINAL_PREFIXES.items():
            if key.startswith(original):
                key = public + key[len(original):]
                break
        if key in converted:
            raise ValueError(f"duplicate model key after checkpoint conversion: {key}")
        converted[key] = tensor
    return converted


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    strict: bool = True,
) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    raw_model = model.module if hasattr(model, "module") else model
    raw_model.load_state_dict(checkpoint_model_state(checkpoint), strict=strict)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    metrics: dict[str, float],
    config: dict,
    scheduler=None,
    scaler=None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    checkpoint = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "config": config,
    }
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    if scaler is not None and scaler.is_enabled():
        checkpoint["scaler"] = scaler.state_dict()
    torch.save(checkpoint, path)
