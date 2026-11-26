"""End-to-end SpikeViMFormer training loop."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tqdm import tqdm

from spikevimformer.losses import (
    FeatureQueue,
    cosine_alignment_loss,
    hral_alignment_loss,
    symmetric_info_nce,
)


@dataclass(frozen=True)
class LossWeights:
    info_nce: float = 1.0
    ssa: float = 0.6
    shs: float = 0.54
    hral: float = 2.0


def _classification_loss(output, labels: Tensor) -> Tensor:
    shs_loss = F.cross_entropy(output.shs_logits, labels)
    backbone_logits = getattr(output, "backbone_logits", None)
    if backbone_logits is None:
        return shs_loss
    return 0.5 * (shs_loss + F.cross_entropy(backbone_logits, labels))


def _compute_loss(
    model: nn.Module,
    query: Tensor,
    gallery: Tensor,
    labels: Tensor,
    weights: LossWeights,
    hral_top_k: int,
    label_smoothing: float = 0.1,
) -> tuple[Tensor, dict[str, Tensor], Tensor, Tensor]:
    query_output, gallery_output = model(query, gallery)
    query_ssa = getattr(query_output, "ssa_features", None)
    gallery_ssa = getattr(gallery_output, "ssa_features", None)
    if query_ssa is None:
        query_ssa = query_output.ssa_descriptor
    if gallery_ssa is None:
        gallery_ssa = gallery_output.ssa_descriptor
    if (
        query_ssa is None
        or gallery_ssa is None
        or query_output.shs_logits is None
        or gallery_output.shs_logits is None
    ):
        raise RuntimeError("training outputs are missing; call model.train() first")

    raw_model = model.module if hasattr(model, "module") else model
    losses = {
        "info_nce": symmetric_info_nce(
            query_output.descriptor,
            gallery_output.descriptor,
            raw_model.logit_scale.exp(),
            label_smoothing,
        ),
        # Both branches of the original DSA loss reduce to this cosine distance.
        "ssa": 2.0 * cosine_alignment_loss(query_ssa, gallery_ssa),
        "shs": _classification_loss(query_output, labels)
        + _classification_loss(gallery_output, labels),
        "hral": hral_alignment_loss(
            query_output.descriptor,
            gallery_output.descriptor,
            top_k=hral_top_k,
        ),
    }
    total = (
        weights.info_nce * losses["info_nce"]
        + weights.ssa * losses["ssa"]
        + weights.shs * losses["shs"]
        + weights.hral * losses["hral"]
    )
    return total, losses, query_output.descriptor, gallery_output.descriptor


def _check_gradients(model: nn.Module) -> None:
    # Infinity norm checks for NaN/Inf before value clipping can hide +/-Inf.
    # With an infinite threshold this public PyTorch helper leaves grads intact.
    try:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf"), norm_type=float("inf"), error_if_nonfinite=True
        )
    except RuntimeError as error:
        raise RuntimeError(
            "nonfinite training gradients; the optimizer was not updated. "
            "Check the checkpoint and loss components, or try --no-amp for diagnosis."
        ) from error


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    scaler=None,
    amp_dtype: torch.dtype = torch.float16,
    scheduler=None,
    weights: LossWeights = LossWeights(),
    hral_top_k: int = 20,
    queue_size: int = 4096,
    history_samples: int = 0,
    gradient_clip: float | None = 100.0,
    label_smoothing: float = 0.1,
) -> dict[str, float]:
    model.train()
    query_queue = FeatureQueue(queue_size) if history_samples else None
    gallery_queue = FeatureQueue(queue_size) if history_samples else None
    totals = {name: 0.0 for name in ("total", "info_nce", "ssa", "shs", "hral")}
    if history_samples:
        totals["hral_history"] = 0.0
    steps = 0
    optimizer_steps = 0
    use_amp = scaler is not None and device.type == "cuda"
    use_scaler = scaler is not None and getattr(scaler, "is_enabled", lambda: True)()
    scatter_inputs = isinstance(model, nn.DataParallel) and len(model.device_ids) > 1

    progress = tqdm(loader, desc="train", leave=False)
    for query, gallery, labels, _ in progress:
        # DataParallel scatters CPU inputs directly to each device. Avoid staging
        # the entire pair of batches on the primary GPU before splitting them.
        if not scatter_inputs:
            query = query.to(device, non_blocking=True)
            gallery = gallery.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            total, losses, query_features, gallery_features = _compute_loss(
                model,
                query,
                gallery,
                labels,
                weights,
                hral_top_k,
                label_smoothing,
            )

        if query_queue is not None and gallery_queue is not None:
            with torch.no_grad():
                query_queue.enqueue(query_features)
                gallery_queue.enqueue(gallery_features)
                losses["hral_history"] = hral_alignment_loss(
                    F.normalize(query_queue.get(history_samples).float(), dim=-1),
                    F.normalize(gallery_queue.get(history_samples).float(), dim=-1),
                    top_k=hral_top_k,
                )
        step_values = torch.stack([total.detach().float(), *(
            value.detach().float() for value in losses.values()
        )]).tolist()
        if not math.isfinite(step_values[0]):
            components = dict(zip(losses, step_values[1:]))
            raise RuntimeError(f"nonfinite training loss at step {steps + 1}: {components}")

        optimizer_stepped = True
        if use_scaler:
            previous_scale = scaler.get_scale()
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            if gradient_clip is not None:
                torch.nn.utils.clip_grad_value_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer_stepped = scaler.get_scale() >= previous_scale
        else:
            total.backward()
            _check_gradients(model)
            if gradient_clip is not None:
                torch.nn.utils.clip_grad_value_(model.parameters(), gradient_clip)
            optimizer.step()
        if scheduler is not None and optimizer_stepped:
            scheduler.step()

        optimizer_steps += int(optimizer_stepped)
        batch = dict(zip(("total", *losses), step_values))
        for name, value in batch.items():
            totals[name] += value
        steps += 1
        monitor = {
            "loss": f"{batch['total']:.4f}",
            "avg": f"{totals['total'] / steps:.4f}",
            "info": f"{weights.info_nce * batch['info_nce']:.3f}",
            "ssa": f"{weights.ssa * batch['ssa']:.3f}",
            "shs": f"{weights.shs * batch['shs']:.3f}",
            "hral": f"{weights.hral * batch['hral']:.3f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            "updates": optimizer_steps,
            "skips": steps - optimizer_steps,
        }
        if "hral_history" in batch:
            monitor["history"] = f"{weights.hral * batch['hral_history']:.3f}"
        progress.set_postfix(monitor)

    if steps == 0:
        raise RuntimeError("training loader yielded no batches")
    if optimizer_steps == 0:
        raise RuntimeError(
            "the optimizer skipped every update in this epoch; "
            "try --amp-dtype bfloat16 on supported GPUs or --no-amp with a smaller batch"
        )
    return {
        **{name: value / steps for name, value in totals.items()},
        "optimizer_steps": optimizer_steps,
        "skipped_steps": steps - optimizer_steps,
    }
