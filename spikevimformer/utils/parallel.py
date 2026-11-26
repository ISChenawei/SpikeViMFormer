"""Device selection and batch checks for single-process multi-GPU training."""

from __future__ import annotations

import torch


class _AutocastReplica(torch.nn.Module):
    def __init__(self, module: torch.nn.Module, dtype: torch.dtype) -> None:
        super().__init__()
        self.module = module
        self.dtype = dtype

    def forward(self, *args, **kwargs):
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            return self.module(*args, **kwargs)


class AutocastDataParallel(torch.nn.DataParallel):
    """Preserve the requested AMP dtype in DataParallel's worker threads."""

    def parallel_apply(self, replicas, inputs, kwargs):
        if torch.is_autocast_enabled():
            # PyTorch's parallel_apply propagates enabled state, but older
            # versions default each worker to FP16 even when the caller uses BF16.
            get_dtype = getattr(torch, "get_autocast_dtype", None)
            dtype = get_dtype("cuda") if get_dtype else torch.get_autocast_gpu_dtype()
            replicas = [_AutocastReplica(replica, dtype) for replica in replicas]
        return super().parallel_apply(replicas, inputs, kwargs)


def resolve_training_device(
    device_name: str, gpu_ids: list[int] | None
) -> tuple[torch.device, list[int]]:
    """GPU IDs are logical indices after CUDA_VISIBLE_DEVICES is applied."""
    device = torch.device(device_name)
    if gpu_ids is None:
        return device, []
    if device.type != "cuda":
        raise ValueError("--gpu-ids requires --device cuda")
    if not gpu_ids or any(index < 0 for index in gpu_ids):
        raise ValueError("--gpu-ids must contain non-negative GPU indices")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpu-ids must not contain duplicate indices")
    if not torch.cuda.is_available():
        raise ValueError("--gpu-ids requires an available CUDA device")
    count = torch.cuda.device_count()
    if any(index >= count for index in gpu_ids):
        raise ValueError(
            f"requested --gpu-ids {gpu_ids}, but only {count} CUDA devices are visible; "
            "indices are relative to CUDA_VISIBLE_DEVICES"
        )
    return torch.device("cuda", gpu_ids[0]), list(gpu_ids)


def validate_parallel_batch_size(batch_size: int, device_ids: list[int]) -> None:
    """Ensure every replica receives at least two samples for BatchNorm."""
    count = len(device_ids)
    if count > 1 and (batch_size < 2 * count or batch_size % count):
        raise ValueError(
            f"effective training batch size {batch_size} must be divisible by {count} GPUs "
            f"and at least {2 * count} (two samples per GPU); the effective batch is "
            "min(--batch-size, shared location count)"
        )


def resolve_amp_dtype(
    device: torch.device, device_ids: list[int], precision: str
) -> torch.dtype:
    """Prefer BF16's wider gradient range when every selected GPU supports it."""
    if precision == "float16":
        return torch.float16
    if precision not in ("auto", "bfloat16"):
        raise ValueError(f"unsupported AMP dtype: {precision}")
    selected = device_ids or [device.index if device.index is not None else torch.cuda.current_device()]
    supported = True
    for index in selected:
        with torch.cuda.device(index):
            supported = supported and torch.cuda.is_bf16_supported()
    if precision == "bfloat16" and not supported:
        raise ValueError("--amp-dtype bfloat16 requires BF16 support on every selected GPU")
    return torch.bfloat16 if supported else torch.float16
