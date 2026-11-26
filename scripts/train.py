"""Train SpikeViMFormer on University-1652 or SUES-200."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from spikevimformer.data import (
    GeoImageDataset,
    PairedGeoDataset,
    UniqueIdentityBatchSampler,
    build_dataset_paths,
    build_transforms,
)
from spikevimformer.engine import LossWeights, evaluate_retrieval, train_one_epoch
from spikevimformer.models import build_model
from spikevimformer.utils import load_checkpoint, save_checkpoint, seed_everything
from spikevimformer.utils.parallel import (
    AutocastDataParallel,
    resolve_amp_dtype,
    resolve_training_device,
    validate_parallel_batch_size,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--dataset", choices=("University-1652", "SUES-200"), default="University-1652"
    )
    parser.add_argument(
        "--direction",
        choices=("drone2satellite", "satellite2drone"),
        default="drone2satellite",
    )
    parser.add_argument("--altitude", type=int, choices=(150, 200, 250, 300), default=150)
    parser.add_argument("--variant", choices=("tiny", "small"), default="small")
    parser.add_argument(
        "--backbone-checkpoint",
        type=Path,
        help="matching official E-SpikeFormer 10M/19M ImageNet checkpoint",
    )
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64, help="total batch across all selected GPUs")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--hral-top-k", type=int, default=20)
    parser.add_argument("--queue-size", type=int, default=4096)
    parser.add_argument(
        "--history-samples", type=int, default=0,
        help="sample count for the optional detached HRAL history diagnostic",
    )
    parser.add_argument("--ssa-weight", type=float, default=0.6)
    parser.add_argument("--shs-weight", type=float, default=0.54)
    parser.add_argument("--hral-weight", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/default"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--gpu-ids", type=int, nargs="+",
        help="visible CUDA indices for DataParallel, e.g. --gpu-ids 0 1 2 3",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--amp-dtype", choices=("auto", "float16", "bfloat16"), default="auto",
        help="auto prefers BF16 on supported GPUs to avoid FP16 surrogate-gradient overflow",
    )
    args = parser.parse_args()
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2 for contrastive training and BatchNorm")
    if not 0.0 <= args.warmup_ratio < 1.0:
        parser.error("--warmup-ratio must be in [0, 1)")
    if not 0.0 <= args.label_smoothing <= 1.0:
        parser.error("--label-smoothing must be in [0, 1]")
    if args.epochs < 1 or args.hral_top_k < 1 or args.queue_size < 1 or args.history_samples < 0:
        parser.error("epochs, hral-top-k, and queue-size must be positive; history-samples must be nonnegative")
    if args.resume is None and args.backbone_checkpoint is None:
        parser.error(
            "--backbone-checkpoint is required for a new training run; "
            "use V3_10.0M_1x4.pth with tiny or V3_19.0M_1x4.pth with small"
        )
    return args


def _warmup_cosine(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, args.deterministic)
    device, gpu_ids = resolve_training_device(args.device, args.gpu_ids)
    paths = build_dataset_paths(
        args.data_root, args.dataset, args.direction, args.altitude
    )
    satellite_transform = build_transforms(args.image_size, training=True, view="satellite")
    drone_transform = build_transforms(args.image_size, training=True, view="drone")
    eval_transform = build_transforms(args.image_size, training=False)
    train_dataset = PairedGeoDataset(
        paths.train_query,
        paths.train_gallery,
        satellite_transform,
        drone_transform,
    )
    if train_dataset.num_classes < 2:
        raise ValueError("training requires at least two shared satellite/drone location identities")
    effective_batch_size = min(args.batch_size, train_dataset.num_classes)
    validate_parallel_batch_size(effective_batch_size, gpu_ids)
    query_dataset = GeoImageDataset(paths.test_query, eval_transform)
    gallery_dataset = GeoImageDataset(paths.test_gallery, eval_transform)

    loader_options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=UniqueIdentityBatchSampler(
            train_dataset.labels,
            batch_size=effective_batch_size,
            drop_last=True,
        ),
        **loader_options,
    )
    query_loader = DataLoader(
        query_dataset, batch_size=args.eval_batch_size, **loader_options
    )
    gallery_loader = DataLoader(
        gallery_dataset, batch_size=args.eval_batch_size, **loader_options
    )

    model = build_model(train_dataset.num_classes, args.variant).to(device)
    if args.resume is None:
        model.load_backbone_checkpoint(str(args.backbone_checkpoint))
        print(f"Loaded E-SpikeFormer backbone: {args.backbone_checkpoint}")
    if len(gpu_ids) > 1:
        model = AutocastDataParallel(model, device_ids=gpu_ids, output_device=gpu_ids[0])
        print(
            f"DataParallel GPUs={gpu_ids}: total batch={effective_batch_size}, "
            f"per-GPU batch={effective_batch_size // len(gpu_ids)}"
        )
    else:
        print(f"Training device={device}, batch={effective_batch_size}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(total_steps - 1, math.ceil(total_steps * args.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _warmup_cosine(step, total_steps, warmup_steps),
    )
    scaler = None
    amp_dtype = torch.float16
    if device.type == "cuda" and not args.no_amp:
        amp_dtype = resolve_amp_dtype(device, gpu_ids, args.amp_dtype)
        enabled = amp_dtype == torch.float16
        if hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=enabled, init_scale=1024.0)
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=enabled, init_scale=1024.0)
        print(f"Mixed precision={amp_dtype}")

    start_epoch = 1
    best_recall = float("-inf")
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer)
        if "scheduler" not in checkpoint or "optimizer" not in checkpoint:
            raise ValueError("--resume requires a training checkpoint from this release")
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None and scaler.is_enabled() and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        previous_metrics = checkpoint.get("metrics", {})
        best_recall = previous_metrics.get("best_R@1", previous_metrics.get("R@1", best_recall))

    args.output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.update(
        {
            "data_root": str(args.data_root),
            "output": str(args.output),
            "resume": str(args.resume) if args.resume else None,
            "backbone_checkpoint": (
                str(args.backbone_checkpoint) if args.backbone_checkpoint else None
            ),
            "num_classes": train_dataset.num_classes,
            "effective_batch_size": effective_batch_size,
            "effective_amp_dtype": str(amp_dtype) if scaler is not None else None,
            "warmup_steps": warmup_steps,
        }
    )
    (args.output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    weights = LossWeights(ssa=args.ssa_weight, shs=args.shs_weight, hral=args.hral_weight)

    for epoch in range(start_epoch, args.epochs + 1):
        losses = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler=scaler,
            amp_dtype=amp_dtype,
            scheduler=scheduler,
            weights=weights,
            hral_top_k=args.hral_top_k,
            queue_size=args.queue_size,
            history_samples=args.history_samples,
            label_smoothing=args.label_smoothing,
        )
        metrics = evaluate_retrieval(model, query_loader, gallery_loader, device)
        print(
            f"epoch={epoch} loss={losses['total']:.4f} "
            f"InfoNCE={losses['info_nce']:.4f} "
            f"updates={losses['optimizer_steps']}/{len(train_loader)} "
            f"R@1={metrics['R@1']:.2f} AP={metrics['AP']:.2f}"
        )
        is_best = metrics["R@1"] > best_recall
        best_recall = max(best_recall, metrics["R@1"])
        metrics["best_R@1"] = best_recall
        save_checkpoint(
            args.output / "last.pt",
            model,
            optimizer,
            epoch=epoch,
            metrics=metrics,
            config=config,
            scheduler=scheduler,
            scaler=scaler,
        )
        if is_best:
            save_checkpoint(
                args.output / "best.pt",
                model,
                optimizer,
                epoch=epoch,
                metrics=metrics,
                config=config,
                scheduler=scheduler,
                scaler=scaler,
            )


if __name__ == "__main__":
    main()
