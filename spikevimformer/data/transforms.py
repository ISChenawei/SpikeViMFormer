"""Image preprocessing adapted from the original University-1652/SUES-200 loaders."""

from __future__ import annotations

from dataclasses import dataclass

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
import torch
from torch import Tensor


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ImageTransform:
    """Pickleable PIL adapter whose augmentation randomness follows PyTorch's seed."""

    pipeline: A.Compose
    training: bool

    def __call__(self, image: Image.Image) -> Tensor:
        if self.training:
            # Albumentations 2 has its own RNG. Draw from PyTorch for every image
            # so manual_seed and DataLoader's per-worker seeds control it too.
            seed = int(torch.randint(0, 2**32, (), dtype=torch.int64, device="cpu").item())
            self.pipeline.set_random_seed(seed)
        array = np.asarray(image.convert("RGB"))
        return self.pipeline(image=array)["image"]


def build_transforms(
    image_size: int, training: bool = False, *, view: str = "drone"
) -> ImageTransform:
    """Build the original active image pipeline using Albumentations 2 APIs.

    Training uses distinct satellite/drone color jitter and satellite-only
    quarter-turn rotations. Paired horizontal flips belong in the dataset so
    both views share the same flip decision.
    """
    if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size <= 0:
        raise ValueError("image_size must be a positive integer")
    if view not in {"drone", "satellite"}:
        raise ValueError("view must be 'drone' or 'satellite'")

    transforms: list = []
    if training:
        transforms.append(A.ImageCompression(quality_range=(90, 100), p=0.5))
    transforms.append(
        A.Resize(image_size, image_size, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0)
    )
    if training:
        # Preserve the original integer pixel limits after resizing.
        hole_range = (max(1, int(0.1 * image_size)), max(1, int(0.2 * image_size)))
        grid_units = max(1, image_size // max(2, image_size // 10))
        transforms.extend(
            [
                A.ColorJitter(
                    brightness=0.15,
                    contrast=0.3 if view == "satellite" else 0.7,
                    saturation=0.3,
                    hue=0.3,
                    p=0.5,
                ),
                A.OneOf([A.AdvancedBlur(p=1.0), A.Sharpen(p=1.0)], p=0.3),
                A.OneOf(
                    [
                        A.GridDropout(
                            ratio=0.4,
                            holes_number_xy=(grid_units, grid_units),
                            random_offset=False,
                            p=1.0,
                        ),
                        A.CoarseDropout(
                            num_holes_range=(10, 25),
                            hole_height_range=hole_range,
                            hole_width_range=hole_range,
                            p=1.0,
                        ),
                    ],
                    p=0.3,
                ),
            ]
        )
        if view == "satellite":
            transforms.append(A.RandomRotate90(p=1.0))
    transforms.extend([A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()])
    return ImageTransform(A.Compose(transforms, strict=True), training=training)
