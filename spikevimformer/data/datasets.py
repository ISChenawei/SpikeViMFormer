"""Image-folder datasets adapted from the original SpikeViMFormer loaders."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm"}


def _discover_images(folder: str | Path) -> dict[str, list[Path]]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"image directory does not exist: {folder}")
    identities = {}
    for identity_dir in sorted(folder.iterdir()):
        if not identity_dir.is_dir() or identity_dir.name.startswith("."):
            continue
        images = sorted(
            path for path in identity_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS
            and not any(part.startswith(".") for part in path.relative_to(identity_dir).parts)
        )
        if images:
            identities[identity_dir.name] = images
    if not identities:
        raise ValueError(f"no images found in {folder}; expected <location_id>/<image>")
    return identities


def _read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


class PairedGeoDataset(Dataset):
    """Pair the first satellite image with every drone image at a shared location.

    The first two folders are training satellite and drone folders, respectively,
    for either retrieval direction. Samples are (satellite, drone, label, identity),
    matching the refactored trainer's numeric-label position.
    """

    def __init__(
        self,
        query_folder: str | Path,
        gallery_folder: str | Path,
        query_transform: Callable | None = None,
        gallery_transform: Callable | None = None,
        *,
        prob_flip: float = 0.5,
    ) -> None:
        if not 0.0 <= prob_flip <= 1.0:
            raise ValueError("prob_flip must be between 0 and 1")
        query_images = _discover_images(query_folder)
        gallery_images = _discover_images(gallery_folder)
        self.ids = sorted(query_images.keys() & gallery_images.keys())
        if not self.ids:
            raise ValueError(
                f"no shared location identities between {query_folder} and {gallery_folder}"
            )
        self.class_to_idx = {identity: label for label, identity in enumerate(self.ids)}
        self.num_classes = len(self.ids)
        self.samples = [
            (query_images[identity][0], gallery_path, self.class_to_idx[identity], identity)
            for identity in self.ids
            for gallery_path in gallery_images[identity]
        ]
        self.labels = [sample[2] for sample in self.samples]
        self.query_transform = query_transform
        self.gallery_transform = gallery_transform
        self.prob_flip = prob_flip

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        query_path, gallery_path, label, identity = self.samples[index]
        query = _read_rgb(query_path)
        gallery = _read_rgb(gallery_path)
        if torch.rand(()).item() < self.prob_flip:
            query, gallery = ImageOps.mirror(query), ImageOps.mirror(gallery)
        if self.query_transform is not None:
            query = self.query_transform(query)
        if self.gallery_transform is not None:
            gallery = self.gallery_transform(gallery)
        return query, gallery, label, identity


class GeoImageDataset(Dataset):
    """Read every evaluation image, preserving location names across both views."""

    def __init__(self, folder: str | Path, transform: Callable | None = None) -> None:
        images = _discover_images(folder)
        self.samples = [(path, identity) for identity, paths in images.items() for path in paths]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, identity = self.samples[index]
        image = _read_rgb(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, identity
