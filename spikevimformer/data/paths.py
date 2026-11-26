"""Locate the prepared University-1652 and SUES-200 splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetPaths:
    train_query: Path
    train_gallery: Path
    test_query: Path
    test_gallery: Path


def build_dataset_paths(
    data_root: str | Path,
    dataset: str,
    direction: str = "drone2satellite",
    altitude: int = 150,
) -> DatasetPaths:
    """Accept a dataset directory or its parent, including evaluation-only data.

    As in the original training code, satellite images anchor training pairs
    and every drone image is sampled. Direction selects only the retrieval splits.
    """
    if dataset not in ("University-1652", "SUES-200"):
        raise ValueError(f"unsupported dataset: {dataset!r}")
    if direction not in ("drone2satellite", "satellite2drone"):
        raise ValueError(f"unsupported retrieval direction: {direction!r}")
    if dataset == "SUES-200" and altitude not in (150, 200, 250, 300):
        raise ValueError("SUES-200 altitude must be 150, 200, 250, or 300")

    data_root = Path(data_root).expanduser()
    split_names = ("train", "test") if dataset == "University-1652" else ("Training", "Testing")
    candidates = (data_root / dataset, data_root)
    root = next(
        (candidate for candidate in candidates
         if any((candidate / split).is_dir() for split in split_names)),
        None,
    )
    if root is None:
        searched = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            f"cannot locate {dataset} in {searched}; expected "
            f"{' or '.join(split_names)} directories (see README Dataset Structure)"
        )

    train_root, test_root = (root / split for split in split_names)
    if dataset == "SUES-200":
        train_root /= str(altitude)
        test_root /= str(altitude)
    query_view, gallery_view = direction.split("2")
    return DatasetPaths(
        train_query=train_root / "satellite",
        train_gallery=train_root / "drone",
        test_query=test_root / f"query_{query_view}",
        test_gallery=test_root / f"gallery_{gallery_view}",
    )
