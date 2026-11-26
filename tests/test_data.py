"""Regression checks for the data package used by both command-line entry points."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from spikevimformer.data import (
    GeoImageDataset,
    PairedGeoDataset,
    UniqueIdentityBatchSampler,
    build_dataset_paths,
    build_transforms,
)


def _image(path: Path, color=128) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 20, 3), color, dtype=np.uint8)).save(path)
    return path


@pytest.mark.parametrize("dataset,altitude", [
    ("University-1652", 150), *(('SUES-200', altitude) for altitude in (150, 200, 250, 300)),
])
@pytest.mark.parametrize("direction", ["drone2satellite", "satellite2drone"])
@pytest.mark.parametrize("use_parent", [False, True])
def test_dataset_paths(tmp_path, dataset, altitude, direction, use_parent):
    root = tmp_path / dataset
    train = root / ("train" if dataset == "University-1652" else f"Training/{altitude}")
    test = root / ("test" if dataset == "University-1652" else f"Testing/{altitude}")
    train.mkdir(parents=True)
    test.mkdir(parents=True)
    paths = build_dataset_paths(tmp_path if use_parent else root, dataset, direction, altitude)
    assert paths.train_query == train / "satellite"
    assert paths.train_gallery == train / "drone"
    query, gallery = direction.split("2")
    assert paths.test_query == test / f"query_{query}"
    assert paths.test_gallery == test / f"gallery_{gallery}"


def test_evaluation_only_dataset_does_not_require_train_split(tmp_path):
    _image(tmp_path / "test/query_drone/001/a.png")
    _image(tmp_path / "test/gallery_satellite/001/a.png")
    paths = build_dataset_paths(tmp_path, "University-1652")
    assert not paths.train_query.exists()
    assert len(GeoImageDataset(paths.test_query)) == 1


def test_invalid_paths_have_useful_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset Structure"):
        build_dataset_paths(tmp_path, "University-1652")
    with pytest.raises(ValueError, match="unsupported dataset"):
        build_dataset_paths(tmp_path, "wrong")
    with pytest.raises(ValueError, match="direction"):
        build_dataset_paths(tmp_path, "University-1652", "wrong")
    with pytest.raises(ValueError, match="altitude"):
        build_dataset_paths(tmp_path, "SUES-200", altitude=100)


def test_pairs_cover_all_drone_images_with_contiguous_labels(tmp_path):
    satellite, drone = tmp_path / "satellite", tmp_path / "drone"
    for identity, count in (("0007", 3), ("0042", 2)):
        _image(satellite / identity / "a.png", 10)
        _image(satellite / identity / "b.png", 20)
        for index in range(count):
            _image(drone / identity / f"{index}.PNG", 30 + index)
    _image(satellite / "satellite-only/a.png")
    _image(drone / "drone-only/a.png")
    transform = build_transforms(32)
    dataset = PairedGeoDataset(satellite, drone, transform, transform, prob_flip=0)
    assert dataset.ids == ["0007", "0042"]
    assert dataset.num_classes == 2
    assert len(dataset) == 5
    assert dataset.labels == [0, 0, 0, 1, 1]
    assert all(sample[0].name == "a.png" for sample in dataset.samples)
    assert {sample[1] for sample in dataset.samples} == set(drone.glob("00*/*.PNG"))
    satellite_image, drone_image, label, identity = dataset[3]
    assert satellite_image.shape == drone_image.shape == (3, 32, 32)
    assert label == 1 and identity == "0042"
    loader = DataLoader(dataset, batch_sampler=UniqueIdentityBatchSampler(dataset.labels, 2, True))
    for query, gallery, labels, identities in loader:
        assert query.shape == gallery.shape == (2, 3, 32, 32)
        assert labels.dtype == torch.long
        assert len(set(identities)) == 2


def test_pair_horizontal_flip_is_synchronized(tmp_path):
    array = np.arange(16 * 20 * 3, dtype=np.uint8).reshape(16, 20, 3)
    for view in ("satellite", "drone"):
        path = _image(tmp_path / view / "0001/a.png")
        Image.fromarray(array).save(path)
    dataset = PairedGeoDataset(tmp_path / "satellite", tmp_path / "drone", prob_flip=1)
    query, gallery, _, _ = dataset[0]
    assert np.array_equal(np.asarray(query), array[:, ::-1])
    assert np.array_equal(np.asarray(query), np.asarray(gallery))


def test_evaluation_preserves_ids_and_gallery_distractors(tmp_path):
    _image(tmp_path / "query/0042/a.png")
    _image(tmp_path / "gallery/0007/a.png")
    _image(tmp_path / "gallery/0042/a.png")
    _image(tmp_path / "gallery/.hidden/a.png")
    (tmp_path / "gallery/0042/readme.txt").write_text("not an image")
    query = GeoImageDataset(tmp_path / "query")
    gallery = GeoImageDataset(tmp_path / "gallery")
    assert query[0][1] == "0042"
    assert [gallery[i][1] for i in range(len(gallery))] == ["0007", "0042"]


def test_missing_empty_and_unmatched_image_folders(tmp_path):
    with pytest.raises(FileNotFoundError, match="image directory"):
        GeoImageDataset(tmp_path / "missing")
    with pytest.raises(ValueError, match="no images"):
        GeoImageDataset(tmp_path)
    _image(tmp_path / "satellite/0001/a.png")
    _image(tmp_path / "drone/0002/a.png")
    with pytest.raises(ValueError, match="no shared location"):
        PairedGeoDataset(tmp_path / "satellite", tmp_path / "drone")


def test_eval_normalization_rgb_conversion_and_repeatability(tmp_path):
    path = _image(tmp_path / "0007/a.png", 255)
    Image.new("L", (20, 16), 255).save(path)
    dataset = GeoImageDataset(tmp_path, build_transforms(32))
    image, identity = dataset[0]
    expected = (torch.ones(3) - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert identity == "0007"
    assert torch.allclose(image[:, 0, 0], expected, atol=1e-6)
    assert torch.equal(dataset[0][0], image)


@pytest.mark.parametrize("view", ["satellite", "drone"])
def test_training_augmentation_outputs_finite_tensors(view):
    transform = build_transforms(32, training=True, view=view)
    image = Image.fromarray(np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3))
    for _ in range(12):
        tensor = transform(image)
        assert tensor.shape == (3, 32, 32)
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()


def test_training_augmentation_respects_torch_seed():
    first = build_transforms(32, training=True, view="satellite")
    second = build_transforms(32, training=True, view="satellite")
    image = Image.fromarray(np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3))
    torch.manual_seed(45)
    expected = [first(image) for _ in range(3)]
    torch.manual_seed(45)
    actual = [second(image) for _ in range(3)]
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))


def test_train_rejects_singleton_batch(monkeypatch, capsys):
    from scripts.train import parse_args

    monkeypatch.setattr("sys.argv", ["train", "--data-root", ".", "--batch-size", "1"])
    with pytest.raises(SystemExit) as error:
        parse_args()
    assert error.value.code == 2
    assert "--batch-size must be at least 2" in capsys.readouterr().err


def test_train_rejects_single_shared_identity(tmp_path, monkeypatch):
    from scripts.train import main

    _image(tmp_path / "train/satellite/0001/a.png")
    _image(tmp_path / "train/drone/0001/a.png")
    monkeypatch.setattr("sys.argv", ["train", "--data-root", str(tmp_path),
        "--backbone-checkpoint", "not-loaded.pth"])
    with pytest.raises(ValueError, match="at least two shared"):
        main()
