from itertools import islice
from pathlib import Path

import pytest
import torch
from PIL import Image

from adain.config import TrainConfig
from adain.dataset import (
    ImageFolderDataset,
    InfiniteSampler,
    build_loader,
    list_images,
    train_transform,
)


@pytest.fixture
def image_dir(tmp_path: Path) -> Path:
    (tmp_path / "nested").mkdir()
    Image.new("RGB", (80, 64), (255, 0, 0)).save(tmp_path / "a.jpg")
    Image.new("L", (64, 100), 128).save(tmp_path / "b.png")
    Image.new("RGBA", (70, 70), (0, 0, 255, 0)).save(tmp_path / "nested" / "c.PNG")
    (tmp_path / "notes.txt").write_text("not an image")
    return tmp_path


def test_list_images_filters_and_recurses(image_dir: Path) -> None:
    names = [p.name for p in list_images(image_dir)]
    assert names == ["a.jpg", "b.png", "c.PNG"]


def test_list_images_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        list_images(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="no images"):
        list_images(tmp_path)


def test_transform_rejects_crop_larger_than_resize() -> None:
    with pytest.raises(ValueError, match="crop_size"):
        train_transform(32, 64)


def test_dataset_returns_rgb_crops_in_unit_range(image_dir: Path) -> None:
    dataset = ImageFolderDataset(image_dir, train_transform(48, 32))
    assert len(dataset) == 3
    for i in range(len(dataset)):
        item = dataset[i]
        assert item.shape == (3, 32, 32)
        assert item.dtype == torch.float32
        assert 0.0 <= item.min() <= item.max() <= 1.0


def test_dataset_skips_corrupt_files(image_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    (image_dir / "0_broken.jpg").write_bytes(b"not a jpeg")
    dataset = ImageFolderDataset(image_dir, train_transform(48, 32))
    assert dataset[0].shape == (3, 32, 32)
    assert "0_broken.jpg" in caplog.text


def test_dataset_raises_when_all_files_corrupt(tmp_path: Path) -> None:
    for name in ("x.jpg", "y.png"):
        (tmp_path / name).write_bytes(b"junk")
    dataset = ImageFolderDataset(tmp_path, train_transform(48, 32), max_retries=1)
    with pytest.raises(RuntimeError, match="unreadable"):
        dataset[0]


def test_infinite_sampler_yields_permutation_blocks() -> None:
    indices = list(islice(InfiniteSampler(5, seed=3), 15))
    for block in range(3):
        assert sorted(indices[block * 5 : (block + 1) * 5]) == list(range(5))
    assert indices == list(islice(InfiniteSampler(5, seed=3), 15))
    assert indices != list(islice(InfiniteSampler(5, seed=4), 15))


def test_infinite_sampler_rejects_empty() -> None:
    with pytest.raises(ValueError, match="positive"):
        InfiniteSampler(0)


def test_build_loader_cycles_beyond_dataset_size(image_dir: Path) -> None:
    config = TrainConfig(image_size=64, crop_size=32, batch_size=2, num_workers=0)
    batches = list(islice(iter(build_loader(image_dir, config)), 4))
    assert len(batches) == 4
    assert all(b.shape == (2, 3, 32, 32) for b in batches)
