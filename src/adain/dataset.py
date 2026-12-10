"""Image-folder datasets and infinite sampling for iteration-based training."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

import torch
from PIL import Image, UnidentifiedImageError
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import v2

from adain.config import TrainConfig

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)

Transform = Callable[[Image.Image], Tensor]


def list_images(root: Path) -> list[Path]:
    """Return image files under ``root`` (recursive), sorted for reproducibility.

    Raises:
        FileNotFoundError: If ``root`` is not a directory or contains no images.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"image directory not found: {root}")
    paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise FileNotFoundError(f"no images with extensions {sorted(IMAGE_EXTENSIONS)} in {root}")
    return paths


def train_transform(image_size: int, crop_size: int) -> Transform:
    """Resize the shorter side to ``image_size``, random-crop ``crop_size``, scale to ``[0, 1]``."""
    if crop_size > image_size:
        raise ValueError("crop_size must not exceed image_size")
    transform: Transform = v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(image_size, antialias=True),
            v2.RandomCrop(crop_size),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    return transform


def eval_transform(image_size: int) -> Transform:
    """Deterministic resize of the shorter side and centre crop to ``image_size``."""
    transform: Transform = v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(image_size, antialias=True),
            v2.CenterCrop(image_size),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    return transform


def load_batch(root: Path, count: int, image_size: int) -> Tensor:
    """Load the first ``count`` images under ``root`` as a deterministic ``(N, 3, S, S)`` batch.

    Raises:
        ValueError: If ``count`` is not positive.
    """
    if count < 1:
        raise ValueError("count must be positive")
    dataset = ImageFolderDataset(root, eval_transform(image_size))
    return torch.stack([dataset[i] for i in range(min(count, len(dataset)))])


class ImageFolderDataset(Dataset[Tensor]):
    """Flat collection of RGB images loaded from a directory tree.

    Unreadable files are logged and replaced by the next readable image so that a
    single corrupt file cannot abort a long training run.

    Args:
        root: Directory searched recursively for images.
        transform: Callable mapping an RGB PIL image to a ``(3, H, W)`` tensor.
        max_retries: Number of subsequent files tried before giving up.
    """

    def __init__(self, root: Path, transform: Transform, *, max_retries: int = 10) -> None:
        self.root = root
        self.paths = list_images(root)
        self.transform = transform
        self.max_retries = max_retries

    def __len__(self) -> int:
        return len(self.paths)

    def _load(self, path: Path) -> Image.Image:
        with Image.open(path) as image:
            return image.convert("RGB")

    def __getitem__(self, index: int) -> Tensor:
        """Return the transformed image at ``index``.

        Raises:
            RuntimeError: If ``max_retries + 1`` consecutive files are unreadable.
        """
        for offset in range(self.max_retries + 1):
            path = self.paths[(index + offset) % len(self.paths)]
            try:
                image = self._load(path)
            except (OSError, UnidentifiedImageError) as exc:
                logger.warning("skipping unreadable image %s: %s", path, exc)
                continue
            return self.transform(image)
        raise RuntimeError(f"{self.max_retries + 1} consecutive unreadable images from {index}")


class InfiniteSampler(Sampler[int]):
    """Yield indices from successive random permutations without end.

    Every block of ``num_samples`` consecutive indices is a full permutation, so each
    image is seen exactly once per pass regardless of where training stops.

    Args:
        num_samples: Dataset length.
        seed: Seed for the sampler's private generator.
    """

    def __init__(self, num_samples: int, seed: int = 0) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        self.num_samples = num_samples
        self.seed = seed

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.randperm(self.num_samples, generator=generator).tolist()

    def __len__(self) -> int:
        return 2**62


def build_loader(
    root: Path,
    config: TrainConfig,
    *,
    seed: int | None = None,
    pin_memory: bool = False,
) -> DataLoader[Tensor]:
    """Create an infinite, shuffled loader of ``(B, 3, crop, crop)`` batches in ``[0, 1]``.

    Args:
        root: Image directory.
        config: Training configuration supplying sizes, batch size and workers.
        seed: Sampler seed; defaults to ``config.seed``.
        pin_memory: Pin host memory for faster host-to-GPU copies.
    """
    dataset = ImageFolderDataset(root, train_transform(config.image_size, config.crop_size))
    sampler = InfiniteSampler(len(dataset), seed=config.seed if seed is None else seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=config.num_workers > 0,
    )
