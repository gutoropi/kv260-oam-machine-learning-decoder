from __future__ import annotations
import os
import pathlib
import random
import re
import warnings
from typing import List, Optional, Tuple, Type

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def seed_everything(seed: int = 42) -> None:
    """Seed torch, numpy, and python random for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_drive_dataset_path(relative_path: str) -> pathlib.Path:
    """Return the full path to a folder in the mounted Google Drive."""
    base_path = pathlib.Path("/content/drive/MyDrive")
    full_path = base_path / relative_path
    if not full_path.exists():
        print(f"Aviso: O caminho {full_path} não foi encontrado. Verifique se o Drive está montado corretamente.")
    return full_path


def get_transforms(img_size: int, custom_transform=None) -> transforms.Compose:
    """Build image transforms (equivalent to rescaling_preprocessing)."""
    if img_size <= 0:
        raise ValueError(f"img_size must be > 0, got {img_size}")
    transform_list = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ]
    if custom_transform:
        transform_list.append(custom_transform)
    return transforms.Compose(transform_list)


class CustomNoiseDataset(datasets.ImageFolder):
    """ImageFolder extension that extracts noise level (T) from filenames."""

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:  # pyright: ignore[reportIncompatibleMethodOverride]
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)

        filename = os.path.basename(path)
        match = re.search(r"turb_([0-9]+)_", filename)
        noise_level = match.group(1) if match else "unknown"
        if noise_level == "unknown":
            warnings.warn(f"Could not parse noise level from filename: {filename}")

        return sample, target, noise_level


def load_dataset(
    dataset_class: Type[datasets.ImageFolder],
    directory,
    img_size: int,
    batch_size: int,
    custom_transform=None,
    num_workers: int = 2,  # min 0 (main process only), max depends on CPU cores; 2-4 recommended for small datasets
    pin_memory: bool = True,
    shuffle: bool = True,
) -> Tuple[DataLoader, List[str]]:
    """Load dataset and create DataLoader with validation."""
    dir_path = pathlib.Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dir_path}")
    if img_size <= 0:
        raise ValueError(f"img_size must be > 0, got {img_size}")

    data_transforms = get_transforms(img_size, custom_transform)
    dataset = dataset_class(root=str(dir_path), transform=data_transforms)
    use_pin = pin_memory and torch.cuda.is_available()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    return loader, dataset.classes


def show_custom_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
    noise_levels: Optional[List[str]] = None,
    num_images: int = 6,
    seed: int = 42,
) -> None:
    """Display a sample of images from a batch with deterministic selection."""
    rng = np.random.RandomState(seed)
    plt.figure(figsize=(18, 5))
    batch_size = len(images)
    indices = rng.choice(batch_size, min(num_images, batch_size), replace=False)
    for i, idx in enumerate(indices):
        plt.subplot(1, num_images, i + 1)
        img = images[idx].numpy().transpose((1, 2, 0))
        plt.imshow(img)
        if noise_levels:
            plt.title(f"{class_names[labels[idx]]}\nNoise T: {noise_levels[idx]}")
        else:
            plt.title(f"{class_names[labels[idx]]}")
        plt.axis("off")
    plt.show()
