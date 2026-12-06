"""Torch datasets and transforms."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import IMG_SIZE, ROOT

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(train: bool, img_size: int = IMG_SIZE):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.72, 1.0), ratio=(0.85, 1.18)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=12, fill=0),
                transforms.ColorJitter(brightness=0.25, contrast=0.25),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _load_image(path: Path) -> Image.Image:
    # NEU-DET is grayscale; the mirror stores 3-channel JPEGs. Converting to
    # RGB keeps torchvision's pretrained weights happy.
    return Image.open(path).convert("RGB")


class PairedImageDataset(Dataset):
    """Image + note + label. Text is returned as a string for the NLP model."""

    def __init__(self, df: pd.DataFrame, root: Path = ROOT, transform=None):
        self.df = df.reset_index(drop=True).copy()
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        rec = self.df.iloc[idx]
        img = _load_image(self.root / rec["image_path"])
        if self.transform is not None:
            img = self.transform(img)
        return {
            "image": img,
            "label": int(rec["label"]),
            "index": idx,
            "sample_id": rec["sample_id"],
            "note": rec["note_text"],
            "split": rec["split"],
            "evidence_level": rec["evidence_level"],
        }


class FusionDataset(PairedImageDataset):
    """Image + dense text vector + label, for end-to-end early fusion."""

    def __init__(self, df: pd.DataFrame, text_matrix: np.ndarray, root: Path = ROOT, transform=None):
        super().__init__(df, root=root, transform=transform)
        if len(text_matrix) != len(self.df):
            raise ValueError("text_matrix rows must match dataframe rows")
        self.text_matrix = np.asarray(text_matrix, dtype=np.float32)

    def __getitem__(self, idx: int) -> dict:
        item = super().__getitem__(idx)
        item["text"] = torch.from_numpy(self.text_matrix[idx])
        return item


def make_loader(
    df: pd.DataFrame,
    train: bool,
    batch_size: int,
    num_workers: int,
    shuffle: Optional[bool] = None,
    root: Path = ROOT,
):
    ds = PairedImageDataset(df, root=root, transform=build_transforms(train))
    return torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train if shuffle is None else shuffle,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )
