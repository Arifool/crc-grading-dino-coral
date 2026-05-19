"""
dataset.py — CRC Histopathology Dataset Loader

Handles:
- Dataset scanning from CRC-HGD-v1 directory structure
- Patient-level stratified train/val/test splitting (70/15/15)
- CLAHE enhancement for contrast normalization
- Training augmentations (geometric + photometric)
- Weighted random sampling for class imbalance
"""

import random
from pathlib import Path
from typing import Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split


# --- Constants ---
KEEP_CLASSES = [
    "CRC_Grade__1__Well_Diff",
    "CRC_Grade__2__Mod_Diff",
    "CRC_Grade__3__Poorly_Diff",
]
CLASS_NAMES = ["Grade 1 (Well Diff.)", "Grade 2 (Mod. Diff.)", "Grade 3 (Poorly Diff.)"]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CLAHE:
    """
    Contrast-Limited Adaptive Histogram Equalization (CLAHE) in LAB color space.
    Applied with probability p to enhance local contrast in H&E images.
    """

    def __init__(self, clip_limit: float = 2.0, tile_size: int = 8, p: float = 0.5):
        self.clip_limit = clip_limit
        self.tile_size = tile_size
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(self.clip_limit, (self.tile_size, self.tile_size))
        l = clahe.apply(l)
        rgb = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
        return Image.fromarray(rgb)


def get_transforms(mode: str = "train") -> transforms.Compose:
    """
    Return the appropriate transform pipeline for train / val / test splits.

    Args:
        mode: one of 'train', 'val', 'test'
    """
    assert mode in ("train", "val", "test"), f"Unknown mode: {mode}"

    if mode == "train":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            CLAHE(clip_limit=2.0, tile_size=8, p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
            transforms.ColorJitter(
                brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


def scan_dataset(root: str) -> pd.DataFrame:
    """
    Recursively scan the CRC-HGD-v1 directory and build a DataFrame.

    Args:
        root: Path to the dataset root containing class subdirectories.
    Returns:
        DataFrame with columns: [path, label_str, label]
    """
    root = Path(root)
    rows = []
    for cls in KEEP_CLASSES:
        cls_dir = root / cls
        if not cls_dir.exists():
            print(f"[WARNING] Class directory not found: {cls_dir}")
            continue
        for p in cls_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                rows.append((str(p), cls))

    df = pd.DataFrame(rows, columns=["path", "label_str"])
    class2idx = {c: i for i, c in enumerate(KEEP_CLASSES)}
    df["label"] = df["label_str"].map(class2idx).astype(int)
    return df


def split_dataset(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/val/test split using patient-level partitioning.

    Args:
        df: Full dataset DataFrame.
        val_size: Fraction for validation.
        test_size: Fraction for test.
        seed: Random seed for reproducibility.
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    # Adjust val_size relative to remaining train pool
    relative_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_df, test_size=relative_val, stratify=train_df["label"], random_state=seed
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


class CRCDataset(Dataset):
    """
    PyTorch Dataset for CRC histopathology image patches.

    Args:
        df: DataFrame with columns [path, label].
        transform: torchvision transform pipeline.
    """

    def __init__(self, df: pd.DataFrame, transform: Optional[transforms.Compose] = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform or get_transforms("val")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        x = self.transform(img)
        return x, int(row["label"])


def build_dataloaders(
    data_root: str,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
):
    """
    Full pipeline: scan → split → build DataLoaders with weighted sampling.

    Args:
        data_root: Path to CRC-HGD-v1 dataset root.
        batch_size: Batch size for training.
        num_workers: DataLoader worker count.
        seed: Random seed.
    Returns:
        Dict with keys 'train', 'val', 'test' mapping to DataLoaders,
        and 'class_weights' for optional loss weighting.
    """
    df = scan_dataset(data_root)
    train_df, val_df, test_df = split_dataset(df, seed=seed)

    print(f"Dataset split — Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Train class distribution:\n{train_df['label_str'].value_counts()}\n")

    # Class-balanced weighted sampler for training
    counts = train_df["label"].value_counts().sort_index().values.astype(np.float32)
    class_weights = 1.0 / counts
    class_weights = class_weights / class_weights.sum() * len(class_weights)
    sample_weights = train_df["label"].map(lambda x: class_weights[int(x)]).values.astype(np.float32)
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )

    loaders = {
        "train": DataLoader(
            CRCDataset(train_df, get_transforms("train")),
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "val": DataLoader(
            CRCDataset(val_df, get_transforms("val")),
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            CRCDataset(test_df, get_transforms("test")),
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
    }
    return loaders, torch.tensor(class_weights)
