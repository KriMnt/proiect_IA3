"""PneumoniaMNIST (MedMNIST v3): chest X-rays, 0 = normal, 1 = pneumonia.

Images are returned as float tensors in [0, 1] with shape (N, 1, H, W).
All attacks work in this pixel space, so eps = 8/255 means "8 gray levels".
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CLASSES = ["normal", "pneumonie"]
IMG_SIZE = 64


def load_split(split: str, size: int = IMG_SIZE):
    """Return (x, y) tensors for split in {'train', 'val', 'test'}.

    The .npz file (about 20 MB for 64x64) is downloaded once into ./data.
    """
    from medmnist import PneumoniaMNIST

    DATA_DIR.mkdir(exist_ok=True)
    ds = PneumoniaMNIST(split=split, download=True, root=str(DATA_DIR), size=size)
    x = torch.from_numpy(ds.imgs).float().div(255.0).unsqueeze(1)
    y = torch.from_numpy(ds.labels).long().view(-1)
    return x, y


def get_loaders(batch_size: int = 128, size: int = IMG_SIZE):
    """Train / val / test DataLoaders (train is shuffled)."""
    loaders = {}
    for split in ("train", "val", "test"):
        x, y = load_split(split, size)
        loaders[split] = DataLoader(
            TensorDataset(x, y), batch_size=batch_size, shuffle=(split == "train")
        )
    return loaders
