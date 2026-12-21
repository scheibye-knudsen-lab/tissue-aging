"""PyTorch datasets for slide-level HDF5 feature bags."""

from __future__ import annotations

import os
from typing import Optional, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dim_reduction import PCAReducer

DEFAULT_FEATURE_KEYS = ("feat", "features")


def load_h5_bag(
    path: str,
    feat_keys: Sequence[str] = DEFAULT_FEATURE_KEYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Load tile features and normalized 2D coordinates from an HDF5 bag file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature bag not found: {path}")

    with h5py.File(path, "r") as f:
        features = None
        for key in feat_keys:
            if key in f:
                features = f[key][:]
                break
        if features is None:
            raise KeyError(f"None of {feat_keys} found in {path}")

        coords = f["coords"][:] if "coords" in f else np.ones((len(features), 2), dtype=np.float32)

    features = np.asarray(features, dtype=np.float32)
    if features.ndim == 1:
        features = features.reshape(1, -1)

    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim == 1:
        coords = coords.reshape(1, -1)
    if coords.size == 0:
        coords = np.ones((len(features), 2), dtype=np.float32)

    if np.isnan(features).any():
        raise ValueError(f"NaN detected in features at {path}")
    if np.isnan(coords).any():
        raise ValueError(f"NaN detected in coords at {path}")

    coords_xy = coords[:, :2]
    max_coords = coords_xy.max(axis=0)
    max_coords = np.where(max_coords == 0, 1.0, max_coords)
    coords_norm = (coords_xy / max_coords).astype(np.float32)
    return features, coords_norm


class SlideFeatureDataset(Dataset):
    """Dataset of labeled slide feature bags for training and validation."""

    def __init__(
        self,
        slide_df: pd.DataFrame,
        feature_reducer: Optional[PCAReducer] = None,
    ) -> None:
        self.slide_df = slide_df.copy().reset_index(drop=True)
        self.feature_reducer = feature_reducer

    def __len__(self) -> int:
        return len(self.slide_df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, torch.Tensor]:
        row = self.slide_df.iloc[idx]
        features, coords = load_h5_bag(row["feature_path"])
        if self.feature_reducer is not None:
            features = self.feature_reducer.transform(features)
        return (
            torch.from_numpy(features),
            float(row["age"]),
            torch.from_numpy(coords),
        )


class InferenceBagDataset(Dataset):
    """Dataset of unlabeled slide feature bags for inference."""

    def __init__(
        self,
        bag_paths: Sequence[str],
        feature_reducer: Optional[PCAReducer] = None,
    ) -> None:
        self.bag_paths = list(bag_paths)
        self.feature_reducer = feature_reducer

    def __len__(self) -> int:
        return len(self.bag_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str, torch.Tensor]:
        path = self.bag_paths[idx]
        slide_id = os.path.splitext(os.path.basename(path))[0]
        features, coords = load_h5_bag(path)
        if self.feature_reducer is not None:
            features = self.feature_reducer.transform(features)
        return (
            torch.from_numpy(features),
            slide_id,
            torch.from_numpy(coords),
        )


def collate_train_bags(batch):
    """Collate single-slide training bags."""
    features = torch.cat([item[0] for item in batch], dim=0)
    labels = torch.tensor([item[1] for item in batch], dtype=torch.float32)
    coords = torch.cat([item[2] for item in batch], dim=0)
    return features, labels, coords


def collate_inference_bags(batch):
    """Collate single-slide inference bags."""
    if len(batch) != 1:
        raise ValueError("Inference DataLoader expects batch_size=1.")
    features, slide_id, coords = batch[0]
    return features, slide_id, coords
