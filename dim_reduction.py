"""Whitened PCA dimensionality reduction for tile-level foundation model embeddings."""

from __future__ import annotations

import os
import pickle
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA


class PCAReducer:
    """Wraps scikit-learn PCA (with optional whitening) for tile feature reduction."""

    def __init__(
        self,
        n_components: int = 512,
        whiten: bool = True,
        random_state: int = 0,
    ) -> None:
        self.n_components = n_components
        self.whiten = whiten
        self.random_state = random_state
        self._pca: Optional[PCA] = None

    def fit(self, features: np.ndarray) -> "PCAReducer":
        """Fit PCA on a ``(num_tiles, feature_dim)`` array."""
        self._pca = PCA(
            n_components=self.n_components,
            whiten=self.whiten,
            random_state=self.random_state,
        )
        self._pca.fit(features)
        explained = float(self._pca.explained_variance_ratio_.sum())
        print(
            f"[PCAReducer] {features.shape[1]}d -> {self.n_components}d | "
            f"variance explained: {explained:.3f} | whiten={self.whiten}"
        )
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self._pca is None:
            raise RuntimeError("PCAReducer must be fitted before calling transform().")
        return self._pca.transform(features).astype(np.float32)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "PCAReducer":
        with open(path, "rb") as f:
            return pickle.load(f)


def collect_tile_features(
    dataset,
    max_tiles: int = 500_000,
    seed: int = 0,
) -> np.ndarray:
    """Sample up to ``max_tiles`` raw tile feature vectors from a training dataset."""
    rng = np.random.default_rng(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)

    chunks = []
    total = 0
    for idx in indices:
        feat_tensor, _, _ = dataset[idx]
        feat = feat_tensor.numpy()
        remaining = max_tiles - total
        if len(feat) > remaining:
            sel = rng.choice(len(feat), size=remaining, replace=False)
            feat = feat[sel]
        chunks.append(feat)
        total += len(feat)
        if total >= max_tiles:
            break

    if not chunks:
        raise ValueError("No tile features could be collected from the training dataset.")

    combined = np.concatenate(chunks, axis=0)
    print(
        f"[PCAReducer] collected {combined.shape[0]:,} tiles x {combined.shape[1]} dims "
        f"from {len(chunks)}/{len(dataset)} slides"
    )
    return combined


def fit_pca_reducer(
    train_dataset,
    n_components: int = 512,
    whiten: bool = True,
    max_tiles: int = 500_000,
    seed: int = 0,
    save_path: Optional[str] = None,
) -> PCAReducer:
    """Collect training tiles, fit a whitened PCA reducer, and optionally save it."""
    features = collect_tile_features(train_dataset, max_tiles=max_tiles, seed=seed)
    reducer = PCAReducer(
        n_components=n_components,
        whiten=whiten,
        random_state=seed,
    ).fit(features)
    if save_path is not None:
        reducer.save(save_path)
        print(f"[PCAReducer] saved -> {save_path}")
    return reducer
