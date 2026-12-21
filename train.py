"""Train the whitened-PCA + multi-head gated AttentionMIL model for tissue age prediction."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import DataLoader, SequentialSampler

from dataset import SlideFeatureDataset, collate_train_bags
from dim_reduction import fit_pca_reducer
from model import AttentionMIL


def resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_metadata(cfg: dict) -> pd.DataFrame:
    meta_path = cfg["metadata_csv"]
    feature_dir = cfg["feature_dir"]
    slide_id_col = cfg.get("slide_id_col", "slide_id")
    age_col = cfg.get("age_col", "age")
    subject_id_col = cfg.get("subject_id_col")

    df = pd.read_csv(meta_path)
    required = {slide_id_col, age_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV {meta_path} is missing required columns: {sorted(missing)}")

    cols = [slide_id_col, age_col]
    if subject_id_col and subject_id_col in df.columns:
        cols.append(subject_id_col)

    df = df[cols].copy()
    rename_map = {slide_id_col: "slide_id", age_col: "age"}
    if subject_id_col and subject_id_col in df.columns:
        rename_map[subject_id_col] = "subject_id"
    df.rename(columns=rename_map, inplace=True)

    df["slide_id"] = df["slide_id"].astype(str)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["slide_id", "age"]).drop_duplicates(subset=["slide_id"])

    df["feature_path"] = df["slide_id"].map(lambda sid: os.path.join(feature_dir, f"{sid}.h5"))
    df = df[df["feature_path"].map(os.path.exists)].reset_index(drop=True)

    if df.empty:
        raise FileNotFoundError(
            f"No matching '<slide_id>.h5' feature files found in {feature_dir} for {meta_path}"
        )

    print(f"Loaded {len(df)} slides with matching HDF5 feature bags from {feature_dir}")
    return df


def make_splits(df: pd.DataFrame, folds: int, seed: int):
    if "subject_id" in df.columns:
        # Shuffle subjects deterministically before GroupKFold so fold assignment is randomized.
        rng = np.random.default_rng(seed)
        shuffled = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
        splitter = GroupKFold(n_splits=folds)
        return shuffled, list(splitter.split(shuffled, groups=shuffled["subject_id"]))

    splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    return df.reset_index(drop=True), list(splitter.split(df))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    slide_df: pd.DataFrame,
) -> tuple[list[dict], float, float, float]:
    model.eval()
    total_loss = 0.0
    preds = []
    labels = []
    rows = []

    for idx, (features, label, coords) in enumerate(loader):
        features = features.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)
        coords = coords.to(device, non_blocking=True)

        pred, _, _ = model(features, coords)
        loss = loss_fn(pred.view(-1), label.view(-1))
        total_loss += float(loss.item())

        pred_val = float(pred.item())
        true_val = float(label.item())
        preds.append(pred_val)
        labels.append(true_val)
        rows.append(
            {
                "slide_id": slide_df.iloc[idx]["slide_id"],
                "true_age": true_val,
                "predicted_age": pred_val,
            }
        )

    preds_arr = np.asarray(preds, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.float64)
    mae = float(np.mean(np.abs(preds_arr - labels_arr)))
    rmse = float(np.sqrt(np.mean((preds_arr - labels_arr) ** 2)))
    mean_loss = total_loss / max(1, len(loader))
    return rows, mean_loss, mae, rmse


def train_fold(
    fold_idx: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: dict,
    device: torch.device,
) -> tuple[list[dict], float, list[dict], float]:
    output_dir = cfg["output_dir"]
    epochs = int(cfg.get("epochs", 20))
    lr = float(cfg.get("learning_rate", 5e-4))
    weight_decay = float(cfg.get("weight_decay", 1e-5))
    grad_clip_norm = float(cfg.get("grad_clip_norm", 5.0))
    num_workers = int(cfg.get("num_workers", 4))
    pca_dim = cfg.get("pca_dim", 512)
    pca_whiten = bool(cfg.get("pca_whiten", True))
    pca_max_tiles = int(cfg.get("pca_max_tiles", 500_000))
    seed = int(cfg.get("seed", 0))

    train_dataset = SlideFeatureDataset(train_df)
    val_dataset = SlideFeatureDataset(val_df)

    if pca_dim is not None:
        pca_dim = int(pca_dim)
        reducer_path = os.path.join(
            output_dir,
            "reducers",
            f"fold_{fold_idx}_pca_whitened_{pca_dim}.pkl",
        )
        reducer = fit_pca_reducer(
            train_dataset,
            n_components=pca_dim,
            whiten=pca_whiten,
            max_tiles=pca_max_tiles,
            seed=seed,
            save_path=reducer_path,
        )
        train_dataset.feature_reducer = reducer
        val_dataset.feature_reducer = reducer
        input_dim = pca_dim
    else:
        sample_feat, _, _ = train_dataset[0]
        input_dim = int(sample_feat.shape[-1])

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_train_bags,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        sampler=SequentialSampler(val_dataset),
        collate_fn=collate_train_bags,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )

    model_cfg = cfg.get("model", {})
    model = AttentionMIL(
        input_dim=input_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 384)),
        head_hidden=int(model_cfg.get("head_hidden", 256)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        dropout_fc=float(model_cfg.get("dropout_fc", 0.3)),
        dropout_atn=float(model_cfg.get("dropout_atn", 0.3)),
        use_pos_enc=bool(model_cfg.get("use_pos_enc", True)),
        use_proj_layernorm=bool(model_cfg.get("use_proj_layernorm", True)),
    ).to(device)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = os.path.join(output_dir, "checkpoints", f"fold_{fold_idx}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    last_ckpt_path = os.path.join(ckpt_dir, "last_model.pt")

    best_val_mae = float("inf")
    last_rows: list[dict] = []
    last_val_mae = float("inf")

    for epoch in range(epochs):
        model.train()
        train_preds = []
        train_labels = []

        for features, label, coords in train_loader:
            features = features.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            coords = coords.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred, _, _ = model(features, coords)
            loss = loss_fn(pred.view(-1), label.view(-1))
            loss.backward()

            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            optimizer.step()
            train_preds.append(float(pred.detach().item()))
            train_labels.append(float(label.detach().item()))

        scheduler.step()

        train_mae = float(np.mean(np.abs(np.asarray(train_preds) - np.asarray(train_labels))))
        val_rows, _, val_mae, val_rmse = evaluate(
            model, val_loader, loss_fn, device, val_dataset.slide_df
        )
        last_rows = val_rows
        last_val_mae = val_mae

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), best_ckpt_path)

        print(
            f"[fold {fold_idx}] epoch {epoch + 1:02d}/{epochs:02d} | "
            f"train_mae={train_mae:.3f} | val_mae={val_mae:.3f} | val_rmse={val_rmse:.3f}"
        )

    torch.save(model.state_dict(), last_ckpt_path)

    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    best_rows, _, best_val_mae, _ = evaluate(
        model, val_loader, loss_fn, device, val_dataset.slide_df
    )
    return best_rows, best_val_mae, last_rows, last_val_mae


def save_oof(rows: list[dict], out_path: str, tag: str) -> None:
    summary = pd.DataFrame(rows)
    mae = float(np.mean(np.abs(summary["predicted_age"] - summary["true_age"])))
    rmse = float(np.sqrt(np.mean((summary["predicted_age"] - summary["true_age"]) ** 2)))
    summary.to_csv(out_path, index=False)
    print(f"OOF ({tag}): MAE={mae:.4f}, RMSE={rmse:.4f} -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AttentionMIL tissue aging model.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).parent / "configs" / "train.yaml"),
        help="Path to training YAML config.",
    )
    parser.add_argument("--feature-dir", type=str, default=None, help="Override feature_dir.")
    parser.add_argument("--metadata-csv", type=str, default=None, help="Override metadata_csv.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output_dir.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/cuda/cpu).")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.feature_dir is not None:
        cfg["feature_dir"] = args.feature_dir
    if args.metadata_csv is not None:
        cfg["metadata_csv"] = args.metadata_csv
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.device is not None:
        cfg["device"] = args.device

    device = resolve_device(str(cfg.get("device", "auto")))
    folds = int(cfg.get("folds", 4))
    seed = int(cfg.get("seed", 0))
    output_dir = cfg["output_dir"]
    pred_dir = os.path.join(output_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    print(f"Using device: {device}")
    df = load_metadata(cfg)
    df, splits = make_splits(df, folds=folds, seed=seed)

    set_seed(seed)
    oof_best_rows = []
    oof_last_rows = []
    fold_maes = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        print(
            f"\n--- Fold {fold_idx + 1}/{folds} "
            f"(train={len(train_df)}, val={len(val_df)}) ---"
        )
        best_rows, best_mae, last_rows, last_mae = train_fold(
            fold_idx, train_df, val_df, cfg, device
        )
        oof_best_rows.extend(best_rows)
        oof_last_rows.extend(last_rows)
        fold_maes.append(last_mae)

    print(f"Mean fold MAE (last): {np.mean(fold_maes):.4f}")
    save_oof(oof_best_rows, os.path.join(pred_dir, "oof_best.csv"), tag="best")
    save_oof(oof_last_rows, os.path.join(pred_dir, "oof_last.csv"), tag="last")


if __name__ == "__main__":
    main()
