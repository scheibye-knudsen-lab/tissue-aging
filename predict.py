"""Run inference with trained whitened-PCA + AttentionMIL fold checkpoints."""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import InferenceBagDataset, collate_inference_bags
from dim_reduction import PCAReducer
from model import AttentionMIL, load_checkpoint


def resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def resolve_unique_path(pattern: str, label: str) -> str:
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 {label} matching '{pattern}', found {len(matches)}: {matches}"
        )
    return matches[0]


def resolve_feature_paths(feature_input: str) -> list[str]:
    if os.path.isdir(feature_input):
        pattern = os.path.join(feature_input, "*.h5")
    else:
        pattern = feature_input
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No HDF5 feature bags found for '{feature_input}'")
    return paths


@torch.no_grad()
def predict_single_model(
    model: AttentionMIL,
    dataset: InferenceBagDataset,
    device: torch.device,
    num_workers: int,
) -> pd.DataFrame:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_inference_bags,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )

    rows = []
    for features, slide_id, coords in loader:
        features = features.to(device, non_blocking=True)
        coords = coords.to(device, non_blocking=True)
        pred, _, _ = model(features, coords)
        rows.append({"slide_id": slide_id, "predicted_age": float(pred.item())})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict tissue age using trained AttentionMIL model.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).parent / "configs" / "predict.yaml"),
        help="Path to prediction YAML config.",
    )
    parser.add_argument("--feature-glob", type=str, default=None, help="Override feature_glob.")
    parser.add_argument("--output-csv", type=str, default=None, help="Override output_csv.")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto/cuda/cpu).")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.feature_glob is not None:
        cfg["feature_glob"] = args.feature_glob
    if args.output_csv is not None:
        cfg["output_csv"] = args.output_csv
    if args.device is not None:
        cfg["device"] = args.device

    device = resolve_device(str(cfg.get("device", "auto")))
    folds = int(cfg.get("folds", 4))
    num_workers = int(cfg.get("num_workers", 4))
    checkpoint_pattern = cfg["checkpoint_pattern"]
    reducer_pattern = cfg.get("reducer_pattern")
    output_csv = cfg["output_csv"]

    bag_paths = resolve_feature_paths(cfg["feature_glob"])
    print(f"Using device: {device}")
    print(f"Found {len(bag_paths)} slides to predict")

    dataset = InferenceBagDataset(bag_paths)

    model_cfg = cfg.get("model", {})
    input_dim = int(model_cfg.get("input_dim", 512))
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

    fold_dfs = []
    for fold_idx in range(folds):
        if reducer_pattern:
            reducer_path = resolve_unique_path(
                reducer_pattern.format(fold=fold_idx),
                label="PCA reducer",
            )
            dataset.feature_reducer = PCAReducer.load(reducer_path)
        else:
            dataset.feature_reducer = None

        ckpt_path = resolve_unique_path(
            checkpoint_pattern.format(fold=fold_idx),
            label="model checkpoint",
        )
        load_checkpoint(model, ckpt_path, device)
        print(f"[fold {fold_idx + 1}/{folds}] loaded {ckpt_path}")

        fold_df = predict_single_model(model, dataset, device, num_workers=num_workers)
        fold_dfs.append(fold_df)

    final_df = (
        pd.concat(fold_dfs, ignore_index=True)
        .groupby("slide_id", as_index=False)["predicted_age"]
        .mean()
    )

    out_dir = os.path.dirname(os.path.abspath(output_csv))
    os.makedirs(out_dir, exist_ok=True)
    final_df.to_csv(output_csv, index=False)
    print(f"Saved {len(final_df)} slide predictions -> {output_csv}")


if __name__ == "__main__":
    main()
