# Tissue Aging Predictor (AttentionMIL)

Multiple-instance learning (MIL) biological age prediction model from H&E whole-slide image (WSI) foundation-model tile embeddings.

## Overview

Each whole-slide image is represented as a bag of tile-level embeddings extracted with [H-optimus-0](https://huggingface.co/bioptimus/H-optimus-0) (1536-d per tile) together with 2D tile coordinates:

1. **Dimensionality reduction**: Per-fold whitened PCA (`1536 -> 512`) fitted strictly on training-fold tiles (up to 500,000 sampled tiles per fold).
2. **Model (`AttentionMIL`)**:
   - Linear projection (`512 -> 384`) with GELU, dropout (`0.3`), and LayerNorm.
   - Residual 4-dim sinusoidal positional encoding of normalized 2D tile coordinates projected to `384`.
   - 4-head gated attention pooling (`head_dim = 96`, attention dropout `0.3`).
   - Regression MLP (`384 -> 256 -> 128 -> 1`) with LayerNorm, ReLU, and dropout.
3. **Training**: 4-fold cross-validation, trained for 20 epochs with MSE loss, Adam (`lr = 5e-4`, `weight_decay = 1e-5`), cosine annealing LR schedule, and gradient norm clipping (`5.0`). Predictions are averaged across folds.

> **Data notice:** No histological images, tile embeddings, or clinical metadata are included in this repository. Users must supply their own extracted tile feature bags and metadata.

## Repository Structure

```
tissue-aging/
├── configs/
│   ├── train.yaml          # Training hyperparameters and data paths
│   └── predict.yaml        # Inference paths and fold settings
├── dataset.py              # HDF5 feature-bag datasets and collate functions
├── dim_reduction.py        # Whitened PCA reducer (fit, transform, save/load)
├── model.py                # AttentionMIL architecture and checkpoint loader
├── train.py                # K-fold cross-validation training script
├── predict.py              # Slide-level age prediction script
└── requirements.txt
```

## Installation

Python 3.9+ is required. Install PyTorch for your CUDA/CPU environment and then install dependencies:

```bash
pip install -r requirements.txt
```

## Input Data Format

### 1. Tile Feature Bags (`.h5`)

Place one HDF5 file per slide in a directory (named `<slide_id>.h5`). Each file should contain:

- `feat` (or `features`): float array of shape `(N_tiles, D)` containing per-tile embeddings (e.g., `D = 1536` for H-optimus-0).
- `coords` *(optional)*: numeric array of shape `(N_tiles, 2)` containing `(x, y)` tile coordinates.

### 2. Metadata CSV (training only)

A CSV file with at least a slide identifier column and an age column (column names are configurable in `configs/train.yaml`):

```csv
slide_id,age
SLIDE_001,42.0
SLIDE_002,61.5
```

If multiple slides come from the same individual, include an optional `subject_id` column and set `subject_id_col: "subject_id"` in `configs/train.yaml` to group cross-validation splits by subject.

## Usage

### Training

Edit `configs/train.yaml` with your paths (or pass CLI overrides) and run:

```bash
python train.py --config configs/train.yaml
```

Optional CLI overrides:

```bash
python train.py \
  --config configs/train.yaml \
  --feature-dir /path/to/h5_features \
  --metadata-csv /path/to/metadata.csv \
  --output-dir outputs \
  --device cuda
```

Training writes:
- `outputs/reducers/fold_<f>_pca_whitened_512.pkl` — per-fold whitened PCA reducers
- `outputs/checkpoints/fold_<f>/{best_model,last_model}.pt` — model weights
- `outputs/predictions/oof_{best,last}.csv` — out-of-fold predictions

### Prediction

Edit `configs/predict.yaml` to point to your `.h5` feature bags, checkpoints, and PCA reducers, then run:

```bash
python predict.py --config configs/predict.yaml
```

Optional CLI overrides:

```bash
python predict.py \
  --config configs/predict.yaml \
  --feature-glob "/path/to/h5_features/*.h5" \
  --output-csv outputs/predictions.csv \
  --device cuda
```

The output CSV contains `slide_id` and `predicted_age`.

#### Using Pre-trained Checkpoints

`checkpoint_pattern` and `reducer_pattern` in `configs/predict.yaml` support the `{fold}` placeholder as well as glob wildcards. For example, if using released fold checkpoints (`19_checkpoint.pt`) and PCA reducers (`*_pca_whitened_512.pkl`):

```yaml
checkpoint_pattern: "weights/checkpoints/*_fold_{fold}/19_checkpoint.pt"
reducer_pattern: "weights/reducers/*_fold_{fold}_pca_whitened_512.pkl"
```
