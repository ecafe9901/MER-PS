# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MER-PS (Multimodal Emotion Recognition with Physiological Signals) — a Codabench competition submission that predicts continuous valence and arousal labels (scale `[1, 255]`) from EEG and fNIRS brain signals. The model uses an ASAC (Adaptive Spectral Attention Convolution) architecture with graph neural networks and cross-modal attention.

## Build / Run / Test

There is no test suite or package manager config in this repo. The code is designed for Codabench's evaluation harness.

**Inference** (what Codabench runs):
```bash
# The entry point is model.py at the repo root.
# Codabench calls: from model import predict; predict(input_dir, output_dir)
python -c "from model import predict; predict('<input_dir>', '<output_dir>')"
```
Set `MERPS_BATCH_SIZE` env var to control inference batch size (default 256).

**Training**:
```bash
python train_baseline.py \
  --data-root /path/to/MER_PS_codabench_public_trainval \
  --output-dir /path/to/checkpoint_output \
  --epochs 50 --batch-size 128 --lr 1e-3
```

Key training flags: `--contrastive-weight` (default 0.05), `--hidden-dim` (64), `--cheb-order` (3), `--heads` (4), `--dropout` (0.2), `--projection-dim` (64), `--temperature` (0.5), `--lr` (1e-3), `--weight-decay` (1e-4), `--limit-train-samples` / `--limit-val-samples` for quick runs. See `parse_args()` in [train_baseline.py](train_baseline.py) for all options.

Important: `hidden_dim` must be divisible by `heads` (enforced in `ASACRegressor.__init__`). Training uses AdamW with gradient clipping at 5.0.

## Architecture

### Entry Point and Submission Contract

[model.py](model.py) (root) defines `predict(input_dir, output_dir)` — the only function Codabench calls. This is distinct from `asac_merps/model.py` which defines the neural architecture. It:
1. Reads `sample_ids.csv` from `input_dir/` and loads EEG/fNIRS `.mat` files from `input_dir/data/<subject>/`
2. Loads `best_model.pt` checkpoint from the submission zip root
3. Runs inference and writes `predictions.csv` to `output_dir/` with columns `sample_id,valence,arousal` (integer `[1, 255]`)

### Package: `asac_merps/`

**`asac_merps/model.py`** — The ASAC neural architecture:
- `AdaptiveChebGraphEncoder` — learns an adjacency matrix and applies Chebyshev graph convolution over EEG/fNIRS sensor nodes. Each modality gets its own encoder.
- `CrossModalBlock` — cross-modal multi-head attention: EEG attends to fNIRS, fNIRS attends to EEG.
- `ContrastiveAlignmentLoss` — symmetric InfoNCE loss that aligns EEG and fNIRS embeddings in a shared projection space.
- `ASACRegressor` — top-level model. Forward pass: encode each modality → compute contrastive loss on projected global embeddings → cross-modal attention in both directions → concatenate 8 pooled statistics (mean/max of original and cross-attended representations) → MLP regressor with sigmoid output. Returns `(prediction, contrastive_loss)` tuple.

**`asac_merps/features.py`** — Feature extraction and data loading:
- Custom MATLAB v5 `.mat` file parser (`read_mat_v5`) — no scipy dependency, reads raw binary format.
- `build_prediction_features()` — extracts per-second features for inference samples, caching by (subject, video) to avoid redundant parsing.
- `load_training_features()` — loads all training data with labels (normalized to `[0, 1]` from `[1, 255]`).
- EEG features: bandpower in 5 frequency bands (delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz) via FFT with Hanning window, log-transformed relative power.
- fNIRS features: mean, std, and slope per second for 3 hemoglobin types (HbO, HbR, HbT).
- `standardize_from_train()` / `apply_standardization()` — z-score normalization computed only on training indices.
- **Label encoding**: training labels are mapped `[1, 255]` → `[0, 1]` via `(label - 1) / 254`. At inference, model output (sigmoid → `[0, 1]`) is decoded back via `output * 254 + 1`, rounded, and clipped to `[1, 255]`.
- **Baseline correction**: by default, pre-stimulus baseline mean is subtracted from both EEG (per-channel) and fNIRS (per-type, per-channel) signals before feature extraction.

### Training Pipeline

[train_baseline.py](train_baseline.py) — Full training script:
- Data split: subjects `test_1`–`test_20` for training, `test_21`–`test_24` for validation (hardcoded as last 4 subjects from sorted `test_*` directories).
- Loss: `MSE(prediction, target) + contrastive_weight * contrastive_loss`
- Checkpoint saved at best validation MSE, containing: model state, model config dict, standardization stats, subject lists, training args, validation metrics.

## Data Format

- Raw data: MATLAB v5 `.mat` files under `data/<subject>/` with `EEG_videos.mat`, `fNIRS_videos.mat`, `EEG_baselines.mat`, `fNIRS_baselines.mat`
- Labels: `annotations/<subject>_label.mat` with per-video label matrices of shape `[2, time]` (valence, arousal rows)
- Sample IDs follow pattern: `<subject>_V<video>_T<timestamp>` (e.g., `test_1_V1_T0`)
- EEG: shape `[channels, time]`; fNIRS: shape `[types, channels, time]`

## Environment

VS Code configured to use Conda for Python environment and package management ([.vscode/settings.json](.vscode/settings.json)). Dependencies are PyTorch and NumPy (no `requirements.txt` in the repo).
