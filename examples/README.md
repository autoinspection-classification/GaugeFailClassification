# Example Videos

Place example `.mp4` videos in the appropriate subfolder for testing. Video files are gitignored due to size.

## Folder Structure

```
examples/
├── success/
│   ├── train/          # Success videos for training
│   └── test/           # Success videos for testing / calibration
├── known_failure/
│   ├── train/          # Failure videos for training
│   └── test/           # Failure videos for evaluating detection
└── ood/                # Out-of-distribution videos (testing only)
```

- **`success/`** — Videos of successful inspection runs (normal behavior). Split into `train/` and `test/`. Training data is used to learn normal behavior; test data is used as calibration for conformal prediction and OOD detection.
- **`known_failure/`** — Videos of known failure cases (e.g., gauge reading errors, missed inspections). Split into `train/` and `test/`. Training data is used for binary classification; test data is used to evaluate detection performance.
- **`ood/`** — Out-of-distribution videos that differ from training data (e.g., unusual environments, unseen failure modes). **Testing only** — these are never used for training, only to evaluate OOD detection methods.

**Note on train/val splitting:** The training script automatically splits `train/` data into training and validation sets (default 70/15/15 train/val/test split, controlled by `--train_split`, `--val_split`, `--test_split`). You do not need to create a separate validation folder.

## Requirements

- Format: `.mp4` (preferred), `.avi`, or `.mov`
- All videos should be trimmed to a consistent length (use `scripts/data_processing/trim_videos.py` to standardize to the last N frames)
- Resolution will be resized automatically by the data loaders

## Quick Test

```bash
# 1. Train the world model on success videos (learns normal behavior)
python scripts/training/main_train.py \
    --train_data_dir examples/success/train \
    --val_data_dir examples/success/train \
    --batch_size 1 --epochs 10 --frame_skip 10

# 2. Run classification on held-out failure test videos
python scripts/inference/classification.py \
    --video_dir examples/known_failure/test \
    --model_checkpoint path/to/model.ckpt \
    --conformal_thresholds path/to/conformal_thresholds.csv

# 3. Run anomaly detection on failure test videos
python scripts/inference/classification_anomaly_detection.py \
    --video_dir examples/known_failure/test \
    --model_path path/to/model.ckpt \
    --band_path conformal_band.npy \
    --render

# 4. Run OOD detection (calibrate on success test, evaluate on OOD)
python scripts/inference/compute_mahalanobis_ood.py \
    --model_checkpoint path/to/model.ckpt \
    --calibration_dir examples/success/test \
    --test_dir examples/ood
```
