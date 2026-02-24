# Simple Datasets

This folder contains simple, lightweight datasets for basic video processing.

## Files

- **`single_video_dataset.py`**: For processing individual video files
  - Input: Single `.mp4` file
  - Output: Video frames with dummy state/action data
  - Use with: `--video_path` argument in `main_train_test.py`
  - Perfect for: Simple anomaly detection on single videos

- **`multi_video_dataset.py`**: For processing multiple synchronized video files
  - Input: Directory containing multiple `.mp4` files
  - Output: Synchronized frames from all videos
  - Use with: `--multi_video --data_dir` arguments in `main_train_test.py`
  - Perfect for: Multi-camera setups
  - **Bonus**: Includes metadata analysis for trajectory datasets with annotations.json files

## Usage Examples

```bash
# Training with explicit splits
python scripts/training/main_train.py --train_data_dir /path/to/train --val_data_dir /path/to/val --test_data_dir /path/to/test

# If --val_data_dir or --test_data_dir are not provided, the training set will be used for those splits.
```

## No Complex Requirements

These datasets work with any video files - no JSON, parquet, or special folder structures needed!

## Metadata Analysis (Optional)

The `MultiVideoDataset` class includes built-in metadata analysis for trajectory datasets:

```python
from src.data.simple_datasets.multi_video_dataset import MultiVideoDataset

# Analyze failure categories in trajectory data
results = MultiVideoDataset.analyze_metadata("/path/to/trajectories/")

# Get trajectories filtered by specific failure category
collision_trajectories = MultiVideoDataset.get_trajectories_by_category(
    "/path/to/trajectories/", 
    category="collision"
)
```

This is useful for research and evaluation when working with annotated trajectory data. 