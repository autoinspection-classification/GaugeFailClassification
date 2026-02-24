# Complex Datasets

This folder contains complex, research-style datasets for multi-modal data processing.

## Files

- **`trajectory.py`**: Complex trajectory processing for multi-modal datasets
  - Input: Folder with `annotations.json`, `feature_report.json`, `episode.parquet`, and `.mp4` files
  - Output: Synchronized video, state, and action data
  - Used in: `main_eval.py`, `main_demo.py`, and model testing
  - Perfect for: Research datasets with rich metadata

- **`video.py`**: Video processing utilities for complex datasets
  - Handles video frame extraction and timestamp synchronization
  - Used by: `trajectory.py`

- **`labels.py`**: Optional timestamp labels for trajectory trimming
  - Defines start/end times for video segments
  - Optional: If no entry found, full trajectory is used

## Requirements

Each trajectory folder must contain:
- `annotations.json`: Metadata and category labels
- `feature_report.json`: Additional metadata/features  
- `episode.parquet`: Time series data (states, actions, timestamps)
- Multiple `.mp4` video files (named according to config)

## Usage

These are used for evaluation and demos, not main training:

```bash
# Evaluation with complex dataset
python main_eval.py --trajectory_path /path/to/complex/trajectory --model_path /path/to/model.ckpt

# Demo with complex dataset  
python main_demo.py --trajectory_path /path/to/complex/trajectory --model_path /path/to/model.ckpt
```

## When to Use

- **Research projects** with rich multi-modal data
- **Evaluation** of trained models on complex datasets
- **Demos** requiring synchronized video/state/action data 