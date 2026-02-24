# Data Loading

This folder contains two different approaches for loading video data, organized by complexity.

## Directory Structure

```
src/data/
├── simple_datasets/          # For basic video processing
│   ├── single_video_dataset.py    # Single video files
│   ├── multi_video_dataset.py     # Multiple synchronized videos
│   └── README.md
├── complex_datasets/         # For research-style multi-modal data
│   ├── trajectory.py              # Complex trajectory processing
│   ├── video.py                   # Video utilities
│   ├── labels.py                  # Optional timestamp labels
│   └── README.md
├── datasets/                 # Legacy dataset folders
├── trajectories_by_category/ # Legacy category files
├── metadata_checker.py       # Metadata analysis tool
└── README.md                 # This file
```

## Which Approach Should You Use?

### **Simple Datasets** (Recommended for most users)

**Use this if you have:**
- Single video files (`.mp4`)
- Multiple synchronized video files
- No complex metadata requirements

**Examples:**
```bash
# Single video training
python main_train_test.py --video_path /path/to/video.mp4

# Multi-video training
python main_train_test.py --multi_video --data_dir /path/to/videos/
```

### **Complex Datasets** (For research/advanced users)

**Use this if you have:**
- Rich multi-modal datasets with JSON/parquet files
- Synchronized video, state, and action data
- Research-style trajectory folders

**Examples:**
```bash
# Evaluation with complex dataset
python main_eval.py --trajectory_path /path/to/trajectory --model_path /path/to/model.ckpt
```

## Quick Decision Guide

| Your Data | Use This | Command |
|-----------|----------|---------|
| Single `.mp4` file | Simple Datasets | `--video_path file.mp4` |
| Multiple `.mp4` files | Simple Datasets | `--multi_video --train_data_dir train/ --val_data_dir val/ --test_data_dir test/` |
| Complex folder with JSON/parquet | Complex Datasets | `--trajectory_path folder/` |

If --val_data_dir or --test_data_dir are not provided, the training set will be used for those splits.
--data_dir is deprecated and only used if the new arguments are not provided.

## Training vs Evaluation

- **Training**: Uses Simple Datasets (`main_train_test.py`)
- **Evaluation**: Can use Complex Datasets (`main_eval.py`, `main_demo.py`) 