#!/usr/bin/env python3
"""
Compare detection overlap between two CSV or JSON files with is_ood data.

Examples:
  python compare_detection_overlap.py a.csv b.csv -v --list
  python compare_detection_overlap.py a.json b.json --key basename --mode union --outdir results/
  python compare_detection_overlap.py a.csv b.json -v
"""

import os
import sys
import pandas as pd
import json
import argparse
from pathlib import Path

def _normalize_is_ood(s):
    # Coerce to {0,1}
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(int).clip(0, 1)

def _load_json_data(json_path):
    """Load data from JSON file and convert to DataFrame format."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError(f"Expected list of dictionaries in {json_path}")
        
        if not data or 'is_ood' not in data[0]:
            raise ValueError(f"'is_ood' field not found in {json_path}")
        
        # Convert JSON data to DataFrame format
        df_data = []
        for item in data:
            df_data.append({
                'video_path': item.get('video_name', ''),
                'is_ood': item.get('is_ood', False)
            })
        
        return pd.DataFrame(df_data)
        
    except FileNotFoundError:
        raise ValueError(f"File {json_path} not found")
    except json.JSONDecodeError as e:
        raise ValueError(f"Error parsing JSON in {json_path}: {e}")

def _prep_df(path, key):
    """Prepare DataFrame from either CSV or JSON file."""
    file_ext = Path(path).suffix.lower()
    
    if file_ext == '.csv':
        df = pd.read_csv(path)
    elif file_ext == '.json':
        df = _load_json_data(path)
    else:
        raise ValueError(f"Unsupported file format '{file_ext}'. Supported formats: .csv, .json")
    
    if "is_ood" not in df.columns:
        raise ValueError(f"'is_ood' column not found in {path}. Columns: {list(df.columns)}")
    if "video_path" not in df.columns:
        raise ValueError(f"'video_path' column not found in {path}. Columns: {list(df.columns)}")

    df = df.copy()
    df["is_ood"] = _normalize_is_ood(df["is_ood"])

    if key == "basename":
        df["_key"] = df["video_path"].apply(os.path.basename)
    elif key == "video_path":
        df["_key"] = df["video_path"]
    else:
        raise ValueError("--key must be 'video_path' or 'basename'")

    # Deduplicate on _key, keep the row with max is_ood (conservative)
    df = df.sort_values("is_ood", ascending=False).drop_duplicates(subset="_key", keep="first")
    return df[["_key", "video_path", "is_ood"]].rename(columns={"is_ood": "is_ood_val"})

def compare_detection_overlap(file1, file2, key="video_path", mode="intersection"):
    """Compare detection overlap between two files (CSV or JSON)."""
    df1 = _prep_df(file1, key)
    df2 = _prep_df(file2, key)

    how = "inner" if mode == "intersection" else "outer"
    merged = pd.merge(
        df1, df2, on="_key", how=how, suffixes=("_1", "_2")
    )

    # If union mode, missing videos are treated as not detected (0) but keep original paths
    merged["is_ood_1"] = _normalize_is_ood(merged.get("is_ood_val_1"))
    merged["is_ood_2"] = _normalize_is_ood(merged.get("is_ood_val_2"))

    # For readability, choose a representative path per side
    merged["video_1"] = merged.get("video_path_1")
    merged["video_2"] = merged.get("video_path_2")

    # Buckets
    both_detected_mask = (merged["is_ood_1"] == 1) & (merged["is_ood_2"] == 1)
    only_1_mask        = (merged["is_ood_1"] == 1) & (merged["is_ood_2"] == 0)
    only_2_mask        = (merged["is_ood_1"] == 0) & (merged["is_ood_2"] == 1)
    neither_mask       = (merged["is_ood_1"] == 0) & (merged["is_ood_2"] == 0)

    total = len(merged)
    detected_1 = int(merged["is_ood_1"].sum())
    detected_2 = int(merged["is_ood_2"].sum())

    both_detected = int(both_detected_mask.sum())
    only_1 = int(only_1_mask.sum())
    only_2 = int(only_2_mask.sum())
    neither = int(neither_mask.sum())

    overlap_rate = (both_detected / total * 100) if total else 0.0
    denom = (detected_1 + detected_2 - both_detected)
    jaccard = (both_detected / denom) if denom > 0 else 0.0

    return {
        "total_videos_compared": total,
        "detected_1": detected_1,
        "detected_2": detected_2,
        "both_detected": both_detected,
        "only_1": only_1,
        "only_2": only_2,
        "neither": neither,
        "overlap_rate": round(overlap_rate, 2),
        "jaccard_index": round(jaccard, 3),
        "buckets": {
            "both_detected": merged.loc[both_detected_mask, ["_key", "video_1", "video_2"]],
            "only_1": merged.loc[only_1_mask, ["_key", "video_1"]],
            "only_2": merged.loc[only_2_mask, ["_key", "video_2"]],
            "neither": merged.loc[neither_mask, ["_key", "video_1", "video_2"]],
        }
    }

def main():
    parser = argparse.ArgumentParser(description="Compare detection overlap between two CSV or JSON files (video-level).")
    parser.add_argument("file1", help="Path to first CSV or JSON file with is_ood data")
    parser.add_argument("file2", help="Path to second CSV or JSON file with is_ood data")
    parser.add_argument("--key", choices=["video_path", "basename"], default="video_path",
                        help="How to align videos across files (default: video_path)")
    parser.add_argument("--mode", choices=["intersection", "union"], default="intersection",
                        help="'intersection' compares only common videos; 'union' treats missing as not detected")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show detailed summary")
    parser.add_argument("--list", action="store_true", help="Print filenames in each bucket")
    parser.add_argument("--outdir", type=str, default=None, help="Directory to write bucket CSVs")
    args = parser.parse_args()

    try:
        res = compare_detection_overlap(args.file1, args.file2, key=args.key, mode=args.mode)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Derive metric names from parent dirs (best-effort)
    metric1 = os.path.basename(os.path.dirname(os.path.abspath(args.file1))) or "metric1"
    metric2 = os.path.basename(os.path.dirname(os.path.abspath(args.file2))) or "metric2"

    if args.verbose:
        print("\n=== Detection Overlap Analysis ===")
        print(f"Metric 1: {metric1}")
        print(f"Metric 2: {metric2}")
        print(f"File 1: {args.file1}")
        print(f"File 2: {args.file2}")
        print(f"Alignment key: {args.key} | Mode: {args.mode}")
        print(f"Videos compared: {res['total_videos_compared']}")
        print(f"Detected by {metric1}: {res['detected_1']}")
        print(f"Detected by {metric2}: {res['detected_2']}")
        print(f"Detected by BOTH: {res['both_detected']}")
        print(f"Only by {metric1}: {res['only_1']}")
        print(f"Only by {metric2}: {res['only_2']}")
        print(f"Detected by NEITHER: {res['neither']}")
        print(f"Overlap rate: {res['overlap_rate']}%")
        print(f"Jaccard index: {res['jaccard_index']}")
    else:
        print(f"BOTH={res['both_detected']} | ONLY_{metric1}={res['only_1']} | ONLY_{metric2}={res['only_2']} | Jaccard={res['jaccard_index']}")

    if args.list:
        print("\n-- both_detected --")
        for v in res["buckets"]["both_detected"]["_key"].tolist():
            print(v)
        print("\n-- only_1 --")
        for v in res["buckets"]["only_1"]["_key"].tolist():
            print(v)
        print("\n-- only_2 --")
        for v in res["buckets"]["only_2"]["_key"].tolist():
            print(v)
        print("\n-- neither --")
        for v in res["buckets"]["neither"]["_key"].tolist():
            print(v)

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        res["buckets"]["both_detected"].to_csv(os.path.join(args.outdir, "both_detected.csv"), index=False)
        res["buckets"]["only_1"].to_csv(os.path.join(args.outdir, f"only_{metric1}.csv"), index=False)
        res["buckets"]["only_2"].to_csv(os.path.join(args.outdir, f"only_{metric2}.csv"), index=False)
        res["buckets"]["neither"].to_csv(os.path.join(args.outdir, "neither.csv"), index=False)
        if args.verbose:
            print(f"\nSaved bucket CSVs to: {args.outdir}")

if __name__ == "__main__":
    main()
