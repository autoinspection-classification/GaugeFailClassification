#!/usr/bin/env python3
"""
Extended script to recalculate threshold at different quantile and generate new results.
Supports both old format (threshold.txt + results.csv) and new format (.npy + .json files).

Usage: 
  python recalculate_threshold_extended.py <threshold_dir> <new_quantile>
  python recalculate_threshold_extended.py <threshold_dir> <new_quantile> --format hybrid
"""

import sys
import pandas as pd
import numpy as np
import json
import argparse
import os
from pathlib import Path

def detect_format(threshold_dir):
    """Detect the format of the threshold directory."""
    threshold_dir = Path(threshold_dir)
    
    # Check for old format files
    old_format_files = ['threshold.txt', 'results.csv', 'calibration_scores.npy']
    old_format_exists = all((threshold_dir / f).exists() for f in old_format_files)
    
    # Check for new format files - calibration scores can be named differently
    calibration_score_variants = ['calibration_scores.npy', 'calibration_distances.npy']
    calibration_score_file = None
    for variant in calibration_score_variants:
        if (threshold_dir / variant).exists():
            calibration_score_file = variant
            break
    
    new_format_files = ['calibration_threshold.npy', 'test_results.json', 'calibration_metadata.json']
    new_format_exists = (calibration_score_file is not None and 
                        all((threshold_dir / f).exists() for f in new_format_files))
    
    if old_format_exists and not new_format_exists:
        return 'old'
    elif new_format_exists and not old_format_exists:
        return 'hybrid'
    elif old_format_exists and new_format_exists:
        return 'both'
    else:
        return 'unknown'

def recalculate_threshold_old_format(threshold_dir, new_quantile):
    """Recalculate threshold for old format (threshold.txt + results.csv)."""
    threshold_dir = Path(threshold_dir)
    
    # Read current threshold
    threshold_file = threshold_dir / "threshold.txt"
    with open(threshold_file, 'r') as f:
        current_threshold = float(f.read().strip())
    
    # Load calibration scores
    calibration_scores_file = threshold_dir / "calibration_scores.npy"
    calibration_scores = np.load(calibration_scores_file)
    
    # Calculate new threshold at specified quantile using calibration scores
    new_threshold = np.quantile(calibration_scores, new_quantile)
    
    # Load results.csv
    results_file = threshold_dir / "results.csv"
    df = pd.read_csv(results_file)
    
    # Get the score column (first numeric column after video_path)
    score_columns = [col for col in df.columns if col not in ['video_path', 'is_ood', 'threshold_exceeding_frames']]
    if not score_columns:
        raise ValueError("No score column found in results.csv")
    
    score_column = score_columns[0]  # Use first score column
    
    # Apply new threshold to determine OOD
    df['is_ood'] = (df[score_column] > new_threshold).astype(int)
    
    # Save new results
    new_quantile_str = f"{int(new_quantile*100):02d}"
    output_file = threshold_dir / f"results_quantile{new_quantile_str}.csv"
    df.to_csv(output_file, index=False)
    
    # Calculate detection rate
    total_videos = len(df)
    ood_count = df['is_ood'].sum()
    detection_rate = (ood_count / total_videos) * 100 if total_videos > 0 else 0
    
    return {
        'format': 'old',
        'old_threshold': current_threshold,
        'new_threshold': new_threshold,
        'score_column': score_column,
        'total_videos': total_videos,
        'ood_detected': ood_count,
        'detection_rate': round(detection_rate, 2),
        'output_file': str(output_file)
    }

def recalculate_threshold_hybrid_format(threshold_dir, new_quantile):
    """Recalculate threshold for hybrid format (.npy + .json files)."""
    threshold_dir = Path(threshold_dir)
    
    # Read current threshold from .npy file
    threshold_file = threshold_dir / "calibration_threshold.npy"
    current_threshold = float(np.load(threshold_file))
    
    # Load calibration scores - try different possible names
    calibration_score_variants = ['calibration_scores.npy', 'calibration_distances.npy']
    calibration_scores = None
    calibration_score_file = None
    
    for variant in calibration_score_variants:
        if (threshold_dir / variant).exists():
            calibration_scores = np.load(threshold_dir / variant)
            calibration_score_file = variant
            break
    
    if calibration_scores is None:
        raise ValueError(f"No calibration scores file found. Tried: {calibration_score_variants}")
    
    # Calculate new threshold at specified quantile using calibration scores
    new_threshold = np.quantile(calibration_scores, new_quantile)
    
    # Load test results from JSON
    test_results_file = threshold_dir / "test_results.json"
    with open(test_results_file, 'r') as f:
        test_results = json.load(f)
    
    # Determine score column from the data
    if not test_results:
        raise ValueError("No test results found in JSON file")
    
    # Get available score fields (exclude metadata fields)
    sample_item = test_results[0]
    score_fields = [k for k in sample_item.keys() if k not in ['video_name', 'is_ood', 'threshold', 'num_frame_pairs']]
    
    if not score_fields:
        raise ValueError("No score fields found in test results")
    
    # Use the first score field (typically max_* or mean_*)
    score_field = score_fields[0]
    
    # Apply new threshold to determine OOD for each video
    for item in test_results:
        item['is_ood'] = bool(item[score_field] > new_threshold)  # Convert to bool for JSON serialization
        item['threshold'] = float(new_threshold)  # Convert to float for JSON serialization
    
    # Save new test results
    new_quantile_str = f"{int(new_quantile*100):02d}"
    output_file = threshold_dir / f"test_results_quantile{new_quantile_str}.json"
    with open(output_file, 'w') as f:
        json.dump(test_results, f, indent=2)
    
    # Save new threshold
    threshold_output_file = threshold_dir / f"calibration_threshold_quantile{new_quantile_str}.npy"
    np.save(threshold_output_file, new_threshold)
    
    # Update calibration metadata
    metadata_file = threshold_dir / "calibration_metadata.json"
    metadata_output_file = None
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Update metadata with new threshold and quantile
        metadata['threshold'] = float(new_threshold)  # Convert to float for JSON serialization
        metadata['quantile'] = float(new_quantile)    # Convert to float for JSON serialization
        metadata['original_threshold'] = float(current_threshold)  # Convert to float for JSON serialization
        
        metadata_output_file = threshold_dir / f"calibration_metadata_quantile{new_quantile_str}.json"
        with open(metadata_output_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    # Calculate detection rate
    total_videos = len(test_results)
    ood_count = sum(1 for item in test_results if item['is_ood'])
    detection_rate = (ood_count / total_videos) * 100 if total_videos > 0 else 0
    
    return {
        'format': 'hybrid',
        'old_threshold': current_threshold,
        'new_threshold': new_threshold,
        'score_field': score_field,
        'calibration_score_file': calibration_score_file,
        'total_videos': total_videos,
        'ood_detected': ood_count,
        'detection_rate': round(detection_rate, 2),
        'output_file': str(output_file),
        'threshold_output_file': str(threshold_output_file),
        'metadata_output_file': str(metadata_output_file) if metadata_output_file else None
    }

def recalculate_threshold(threshold_dir, new_quantile, format_override=None):
    """
    Recalculate threshold at new quantile and generate new results.
    
    Args:
        threshold_dir (str): Directory containing threshold and results files
        new_quantile (float): New quantile (0.0 to 1.0, e.g., 0.9 for 90%)
        format_override (str): Force specific format ('old' or 'hybrid')
    """
    try:
        threshold_dir = Path(threshold_dir)
        
        # Detect format unless overridden
        if format_override:
            detected_format = format_override
        else:
            detected_format = detect_format(threshold_dir)
        
        if detected_format == 'unknown':
            print(f"Error: Could not detect format in {threshold_dir}")
            print("Expected files:")
            print("  Old format: threshold.txt, results.csv, calibration_scores.npy")
            print("  Hybrid format: calibration_threshold.npy, test_results.json, calibration_scores.npy (or calibration_distances.npy), calibration_metadata.json")
            return None
        
        if detected_format in ['old', 'both']:
            return recalculate_threshold_old_format(threshold_dir, new_quantile)
        elif detected_format == 'hybrid':
            return recalculate_threshold_hybrid_format(threshold_dir, new_quantile)
        else:
            print(f"Error: Unsupported format: {detected_format}")
            return None
        
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Recalculate threshold at different quantile')
    parser.add_argument('threshold_dir', help='Directory containing threshold and results files')
    parser.add_argument('quantile', type=float, help='New quantile (0.0 to 1.0, e.g., 0.9 for 90%)')
    parser.add_argument('--format', choices=['old', 'hybrid'], help='Force specific format (auto-detect if not specified)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed output')
    
    args = parser.parse_args()
    
    # Validate quantile
    if not 0.0 <= args.quantile <= 1.0:
        print("Error: Quantile must be between 0.0 and 1.0")
        sys.exit(1)
    
    results = recalculate_threshold(args.threshold_dir, args.quantile, args.format)
    
    if results:
        # Get metric name from directory
        metric_name = Path(args.threshold_dir).name
        
        if args.verbose:
            print(f"\n=== Threshold Recalculation Results ===")
            print(f"Metric: {metric_name}")
            print(f"Format: {results['format']}")
            print(f"Quantile: {args.quantile}")
            if results['format'] == 'old':
                print(f"Score column: {results['score_column']}")
            else:
                print(f"Score field: {results['score_field']}")
                print(f"Calibration file: {results['calibration_score_file']}")
            print(f"Old threshold: {results['old_threshold']:.6f}")
            print(f"New threshold: {results['new_threshold']:.6f}")
            print(f"Total videos: {results['total_videos']}")
            print(f"OOD detected: {results['ood_detected']}")
            print(f"Detection rate: {results['detection_rate']}%")
            print(f"Output file: {results['output_file']}")
            if results['format'] == 'hybrid':
                print(f"Threshold output: {results['threshold_output_file']}")
                if results['metadata_output_file']:
                    print(f"Metadata output: {results['metadata_output_file']}")
        else:
            print(f"Detection rate: {results['detection_rate']}% ({results['ood_detected']}/{results['total_videos']} videos)")
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
