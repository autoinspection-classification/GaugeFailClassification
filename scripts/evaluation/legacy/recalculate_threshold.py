#!/usr/bin/env python3
"""
Script to recalculate threshold at different quantile and generate new results.
Usage: python recalculate_threshold.py <threshold_dir> <new_quantile>
"""

import sys
import pandas as pd
import numpy as np
import argparse
import os
from pathlib import Path

def recalculate_threshold(threshold_dir, new_quantile):
    """
    Recalculate threshold at new quantile and generate new results.
    
    Args:
        threshold_dir (str): Directory containing threshold.txt and results.csv
        new_quantile (float): New quantile (0.0 to 1.0, e.g., 0.9 for 90%)
    """
    try:
        threshold_dir = Path(threshold_dir)
        
        # Check if required files exist
        threshold_file = threshold_dir / "threshold.txt"
        results_file = threshold_dir / "results.csv"
        calibration_scores_file = threshold_dir / "calibration_scores.npy"
        
        if not threshold_file.exists():
            print(f"Error: threshold.txt not found in {threshold_dir}")
            return None
            
        if not results_file.exists():
            print(f"Error: results.csv not found in {threshold_dir}")
            return None
            
        if not calibration_scores_file.exists():
            print(f"Error: calibration_scores.npy not found in {threshold_dir}")
            return None
        
        # Read current threshold
        with open(threshold_file, 'r') as f:
            current_threshold = float(f.read().strip())
        
        # Load calibration scores
        calibration_scores = np.load(calibration_scores_file)
        
        # Calculate new threshold at specified quantile using calibration scores
        new_threshold = np.quantile(calibration_scores, new_quantile)
        
        # Load results.csv
        df = pd.read_csv(results_file)
        
        # Get the score column (first numeric column after video_path)
        score_columns = [col for col in df.columns if col not in ['video_path', 'is_ood', 'threshold_exceeding_frames']]
        if not score_columns:
            print("Error: No score column found in results.csv")
            return None
        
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
        
        # Get metric name from directory
        metric_name = threshold_dir.name
        
        results_summary = {
            'metric': metric_name,
            'quantile': new_quantile,
            'old_threshold': current_threshold,
            'new_threshold': new_threshold,
            'score_column': score_column,
            'total_videos': total_videos,
            'ood_detected': ood_count,
            'detection_rate': round(detection_rate, 2),
            'output_file': str(output_file)
        }
        
        return results_summary
        
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Recalculate threshold at different quantile')
    parser.add_argument('threshold_dir', help='Directory containing threshold.txt and results.csv')
    parser.add_argument('quantile', type=float, help='New quantile (0.0 to 1.0, e.g., 0.9 for 90%)')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed output')
    
    args = parser.parse_args()
    
    # Validate quantile
    if not 0.0 <= args.quantile <= 1.0:
        print("Error: Quantile must be between 0.0 and 1.0")
        sys.exit(1)
    
    results = recalculate_threshold(args.threshold_dir, args.quantile)
    
    if results:
        if args.verbose:
            print(f"\n=== Threshold Recalculation Results ===")
            print(f"Metric: {results['metric']}")
            print(f"Quantile: {results['quantile']}")
            print(f"Score column: {results['score_column']}")
            print(f"Old threshold: {results['old_threshold']:.6f}")
            print(f"New threshold: {results['new_threshold']:.6f}")
            print(f"Total videos: {results['total_videos']}")
            print(f"OOD detected: {results['ood_detected']}")
            print(f"Detection rate: {results['detection_rate']}%")
            print(f"Output file: {results['output_file']}")
        else:
            print(f"Detection rate: {results['detection_rate']}% ({results['ood_detected']}/{results['total_videos']} videos)")
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
