#!/usr/bin/env python3
"""
Script to calculate detection rate from CSV files with is_ood column.
Usage: python calculate_detection_rate.py <csv_file_path>
"""

import sys
import pandas as pd
import argparse

def calculate_detection_rate(csv_file):
    """
    Calculate detection rate from CSV file with is_ood column.
    
    Args:
        csv_file (str): Path to CSV file
        
    Returns:
        dict: Dictionary with detection statistics
    """
    try:
        # Read CSV file
        df = pd.read_csv(csv_file)
        
        # Check if is_ood column exists
        if 'is_ood' not in df.columns:
            print(f"Error: 'is_ood' column not found in {csv_file}")
            print(f"Available columns: {list(df.columns)}")
            return None
        
        # Calculate statistics
        total_videos = len(df)
        detected_ood = df['is_ood'].sum()  # Count of 1s in is_ood column
        detection_rate = (detected_ood / total_videos) * 100 if total_videos > 0 else 0
        
        # Get the metric name from the file path
        metric_name = csv_file.split('/')[-2] if '/' in csv_file else 'unknown'
        
        results = {
            'metric': metric_name,
            'total_videos': total_videos,
            'detected_ood': int(detected_ood),
            'detection_rate': round(detection_rate, 2)
        }
        
        return results
        
    except FileNotFoundError:
        print(f"Error: File {csv_file} not found")
        return None
    except Exception as e:
        print(f"Error reading {csv_file}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Calculate detection rate from CSV file')
    parser.add_argument('--csv_file', help='Path to CSV file with is_ood column')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed output')
    
    args = parser.parse_args()
    
    results = calculate_detection_rate(args.csv_file)
    
    if results:
        if args.verbose:
            print(f"\n=== Detection Rate Analysis ===")
            print(f"Metric: {results['metric']}")
            print(f"Total videos: {results['total_videos']}")
            print(f"Detected as OOD: {results['detected_ood']}")
            print(f"Detection rate: {results['detection_rate']}%")
        else:
            print(f"{results['detection_rate']}%")
    else:
        sys.exit(1)

if __name__ == "__main__":
    main()
