#!/usr/bin/env python3
"""
Script to demonstrate getting all results from a directory using the extended detection rate script.
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from calculate_detection_rate_extended import get_all_results_from_directory

def main():
    if len(sys.argv) != 2:
        print("Usage: python get_all_results.py <results_directory>")
        sys.exit(1)
    
    results_dir = sys.argv[1]
    
    # Get all results from the directory
    all_results = get_all_results_from_directory(results_dir)
    
    if not all_results:
        print(f"No valid result files found in {results_dir}")
        return
    
    print(f"Found {len(all_results)} results from {results_dir}:")
    print()
    
    # Print all results
    for i, result in enumerate(all_results, 1):
        print(f"{i}. {result['metric']}")
        print(f"   Detection rate: {result['detection_rate']}%")
        print(f"   Total videos: {result['total_videos']}")
        print(f"   Detected OOD: {result['detected_ood']}")
        print(f"   File type: {result['file_type']}")
        print(f"   File path: {result['file_path']}")
        print()
    
    # Calculate summary statistics
    total_videos = sum(r['total_videos'] for r in all_results)
    total_detected = sum(r['detected_ood'] for r in all_results)
    overall_rate = (total_detected / total_videos) * 100 if total_videos > 0 else 0
    
    print("=== SUMMARY ===")
    print(f"Total metrics: {len(all_results)}")
    print(f"Total videos across all metrics: {total_videos}")
    print(f"Total OOD detections: {total_detected}")
    print(f"Overall detection rate: {overall_rate:.2f}%")
    
    # Find best and worst performing metrics
    best_metric = max(all_results, key=lambda x: x['detection_rate'])
    worst_metric = min(all_results, key=lambda x: x['detection_rate'])
    
    print(f"\nBest performing: {best_metric['metric']} ({best_metric['detection_rate']}%)")
    print(f"Worst performing: {worst_metric['metric']} ({worst_metric['detection_rate']}%)")
    
    # Return the results for further processing if needed
    return all_results

if __name__ == "__main__":
    results = main()
