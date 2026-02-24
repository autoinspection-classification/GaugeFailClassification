#!/usr/bin/env python3
"""
Create histogram from existing Mahalanobis OOD results.

This script loads existing calibration and test results and creates the histogram
without needing to rerun the full analysis.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

def create_histogram_from_results(results_dir, output_path=None, normalize='count', bin_count=20):
    """
    Create histogram from existing Mahalanobis OOD results.
    
    Args:
        results_dir: Directory containing the saved results
        output_path: Optional path to save the histogram (default: results_dir/histogram.png)
        normalize: Normalization method ('density', 'count', 'percentage', 'none')
        bin_count: Number of histogram bins
    """
    results_dir = Path(results_dir)
    
    # Load calibration results
    print(f"Loading calibration results from {results_dir}")
    
    try:
        calibration_distances = np.load(results_dir / 'calibration_distances.npy')
        threshold = np.load(results_dir / 'calibration_threshold.npy')
        print(f"Loaded {len(calibration_distances)} calibration distances")
        print(f"Threshold: {threshold:.4f}")
    except FileNotFoundError as e:
        print(f"Error loading calibration results: {e}")
        return
    
    # Load test results
    try:
        with open(results_dir / 'test_results.json', 'r') as f:
            test_results = json.load(f)
        print(f"Loaded {len(test_results)} test results")
    except FileNotFoundError as e:
        print(f"Error loading test results: {e}")
        return
    
    # Extract test distances
    test_max_distances = [r['max_mahalanobis_distance'] for r in test_results]
    test_mean_distances = [r['mean_mahalanobis_distance'] for r in test_results]
    
    # Determine histogram parameters based on normalization
    if normalize == 'density':
        density = True
        ylabel = 'Density'
        title_suffix = '(Density Normalized)'
    elif normalize == 'count':
        density = False
        ylabel = 'Count'
        title_suffix = '(Count Normalized)'
    elif normalize == 'percentage':
        density = False
        ylabel = 'Percentage (%)'
        title_suffix = '(Percentage Normalized)'
    elif normalize == 'none':
        density = False
        ylabel = 'Count'
        title_suffix = '(Raw Counts)'
    else:
        print(f"Unknown normalization method: {normalize}. Using 'density'.")
        density = True
        ylabel = 'Density'
        title_suffix = '(Density Normalized)'
    
    # Create histogram
    plt.figure(figsize=(12, 8))
    
    # Plot calibration distances
    calib_hist, calib_bins, _ = plt.hist(calibration_distances, bins=bin_count, alpha=0.7, 
                                         label='Nominal Videos', color='blue', density=density)
    
    # Plot test video max distances
    test_max_hist, test_max_bins, _ = plt.hist(test_max_distances, bins=bin_count, alpha=0.7, 
                                               label='Test Videos (Max Distance)', color='red', density=density)
    
    # Plot test video mean distances (optional)
    test_mean_hist, test_mean_bins, _ = plt.hist(test_mean_distances, bins=bin_count, alpha=0.5, 
                                                 label='Test Videos (Mean Distance)', color='orange', density=density)
    
    # Apply percentage normalization if requested
    if normalize == 'percentage':
        # Convert counts to percentages
        calib_total = len(calibration_distances)
        test_max_total = len(test_max_distances)
        test_mean_total = len(test_mean_distances)
        
        # Get the histogram data for percentage calculation
        calib_counts, _ = np.histogram(calibration_distances, bins=calib_bins)
        test_max_counts, _ = np.histogram(test_max_distances, bins=test_max_bins)
        test_mean_counts, _ = np.histogram(test_mean_distances, bins=test_mean_bins)
        
        # Convert to percentages
        calib_percentages = (calib_counts / calib_total) * 100
        test_max_percentages = (test_max_counts / test_max_total) * 100
        test_mean_percentages = (test_mean_counts / test_mean_total) * 100
        
        # Clear the plot and recreate with percentage data
        plt.clf()
        
        # Plot with percentage data
        bin_centers = (calib_bins[:-1] + calib_bins[1:]) / 2
        plt.bar(bin_centers, calib_percentages, width=np.diff(calib_bins), alpha=0.7,
                label='Nominal Videos', color='blue')
        
        bin_centers_max = (test_max_bins[:-1] + test_max_bins[1:]) / 2
        plt.bar(bin_centers_max, test_max_percentages, width=np.diff(test_max_bins), alpha=0.7,
                label='Test Videos (Max Distance)', color='red')
        
        bin_centers_mean = (test_mean_bins[:-1] + test_mean_bins[1:]) / 2
        plt.bar(bin_centers_mean, test_mean_percentages, width=np.diff(test_mean_bins), alpha=0.5,
                label='Test Videos (Mean Distance)', color='orange')
    
    # Add threshold line
    plt.axvline(threshold, color='black', linestyle='--', 
                label=f'Threshold (α=0.05): {threshold:.4f}')
    
    # Use log scale on y-axis for density normalization to handle wide range
    if normalize == 'density':
        plt.yscale('log')
        ylabel += ' (log scale)'
    
    # Labels and title
    plt.xlabel('Mahalanobis Distance')
    plt.ylabel(ylabel)
    plt.title(f'Mahalanobis Distance Distribution: Calibration vs Test Videos {title_suffix}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add summary statistics
    ood_count = sum(1 for r in test_results if r['is_ood'])
    total_count = len(test_results)
    ood_rate = ood_count / total_count if total_count > 0 else 0
    
    plt.figtext(0.02, 0.02, 
                f'Test Videos: {total_count} | OOD: {ood_count} | OOD Rate: {ood_rate:.2%}',
                fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # Save or show
    if output_path:
        output_path = Path(output_path)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Histogram saved to: {output_path}")
    else:
        plt.savefig(results_dir / f'mahalanobis_distribution_{normalize}.png', dpi=300, bbox_inches='tight')
        print(f"Histogram saved to: {results_dir}/mahalanobis_distribution_{normalize}.png")
    
    plt.show()
    
    # Print summary
    print(f"\n=== Summary ===")
    print(f"Calibration frame pairs: {len(calibration_distances)}")
    print(f"Test videos: {total_count}")
    print(f"OOD videos: {ood_count}")
    print(f"OOD rate: {ood_rate:.2%}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Normalization method: {normalize}")
    print(f"Number of bins: {bin_count}")
    
    # Print some test video details
    print(f"\n=== Test Video Details ===")
    for i, result in enumerate(test_results[:10]):  # Show first 10
        print(f"  {result['video_name']}: Max: {result['max_mahalanobis_distance']:.2f}, "
              f"Mean: {result['mean_mahalanobis_distance']:.2f}, OOD: {result['is_ood']}")
    
    if len(test_results) > 10:
        print(f"  ... and {len(test_results) - 10} more videos")

def main():
    parser = argparse.ArgumentParser(description="Create histogram from existing Mahalanobis OOD results")
    parser.add_argument('--results_dir', type=str, default='mahalanobis_results',
                       help='Directory containing saved results (default: mahalanobis_results)')
    parser.add_argument('--output_path', type=str, default=None,
                       help='Optional path to save histogram (default: results_dir/histogram.png)')
    parser.add_argument('--normalize', type=str, default='count', choices=['density', 'count', 'percentage', 'none'],
                       help='Normalization method for histogram (default: count)')
    parser.add_argument('--bin_count', type=int, default=20,
                       help='Number of bins for the histogram (default: 20)')
    
    args = parser.parse_args()
    
    create_histogram_from_results(args.results_dir, args.output_path, args.normalize, args.bin_count)

if __name__ == "__main__":
    main() 