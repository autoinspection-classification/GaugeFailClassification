#!/usr/bin/env python3
"""
Plot three distributions for Mahalanobis distance results.

This script creates a histogram plot with three distributions:
1. Calibration distances (from calibration_distances.npy file)
2. Test results from first test_results.json file
3. Test results from second test_results.json file

Each distribution is plotted in a different color with proper labels.
Supports both PNG and TikZ (pgf) export formats.
Can optionally plot a threshold line from a calibration_threshold.npy file.

Model type support:
- success: Calibration -> "Nominal (success)", Test1 -> "OOD", Test2 -> "Failure"
- failure: Calibration -> "Nominal (failure)", Test1 -> "OOD", Test2 -> "Success"
"""

import argparse
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
import sys

def setup_pgf_backend():
    """Configure matplotlib for pgf/TikZ export."""
    matplotlib.use('pgf')
    matplotlib.rcParams.update({
        'pgf.texsystem': 'pdflatex',
        'font.family': 'serif',
        'text.usetex': True,
        'pgf.rcfonts': False,
        'pgf.preamble': [
            r'\usepackage[utf8]{inputenc}',
            r'\usepackage[T1]{fontenc}',
            r'\usepackage{amsmath}',
            r'\usepackage{amssymb}',
        ]
    })

def get_model_labels(model_type):
    """Get appropriate labels based on model type."""
    if model_type == 'success':
        return {
            'calib': 'Nominal (success)',
            'test1': 'OOD',
            'test2': 'Failure'
        }
    elif model_type == 'failure':
        return {
            'calib': 'Nominal (failure)',
            'test1': 'OOD', 
            'test2': 'Success'
        }
    else:
        # Default labels
        return {
            'calib': 'Calibration Frame Pairs',
            'test1': 'Test Set 1',
            'test2': 'Test Set 2'
        }

def load_threshold(threshold_file: Path) -> float:
    """Load threshold value from calibration_threshold.npy file."""
    if not threshold_file.exists():
        raise FileNotFoundError(f"Threshold file not found: {threshold_file}")
    
    threshold = np.load(threshold_file)
    if threshold.size == 1:
        threshold_value = float(threshold.item())
    else:
        threshold_value = float(threshold[0])  # Take first value if array
    
    print(f"Loaded threshold: {threshold_value:.6f} from {threshold_file}")
    return threshold_value

def load_calibration_distances(calib_file: Path) -> np.ndarray:
    """Load calibration distances from calibration_distances.npy file."""
    if not calib_file.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_file}")
    
    distances = np.load(calib_file)
    print(f"Loaded {len(distances)} calibration distances from {calib_file}")
    return distances

def load_test_scores_from_json(json_file: Path, score_key: str = 'max_mahalanobis_distance') -> np.ndarray:
    """Load test scores from test_results.json file."""
    if not json_file.exists():
        raise FileNotFoundError(f"Results file not found: {json_file}")
    
    with open(json_file, 'r') as f:
        results = json.load(f)
    
    scores = []
    for result in results:
        if score_key in result:
            scores.append(float(result[score_key]))
        else:
            print(f"Warning: Key '{score_key}' not found in result: {result}")
    
    scores_array = np.array(scores)
    print(f"Loaded {len(scores_array)} test scores from {json_file}")
    return scores_array

def plot_three_distributions(calib_scores, test_scores1, test_scores2, 
                           calib_label="Calibration Frame Pairs", test1_label="Test Set 1", test2_label="Test Set 2",
                           title="Mahalanobis Distance Distribution Comparison", xlabel="Mahalanobis Distance", 
                           output_file="mahalanobis_distributions.png", alpha=0.7, bins=30,
                           use_pgf=False, threshold=None, threshold_label="Threshold", alpha_value=None, log_scale=False):
    """Create a histogram plot with three distributions using proven mahalanobis plotting techniques."""
    
    # Set up backend if using pgf
    if use_pgf:
        setup_pgf_backend()
    
    # Use the same figure size as the original mahalanobis scripts
    plt.figure(figsize=(12, 8))
    
    # Create separate bin edges for each distribution (1/3 of bins each)
    bins_per_dist = bins // 3
    if bins_per_dist < 5:
        bins_per_dist = 5  # minimum 5 bins per distribution
    
    # Plot calibration scores (blue, like in original scripts)
    if calib_scores.size > 0:
        calib_min = np.min(calib_scores)
        calib_max = np.max(calib_scores)
        calib_bins = np.linspace(calib_min, calib_max, bins_per_dist + 1)
        plt.hist(calib_scores, bins=calib_bins, alpha=alpha, density=True, 
                label=calib_label, color='blue', edgecolor='none')
        print(f"Calibration bins: {calib_min:.2f} to {calib_max:.2f} with {bins_per_dist} bins")
    
    # Plot first test set (red, like in original scripts)
    if test_scores1.size > 0:
        test1_min = np.min(test_scores1)
        test1_max = np.max(test_scores1)
        test1_bins = np.linspace(test1_min, test1_max, bins_per_dist + 1)
        plt.hist(test_scores1, bins=test1_bins, alpha=alpha, density=True, 
                label=test1_label, color='red', edgecolor='none')
        print(f"Test1 bins: {test1_min:.2f} to {test1_max:.2f} with {bins_per_dist} bins")
    
    # Plot second test set (green for third distribution)
    if test_scores2.size > 0:
        test2_min = np.min(test_scores2)
        test2_max = np.max(test_scores2)
        test2_bins = np.linspace(test2_min, test2_max, bins_per_dist + 1)
        plt.hist(test_scores2, bins=test2_bins, alpha=alpha, density=True, 
                label=test2_label, color='green', edgecolor='none')
        print(f"Test2 bins: {test2_min:.2f} to {test2_max:.2f} with {bins_per_dist} bins")
    
    # Plot threshold line if provided (black dashed, like in original scripts)
    if threshold is not None:
        if alpha_value is not None:
            threshold_display_label = f'{threshold_label} (α={alpha_value})'
        else:
            threshold_display_label = f'{threshold_label} ({threshold:.4f})'
        plt.axvline(threshold, color='black', linestyle='--', linewidth=2, 
                   label=threshold_display_label)
    
    # Use the same styling as original mahalanobis scripts
    plt.xlabel(xlabel, fontsize=12)
    
    # Apply log scale to y-axis if requested
    if log_scale:
        plt.yscale("log")
        plt.ylabel("Density (log scale)", fontsize=12)
    else:
        plt.ylabel("Density", fontsize=12)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Save plot
    plt.tight_layout()
    
    if use_pgf:
        # For pgf, we need to save with .pgf extension
        pgf_file = str(output_file).replace('.png', '.pgf')
        plt.savefig(pgf_file, dpi=300, bbox_inches="tight")
        print(f"TikZ plot saved to: {pgf_file}")
        
        # Also save as PDF for easier viewing
        pdf_file = str(output_file).replace('.png', '.pdf')
        plt.savefig(pdf_file, dpi=300, bbox_inches="tight")
        print(f"PDF plot saved to: {pdf_file}")
    else:
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"Plot saved to: {output_file}")
    
    # Show statistics
    print(f"\n=== Distribution Statistics ===")
    if calib_scores.size > 0:
        print(f"{calib_label}:")
        print(f"  Count: {len(calib_scores)}")
        print(f"  Mean: {calib_scores.mean():.6f}")
        print(f"  Std: {calib_scores.std():.6f}")
        print(f"  Min: {calib_scores.min():.6f}")
        print(f"  Max: {calib_scores.max():.6f}")
        if threshold is not None:
            above_threshold = np.sum(calib_scores > threshold)
            print(f"  Above threshold: {above_threshold} ({above_threshold/len(calib_scores)*100:.1f}%)")
    
    if test_scores1.size > 0:
        print(f"\n{test1_label}:")
        print(f"  Count: {len(test_scores1)}")
        print(f"  Mean: {test_scores1.mean():.6f}")
        print(f"  Std: {test_scores1.std():.6f}")
        print(f"  Min: {test_scores1.min():.6f}")
        print(f"  Max: {test_scores1.max():.6f}")
        if threshold is not None:
            above_threshold = np.sum(test_scores1 > threshold)
            print(f"  Above threshold: {above_threshold} ({above_threshold/len(test_scores1)*100:.1f}%)")
    
    if test_scores2.size > 0:
        print(f"\n{test2_label}:")
        print(f"  Count: {len(test_scores2)}")
        print(f"  Mean: {test_scores2.mean():.6f}")
        print(f"  Std: {test_scores2.std():.6f}")
        print(f"  Min: {test_scores2.min():.6f}")
        print(f"  Max: {test_scores2.max():.6f}")
        if threshold is not None:
            above_threshold = np.sum(test_scores2 > threshold)
            print(f"  Above threshold: {above_threshold} ({above_threshold/len(test_scores2)*100:.1f}%)")
    
    if threshold is not None:
        if alpha_value is not None:
            print(f"\nThreshold: {threshold:.6f} (α={alpha_value})")
        else:
            print(f"\nThreshold: {threshold:.6f}")
    
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Plot three distributions for Mahalanobis distance results')
    parser.add_argument('--calibration_file', required=True, 
                       help='Path to calibration_distances.npy file')
    parser.add_argument('--test1_json', required=True,
                       help='Path to first test_results.json file')
    parser.add_argument('--test2_json', required=True,
                       help='Path to second test_results.json file')
    parser.add_argument('--threshold_file', default=None,
                       help='Path to calibration_threshold.npy file (optional)')
    parser.add_argument('--alpha_value', type=float, default=0.05,
                       help='Alpha value used to compute threshold (default: 0.05). Will be displayed instead of threshold value.')
    parser.add_argument('--output_file', default='mahalanobis_distributions.png',
                       help='Output plot filename (default: mahalanobis_distributions.png)')
    parser.add_argument('--model_type', choices=['success', 'failure'], default=None,
                       help='Model type: "success" (Calibration->Nominal(success), Test1->OOD, Test2->Failure) or "failure" (Calibration->Nominal(failure), Test1->OOD, Test2->Success). Overrides individual label arguments.')
    parser.add_argument('--calib_label', default='Calibration Frame Pairs',
                       help='Label for calibration distribution (default: Calibration Frame Pairs, overridden by --model_type)')
    parser.add_argument('--test1_label', default='Test Set 1',
                       help='Label for first test set (default: Test Set 1, overridden by --model_type)')
    parser.add_argument('--test2_label', default='Test Set 2',
                       help='Label for second test set (default: Test Set 2, overridden by --model_type)')
    parser.add_argument('--threshold_label', default='Threshold',
                       help='Label for threshold line (default: Threshold)')
    parser.add_argument('--title', default='Mahalanobis Distance Distribution Comparison',
                       help='Plot title (default: Mahalanobis Distance Distribution Comparison)')
    parser.add_argument('--xlabel', default='Mahalanobis Distance',
                       help='X-axis label (default: Mahalanobis Distance)')
    parser.add_argument('--score_key', default='max_mahalanobis_distance',
                       help='Key to extract from JSON results (default: max_mahalanobis_distance)')
    parser.add_argument('--bins', type=int, default=30,
                       help='Total number of bins (will be split 1/3 to each distribution, default: 30)')
    parser.add_argument('--alpha', type=float, default=0.7,
                       help='Transparency for histograms (default: 0.7, matching original mahalanobis scripts)')
    parser.add_argument('--log_scale', action='store_true',
                       help='Use logarithmic scale for y-axis (density)')
    parser.add_argument('--tikz', action='store_true',
                       help='Export as TikZ format (.pgf) instead of PNG')
    parser.add_argument('--no_show', action='store_true',
                       help='Do not display the plot (useful for headless environments)')
    
    args = parser.parse_args()
    
    # Determine labels based on model type
    if args.model_type:
        labels = get_model_labels(args.model_type)
        calib_label = labels['calib']
        test1_label = labels['test1']
        test2_label = labels['test2']
        print(f"Using {args.model_type} model labels: {calib_label}, {test1_label}, {test2_label}")
    else:
        calib_label = args.calib_label
        test1_label = args.test1_label
        test2_label = args.test2_label
    
    # Load threshold if provided
    threshold = None
    if args.threshold_file:
        threshold = load_threshold(Path(args.threshold_file))
    
    # Load data
    print("Loading calibration distances...")
    calib_scores = load_calibration_distances(Path(args.calibration_file))
    
    print("Loading first test set...")
    test_scores1 = load_test_scores_from_json(Path(args.test1_json), args.score_key)
    
    print("Loading second test set...")
    test_scores2 = load_test_scores_from_json(Path(args.test2_json), args.score_key)
    
    # Create plot
    plot_three_distributions(
        calib_scores, test_scores1, test_scores2,
        calib_label=calib_label,
        test1_label=test1_label, 
        test2_label=test2_label,
        title=args.title,
        xlabel=args.xlabel,
        output_file=args.output_file,
        alpha=args.alpha,
        bins=args.bins,
        use_pgf=args.tikz,
        threshold=threshold,
        threshold_label=args.threshold_label,
        alpha_value=args.alpha_value,
        log_scale=args.log_scale
    )
    
    if args.no_show:
        plt.close()

if __name__ == "__main__":
    main()
