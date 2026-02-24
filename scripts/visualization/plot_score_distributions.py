#!/usr/bin/env python3
"""
Plot three distributions: calibration scores and two sets of test results.

This script creates a histogram plot with three distributions:
1. Calibration scores (from .npy file)
2. Test results from first results.csv file
3. Test results from second results.csv file

Each distribution is plotted in a different color with proper labels.
Supports both PNG and TikZ (pgf) export formats.
Can optionally plot a threshold line from a threshold.txt file.

Model type support:
- success: Calibration -> "Nominal (success)", Test1 -> "OOD", Test2 -> "Failure"
- failure: Calibration -> "Nominal (failure)", Test1 -> "OOD", Test2 -> "Success"
"""

import argparse
import csv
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
            'calib': 'Calibration',
            'test1': 'Test Set 1',
            'test2': 'Test Set 2'
        }

def load_threshold(threshold_file: Path) -> float:
    """Load threshold value from threshold.txt file."""
    if not threshold_file.exists():
        raise FileNotFoundError(f"Threshold file not found: {threshold_file}")
    
    with open(threshold_file, 'r') as f:
        threshold_str = f.read().strip()
        try:
            threshold = float(threshold_str)
            print(f"Loaded threshold: {threshold:.6f} from {threshold_file}")
            return threshold
        except ValueError:
            raise ValueError(f"Could not parse threshold value from {threshold_file}: '{threshold_str}'")

def load_calibration_scores(calib_file: Path) -> np.ndarray:
    """Load calibration scores from .npy file."""
    if not calib_file.exists():
        raise FileNotFoundError(f"Calibration file not found: {calib_file}")
    
    scores = np.load(calib_file)
    print(f"Loaded {len(scores)} calibration scores from {calib_file}")
    return scores

def load_test_scores(csv_file: Path, score_column: str = None) -> np.ndarray:
    """Load test scores from results.csv file."""
    if not csv_file.exists():
        raise FileNotFoundError(f"Results file not found: {csv_file}")
    
    scores = []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        
        # Auto-detect score column if not specified
        if score_column is None:
            # Look for common score column names
            possible_columns = [
                'max_recon_mse', 'max_latent_std', 'max_one_minus_cosine_to_mean',
                'max_l2_to_mean', 'max_latent_pred_err_l2', 'max_mahalanobis_distance'
            ]
            available_columns = reader.fieldnames
            score_column = None
            for col in possible_columns:
                if col in available_columns:
                    score_column = col
                    break
            
            if score_column is None:
                # Use the second column (assuming first is video_path)
                if len(available_columns) >= 2:
                    score_column = available_columns[1]
                else:
                    raise ValueError(f"Could not auto-detect score column in {csv_file}. Available columns: {available_columns}")
        
        print(f"Using score column '{score_column}' from {csv_file}")
        
        for row in reader:
            try:
                score = float(row[score_column])
                scores.append(score)
            except (ValueError, KeyError) as e:
                print(f"Warning: Could not parse score from row: {row}")
                continue
    
    scores_array = np.array(scores)
    print(f"Loaded {len(scores_array)} test scores from {csv_file}")
    return scores_array

def plot_three_distributions(calib_scores, test_scores1, test_scores2, 
                           calib_label="Calibration", test1_label="Test Set 1", test2_label="Test Set 2",
                           title="Distribution Comparison", xlabel="Score", 
                           output_file="three_distributions.png", alpha=0.6, bins=50,
                           use_pgf=False, threshold=None, threshold_label="Threshold", alpha_value=None):
    """Create a histogram plot with three distributions."""
    
    # Set up backend if using pgf
    if use_pgf:
        setup_pgf_backend()
    
    plt.figure(figsize=(10, 6))
    
    # Plot calibration scores
    if calib_scores.size > 0:
        plt.hist(calib_scores, bins=bins, alpha=alpha, density=True, 
                label=calib_label, color='blue')
    
    # Plot first test set
    if test_scores1.size > 0:
        plt.hist(test_scores1, bins=bins//2, alpha=alpha, density=True, 
                label=test1_label, color='red')
    
    # Plot second test set
    if test_scores2.size > 0:
        plt.hist(test_scores2, bins=bins//2, alpha=alpha, density=True, 
                label=test2_label, color='green')
    
    # Plot threshold line if provided
    if threshold is not None:
        if alpha_value is not None:
            threshold_display_label = f'{threshold_label} (α={alpha_value})'
        else:
            threshold_display_label = f'{threshold_label} ({threshold:.4f})'
        plt.axvline(threshold, color='black', linestyle='--', linewidth=2, 
                   label=threshold_display_label)
    
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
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
    parser = argparse.ArgumentParser(description='Plot three distributions: calibration scores and two test result sets')
    parser.add_argument('--calibration_file', required=True, 
                       help='Path to calibration scores .npy file')
    parser.add_argument('--test1_csv', required=True,
                       help='Path to first results.csv file')
    parser.add_argument('--test2_csv', required=True,
                       help='Path to second results.csv file')
    parser.add_argument('--threshold_file', default=None,
                       help='Path to threshold.txt file (optional)')
    parser.add_argument('--alpha_value', type=float, default=0.05,
                       help='Alpha value used to compute threshold (default: 0.05). Will be displayed instead of threshold value.')
    parser.add_argument('--output_file', default='three_distributions.png',
                       help='Output plot filename (default: three_distributions.png)')
    parser.add_argument('--model_type', choices=['success', 'failure'], default=None,
                       help='Model type: "success" (Calibration->Nominal(success), Test1->OOD, Test2->Failure) or "failure" (Calibration->Nominal(failure), Test1->OOD, Test2->Success). Overrides individual label arguments.')
    parser.add_argument('--calib_label', default='Calibration',
                       help='Label for calibration distribution (default: Calibration, overridden by --model_type)')
    parser.add_argument('--test1_label', default='Test Set 1',
                       help='Label for first test set (default: Test Set 1, overridden by --model_type)')
    parser.add_argument('--test2_label', default='Test Set 2',
                       help='Label for second test set (default: Test Set 2, overridden by --model_type)')
    parser.add_argument('--threshold_label', default='Threshold',
                       help='Label for threshold line (default: Threshold)')
    parser.add_argument('--title', default='Distribution Comparison',
                       help='Plot title (default: Distribution Comparison)')
    parser.add_argument('--xlabel', default='Score',
                       help='X-axis label (default: Score)')
    parser.add_argument('--score_column', default=None,
                       help='Name of score column in CSV files (auto-detected if not specified)')
    parser.add_argument('--bins', type=int, default=50,
                       help='Number of histogram bins (default: 50)')
    parser.add_argument('--alpha', type=float, default=0.6,
                       help='Transparency for histograms (default: 0.6)')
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
    print("Loading calibration scores...")
    calib_scores = load_calibration_scores(Path(args.calibration_file))
    
    print("Loading first test set...")
    test_scores1 = load_test_scores(Path(args.test1_csv), args.score_column)
    
    print("Loading second test set...")
    test_scores2 = load_test_scores(Path(args.test2_csv), args.score_column)
    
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
        alpha_value=args.alpha_value
    )
    
    if args.no_show:
        plt.close()

if __name__ == "__main__":
    main()
