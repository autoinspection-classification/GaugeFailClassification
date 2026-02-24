#!/usr/bin/env python3
"""
Script to analyze detection timing differences between true failure frames and detected spikes.
Converts frame differences to seconds and calculates average timing differences.

Usage:
    python analyze_detection_timing.py --true_failures true_failures.csv --detected_spikes detected_spikes.csv --output_dir timing_analysis

Input CSV format:
    - true_failures.csv: video_path,true_failure_frames (comma-separated frame numbers)
    - detected_spikes.csv: video_path,threshold_exceeding_frames (comma-separated frame numbers)

Output:
    - per_video_timing.csv: video_path,fps,true_failure_seconds,detected_spike_seconds,time_difference_seconds
    - summary_timing.csv: average_time_difference,std_time_difference,num_videos_analyzed
"""

import argparse
import csv
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import sys

def get_video_fps(video_path: str) -> Optional[float]:
    """Get FPS of a video file."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Warning: Could not open video {video_path}")
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps
    except Exception as e:
        print(f"Error getting FPS for {video_path}: {e}")
        return None

def parse_frame_string(frames_str: str) -> List[int]:
    """Parse comma-separated frame numbers string into list of integers."""
    if not frames_str or pd.isna(frames_str) or frames_str.strip() == "":
        return []
    
    try:
        return [int(x.strip()) for x in frames_str.split(',') if x.strip()]
    except Exception as e:
        print(f"Error parsing frames '{frames_str}': {e}")
        return []

def frames_to_seconds(frames: List[int], fps: float) -> List[float]:
    """Convert frame numbers to seconds."""
    return [round(frame / fps, 3) for frame in frames]

def calculate_timing_difference(true_failure_frames: List[int], detected_spike_frames: List[int], fps: float) -> Tuple[List[float], List[float], List[float]]:
    """
    Calculate signed timing differences between true failures and detected spikes.
    # Note: detected_spike_frames are frame pair indices that need to be converted to actual video frames
    # Negative = detection before true failure (early), Positive = detection after true failure (late)
    
    Args:
        true_failure_frames: List of true failure frame indices
        detected_spike_frames: List of detected spike frame indices
        fps: Video FPS
    
    Returns:
        Tuple of (true_failure_seconds, detected_spike_seconds, time_differences)
    """
    true_failure_seconds = frames_to_seconds(true_failure_frames, fps)
    detected_spike_seconds = frames_to_seconds(detected_spike_frames, fps)
    
    time_differences = []
    
    if not true_failure_frames or not detected_spike_frames:
        return true_failure_seconds, detected_spike_seconds, time_differences
    
    # For each true failure, find the closest detected spike
    # Convert frame pair indices to actual video frame numbers
    true_failure_frames = [frame * frame_skip for frame in true_failure_frames]
    detected_spike_frames = [frame * frame_skip for frame in detected_spike_frames]
    for true_frame in true_failure_frames:
        true_second = true_frame / fps
        
        # Find closest detected spike
        min_diff = float('inf')
        for detected_frame in detected_spike_frames:
            detected_second = detected_frame / fps
            diff = detected_second - true_second
            if diff < min_diff:
                min_diff = diff
        
        if min_diff != float('inf'):
            time_differences.append(round(min_diff, 3))
    
    return true_failure_seconds, detected_spike_seconds, time_differences

def analyze_detection_timing(true_failures_csv: str, detected_spikes_csv: str, output_dir: str, frame_skip: int = 1):
    """
    Analyze detection timing differences between true failures and detected spikes.
    
    Args:
        true_failures_csv: Path to CSV with true failure frames
        detected_spikes_csv: Path to CSV with detected spike frames
        output_dir: Directory to save results
    """
    # Read input CSVs
    try:
        true_df = pd.read_csv(true_failures_csv)
        detected_df = pd.read_csv(detected_spikes_csv)
    except Exception as e:
        print(f"Error reading CSV files: {e}")
        return
    
    # Check required columns
    if 'video_path' not in true_df.columns or 'true_failure_frames' not in true_df.columns:
        print("Error: true_failures.csv must have 'video_path' and 'true_failure_frames' columns")
        return
    
    if 'video_path' not in detected_df.columns or 'threshold_exceeding_frames' not in detected_df.columns:
        print("Error: detected_spikes.csv must have 'video_path' and 'threshold_exceeding_frames' columns")
        return
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each video
    per_video_results = []
    all_time_differences = []
    
    print("Analyzing detection timing...")
    print("=" * 60)
    
    for idx, true_row in true_df.iterrows():
        video_path = true_row['video_path']
        true_frames_str = true_row['true_failure_frames']
        
        # Find corresponding detected spikes
        detected_row = detected_df[detected_df['video_path'] == video_path]
        if detected_row.empty:
            print(f"Warning: No detected spikes found for {Path(video_path).name}")
            continue
        
        detected_frames_str = detected_row.iloc[0]['threshold_exceeding_frames']
        
        # Get video FPS
        fps = get_video_fps(video_path)
        if fps is None:
            print(f"Warning: Could not get FPS for {Path(video_path).name}, skipping")
            continue
        
        # Parse frame numbers
        true_failure_frames = parse_frame_string(true_frames_str)
        detected_spike_frames = parse_frame_string(detected_frames_str)
        
        # Calculate timing differences
        true_failure_seconds, detected_spike_seconds, time_differences = calculate_timing_difference(
            true_failure_frames, detected_spike_frames, fps, frame_skip
        )
        
        # Store results
        result = {
            'video_path': video_path,
            'video_name': Path(video_path).name,
            'fps': round(fps, 2),
            'true_failure_frames': ','.join(map(str, true_failure_frames)),
            'detected_spike_frames': ','.join(map(str, detected_spike_frames)),
            'true_failure_seconds': ','.join(map(str, true_failure_seconds)),
            'detected_spike_seconds': ','.join(map(str, detected_spike_seconds)),
            'time_differences_seconds_signed_signed': ','.join(map(str, time_differences)),
            'num_true_failures': len(true_failure_frames),
            'num_detected_spikes': len(detected_spike_frames),
            'num_timing_differences': len(time_differences)
        }
        
        if time_differences:
            result['min_time_difference'] = min(time_differences)
            result['max_time_difference'] = max(time_differences)
            result['avg_time_difference'] = round(np.mean(time_differences), 3)
            result['std_time_difference'] = round(np.std(time_differences), 3)
            all_time_differences.extend(time_differences)
        else:
            result['min_time_difference'] = None
            result['max_time_difference'] = None
            result['avg_time_difference'] = None
            result['std_time_difference'] = None
        
        per_video_results.append(result)
        
        print(f"  {Path(video_path).name}:")
        print(f"    FPS: {fps:.2f}")
        print(f"    True failures: {len(true_failure_frames)} frames -> {len(true_failure_seconds)} seconds")
        print(f"    Frame skip: {frame_skip} (converting frame pair indices to actual video frames)")
        print(f"    Detected spikes: {len(detected_spike_frames)} frames -> {len(detected_spike_seconds)} seconds")
        if time_differences:
            print(f"    Time differences: {len(time_differences)} comparisons, avg: {result['avg_time_difference']:.3f}s")
        else:
            print(f"    Time differences: No valid comparisons")
        print()
    
    # Save per-video results
    per_video_df = pd.DataFrame(per_video_results)
    per_video_output = output_path / "per_video_timing.csv"
    per_video_df.to_csv(per_video_output, index=False)
    
    # Calculate summary statistics
    summary_results = {
        'total_videos_analyzed': len(per_video_results),
        'total_time_differences': len(all_time_differences),
        'videos_with_valid_comparisons': len([r for r in per_video_results if r['num_timing_differences'] > 0])
    }
    
    if all_time_differences:
        summary_results.update({
            'overall_avg_signed_time_difference': round(np.mean(all_time_differences), 3),
            'overall_std_time_difference': round(np.std(all_time_differences), 3),
            'overall_min_time_difference': round(min(all_time_differences), 3),
            'overall_max_time_difference': round(max(all_time_differences), 3),
            'overall_median_time_difference': round(np.median(all_time_differences), 3)
        })
    else:
        summary_results.update({
            'overall_avg_signed_time_difference': None,
            'overall_std_time_difference': None,
            'overall_min_time_difference': None,
            'overall_max_time_difference': None,
            'overall_median_time_difference': None
        })
    
    # Save summary results
    summary_df = pd.DataFrame([summary_results])
    summary_output = output_path / "summary_timing.csv"
    summary_df.to_csv(summary_output, index=False)
    
    # Print summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total videos analyzed: {summary_results['total_videos_analyzed']}")
    print(f"Videos with valid comparisons: {summary_results['videos_with_valid_comparisons']}")
    print(f"Total time differences calculated: {summary_results['total_time_differences']}")
    
    if all_time_differences:
        print(f"\nOverall timing statistics:")
        print(f"  Average signed time difference (negative=early, positive=late): {summary_results['overall_avg_signed_time_difference']:.3f} seconds")
        print(f"  Standard deviation: {summary_results['overall_std_time_difference']:.3f} seconds")
        print(f"  Median time difference: {summary_results['overall_median_time_difference']:.3f} seconds")
        print(f"  Min time difference: {summary_results['overall_min_time_difference']:.3f} seconds")
        print(f"  Max time difference: {summary_results['overall_max_time_difference']:.3f} seconds")
    else:
        print("\nNo valid timing comparisons found.")
    
    print(f"\nResults saved to:")
    print(f"  Per-video details: {per_video_output}")
    print(f"  Summary statistics: {summary_output}")

def main():
    parser = argparse.ArgumentParser(description="Analyze detection timing differences between true failures and detected spikes")
    parser.add_argument('--true_failures', type=str, required=True, 
                       help='CSV file with true failure frames (columns: video_path, true_failure_frames)')
    parser.add_argument('--detected_spikes', type=str, required=True,
                       help='CSV file with detected spike frames (columns: video_path, threshold_exceeding_frames)')
    parser.add_argument('--output_dir', type=str, default='timing_analysis',
                       help='Output directory for results (default: timing_analysis)')
    parser.add_argument('--frame_skip', type=int, default=1,
                       help='Frame skip rate used in OOD detection (default: 1)')
    
    args = parser.parse_args()
    
    # Validate input files
    if not Path(args.true_failures).exists():
        print(f"Error: True failures file not found: {args.true_failures}")
        sys.exit(1)
    
    if not Path(args.detected_spikes).exists():
        print(f"Error: Detected spikes file not found: {args.detected_spikes}")
        sys.exit(1)
    
    print(f"Analyzing detection timing differences...")
    print(f"True failures file: {args.true_failures}")
    print(f"Detected spikes file: {args.detected_spikes}")
    print(f"Output directory: {args.output_dir}")
    print()
    
    analyze_detection_timing(args.true_failures, args.detected_spikes, args.output_dir, args.frame_skip)

if __name__ == "__main__":
    main()
