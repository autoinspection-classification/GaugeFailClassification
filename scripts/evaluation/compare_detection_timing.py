#!/usr/bin/env python3
"""
Compare detection timing between true failure frames and detected spikes from classify.py.
Converts frame differences to seconds and calculates SIGNED timing differences.

SIGNED DIFFERENCES:
- Negative values = Detection came BEFORE true failure (early detection)
- Positive values = Detection came AFTER true failure (late detection)

Usage:
    python compare_detection_timing.py --true_failures true_failures.csv --detected_spikes results.csv --video_dir /path/to/videos --output_dir timing_analysis

Input CSV format:
    - true_failures.csv: video_name,true_failure_frames (comma-separated frame numbers)
    - detected_spikes.csv: output from classify.py with columns: video_path, exceeding_frames

Output:
    - per_video_signed_timing.csv: per-video timing details
    - summary_signed_timing.csv: overall timing statistics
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

def calculate_signed_timing_difference(true_failure_frames: List[int], detected_spike_frames: List[int], fps: float, frame_skip: int = 1, use_first_detection: bool = False) -> Tuple[List[float], List[float], List[float]]:
    """
    Calculate SIGNED timing differences between true failures and detected spikes.
    
    Args:
        true_failure_frames: List of true failure frame indices
        detected_spike_frames: List of detected spike frame indices
        fps: Video FPS
        frame_skip: Frame skip rate used in detection
        use_first_detection: If True, use first frame in detected_spike_frames list; if False, use closest detection
    
    Returns:
        Tuple of (true_failure_seconds, detected_spike_seconds, signed_time_differences)
        where signed_time_differences: negative = early detection, positive = late detection
    """
    true_failure_seconds = frames_to_seconds(true_failure_frames, fps)
    detected_spike_seconds = frames_to_seconds(detected_spike_frames, fps)
    
    signed_time_differences = []
    
    if not true_failure_frames or not detected_spike_frames:
        return true_failure_seconds, detected_spike_seconds, signed_time_differences
    
    # Convert frame pair indices to actual video frame numbers
    true_failure_frames_actual = [frame * frame_skip for frame in true_failure_frames]
    detected_spike_frames_actual = [frame * frame_skip for frame in detected_spike_frames]
    
    for true_frame in true_failure_frames_actual:
        true_second = true_frame / fps
        
        if use_first_detection:
            # Use the FIRST frame in the detected_spike_frames list
            first_detected_frame = detected_spike_frames_actual[0]  # First frame in the list
            first_detected_second = first_detected_frame / fps
            signed_diff = first_detected_second - true_second  # Positive = late, Negative = early
            signed_time_differences.append(round(signed_diff, 3))
        else:
            # Find closest detected spike (original behavior)
            min_abs_diff = float('inf')
            closest_signed_diff = None
            for detected_frame in detected_spike_frames_actual:
                detected_second = detected_frame / fps
                signed_diff = detected_second - true_second  # Positive = late, Negative = early
                abs_diff = abs(signed_diff)
                
                if abs_diff < min_abs_diff:
                    min_abs_diff = abs_diff
                    closest_signed_diff = signed_diff
            
            if closest_signed_diff is not None:
                signed_time_differences.append(round(closest_signed_diff, 3))
    
    return true_failure_seconds, detected_spike_seconds, signed_time_differences

def find_video_path(video_name: str, video_dir: str) -> Optional[str]:
    """Find the full path to a video file given its name and directory."""
    video_dir_path = Path(video_dir)
    video_file = video_dir_path / video_name
    
    if video_file.exists():
        return str(video_file)
    
    # Try common video extensions if not found
    for ext in ['.mp4', '.avi', '.mov', '.mkv', '.wmv']:
        video_file_with_ext = video_dir_path / f"{video_name}{ext}"
        if video_file_with_ext.exists():
            return str(video_file_with_ext)
    
    return None

def analyze_detection_timing(true_failures_csv: str, detected_spikes_csv: str, video_dir: str, output_dir: str, frame_skip: int = 1, use_first_detection: bool = False):
    """
    Analyze SIGNED detection timing differences between true failures and detected spikes.
    
    Args:
        true_failures_csv: Path to CSV with true failure frames (video_name, true_failure_frames)
        detected_spikes_csv: Path to CSV with detected spike frames (video_path, exceeding_frames)
        video_dir: Directory containing the video files
        output_dir: Directory to save results
        frame_skip: Frame skip rate used in detection
        use_first_detection: If True, use first frame in detected_spike_frames list; if False, use closest detection
    """
    # Read input CSVs
    try:
        true_df = pd.read_csv(true_failures_csv)
        detected_df = pd.read_csv(detected_spikes_csv)
    except Exception as e:
        print(f"Error reading CSV files: {e}")
        return
    
    # Check required columns
    if 'video_name' not in true_df.columns or 'true_failure_frames' not in true_df.columns:
        print("Error: true_failures.csv must have 'video_name' and 'true_failure_frames' columns")
        return
    
    if 'video_path' not in detected_df.columns or 'exceeding_frames' not in detected_df.columns:
        print("Error: detected_spikes.csv must have 'video_path' and 'exceeding_frames' columns")
        return
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process each video
    per_video_results = []
    all_signed_differences = []
    
    detection_method = "FIRST frame in detected spikes list" if use_first_detection else "CLOSEST detection"
    print(f"Analyzing SIGNED detection timing using {detection_method}...")
    print("(Negative = Early detection, Positive = Late detection)")
    print("=" * 60)
    
    for idx, true_row in true_df.iterrows():
        video_name = true_row['video_name']
        true_frames_str = true_row['true_failure_frames']
        
        # Find the full video path
        video_path = find_video_path(video_name, video_dir)
        if video_path is None:
            print(f"Warning: Could not find video {video_name} in {video_dir}")
            continue
        
        # Find corresponding detected spikes (match by video name)
        video_name_only = Path(video_path).name
        detected_row = detected_df[detected_df['video_path'].str.endswith(video_name_only)]
        if detected_row.empty:
            print(f"Warning: No detected spikes found for {video_name}")
            continue
        
        detected_frames_str = detected_row.iloc[0]['exceeding_frames']
        
        # Get video FPS
        fps = get_video_fps(video_path)
        if fps is None:
            print(f"Warning: Could not get FPS for {video_name}, skipping")
            continue
        
        # Parse frame numbers
        true_failure_frames = parse_frame_string(true_frames_str)
        detected_spike_frames = parse_frame_string(detected_frames_str)
        
        # Calculate signed timing differences
        true_failure_seconds, detected_spike_seconds, signed_differences = calculate_signed_timing_difference(
            true_failure_frames, detected_spike_frames, fps, frame_skip, use_first_detection
        )
        
        # Analyze early vs late detections
        early_detections = [d for d in signed_differences if d < 0]
        late_detections = [d for d in signed_differences if d > 0]
        on_time_detections = [d for d in signed_differences if d == 0]
        
        # Store results
        result = {
            'video_path': video_path,
            'video_name': video_name,
            'fps': round(fps, 2),
            'true_failure_frames': ','.join(map(str, true_failure_frames)),
            'detected_spike_frames': ','.join(map(str, detected_spike_frames)),
            'true_failure_seconds': ','.join(map(str, true_failure_seconds)),
            'detected_spike_seconds': ','.join(map(str, detected_spike_seconds)),
            'signed_time_differences': ','.join(map(str, signed_differences)),
            'num_true_failures': len(true_failure_frames),
            'num_detected_spikes': len(detected_spike_frames),
            'num_timing_differences': len(signed_differences),
            'num_early_detections': len(early_detections),
            'num_late_detections': len(late_detections),
            'num_on_time_detections': len(on_time_detections),
            'detection_method': detection_method
        }
        
        if signed_differences:
            result['avg_signed_difference'] = round(np.mean(signed_differences), 3)
            result['std_signed_difference'] = round(np.std(signed_differences), 3)
            result['min_signed_difference'] = min(signed_differences)
            result['max_signed_difference'] = max(signed_differences)
            
            if early_detections:
                result['avg_early_detection'] = round(np.mean(early_detections), 3)
                result['max_early_detection'] = max(early_detections)  # Most negative (earliest)
            else:
                result['avg_early_detection'] = None
                result['max_early_detection'] = None
                
            if late_detections:
                result['avg_late_detection'] = round(np.mean(late_detections), 3)
                result['max_late_detection'] = max(late_detections)  # Most positive (latest)
            else:
                result['avg_late_detection'] = None
                result['max_late_detection'] = None
                
            all_signed_differences.extend(signed_differences)
        else:
            result['avg_signed_difference'] = None
            result['std_signed_difference'] = None
            result['min_signed_difference'] = None
            result['max_signed_difference'] = None
            result['avg_early_detection'] = None
            result['max_early_detection'] = None
            result['avg_late_detection'] = None
            result['max_late_detection'] = None
        
        per_video_results.append(result)
        
        print(f"  {video_name}:")
        print(f"    FPS: {fps:.2f}")
        print(f"    True failures: {len(true_failure_frames)} frames -> {len(true_failure_seconds)} seconds")
        print(f"    Frame skip: {frame_skip} (converting frame pair indices to actual video frames)")
        print(f"    Detected spikes: {len(detected_spike_frames)} frames -> {len(detected_spike_seconds)} seconds")
        if use_first_detection and detected_spike_frames:
            print(f"    Using first detected frame: {detected_spike_frames[0]} (frame pair index)")
        if signed_differences:
            print(f"    Signed differences: {len(signed_differences)} comparisons, avg: {result['avg_signed_difference']:.3f}s")
            print(f"    Early: {len(early_detections)}, Late: {len(late_detections)}, On-time: {len(on_time_detections)}")
            if early_detections:
                print(f"    Avg early: {result['avg_early_detection']:.3f}s, Max early: {result['max_early_detection']:.3f}s")
            if late_detections:
                print(f"    Avg late: {result['avg_late_detection']:.3f}s, Max late: {result['max_late_detection']:.3f}s")
        else:
            print(f"    Signed differences: No valid comparisons")
        print()
    
    # Save per-video results
    per_video_df = pd.DataFrame(per_video_results)
    per_video_output = output_path / "per_video_signed_timing.csv"
    per_video_df.to_csv(per_video_output, index=False)
    
    # Calculate summary statistics
    all_early = [d for d in all_signed_differences if d < 0]
    all_late = [d for d in all_signed_differences if d > 0]
    all_on_time = [d for d in all_signed_differences if d == 0]
    
    summary_results = {
        'detection_method': detection_method,
        'total_videos_analyzed': len(per_video_results),
        'total_signed_differences': len(all_signed_differences),
        'videos_with_valid_comparisons': len([r for r in per_video_results if r['num_timing_differences'] > 0]),
        'total_early_detections': len(all_early),
        'total_late_detections': len(all_late),
        'total_on_time_detections': len(all_on_time)
    }
    
    if all_signed_differences:
        summary_results.update({
            'overall_avg_signed_difference': round(np.mean(all_signed_differences), 3),
            'overall_std_signed_difference': round(np.std(all_signed_differences), 3),
            'overall_min_signed_difference': round(min(all_signed_differences), 3),
            'overall_max_signed_difference': round(max(all_signed_differences), 3),
            'overall_median_signed_difference': round(np.median(all_signed_differences), 3)
        })
        
        if all_early:
            summary_results.update({
                'overall_avg_early_detection': round(np.mean(all_early), 3),
                'overall_max_early_detection': round(max(all_early), 3),  # Most negative
                'overall_min_early_detection': round(min(all_early), 3)   # Least negative
            })
        else:
            summary_results.update({
                'overall_avg_early_detection': None,
                'overall_max_early_detection': None,
                'overall_min_early_detection': None
            })
            
        if all_late:
            summary_results.update({
                'overall_avg_late_detection': round(np.mean(all_late), 3),
                'overall_max_late_detection': round(max(all_late), 3),    # Most positive
                'overall_min_late_detection': round(min(all_late), 3)     # Least positive
            })
        else:
            summary_results.update({
                'overall_avg_late_detection': None,
                'overall_max_late_detection': None,
                'overall_min_late_detection': None
            })
    else:
        summary_results.update({
            'overall_avg_signed_difference': None,
            'overall_std_signed_difference': None,
            'overall_min_signed_difference': None,
            'overall_max_signed_difference': None,
            'overall_median_signed_difference': None,
            'overall_avg_early_detection': None,
            'overall_max_early_detection': None,
            'overall_min_early_detection': None,
            'overall_avg_late_detection': None,
            'overall_max_late_detection': None,
            'overall_min_late_detection': None
        })
    
    # Save summary results
    summary_df = pd.DataFrame([summary_results])
    summary_output = output_path / "summary_signed_timing.csv"
    summary_df.to_csv(summary_output, index=False)
    
    # Print summary
    print("=" * 60)
    print(f"SIGNED TIMING ANALYSIS SUMMARY ({detection_method})")
    print("=" * 60)
    print(f"Total videos analyzed: {summary_results['total_videos_analyzed']}")
    print(f"Videos with valid comparisons: {summary_results['videos_with_valid_comparisons']}")
    print(f"Total signed differences calculated: {summary_results['total_signed_differences']}")
    print(f"Early detections: {summary_results['total_early_detections']}")
    print(f"Late detections: {summary_results['total_late_detections']}")
    print(f"On-time detections: {summary_results['total_on_time_detections']}")
    
    if all_signed_differences:
        print(f"\nOverall SIGNED timing statistics:")
        print(f"  Average signed difference: {summary_results['overall_avg_signed_difference']:.3f} seconds")
        print(f"    (Negative = Early, Positive = Late)")
        print(f"  Standard deviation: {summary_results['overall_std_signed_difference']:.3f} seconds")
        print(f"  Median signed difference: {summary_results['overall_median_signed_difference']:.3f} seconds")
        print(f"  Range: {summary_results['overall_min_signed_difference']:.3f} to {summary_results['overall_max_signed_difference']:.3f} seconds")
        
        if all_early:
            print(f"\nEarly Detection Statistics:")
            print(f"  Average early detection: {summary_results['overall_avg_early_detection']:.3f} seconds")
            print(f"  Earliest detection: {summary_results['overall_max_early_detection']:.3f} seconds")
            print(f"  Latest early detection: {summary_results['overall_min_early_detection']:.3f} seconds")
        
        if all_late:
            print(f"\nLate Detection Statistics:")
            print(f"  Average late detection: {summary_results['overall_avg_late_detection']:.3f} seconds")
            print(f"  Latest detection: {summary_results['overall_max_late_detection']:.3f} seconds")
            print(f"  Earliest late detection: {summary_results['overall_min_late_detection']:.3f} seconds")
        
        # Interpretation
        avg_diff = summary_results['overall_avg_signed_difference']
        if avg_diff < -1.0:
            print(f"\n🎯 INTERPRETATION: Model tends to detect failures EARLY (avg {avg_diff:.3f}s)")
        elif avg_diff > 1.0:
            print(f"\n⚠️  INTERPRETATION: Model tends to detect failures LATE (avg {avg_diff:.3f}s)")
        else:
            print(f"\n✅ INTERPRETATION: Model has good timing accuracy (avg {avg_diff:.3f}s)")
    else:
        print("\nNo valid signed timing comparisons found.")
    
    print(f"\nResults saved to:")
    print(f"  Per-video details: {per_video_output}")
    print(f"  Summary statistics: {summary_output}")

def main():
    parser = argparse.ArgumentParser(description="Compare detection timing between true failures and detected spikes from classify.py")
    parser.add_argument('--true_failures', type=str, required=True, 
                       help='CSV file with true failure frames (columns: video_name, true_failure_frames)')
    parser.add_argument('--detected_spikes', type=str, required=True,
                       help='Results CSV from classify.py (columns: video_path, exceeding_frames)')
    parser.add_argument('--video_dir', type=str, required=True,
                       help='Directory containing the video files')
    parser.add_argument('--output_dir', type=str, default='signed_timing_analysis',
                       help='Output directory for results (default: signed_timing_analysis)')
    parser.add_argument('--frame_skip', type=int, default=3,
                       help='Frame skip rate used in OOD detection (default: 3)')
    parser.add_argument('--use_first_detection', action='store_true',
                       help='Use first frame in detected_spike_frames list instead of closest detection')
    
    args = parser.parse_args()
    
    # Validate input files
    if not Path(args.true_failures).exists():
        print(f"Error: True failures file not found: {args.true_failures}")
        sys.exit(1)
    
    if not Path(args.detected_spikes).exists():
        print(f"Error: Detected spikes file not found: {args.detected_spikes}")
        sys.exit(1)
    
    if not Path(args.video_dir).exists():
        print(f"Error: Video directory not found: {args.video_dir}")
        sys.exit(1)
    
    print(f"Analyzing SIGNED detection timing differences...")
    print(f"True failures file: {args.true_failures}")
    print(f"Detected spikes file: {args.detected_spikes}")
    print(f"Video directory: {args.video_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Detection method: {'FIRST frame in detected spikes list' if args.use_first_detection else 'CLOSEST detection'}")
    print()
    
    analyze_detection_timing(args.true_failures, args.detected_spikes, args.video_dir, args.output_dir, args.frame_skip, args.use_first_detection)

if __name__ == "__main__":
    main()
