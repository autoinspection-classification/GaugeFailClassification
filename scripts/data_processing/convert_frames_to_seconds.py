#!/usr/bin/env python3
"""
Script to convert frame numbers to seconds using actual video FPS.
Usage: python convert_frames_to_seconds.py <results_csv_file>
"""

import sys
import pandas as pd
import cv2
import argparse
from pathlib import Path

def get_video_fps(video_path):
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

def frames_to_seconds(frames_str, fps):
    """Convert frame numbers string to seconds string."""
    if not frames_str or pd.isna(frames_str):
        return ""
    
    try:
        # Parse frame numbers
        frame_numbers = [int(x.strip()) for x in frames_str.split(',') if x.strip()]
        
        # Convert to seconds
        seconds = [round(frame / fps, 2) for frame in frame_numbers]
        
        # Return as comma-separated string
        return ','.join(map(str, seconds))
    except Exception as e:
        print(f"Error converting frames '{frames_str}': {e}")
        return frames_str

def convert_results_to_seconds(results_csv_path):
    """Convert frame numbers to seconds in results CSV."""
    try:
        # Read the CSV
        df = pd.read_csv(results_csv_path)
        
        # Check if threshold_exceeding_frames column exists
        if 'threshold_exceeding_frames' not in df.columns:
            print("Error: 'threshold_exceeding_frames' column not found in CSV")
            return None
        
        # Create new dataframe with seconds column
        df_with_seconds = df.copy()
        df_with_seconds['threshold_exceeding_seconds'] = ""
        
        # Process each video
        for idx, row in df.iterrows():
            video_path = row['video_path']
            frames_str = row['threshold_exceeding_frames']
            
            # Get FPS for this video
            fps = get_video_fps(video_path)
            if fps is None:
                print(f"Warning: Could not get FPS for {video_path}, skipping")
                df_with_seconds.loc[idx, 'threshold_exceeding_seconds'] = frames_str
                continue
            
            # Convert frames to seconds
            seconds_str = frames_to_seconds(frames_str, fps)
            df_with_seconds.loc[idx, 'threshold_exceeding_seconds'] = seconds_str
            
            print(f"  {Path(video_path).name}: FPS={fps:.2f}, Frames={frames_str} -> Seconds={seconds_str}")
        
        # Save to same directory as original CSV
        output_path = results_csv_path.parent / f"{results_csv_path.stem}_with_seconds.csv"
        df_with_seconds.to_csv(output_path, index=False)
        
        print(f"\nResults saved to: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Convert frame numbers to seconds using video FPS')
    parser.add_argument('results_csv', help='Path to results.csv file')
    parser.add_argument('--verbose', '-v', action='store_true', help='Show detailed output')
    
    args = parser.parse_args()
    
    results_csv_path = Path(args.results_csv)
    if not results_csv_path.exists():
        print(f"Error: File {results_csv_path} not found")
        sys.exit(1)
    
    print(f"Converting frame numbers to seconds for: {results_csv_path}")
    print("=" * 60)
    
    output_path = convert_results_to_seconds(results_csv_path)
    
    if output_path:
        print(f"\nConversion completed successfully!")
        print(f"Output file: {output_path}")
    else:
        print("Conversion failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
