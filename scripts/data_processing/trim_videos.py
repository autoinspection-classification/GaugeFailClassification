#!/usr/bin/env python3
"""
Script to trim videos to the last N frames.

This script processes all videos in a directory and trims them to keep only the last N frames.
This is useful for focusing on the end of videos where success/failure is determined.

Usage:
    python3 -m scripts.trim_videos --input_dir /path/to/videos --output_dir /path/to/output --frames 300

Example:
    python3 -m scripts.trim_videos --input_dir src/data/video_categories/train_fold1/success --output_dir src/data/video_categories/train_fold1/success_trimmed --frames 300
"""

import argparse
import os
import cv2
from pathlib import Path
import sys

def trim_video_to_last_frames(input_path, output_path, num_frames):
    """
    Trim a video to keep only the last N frames.
    
    Args:
        input_path (str): Path to input video file
        output_path (str): Path to output video file
        num_frames (int): Number of frames to keep from the end
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Open the video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Error: Could not open video {input_path}")
            return False
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Check if video is long enough
        if total_frames <= num_frames:
            print(f"Warning: Video {input_path} has {total_frames} frames, which is <= {num_frames}. Copying entire video.")
            start_frame = 0
        else:
            start_frame = total_frames - num_frames
        
        # Set up video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Seek to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Read and write frames
        frames_written = 0
        while frames_written < num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            frames_written += 1
        
        # Clean up
        cap.release()
        out.release()
        
        print(f"Successfully trimmed {input_path} -> {output_path} ({frames_written} frames)")
        return True
        
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False

def process_directory(input_dir, output_dir, num_frames):
    """
    Process all videos in a directory.
    
    Args:
        input_dir (str): Input directory containing videos
        output_dir (str): Output directory for trimmed videos
        num_frames (int): Number of frames to keep from the end
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Video extensions to process
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    
    # Find all video files
    video_files = []
    for ext in video_extensions:
        video_files.extend(input_path.glob(f'*{ext}'))
        video_files.extend(input_path.glob(f'*{ext.upper()}'))
    
    if not video_files:
        print(f"No video files found in {input_dir}")
        return
    
    print(f"Found {len(video_files)} video files to process")
    
    # Process each video
    successful = 0
    failed = 0
    
    for video_file in video_files:
        output_file = output_path / video_file.name
        if trim_video_to_last_frames(str(video_file), str(output_file), num_frames):
            successful += 1
        else:
            failed += 1
    
    print(f"\nProcessing complete:")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Output directory: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Trim videos to the last N frames')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input directory containing videos')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for trimmed videos')
    parser.add_argument('--frames', type=int, default=300,
                       help='Number of frames to keep from the end (default: 300)')
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory {args.input_dir} does not exist")
        sys.exit(1)
    
    # Process the directory
    process_directory(args.input_dir, args.output_dir, args.frames)

if __name__ == "__main__":
    main()

# Example usage:
# python3 -m scripts.trim_videos --input_dir src/data/video_categories/train_fold1/success --output_dir src/data/video_categories/train_fold1/success_trimmed --frames 300
# python3 -m scripts.trim_videos --input_dir src/data/video_categories/train_fold1/failure --output_dir src/data/video_categories/train_fold1/failure_trimmed --frames 300 