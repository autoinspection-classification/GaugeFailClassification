#!/usr/bin/env python3

"""
frames_to_video.py
Convert a sequence of image frames to MP4 video.
Supports various image formats and video codecs.

Usage:
    python3 scripts/frames_to_video.py --input_dir path/to/frames --output_path output.mp4 --fps 25
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import sys
import os
from tqdm import tqdm
import warnings
import re
from typing import List, Optional

# Suppress OpenCV warnings and errors
os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = pow(2, 40).__str__()
cv2.setUseOptimized(True)

# Suppress OpenCV error messages
def suppress_opencv_errors():
    """Suppress OpenCV error messages"""
    import logging
    logging.getLogger('cv2').setLevel(logging.ERROR)

suppress_opencv_errors()


def natural_sort_key(text):
    """Sort strings containing numbers naturally"""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', text)]


def get_frame_files(input_dir: Path, pattern: str = "*.png") -> List[Path]:
    """
    Get sorted list of frame files from input directory.
    
    Args:
        input_dir: Directory containing frame files
        pattern: File pattern to match (e.g., "*.jpg", "*.png", "frame_*.jpg")
    
    Returns:
        List of sorted frame file paths
    """
    frame_files = list(input_dir.glob(pattern))
    
    if not frame_files:
        # Try alternative patterns
        for alt_pattern in ["*.png", "*.jpeg", "*.bmp", "*.tiff", "*.tif"]:
            frame_files = list(input_dir.glob(alt_pattern))
            if frame_files:
                print(f"Found frames with pattern: {alt_pattern}")
                break
    
    if not frame_files:
        raise ValueError(f"No frame files found in {input_dir} with pattern {pattern}")
    
    # Sort files naturally (e.g., frame_1.jpg, frame_2.jpg, frame_10.jpg)
    frame_files.sort(key=lambda x: natural_sort_key(x.name))
    
    print(f"Found {len(frame_files)} frame files")
    return frame_files


def get_video_writer(output_path: Path, fps: float, frame_size: tuple, 
                    codec: str = "mp4v", fourcc: Optional[str] = None) -> cv2.VideoWriter:
    """
    Create video writer with specified parameters.
    
    Args:
        output_path: Output video file path
        fps: Frames per second
        frame_size: (width, height) of frames
        codec: Video codec (mp4v, avc1, h264, etc.)
        fourcc: FourCC code (if None, will be derived from codec)
    
    Returns:
        cv2.VideoWriter object
    """
    if fourcc is None:
        if codec == "mp4v":
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        elif codec == "avc1":
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
        elif codec == "h264":
            fourcc = cv2.VideoWriter_fourcc(*'h264')
        elif codec == "xvid":
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
        else:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        frame_size,
        isColor=True
    )
    
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create video writer for {output_path}")
    
    return writer


def frames_to_video(input_dir: Path, output_path: Path, fps: float = 25.0, 
                   pattern: str = "*.png", codec: str = "mp4v", 
                   resize: Optional[tuple] = None, quality: int = 95):
    """
    Convert a sequence of image frames to MP4 video.
    
    Args:
        input_dir: Directory containing frame files
        output_path: Output video file path
        fps: Frames per second
        pattern: File pattern to match frames
        codec: Video codec to use
        resize: Optional (width, height) to resize frames
        quality: Video quality (0-100)
    """
    print(f"Converting frames from {input_dir} to {output_path}")
    print(f"FPS: {fps}, Pattern: {pattern}, Codec: {codec}")
    
    # Get sorted frame files
    frame_files = get_frame_files(input_dir, pattern)
    
    if not frame_files:
        print("No frame files found!")
        return
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(str(frame_files[0]))
    if first_frame is None:
        raise ValueError(f"Failed to read first frame: {frame_files[0]}")
    
    original_size = (first_frame.shape[1], first_frame.shape[0])  # (width, height)
    
    if resize:
        frame_size = resize
        print(f"Resizing frames from {original_size} to {frame_size}")
    else:
        frame_size = original_size
    
    # Create video writer
    writer = get_video_writer(output_path, fps, frame_size, codec)
    
    try:
        # Process frames
        for frame_file in tqdm(frame_files, desc="Processing frames"):
            frame = cv2.imread(str(frame_file))
            
            if frame is None:
                print(f"Warning: Failed to read frame {frame_file}")
                continue
            
            # Resize if needed
            if resize:
                frame = cv2.resize(frame, frame_size, interpolation=cv2.INTER_LANCZOS4)
            
            # Write frame
            writer.write(frame)
    
    finally:
        writer.release()
        print(f"Video saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert image frames to MP4 video")
    parser.add_argument("--input_dir", type=Path, required=True,
                       help="Directory containing frame files")
    parser.add_argument("--output_path", type=Path, required=True,
                       help="Output video file path")
    parser.add_argument("--fps", type=float, default=25.0,
                       help="Frames per second (default: 25.0)")
    parser.add_argument("--pattern", type=str, default="*.png",
                       help="File pattern to match frames (default: *.png)")
    parser.add_argument("--codec", type=str, default="mp4v",
                       choices=["mp4v", "avc1", "h264", "xvid"],
                       help="Video codec (default: mp4v)")
    parser.add_argument("--width", type=int, help="Resize width (optional)")
    parser.add_argument("--height", type=int, help="Resize height (optional)")
    parser.add_argument("--quality", type=int, default=95, choices=range(0, 101),
                       help="Video quality 0-100 (default: 95)")
    
    args = parser.parse_args()
    
    # Validate input directory
    if not args.input_dir.exists():
        print(f"Error: Input directory {args.input_dir} does not exist")
        sys.exit(1)
    
    if not args.input_dir.is_dir():
        print(f"Error: {args.input_dir} is not a directory")
        sys.exit(1)
    
    # Set resize dimensions if provided
    resize = None
    if args.width and args.height:
        resize = (args.width, args.height)
    elif args.width or args.height:
        print("Warning: Both width and height must be specified for resizing")
    
    try:
        frames_to_video(
            input_dir=args.input_dir,
            output_path=args.output_path,
            fps=args.fps,
            pattern=args.pattern,
            codec=args.codec,
            resize=resize,
            quality=args.quality
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

# Example usage:
# python3 scripts/frames_to_video.py --input_dir frames/ --output_path output.mp4 --fps 30
# python3 scripts/frames_to_video.py --input_dir frames/ --output_path output.mp4 --fps 25 --pattern "frame_*.png" --width 1920 --height 1080
# python3 scripts/frames_to_video.py --input_dir frames/ --output_path output.mp4 --fps 60 --codec h264 --quality 90 