import cv2
import os
from pathlib import Path

def debug_video_info(video_path):
    """Debug video file properties to identify potential issues."""
    print(f"Checking video: {video_path}")
    
    if not os.path.exists(video_path):
        print(f"ERROR: Video file does not exist: {video_path}")
        return
    
    # Get file size
    file_size = os.path.getsize(video_path) / (1024 * 1024)  # MB
    print(f"File size: {file_size:.2f} MB")
    
    # Open video with OpenCV
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("ERROR: Could not open video file")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    print(f"FPS: {fps}")
    print(f"Frame count: {frame_count}")
    print(f"Resolution: {width}x{height}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Estimated memory per frame: {width * height * 3 / (1024*1024):.2f} MB")
    print(f"Total estimated memory: {frame_count * width * height * 3 / (1024*1024):.2f} MB")
    
    # Check if frame count seems reasonable
    if frame_count > 10000:
        print(f"WARNING: Very high frame count ({frame_count}). This might cause memory issues.")
    
    cap.release()

if __name__ == "__main__":
    # Debug your specific video
    video_dir = "/home/michelle-ho/Documents/GaugeFailDetect/src/data/trajectories_by_category/test/"
    
    # Find video files in the directory
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(Path(video_dir).glob(f'*{ext}'))
        video_files.extend(Path(video_dir).glob(f'*{ext.upper()}'))
    
    if video_files:
        for video_file in video_files:
            debug_video_info(str(video_file))
            print("-" * 50)
    else:
        print(f"No video files found in {video_dir}")
        # Also try looking recursively
        print("Searching recursively...")
        for ext in video_extensions:
            video_files.extend(Path(video_dir).rglob(f'*{ext}'))
            video_files.extend(Path(video_dir).rglob(f'*{ext.upper()}'))
        
        if video_files:
            for video_file in video_files:
                debug_video_info(str(video_file))
                print("-" * 50)