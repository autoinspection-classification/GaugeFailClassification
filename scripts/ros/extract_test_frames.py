#!/usr/bin/env python3
"""
Extract two frames from the end of a success calibration video for testing.
"""

import cv2
import os
from pathlib import Path

def extract_frames_from_video(video_path, output_dir, num_frames=2):
    """
    Extract the last N frames from a video and save them as PNG files.
    
    Args:
        video_path (str): Path to the video file
        output_dir (str): Directory to save the extracted frames
        num_frames (int): Number of frames to extract from the end
    """
    # Open the video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Video: {Path(video_path).name}")
    print(f"Total frames: {total_frames}")
    print(f"FPS: {fps:.2f}")
    print(f"Duration: {duration:.2f} seconds")
    
    # Calculate frame indices to extract (from the middle of the video)
    frame_indices = []
    middle_frame = total_frames // 2
    for i in range(num_frames):
        frame_idx = middle_frame + (i * 10)  # Take frames 10 apart from middle
        if frame_idx < total_frames:
            frame_indices.append(frame_idx)
    
    print(f"Extracting frames: {frame_indices}")
    
    extracted_frames = []
    
    # Extract the specified frames
    for i, frame_idx in enumerate(frame_indices):
        # Set position to the specific frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        
        # Read the frame
        ret, frame = cap.read()
        
        if ret:
            # Save the frame
            output_filename = f"test_frame_{i+1}.png"
            output_path = os.path.join(output_dir, output_filename)
            
            cv2.imwrite(output_path, frame)
            print(f"Saved frame {frame_idx} to {output_filename}")
            
            extracted_frames.append(output_path)
        else:
            print(f"Error reading frame {frame_idx}")
    
    # Release the video capture
    cap.release()
    
    return extracted_frames

def main():
    # Path to a success calibration video
    video_path = "src/data/video_categories/success/success_calibration/success9_samsung.mp4"
    
    # Output directory (where fail_server expects PNG files)
    output_dir = "robot_commands"
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    print("Extracting test frames for fail_server testing...")
    print(f"Video: {video_path}")
    print(f"Output: {output_dir}")
    print("-" * 50)
    
    # Extract 2 frames from the end of the video
    extracted_frames = extract_frames_from_video(video_path, output_dir, num_frames=2)
    
    if extracted_frames:
        print("\n" + "=" * 50)
        print("SUCCESS: Extracted test frames!")
        print(f"Files created in {output_dir}:")
        for frame_path in extracted_frames:
            print(f"  - {os.path.basename(frame_path)}")
        print("\nYou can now test the fail_server script with these frames.")
        print("The script will look for PNG files in the robot_commands directory.")
    else:
        print("Failed to extract frames.")

if __name__ == "__main__":
    main() 