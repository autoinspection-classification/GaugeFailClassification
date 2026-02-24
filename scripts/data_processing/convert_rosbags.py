#!/usr/bin/env python3

"""
convert_rosbags.py
Convert multiple ROS1 bag files to MP4 videos and stitch them together.
No ROS installation required.
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import sys
import os
from tqdm import tqdm
import warnings
import signal
import time

# Suppress OpenCV warnings and errors
os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = pow(2, 40).__str__()
cv2.setUseOptimized(True)

# Suppress OpenCV error messages
def suppress_opencv_errors():
    """Suppress OpenCV error messages"""
    import logging
    logging.getLogger('cv2').setLevel(logging.ERROR)

suppress_opencv_errors()

try:
    from rosbags.rosbag1 import Reader
except ImportError:
    print("This script requires the 'rosbags' package (>=0.9.0). Install it with 'pip install rosbags opencv-python'.")
    sys.exit(1)


def find_image_data_in_bytes(rawdata, timeout=1.0):
    """Try to find image data within the serialized message with improved error handling"""
    if not rawdata or len(rawdata) == 0:
        return None
    
    data = np.frombuffer(rawdata, dtype=np.uint8)
    
    # Validate data size
    if len(data) < 100:  # Too small to be a valid image
        return None
    
    # Set a timeout for this function
    start_time = time.time()
    
    # Method 1: Quick check for JPEG/PNG headers with limited search
    jpeg_start = b'\xff\xd8\xff'  # JPEG start marker
    png_start = b'\x89PNG\r\n\x1a\n'  # PNG start marker
    
    # Search for JPEG with limited range to avoid slow processing
    search_limit = min(100000, len(data))  # Limit search to first 100KB
    for i in range(0, search_limit - 3, 100):  # Step by 100 for speed
        # Check timeout
        if time.time() - start_time > timeout:
            return None
            
        if bytes(data[i:i+3]) == jpeg_start:
            # Try to find JPEG end marker within reasonable range
            end_search_limit = min(i + 500000, len(data) - 2)  # Max 500KB search
            for j in range(i + 3, end_search_limit, 100):  # Step by 100 for speed
                # Check timeout
                if time.time() - start_time > timeout:
                    return None
                    
                if bytes(data[j:j+2]) == b'\xff\xd9':  # JPEG end marker
                    jpeg_data = data[i:j+2]
                    if len(jpeg_data) > 1000:  # Ensure minimum size
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                img = cv2.imdecode(jpeg_data, cv2.IMREAD_COLOR)
                                if img is not None and img.size > 0 and img.shape[0] > 50 and img.shape[1] > 50:
                                    return img
                        except Exception:
                            continue
                    break  # Found end marker, try next start marker
    
    # Search for PNG with limited range
    for i in range(0, search_limit - 8, 100):  # Step by 100 for speed
        # Check timeout
        if time.time() - start_time > timeout:
            return None
            
        if bytes(data[i:i+8]) == png_start:
            png_data = data[i:]
            if len(png_data) > 1000:  # Ensure minimum size
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        img = cv2.imdecode(png_data, cv2.IMREAD_COLOR)
                        if img is not None and img.size > 0 and img.shape[0] > 50 and img.shape[1] > 50:
                            return img
                except Exception:
                    continue
    
    # Method 2: Quick try with first 200KB of data
    if len(data) > 2000:
        # Check timeout
        if time.time() - start_time > timeout:
            return None
            
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Try first 200KB
                test_data = data[:200000]
                img = cv2.imdecode(test_data, cv2.IMREAD_COLOR)
                if img is not None and img.size > 0 and img.shape[0] > 50 and img.shape[1] > 50:
                    return img
        except Exception:
            pass
    
    # Method 3: Try with different offsets but limited search
    if len(data) > 100000:
        for offset in [0, 1000, 5000, 10000, 20000]:  # Fewer, larger steps
            # Check timeout
            if time.time() - start_time > timeout:
                return None
                
            if offset + 100000 < len(data):
                test_data = data[offset:offset+100000]
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        img = cv2.imdecode(test_data, cv2.IMREAD_COLOR)
                        if img is not None and img.size > 0 and img.shape[0] > 50 and img.shape[1] > 50:
                            return img
                except Exception:
                    continue
    
    return None


def extract_compressed_image(rawdata, msgtype):
    """Extract image data from CompressedImage messages"""
    try:
        # For CompressedImage messages, we need to parse the message structure properly
        if 'CompressedImage' in msgtype:
            data = np.frombuffer(rawdata, dtype=np.uint8)
            
            # Look for JPEG data directly in the message
            jpeg_start = b'\xff\xd8\xff'
            jpeg_end = b'\xff\xd9'
            
            # Search for JPEG start marker
            for i in range(len(data) - 3):
                if bytes(data[i:i+3]) == jpeg_start:
                    # Found JPEG start, now look for end marker
                    for j in range(i + 3, len(data) - 1):
                        if bytes(data[j:j+2]) == jpeg_end:
                            # Found complete JPEG
                            jpeg_data = data[i:j+2]
                            if len(jpeg_data) > 1000:  # Ensure it's a reasonable size
                                try:
                                    with warnings.catch_warnings():
                                        warnings.simplefilter("ignore")
                                        img = cv2.imdecode(jpeg_data, cv2.IMREAD_COLOR)
                                        if img is not None and img.size > 0 and img.shape[0] > 50 and img.shape[1] > 50:
                                            return img
                                except Exception:
                                    continue
                            break  # Found end marker, try next start marker
                    break  # Found start marker, try next one
        
        # For regular Image messages or if CompressedImage extraction failed
        return find_image_data_in_bytes(rawdata)
    except Exception:
        return None


def print_bag_topics(bag_path):
    """
    Print all topics and their types in a ROS bag file.
    """
    try:
        with Reader(bag_path) as reader:
            print(f"\nTopics in {bag_path.name}:")
            for c in reader.connections:
                print(f"  Topic: {c.topic}, Type: {c.msgtype}")
    except Exception as e:
        print(f"Error reading {bag_path}: {e}")


def convert_bag_to_video(bag_path, topic, output_path, fps=25.0, timeout=1.0, max_frames=0):
    """
    Convert a single ROS bag file to MP4 video.
    
    Args:
        bag_path (Path): Path to the .bag file
        topic (str): Image topic to extract
        output_path (Path): Output MP4 video file path
        fps (float): Frames per second for output video
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Open the bag file
        with Reader(bag_path) as reader:
            # Find the connection for the desired topic
            if topic:
                connections = [c for c in reader.connections if c.topic == topic]
            else:
                # Priority order: DetectImage first, then CompressedImage
                connections = [c for c in reader.connections if 'DetectImage' in c.msgtype]
                if not connections:
                    connections = [c for c in reader.connections if 'CompressedImage' in c.msgtype]
            
            if not connections:
                if topic:
                    print(f"Topic '{topic}' not found in bag {bag_path.name}.")
                    print(f"Available topics in {bag_path.name}:")
                    for c in reader.connections:
                        print(f"  - {c.topic} ({c.msgtype})")
                    print(f"\nPlease rerun the script with --topic <topic_name> using one of the topics above.")
                else:
                    print(f"No DetectImage or CompressedImage topics found in bag {bag_path.name}.")
                return False
            
            connection = connections[0]
            print(f"Using topic: {connection.topic} ({connection.msgtype})")

            # Get the first valid image to determine frame size
            frame = None
            message_count = 0
            for _, _, rawdata in reader.messages(connections=[connection]):
                message_count += 1
                frame = extract_compressed_image(rawdata, connection.msgtype)
                if frame is not None:
                    break
                if message_count > 10:  # Only try first 10 messages to avoid long delays
                    break
            if frame is None:
                print(f"No valid images found on topic '{connection.topic}' in {bag_path.name} (tried {message_count} messages).")
                # Print some debug info
                if message_count > 0:
                    print(f"  Message type: {connection.msgtype}")
                    print(f"  First message size: {len(rawdata)} bytes")
                return False
            height, width = frame.shape[:2]
            print(f"Image size: {width}x{height}")

            # Set up the video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # type: ignore
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

            # Write all frames with error handling
            count = 0
            failed_frames = 0
            
            # Process messages with progress bar
            with tqdm(desc=f"Converting {bag_path.name}", leave=False) as pbar:
                for _, _, rawdata in reader.messages(connections=[connection]):
                    try:
                        frame = extract_compressed_image(rawdata, connection.msgtype)
                        if frame is not None and frame.shape[:2] == (height, width):
                            out.write(frame)
                            count += 1
                        else:
                            failed_frames += 1
                    except Exception as e:
                        failed_frames += 1
                        # Don't print every error to avoid spam
                    
                    pbar.update(1)
                    if count % 100 == 0 and count > 0:  # Update progress every 100 frames
                        pbar.set_postfix({'frames': count, 'failed': failed_frames})
                    
                    # Stop if we've reached the maximum frames
                    if max_frames > 0 and count >= max_frames:
                        break
            
            out.release()
            
            if count == 0:
                print(f"Warning: No valid frames extracted from {bag_path.name}")
                return False
            
            print(f"Wrote {count} frames to {output_path} (skipped {failed_frames} corrupted frames)")
            return True  # Return True if we got at least one frame
            
    except Exception as e:
        print(f"Error processing {bag_path}: {e}")
        return False


def stitch_videos(video_paths, output_path, fps=25.0):
    """
    Stitch multiple MP4 videos together into a single video.
    
    Args:
        video_paths (list): List of paths to MP4 files to stitch
        output_path (Path): Output path for stitched video
        fps (float): Frames per second for output video
        
    Returns:
        bool: True if successful, False otherwise
    """
    if not video_paths:
        print("No video files to stitch.")
        return False
    
    # Validate all videos have the same dimensions and get info
    print(f"\nValidating {len(video_paths)} videos for stitching...")
    video_info = []
    first_width, first_height = None, None
    
    for i, video_path in enumerate(video_paths):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            continue
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        duration = frame_count / video_fps if video_fps > 0 else 0
        
        cap.release()
        
        if first_width is None:
            first_width, first_height = width, height
        elif width != first_width or height != first_height:
            print(f"WARNING: Video {video_path.name} has different dimensions ({width}x{height}) vs expected ({first_width}x{first_height})")
        
        video_info.append({
            'path': video_path,
            'width': width,
            'height': height,
            'frame_count': frame_count,
            'fps': video_fps,
            'duration': duration
        })
        
        print(f"  Video {i+1}: {video_path.name} - {frame_count} frames, {video_fps:.1f} fps, {duration:.1f}s")
    
    if not video_info:
        print("No valid videos to stitch.")
        return False
    
    # Set up the video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # type: ignore
    if first_width is None or first_height is None:
        print("ERROR: Could not determine video dimensions")
        return False
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (first_width, first_height))
    
    total_frames = 0
    for i, info in enumerate(video_info):
        video_path = info['path']
        print(f"\nStitching video {i+1}/{len(video_info)}: {video_path.name}")
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            continue
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            total_frames += 1
            frame_count += 1
        
        cap.release()
        print(f"  Added {frame_count} frames from {video_path.name}")
    
    out.release()
    print(f"\nStitched {len(video_info)} videos with {total_frames} total frames to {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Convert multiple ROS1 bags to MP4 videos and stitch them together.")
    parser.add_argument("--bags_dir", required=True, help="Directory containing .bag files")
    parser.add_argument("--topic", help="Image topic to extract (e.g. /camera/image_raw). If not specified, will use DetectImage topic first, then CompressedImage.")
    parser.add_argument("--output_dir", default="videos", help="Output directory for videos")
    parser.add_argument("--fps", type=float, default=25.0, help="Frames per second for output videos")
    parser.add_argument("--no-stitch", action="store_true", help="Do not stitch all videos together into a single output (default: stitch all videos)")
    parser.add_argument("--output_filename", default="stitched_video.mp4", help="Output filename for stitched video")
    parser.add_argument("--list_topics", action="store_true", help="List all topics in each bag file before conversion")
    parser.add_argument("--timeout", type=float, default=1.0, help="Timeout in seconds for processing each message")
    parser.add_argument("--max_frames", type=int, default=0, help="Maximum number of frames to extract per bag (0 = all frames)")
    parser.add_argument("--order_by_filename", action="store_true", help="Sort bags by filename instead of creation time (default: sort by creation time)")
    args = parser.parse_args()

    # Validate output filename has valid video extension
    valid_video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    output_filename = Path(args.output_filename)
    
    if not any(output_filename.suffix.lower() == ext.lower() for ext in valid_video_extensions):
        print(f"ERROR: Output filename '{args.output_filename}' must end with a valid video extension.")
        print(f"Valid extensions: {', '.join(valid_video_extensions)}")
        print(f"Example: --output_filename my_video.mp4")
        return

    bags_dir = Path(args.bags_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    if not bags_dir.exists():
        print(f"Bags directory {bags_dir} does not exist.")
        return
    
    # Find all .bag files and sort them by creation time (chronological order)
    bag_files = list(bags_dir.glob("*.bag"))
    if not bag_files:
        print(f"No .bag files found in {bags_dir}")
        return
    
    # Sort bags by creation time (default) or filename
    if args.order_by_filename:
        bag_files.sort(key=lambda x: x.name)
        print(f"Found {len(bag_files)} bag files (sorted by filename):")
        for i, bag_file in enumerate(bag_files, 1):
            print(f"  {i}. {bag_file.name}")
    else:
        # Try to sort by timestamp in filename first, fallback to creation time
        def extract_timestamp(filename):
            # Look for timestamp pattern like 2025-07-09-14-43-49
            import re
            match = re.search(r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})', filename)
            if match:
                return match.group(1)
            return filename  # fallback to filename if no timestamp found
        
        try:
            bag_files.sort(key=lambda x: extract_timestamp(x.name))
            print(f"Found {len(bag_files)} bag files (sorted by timestamp in filename):")
            for i, bag_file in enumerate(bag_files, 1):
                timestamp = extract_timestamp(bag_file.name)
                print(f"  {i}. {bag_file.name} (timestamp: {timestamp})")
        except Exception as e:
            print(f"Warning: Could not sort by timestamp, using creation time: {e}")
            bag_files.sort(key=lambda x: x.stat().st_ctime)
            print(f"Found {len(bag_files)} bag files (sorted chronologically by creation time):")
            for i, bag_file in enumerate(bag_files, 1):
                ctime = time.ctime(bag_file.stat().st_ctime)
                print(f"  {i}. {bag_file.name} (created: {ctime})")
    
    # Print topics in each bag (only if --list-topics is specified)
    if args.list_topics:
        for bag_file in bag_files:
            print_bag_topics(bag_file)
        print("\n--- End of topic listing. If you see your desired image topic above, rerun this script with --topic <topic_name> ---\n")
    
    # Convert each bag to video
    video_paths = []
    temp_dir = None
    bags_with_suitable_topics = 0
    
    # If stitching is enabled, create a temporary directory for individual videos
    if not args.no_stitch:
        import tempfile
        temp_dir = Path(tempfile.mkdtemp(prefix="rosbag_temp_"))
        print(f"Using temporary directory for individual videos: {temp_dir}")
    
    for bag_file in tqdm(bag_files, desc="Converting bags to videos"):
        video_name = f"{bag_file.stem}.mp4"
        # Use temp directory if stitching, otherwise use output directory
        video_path = (temp_dir if temp_dir else output_dir) / video_name
        
        success = convert_bag_to_video(bag_file, args.topic, video_path, args.fps, args.timeout, args.max_frames)
        if success:
            video_paths.append(video_path)
            bags_with_suitable_topics += 1
    
    print(f"Successfully converted {len(video_paths)} videos")
    
    # Sort video_paths to match the original bag file order
    # Create a mapping from bag file to video path
    bag_to_video = {}
    for bag_file in bag_files:
        video_name = f"{bag_file.stem}.mp4"
        video_path = (temp_dir if temp_dir else output_dir) / video_name
        if video_path.exists():
            bag_to_video[bag_file] = video_path
    
    # Reorder video_paths to match the sorted bag_files order
    video_paths = [bag_to_video[bag_file] for bag_file in bag_files if bag_file in bag_to_video]
    
    # If no bags had suitable topics, show topic lists from first few bags
    if bags_with_suitable_topics == 0 and not args.topic:
        print(f"\nNo DetectImage or CompressedImage topics found in any bag files.")
        print(f"Showing available topics from first few bags:")
        for i, bag_file in enumerate(bag_files[:3]):  # Show first 3 bags
            try:
                with Reader(bag_file) as reader:
                    print(f"\nTopics in {bag_file.name}:")
                    for c in reader.connections:
                        print(f"  - {c.topic} ({c.msgtype})")
            except Exception as e:
                print(f"Error reading {bag_file}: {e}")
        print(f"\nUse --list-topics to see all topics, or specify a topic with --topic <topic_name>.")
    
    # Stitch videos by default unless --no-stitch is specified
    if not args.no_stitch and video_paths:
        stitch_output = output_dir / args.output_filename
        success = stitch_videos(video_paths, stitch_output, args.fps)
        if success:
            print(f"Stitched video saved to: {stitch_output}")
            print(f"You can now use this for training:")
            print(f"python scripts/main_train_test.py --video_path {stitch_output}")
        
        # Clean up temporary individual videos
        if temp_dir and temp_dir.exists():
            import shutil
            shutil.rmtree(temp_dir)
            print(f"Cleaned up temporary directory: {temp_dir}")
    
    # Print summary
    print(f"\nConversion complete!")
    if args.no_stitch:
        print(f"Individual videos saved to: {output_dir}")
    else:
        print(f"Stitched video saved to: {output_dir / args.output_filename}")
    print(f"\nNext steps:")
    if not args.no_stitch:
        print(f"1. Train model: python scripts/main_train_test.py --video_path {output_dir}/{args.output_filename}")
        print(f"2. Generate inference: python scripts/generate_inference_results.py --model_checkpoint model.ckpt --video_path {output_dir}/{args.output_filename}")
        print(f"3. Run analysis: python scripts/conformal_prediction.py --data_dir inference_results")
    else:
        print(f"1. Train model: python scripts/main_train_test.py --video_path <individual_video.mp4>")
        print(f"2. Generate inference: python scripts/generate_inference_results.py --model_checkpoint model.ckpt --video_path <individual_video.mp4>")
        print(f"3. Run analysis: python scripts/conformal_prediction.py --data_dir inference_results")


if __name__ == "__main__":
    main()
