#!/usr/bin/env python3

"""
debug_bags.py
Debug script to examine ROS bag contents and message structure.
"""

import argparse
from pathlib import Path
import sys

try:
    from rosbags.rosbag1 import Reader
except ImportError:
    print("This script requires the 'rosbags' package. Install it with 'pip install rosbags'.")
    sys.exit(1)


def examine_bag(bag_path, max_messages=5):
    """Examine a single bag file and show its contents"""
    print(f"\n=== Examining {bag_path.name} ===")
    
    try:
        with Reader(bag_path) as reader:
            print(f"Connections: {len(reader.connections)}")
            
            for i, connection in enumerate(reader.connections):
                print(f"  {i+1}. Topic: {connection.topic}")
                print(f"     Type: {connection.msgtype}")
                print(f"     Message count: {connection.msgcount}")
                
                # Examine first few messages
                message_count = 0
                for _, _, rawdata in reader.messages(connections=[connection]):
                    message_count += 1
                    print(f"     Message {message_count}: {len(rawdata)} bytes")
                    
                    # Show first 100 bytes as hex
                    if len(rawdata) > 0:
                        hex_data = rawdata[:100].hex()
                        print(f"     First 100 bytes: {hex_data}")
                    
                    if message_count >= max_messages:
                        break
                print()
                
    except Exception as e:
        print(f"Error reading {bag_path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Debug ROS bag contents")
    parser.add_argument("bags_dir", help="Directory containing .bag files")
    parser.add_argument("--max-messages", type=int, default=3, help="Maximum messages to examine per topic")
    args = parser.parse_args()

    bags_dir = Path(args.bags_dir)
    if not bags_dir.exists():
        print(f"Bags directory {bags_dir} does not exist.")
        return
    
    bag_files = list(bags_dir.glob("*.bag"))
    if not bag_files:
        print(f"No .bag files found in {bags_dir}")
        return
    
    print(f"Found {len(bag_files)} bag files")
    
    # Examine first few bags
    for bag_file in bag_files[:3]:  # Only examine first 3 bags
        examine_bag(bag_file, args.max_messages)


if __name__ == "__main__":
    main() 