"""
Video timestamp labels for training data (OPTIONAL).

This file is only needed if you want to trim a trajectory to a specific segment (e.g., start at 10s, end at 45s).
If no entry is provided for a trajectory, the full video/trajectory will be used.

To customize for your project:
1. Replace the keys with your video file names or identifiers
2. Update the timestamp values to match your video segments
3. Use "end" to indicate the end of the video

Example format:
DATA_START_END_TIMES_S = {
    "video_001.mp4": [10, 45],      # Start at 10s, end at 45s
    "video_002.mp4": [5, "end"],    # Start at 5s, end at video end
    "video_003.mp4": [0, 30],       # Start at beginning, end at 30s
}
"""

# Generic template - replace with your actual video labels
DATA_START_END_TIMES_S = {
    # Example video segments - replace with your actual data
    # "example_video_001.mp4": [10, 45],
    # "example_video_002.mp4": [5, "end"],
    # "example_video_003.mp4": [0, 30],
}