import numpy as np
import moviepy
import json
from moviepy import ImageClip, ImageSequenceClip, TextClip, CompositeVideoClip, VideoClip, VideoFileClip, concatenate_videoclips
import matplotlib
import wandb
import imageio
import ffmpegio
import math
import pandas as pd
from tqdm import tqdm
import os
import warnings
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import av 

class Video:
    """
    This helper class extract's all the frames from a given video, and timestamps each
    individual frame
    """
    def __init__(
        self, 
        filepath_mp4, 
        desired_width=640, 
        desired_height=320, 
        keep_frames_ratio=0.25,
        metadata_external=None, 
        force_regenerate=False, 
        verbose=False
    ):
        # Store field variables
        self.filepath_mp4 = filepath_mp4
        self.desired_width = desired_width
        self.desired_height = desired_height
        self.keep_frames_ratio = keep_frames_ratio
        self.metadata_external = metadata_external
        self.force_regenerate = force_regenerate
        self.verbose = verbose
        # Perform simple computations and setup utility objects
        self.n_frames_original = self._get_num_frames_from_reader()
        self.reader = imageio.get_reader(filepath_mp4, 'ffmpeg')

        if self.verbose and metadata_external is not None:
            print(f"Considering {self.metadata_external['label']} video")

        # Internal metadata is within the file, external is what we've attached. Get the internal
        self.metadata_internal = self.reader.get_meta_data()
        
        # Get how long this video is
        self.video_length_s = self.metadata_internal.get("duration", None)
        # Try to get the pts data
        self.pts = self._get_presentation_timestamp(self.filepath_mp4)
        # If we have more original frames than pts data, we need to spread the pts data out over the frames (interpolate)
        self.pts = np.interp(np.arange(self.n_frames_original), np.linspace(0, self.n_frames_original, len(self.pts)), self.pts) if len(self.pts) < self.n_frames_original else self.pts
        # Try to get the fps
        self.fps = self.metadata_internal.get("fps", None)
        # If we didn't get either raise an exception
        if self.fps is None and self.pts is None:
            raise ValueError(f"Could not get pts or fps from {self.filepath_mp4}")
        self.flag_using_fps_estimate = True if self.pts is None else False
        if verbose: print(f"Using {'fps' if self.flag_using_fps_estimate else 'pts'} (not {'pts' if self.flag_using_fps_estimate else 'fps'}) to get timestamps")
        # If we're using pts, then the amount of pts data sets the upper limit for the number of frames in the original file that we can process
        if not self.flag_using_fps_estimate:
            self.n_frames_original_upper_limit = min(self.n_frames_original, len(self.pts))
        else:
            # Otherwise, the number of frames in the original file is the upper limit
            self.n_frames_original_upper_limit = self.n_frames_original
            
        # Report frame rate and video_length
        if verbose:
            print(f"Video length = {self.video_length_s:.2f} seconds")
            if self.pts is not None:
                print(f"len(pts)={len(self.pts)}, pts[0] = {self.pts[0]:.4f} seconds, pts[1] = {self.pts[1]:.4f} seconds, pts[2] = {self.pts[2]:.4f} seconds, ...")
            if self.fps is not None:
                print(f"FPS = {self.fps:.2f} frames per second")
            print(f"Expected number of frames = {self.video_length_s * self.fps:.2f} frames")

        # Save the original and desired spatiotemporal resolutions
        self.width_original = self.metadata_internal['size'][0]
        self.height_original = self.metadata_internal['size'][1]
        # Now downscaled/modified versions
        self.n_frames_downscaled = int(self.n_frames_original_upper_limit * keep_frames_ratio)
        self.width_downscaled = desired_width
        self.height_downscaled = desired_height
        # And report
        if verbose:
            print(f"Found {self.n_frames_original} frames -->(*keep_frames_ratio={keep_frames_ratio})--> {int(self.n_frames_original * keep_frames_ratio)} frames")
            print(f"Due to available data, the upper limit of usable frames is {self.n_frames_original_upper_limit} -->(*keep_frames_ratio={keep_frames_ratio})--> {self.n_frames_downscaled} frames")
            print(f"Resized spatially {self.width_original}x{self.height_original} --> {self.width_downscaled}x{self.height_downscaled} (as requested)")

        # Check if the numpy files already exist
        # TODO check for settings change
        filepath_numpy = f"{self.filepath_mp4}.npy"
        filepath_timestamps = f"{self.filepath_mp4}_timestamps.npy"
        # Save the filepaths that this object owns
        self.filepath_numpy = filepath_numpy
        self.filepath_timestamps = filepath_timestamps
        if (os.path.exists(filepath_numpy) and os.path.exists(filepath_timestamps)) and not force_regenerate:
            # Load the numpy files
            self.video = np.load(filepath_numpy, mmap_mode='r')
            self.timestamps = np.load(filepath_timestamps)
            if self.verbose:
                print(f"Loaded preprocessed {filepath_numpy} (shape={self.video.shape})")
                print(f"Loaded preprocessed {filepath_timestamps} (shape={self.timestamps.shape})")
            return

        # If we did not reload the files then we need to create them, so get rid of
        # an existing files
        #self.delete_npy_files()

        # Create a memory-mapped .npy file for the video
        self.video = np.lib.format.open_memmap(
            filepath_numpy,
            mode='w+',
            dtype=np.uint8,
            shape=(self.n_frames_downscaled, self.height_downscaled, self.width_downscaled, 3)  # RGB channels
        )
        # Create a memory-mapped .npy file for the timestamps
        # as measured in seconds
        self.timestamps = np.lib.format.open_memmap(
            filepath_timestamps,
            mode='w+',
            dtype=np.float64,
            shape=(self.n_frames_downscaled,)
        )

        # Read and save frame-by-frame the image data and the timestamp
        last_index_written = -1
        for frame_index_original, frame in enumerate(tqdm(self.reader, total=self.n_frames_original_upper_limit, desc=f"Processing {Path(filepath_mp4).name}", unit="frame", leave=False)):
            # We're going through the original frames, so we need to transform the frame index
            frame_index_downscaled = int(frame_index_original * self.keep_frames_ratio)
            # If it's the same as the last index written the skip it, or if it's beyond the downscaled range
            if frame_index_downscaled == last_index_written or frame_index_downscaled >= self.n_frames_downscaled:
                continue
            #print(f"this frame index: {frame_index_original} --> downscaled frame index: {frame_index_downscaled}, max frames: {self.n_frames_original} --> {self.n_frames_downscaled}")

            # And resize spatially
            resized = np.array(Image.fromarray(frame).resize((self.width_downscaled, self.height_downscaled), Image.LANCZOS))
            self.video[frame_index_downscaled] = resized

            # If we got the pts then use that, otherwise use the fps estimate
            # to determine the fps
            if self.flag_using_fps_estimate:
                # Get the timestamp in seconds
                warnings.warn("Using fps estimate to get timestamps because pts data could not be found, this is advised against and may be inaccurate")
                timestamp_s = frame_index_original / self.fps
            else:
                # Use pts
                timestamp_s = self.pts[frame_index_original]
            # Save the timestamp
            self.timestamps[frame_index_downscaled] = timestamp_s

            last_index_written = frame_index_downscaled

        # Close the memory-mapped files
        self.video.flush() # writes changes in memory to disk, does not invalidate the self.video object
        self.timestamps.flush()

        # Close the reader
        self.reader.close()
        # Report the save of the video as a numpy file
        if self.verbose:
            print(f"Created and saved {self.filepath_mp4}.npy (shape={self.video.shape})")
            print(f"Created and saved {self.filepath_mp4}_timestamps.npy (shape={self.timestamps.shape})")

    def _get_num_frames_from_reader(self):
        """
        Get the number of frames from the video reader
        """
        # Get a handle to the video file and compute the number of frames
        reader = imageio.get_reader(self.filepath_mp4, 'ffmpeg')
        n_frames = sum(1 for _ in reader)
        reader.close()
        return n_frames

    def _get_presentation_timestamp(self, filepath):
        try:
            # Try using ffmpegio first
            pts = ffmpegio.probe.frames(filepath, entries=["pts", "pts_time", "dts", "dts_time"])
            if not pts or pts[0] == {} or "pts_time" not in pts[0]:
                raise ValueError("ffmpegio returned empty or invalid pts data")

            return np.array([frame["pts_time"] for frame in pts if "pts_time" in frame], dtype=np.float64)

        except Exception as e:
            if self.verbose:
                print(f"ffmpegio failed with: {e}. Falling back to av...")

            # Use PyAV as fallback
            container = av.open(filepath)
            pts_list = []

            for frame in container.decode(video=0):
                if frame.pts is not None and frame.time is not None:
                    pts_list.append(frame.time)  # time is in seconds
            container.close()

            if not pts_list:
                raise ValueError(f"Could not extract PTS from {filepath} using av either")

            return np.array(pts_list, dtype=np.float64)

    def delete_npy_files(self):
        """
        Delete the numpy files associated with this video
        """
        if os.path.exists(self.filepath_numpy):
            os.remove(self.filepath_numpy)
            print(f"Deleted existing {self.filepath_numpy}")
        if os.path.exists(self.filepath_timestamps):
            os.remove(self.filepath_timestamps)
            print(f"Deleted existing {self.filepath_timestamps}")

    def get_frame_at(self, desired_timestamp_s):
        """
        Given a timestamp, return the frame at that timestamp
        """

        # Find the index of the closest timestamp that is less than or equal to the given timestamp
        closest_index = np.searchsorted(self.timestamps, desired_timestamp_s, side='right') - 1
        # Get the frame at that index
        frame = self.video[closest_index]

        if self.verbose:
            print(f"Finding frame in label {self.metadata_external['label']}, with framerate {self.fps} fps")
            print(f"Desired timestamp {desired_timestamp_s} seconds is closest to {self.timestamps[closest_index]:.2f} seconds (frame index={closest_index}/{len(self.timestamps)} ~ {closest_index / len(self.timestamps) * 100:.2f}% through the file)")
            #print(f"Video timestamps: {self.timestamps}")

        return frame
    
    # It's gotta be picklable to be used with dataloaders
    def __getstate__(self):
        # Get the state of the object
        state = self.__dict__.copy()
        # Remove the reader object from the state
        del state['reader']
        return state
    def __setstate__(self, state):
        # Set the state of the object
        self.__dict__.update(state)
        # Recreate the reader object
        self.reader = imageio.get_reader(self.filepath_mp4, 'ffmpeg')
