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
import torch
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor, as_completed

# NOTE: labels.py is OPTIONAL. If no entry is found for a run, the full trajectory is used.
from src.data.complex_datasets.labels import DATA_START_END_TIMES_S
from src.data.complex_datasets.video import Video
import src.utils.config as config
import src.utils.data as data

# Suppress MoviePy warnings about failed frame reads
warnings.filterwarnings("ignore", category=UserWarning, module="moviepy")

class Trajectory:
    """
    Represents all the data associated with one run (folder) in the dataset.

    Each run/trajectory folder is expected to contain:
        - annotations.json: metadata and category labels for the run
        - feature_report.json: additional metadata/features
        - episode.parquet: time series data (states, actions, timestamps)
        - One or more .mp4 video files (named according to FEED_IMAGE_LABELS_TO_USE)

    This class synchronizes video frames with state/action data using timestamps from the parquet file.
    Optionally, you can trim the trajectory using start/end times in labels.py (see DATA_START_END_TIMES_S).
    If no entry is found for a run in labels.py, the full trajectory is used.
    """

    def __init__(
        self, 
        filepath_run, 
        temporal_downscale=0.2,
        desired_widths=640,
        desired_heights=320, 
        verbose=False, 
        force_regenerate=False,
        parallelize_video_loading=False,
    ):
        """
        Args:
            filepath_run (str): Path to the run/trajectory folder.
            temporal_downscale (float): Fraction of frames to keep (e.g., 0.25 keeps 1/4 of frames).
            desired_widths (int): Width to resize video frames to.
            desired_heights (int): Height to resize video frames to.
            verbose (bool): Print detailed info during loading.
            force_regenerate (bool): Force regeneration of cached video/metadata files.
            parallelize_video_loading (bool): Load videos in parallel for speed.
        Raises:
            FileNotFoundError: If required files are missing in the run folder.
        """
        self.filepath_run = filepath_run
        self.verbose = verbose
        self.temporal_downscale = temporal_downscale
        self.desired_widths = desired_widths
        self.desired_heights = desired_heights
        self.force_regenerate = force_regenerate
        self.parallelize_video_loading = parallelize_video_loading
        
        # Check for required files and load them
        self.filepath_annotations = f"{self.filepath_run}/annotations.json"
        self.filepath_feature_report = f"{self.filepath_run}/feature_report.json"
        self.filepath_parquet = f"{self.filepath_run}/episode.parquet"
        for f in [self.filepath_annotations, self.filepath_feature_report, self.filepath_parquet]:
            if not os.path.exists(f):
                raise FileNotFoundError(f"Required file not found in run folder: {f}\n\nEach run folder must contain: annotations.json, feature_report.json, episode.parquet, and the relevant .mp4 video files.")
        self.annotations = json.load(open(self.filepath_annotations, "r"))
        self.feature_report = json.load(open(self.filepath_feature_report, "r"))
        self.df_parquet = pd.read_parquet(self.filepath_parquet, engine='pyarrow')
        
        # Check that the timestamps column is equally spaced
        timestamps = self.df_parquet["timestamp"].values
        # Timestamps are at 100Hz, or units of 10 microseconds
        timestamps = timestamps.astype(np.float64) * 1e-9
        timestamps = timestamps[::math.floor(1 / self.temporal_downscale)]

        # Optionally trim the trajectory using labels.py (DATA_START_END_TIMES_S)
        # NOTE: If no entry is found for this run in DATA_START_END_TIMES_S, the full trajectory is used.
        self.run_id = Path(filepath_run).resolve().name
        if self.run_id in list(DATA_START_END_TIMES_S.keys()):
            start_time_s, end_time_s = DATA_START_END_TIMES_S[self.run_id]
            if start_time_s == "start":
                start_time_s = 0
            if end_time_s == "end":
                end_time_s = timestamps[-1]
            data_used = (end_time_s - start_time_s) / (timestamps[-1] - timestamps[0])
            if self.verbose:
                print(f"Using {data_used:.2%} of the data for this run ({self.run_id}) due to start/end time labels")
            timestamps = timestamps[(timestamps >= start_time_s) & (timestamps <= end_time_s)]

        # Check that the delta is the same for all timestamps
        timestamp_delta = np.diff(timestamps)
        if not np.allclose(timestamp_delta, timestamp_delta[0], atol=1e-6):
            raise ValueError("Timestamps are not equally spaced")
        self.num_timesteps = len(timestamps)
        self.timestamp_delta_s = timestamp_delta[0]
        if self.verbose:
            print(f"Num. timesteps in this trajectory (at this keep rate): {self.num_timesteps}")
            print(f"Timestamp delta: {self.timestamp_delta_s:.4f} seconds")
        
        # What are the videos that we want?
        video_labels = config.FEED_IMAGE_LABELS_TO_USE

        # Inner helper for concurrent futures
        def load_video(label):
            return Video(
                f"{self.filepath_run}/{label}.mp4",
                metadata_external={"label": label},
                verbose=self.verbose,
                force_regenerate=self.force_regenerate,
                keep_frames_ratio=self.temporal_downscale,
                desired_width=self.desired_widths,
                desired_height=self.desired_heights,
            )
        
        # Use concurrent futures to load the videos in parallel
        max_workers = len(video_labels) if self.parallelize_video_loading else 1
        if self.verbose and self.parallelize_video_loading:
            print(f"Loading videos in parallel with {max_workers} workers")
        def shorten_path(path):
            X = 80
            if len(path) > X:
                return f"{path[:X//2]}...{path[-X//2:]}"
            return path
        pbar = tqdm(total=len(video_labels), desc=f"Loading video data at {shorten_path(self.filepath_run)}", unit="feed")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(load_video, label): label for label in video_labels}
            self.videos = []
            for future in as_completed(futures):
                self.videos.append(future.result())
                pbar.update(1)

    @staticmethod
    def add_text_to_frame(frame, text, location):
        font_size = 30 * (config.FEED_IMAGE_HEIGHT / 320)
        pil_img = Image.fromarray(frame)
        draw = ImageDraw.Draw(pil_img)
        font = ImageFont.load_default()
        # Add text to the specified location of the image
        draw.text(location, text, font=font, fill="white")
        # Convert back to numpy array
        return np.array(pil_img)

    @staticmethod
    def add_obs_act_to_frame(frame, observation_text, action_text):
        """
        Add the observation and action text to the given frame.
        """
        frame = Trajectory.add_text_to_frame(frame, observation_text, (10, 10))
        frame = Trajectory.add_text_to_frame(frame, action_text, (10, 30))
        return frame
    
    @staticmethod
    def render_general(
        filepath_out, 
        timestamp_delta_s,
        images_by_key_list, 
        observation_list,
        action_list, 
        write_dict={},
        overwrite=True, 
        verbose=False
    ):
        
        # print(images_by_key_list)
        # print(images_by_key_list[0])
        # print(images_by_key_list[0][images_by_key_list[0].keys()[0]])

        # Check output file
        if os.path.exists(filepath_out):
            if overwrite:
                if verbose:
                    print(f"Output file {filepath_out} exists, overwriting")
                os.remove(filepath_out)
            else:
                if verbose:
                    print(f"Output file {filepath_out} exists, not overwriting")
                return

        # Assemble video frames
        frame_clip_list = []

        num_frames = len(images_by_key_list)
        for i in tqdm(range(num_frames), desc="Generating frames for render"):
            images = images_by_key_list[i]
            obs = observation_list[i]
            act = action_list[i]

            # print(images)
            # keys = list(images.keys())
            # print(images[keys[0]])
            # break

            # Add labels to images
            for label, img in images.items():
                images[label] = Trajectory.add_text_to_frame(img, label, (10, img.shape[0] - 20))

            # Arrange images in a 2-row grid
            num_per_row = len(config.FEED_IMAGE_LABELS_TO_USE) // 2
            row1_imgs = [images[label] for label in config.FEED_IMAGE_LABELS_TO_USE[:num_per_row]]
            row2_imgs = [images[label] for label in config.FEED_IMAGE_LABELS_TO_USE[num_per_row:]]

            grid_img = np.concatenate([
                np.concatenate(row1_imgs, axis=1),
                np.concatenate(row2_imgs, axis=1)
            ], axis=0)

            # Format observation/action text
            format_fn = lambda x: f"+{x:.2f}" if x >= 0 else f"{x:.2f}"
            observation_text = f"observation: {', '.join(map(format_fn, obs))}"
            action_text = f"action: {', '.join(map(format_fn, act))}"

            frame_with_text = Trajectory.add_obs_act_to_frame(grid_img, observation_text, action_text)

            # Add category annotations
            categories_str = json.dumps(write_dict, indent=4)
            frame_with_text = Trajectory.add_text_to_frame(frame_with_text, categories_str, (10, 50))

            # Convert to clip
            clip = ImageClip(frame_with_text, duration=timestamp_delta_s)
            frame_clip_list.append(clip)

        # Concatenate and save video
        final_clip = concatenate_videoclips(frame_clip_list, method="compose")
        final_clip.write_videofile(filepath_out, fps=30, codec="libx264", audio=False)
        final_clip.close()

        for clip in frame_clip_list:
            clip.close()

        if verbose:
            print(f"Saved video to {filepath_out}")

    def render(self, overwrite=True):
        """
        Render a synchronized video of the trajectory and the state and action labels
        using moviepy (for testing synchronization)
        """

        # Create the output path
        output_path = os.path.join(self.filepath_run, "synchronized_render.mp4")

        # Call the render_general function
        Trajectory.render_general(
            filepath_out=output_path,
            timestamp_delta_s=self.timestamp_delta_s,
            images_by_key_list=[self[i][0] for i in range(self.num_timesteps)],
            observation_list=[self[i][1] for i in range(self.num_timesteps)],
            action_list=[self[i][2] for i in range(self.num_timesteps)],
            write_dict=self.annotations["categories"],
            overwrite=overwrite,
            verbose=self.verbose,
        )

    def __len__(self):
        """
        Returns the number of timesteps in the trajectory
        """
        return self.num_timesteps

    def __getitem__(self, index):
        """
        Returns the observation, action, and video frames for a given timestep
        """
        # Get the observation and action vectors
        observation = self.df_parquet.iloc[index]["observation.state"]
        action = self.df_parquet.iloc[index]["action"]

        # Get the timestamp for the current index in seconds
        timestamp_s = self.timestamp_delta_s * index

        # Get the video frames for each video
        images = {}
        for v in self.videos:
            # Get the frame at the current timestamp
            frame = v.get_frame_at(timestamp_s)
            # Store the frame in the images dictionary
            images[v.metadata_external["label"]] = frame

        # Convert everything to numpy arrays
        observation = np.array(observation)
        action = np.array(action)

        # Return the observation (images and state, and the action)
        return images, observation, action

    def get_s_a_s_prime_triplet_at_index(self, index, preprocess_for_learning=False):
        """
        Returns the observation, action, and next observation for a given timestep
        """
        # Check if index is valid (need -1 because we want the next timestep too)
        if index < 0 or not (index < self.num_timesteps - 1):
            raise IndexError("Index out of range")

        # Get this item and the next item
        s_images, s, a = self[index]
        s_prime_images, s_prime, a_prime = self[index + 1]

        # This helps for deep learning
        if preprocess_for_learning:
            for key in list(s_images.keys()):
                s_images[key] = data.normalize_image(s_images[key])
                s_prime_images[key] = data.normalize_image(s_prime_images[key])
            s = torch.tensor(s, dtype=torch.float32)
            s_prime = torch.tensor(s_prime, dtype=torch.float32)
            a = torch.tensor(a, dtype=torch.float32)

        # Return the triplet in the order state, action, state'
        return s_images, s, a, s_prime_images, s_prime
    
    # It's gotta be picklable to be used with dataloaders
    def __getstate__(self):
        # TODO videos should be removed and reloaded when pickled
        return self.__dict__.copy()
    def __setstate__(self, state):
        self.__dict__.update(state)

if __name__ == "__main__":
    # Example usage:
    # To test, put in the filepath for a run/filepath folder:
    test_run = "E:/watney-robotics/test/4c6d254e-080b-47f0-b65a-ebdeb655c70d.1736420937066317999.1736422137066776853.1736421960508884508.1736422004803886955.protocolv2.Phase A/"
    trajectory = Trajectory(
        test_run, 
        verbose=True, 
        force_regenerate=True,
        temporal_downscale=config.TEMPORAL_DOWNSCALE,
        desired_widths=config.FEED_IMAGE_WIDTH,
        desired_heights=config.FEED_IMAGE_HEIGHT,
        parallelize_video_loading=True,
    )
    # Sample a timestep worth of data
    images, observation, action = trajectory[50]
    # Report shapes
    print(f"trajectory has {len(trajectory)} timesteps, each comprised of:") 
    print(f"observation --> {observation.shape}") # will be [47] (see config.py)
    print(f"action --> {action.shape}") # will be [31] (see config.py)
    for label, img in images.items():
        print(f"images[{label}] --> {img.shape}") # will be [320, 640, 3] (see config.py)
    # And get the rendered video too for visualization (warning, this takes a while)
    trajectory.render(overwrite=False)
