import torch
from torch.utils.data import Dataset, DataLoader
import imageio
import numpy as np
from pathlib import Path
import pytorch_lightning as pl
import src.utils.config as config_utils
import random
import sys
import cv2
from torch.utils.data.dataloader import default_collate

def safe_collate(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None  # DataLoader will skip this batch
    return default_collate(batch)

class BinaryClassificationDataset(Dataset):
    """
    A PyTorch Dataset for binary classification of video frame pairs.
    Each video is labeled as success (0) or failure (1) based on its folder location.
    
    Expected folder structure:
    - success_videos/
        - video1.mp4
        - video2.mp4
        - ...
    - failure_videos/
        - video1.mp4
        - video2.mp4
        - ...

    Args:
        success_video_paths (list): List of paths to success video files
        failure_video_paths (list): List of paths to failure video files
        transform (callable, optional): Optional transform to be applied on a frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        generate_dummy_data (bool): If True, generates dummy state/action data for Cosmos compatibility.
        frame_skip (int): Sample every Nth frame (default: 1 = all frames, 2 = every 2nd frame, etc.)
        validation_stride (int): For validation, sample every Nth frame pair (default: 1 = all pairs)

    Returns:
        dict: Contains individual frame pairs in Cosmos-compatible format with binary labels.
    """
    def __init__(self, success_video_paths, failure_video_paths, transform=None, to_tensor=True, generate_dummy_data=True, frame_skip=1, validation_stride=1, debug=False):
        self.success_video_paths = [Path(p) for p in success_video_paths]
        self.failure_video_paths = [Path(p) for p in failure_video_paths]
        self.transform = transform
        self.to_tensor = to_tensor
        self.generate_dummy_data = generate_dummy_data
        self.frame_skip = frame_skip
        self.validation_stride = validation_stride
        self.debug = debug
        
        # Create list of (video_path, label) pairs
        self.video_label_pairs = []
        for video_path in self.success_video_paths:
            self.video_label_pairs.append((video_path, 0))  # 0 for success
        for video_path in self.failure_video_paths:
            self.video_label_pairs.append((video_path, 1))  # 1 for failure
            
        self.valid_pairs = []
        for video_path, label in self.video_label_pairs:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"Warning: Could not open video {video_path}")
                continue
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"Video: {video_path}, label: {label}, frame_count: {frame_count}")
            # Apply validation stride to reduce the number of frame pairs for validation
            total_pairs = (frame_count - 1) // self.frame_skip
            for pair_idx in range(0, total_pairs, self.validation_stride):
                start_frame = pair_idx * self.frame_skip
                next_frame = start_frame + self.frame_skip
                if next_frame >= frame_count:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                ret1, _ = cap.read()
                cap.set(cv2.CAP_PROP_POS_FRAMES, next_frame)
                ret2, _ = cap.read()
                if ret1 and ret2:
                    self.valid_pairs.append((str(video_path), start_frame, next_frame, label))
            cap.release()
        self.total_frame_pairs = len(self.valid_pairs)
        if not self.valid_pairs:
            raise ValueError("No valid videos with at least 2 readable frames could be loaded")

    def __len__(self):
        return self.total_frame_pairs

    def __getitem__(self, idx):
        for attempt in range(5):  # Try up to 5 times to get a valid sample
            if len(self.valid_pairs) == 0:
                msg = "[WARNING] No valid samples left in dataset!"
                print(msg)
                with open("skipped_samples.log", "a") as f:
                    f.write(msg + "\n")
                return None
            video_path, start_frame, next_frame, label = self.valid_pairs[idx % len(self.valid_pairs)]
            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            ret1, current_frame = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, next_frame)
            ret2, next_frame_data = cap.read()
            cap.release()
            if ret1 and ret2:
                # Resize frames to config dimensions
                current_frame = cv2.resize(current_frame, (config_utils.FEED_IMAGE_WIDTH, config_utils.FEED_IMAGE_HEIGHT))
                next_frame_data = cv2.resize(next_frame_data, (config_utils.FEED_IMAGE_WIDTH, config_utils.FEED_IMAGE_HEIGHT))

                if self.transform:
                    current_frame = self.transform(current_frame)
                    next_frame_data = self.transform(next_frame_data)

                if self.to_tensor:
                    # Convert to torch tensor and permute to (C, H, W)
                    current_frame = torch.from_numpy(current_frame).permute(2, 0, 1).float() / 255.0
                    next_frame_data = torch.from_numpy(next_frame_data).permute(2, 0, 1).float() / 255.0
                
                # For each feed, use the same frames (single camera setup)
                current_images = {}
                next_images = {}
                
                for feed_label in config_utils.FEED_IMAGE_LABELS_TO_USE:
                    current_images[feed_label] = current_frame
                    next_images[feed_label] = next_frame_data
                
                if self.generate_dummy_data:
                    # Generate dummy state and action data for Cosmos compatibility
                    state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
                    action = torch.zeros(config_utils.ACTION_DIM, dtype=torch.float32)
                    next_state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
                else:
                    # If you have actual state/action data, you can provide it here
                    state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
                    action = torch.zeros(config_utils.ACTION_DIM, dtype=torch.float32)
                    next_state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
                
                # Convert label to tensor
                label_tensor = torch.tensor(label, dtype=torch.long)
                
                # Return in the format expected by classifier model: (s_images, s_obs, a, s_images_next, s_obs_next, labels)
                return current_images, state_obs, action, next_images, next_state_obs, label_tensor
            else:
                msg = f"[WARNING] Skipping sample: Could not read frame {start_frame} or {next_frame} from {video_path}"
                print(msg)
                with open("skipped_samples.log", "a") as f:
                    f.write(msg + "\n")
                self.valid_pairs.pop(idx % len(self.valid_pairs))
        msg = "[WARNING] Could not read valid sample after 5 attempts, returning None."
        print(msg)
        with open("skipped_samples.log", "a") as f:
            f.write(msg + "\n")
        return None

class BinaryClassificationDataModule(pl.LightningDataModule):
    """
    A PyTorch Lightning DataModule for binary classification of videos.
    Each video is labeled as success (0) or failure (1) based on its folder location.

    Args:
        success_video_paths (list): List of paths to success video files
        failure_video_paths (list): List of paths to failure video files
        batch_size (int): Batch size for DataLoader.
        num_workers (int): Number of workers for DataLoader.
        transform (callable, optional): Optional transform to be applied on a frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        generate_dummy_data (bool): If True, generates dummy state/action data for Cosmos compatibility.
        frame_skip (int): Sample every Nth frame (default: 1 = all frames, 2 = every 2nd frame, etc.)
        train_split (float): Fraction of data to use for training (default: 0.7)
        val_split (float): Fraction of data to use for validation (default: 0.15)
        test_split (float): Fraction of data to use for testing (default: 0.15)
        random_seed (int): Random seed for reproducible splits (default: 42)
    """
    def __init__(self, success_video_paths, failure_video_paths, batch_size=32, num_workers=4, transform=None, to_tensor=True, generate_dummy_data=True, frame_skip=1, validation_stride=1, debug=False, train_split=0.7, val_split=0.15, test_split=0.15, random_seed=42):
        super().__init__()
        self.success_video_paths = success_video_paths
        self.failure_video_paths = failure_video_paths
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.transform = transform
        self.to_tensor = to_tensor
        self.generate_dummy_data = generate_dummy_data
        self.frame_skip = frame_skip
        self.validation_stride = validation_stride
        self.debug = debug
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.random_seed = random_seed
        
        # Validate splits
        total_split = train_split + val_split + test_split
        if abs(total_split - 1.0) > 1e-6:
            raise ValueError(f"Train, validation, and test splits must sum to 1.0, got {total_split}")
        
        # Initialize split paths
        self.train_success_paths = None
        self.train_failure_paths = None
        self.val_success_paths = None
        self.val_failure_paths = None
        self.test_success_paths = None
        self.test_failure_paths = None

    def setup(self, stage=None):
        """Split the data into train/val/test sets."""
        import random
        
        # Set random seed for reproducible splits
        random.seed(self.random_seed)
        
        # Shuffle the video paths
        success_paths = self.success_video_paths.copy()
        failure_paths = self.failure_video_paths.copy()
        random.shuffle(success_paths)
        random.shuffle(failure_paths)
        
        # Calculate split indices
        n_success = len(success_paths)
        n_failure = len(failure_paths)
        
        train_success_end = int(n_success * self.train_split)
        val_success_end = train_success_end + int(n_success * self.val_split)
        
        train_failure_end = int(n_failure * self.train_split)
        val_failure_end = train_failure_end + int(n_failure * self.val_split)
        
        # Split success videos
        self.train_success_paths = success_paths[:train_success_end]
        self.val_success_paths = success_paths[train_success_end:val_success_end]
        self.test_success_paths = success_paths[val_success_end:]
        
        # Split failure videos
        self.train_failure_paths = failure_paths[:train_failure_end]
        self.val_failure_paths = failure_paths[train_failure_end:val_failure_end]
        self.test_failure_paths = failure_paths[val_failure_end:]
        
        print(f"Data splits:")
        print(f"  Success videos - Train: {len(self.train_success_paths)}, Val: {len(self.val_success_paths)}, Test: {len(self.test_success_paths)}")
        print(f"  Failure videos - Train: {len(self.train_failure_paths)}, Val: {len(self.val_failure_paths)}, Test: {len(self.test_failure_paths)}")

    def train_dataloader(self):
        return DataLoader(
            BinaryClassificationDataset(
                self.train_success_paths,
                self.train_failure_paths,
                transform=self.transform,
                to_tensor=self.to_tensor,
                generate_dummy_data=self.generate_dummy_data,
                frame_skip=self.frame_skip,
                debug=self.debug
            ),
            batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=safe_collate
        )

    def val_dataloader(self):
        return DataLoader(
            BinaryClassificationDataset(
                self.val_success_paths,
                self.val_failure_paths,
                transform=self.transform,
                to_tensor=self.to_tensor,
                generate_dummy_data=self.generate_dummy_data,
                frame_skip=self.frame_skip,
                validation_stride=self.validation_stride,
                debug=self.debug
            ),
            batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=safe_collate
        )

    def test_dataloader(self):
        return DataLoader(
            BinaryClassificationDataset(
                self.test_success_paths,
                self.test_failure_paths,
                transform=self.transform,
                to_tensor=self.to_tensor,
                generate_dummy_data=self.generate_dummy_data,
                frame_skip=self.frame_skip,
                debug=self.debug
            ),
            batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=safe_collate
        ) 