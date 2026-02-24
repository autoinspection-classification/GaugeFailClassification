import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import pytorch_lightning as pl
import src.utils.config as config_utils
import cv2

class SingleVideoDataset(Dataset):
    """
    A PyTorch Dataset for loading frames from a single video file.
    Compatible with Cosmos model by providing data in the expected format.

    Args:
        video_path (str or Path): Path to the .mp4 video file.
        transform (callable, optional): Optional transform to be applied on a frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        generate_dummy_data (bool): If True, generates dummy state/action data for Cosmos compatibility.

    Returns:
        dict: Contains video frames, state observations, and actions in Cosmos-compatible format.
    """
    def __init__(self, video_path, transform=None, to_tensor=True, generate_dummy_data=True):
        print("SingleVideoDataset __init__ called with", video_path)
        self.video_path = Path(video_path)
        self.transform = transform
        self.to_tensor = to_tensor
        self.generate_dummy_data = generate_dummy_data
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            print(f"Error: Could not open video {self.video_path}")
            self.n_frames = 0
        else:
            self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        print("SingleVideoDataset __init__ finished, n_frames =", self.n_frames)

    def __len__(self):
        print("SingleVideoDataset __len__ called, n_frames =", getattr(self, 'n_frames', 'NOT SET'))
        return self.n_frames - 1  # -1 because we need pairs for s->s' prediction

    def __getitem__(self, idx):
        cap = cv2.VideoCapture(str(self.video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, current_frame = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx + 1)
        ret2, next_frame = cap.read()
        cap.release()
        if not ret or not ret2:
            raise IndexError(f"Could not read frame {idx} or {idx+1} from {self.video_path}")
        
        if self.transform:
            current_frame = self.transform(current_frame)
            next_frame = self.transform(next_frame)
        
        if self.to_tensor:
            # Convert to torch tensor and permute to (C, H, W)
            current_frame = torch.from_numpy(current_frame).permute(2, 0, 1).float() / 255.0
            next_frame = torch.from_numpy(next_frame).permute(2, 0, 1).float() / 255.0
        
        # For single video, we'll use the same frame for all feeds
        # This makes it compatible with the multi-feed Cosmos model
        current_images = {}
        next_images = {}
        
        for feed_label in config_utils.FEED_IMAGE_LABELS_TO_USE:
            current_images[feed_label] = current_frame
            next_images[feed_label] = next_frame
        
        if self.generate_dummy_data:
            # Generate dummy state and action data for Cosmos compatibility
            # NOTE: For single video anomaly detection, dummy data is intentional and optimal.
            # The model learns pure video prediction without action dependencies, which is
            # perfect for detecting visual anomalies when the predicted next frame doesn't
            # match the actual next frame.
            state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
            action = torch.zeros(config_utils.ACTION_DIM, dtype=torch.float32)
            next_state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
        else:
            # If you have actual state/action data, you can provide it here
            # This would be useful for multi-modal world modeling with actions
            state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
            action = torch.zeros(config_utils.ACTION_DIM, dtype=torch.float32)
            next_state_obs = torch.zeros(config_utils.STATE_OBS_DIM, dtype=torch.float32)
        
        # Return in the format expected by Cosmos model: (s_images, s_obs, a, s_images_next, s_obs_next)
        return current_images, state_obs, action, next_images, next_state_obs

    def __del__(self):
        # Close the video reader when the dataset is deleted
        try:
            self.reader.close()
        except Exception:
            pass

class SingleVideoDataModule(pl.LightningDataModule):
    """
    A PyTorch Lightning DataModule for loading frames from a single video file.
    Compatible with Cosmos model by providing data in the expected format.

    Args:
        video_path (str or Path): Path to the .mp4 video file.
        batch_size (int): Batch size for DataLoader.
        num_workers (int): Number of workers for DataLoader.
        transform (callable, optional): Optional transform to be applied on a frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        generate_dummy_data (bool): If True, generates dummy state/action data for Cosmos compatibility.
    """
    def __init__(self, video_path, batch_size=32, num_workers=4, val_workers=None, transform=None, to_tensor=True, generate_dummy_data=True):
        super().__init__()
        self.video_path = video_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_workers = val_workers if val_workers is not None else num_workers
        self.transform = transform
        self.to_tensor = to_tensor
        self.generate_dummy_data = generate_dummy_data

    def setup(self, stage=None):
        # For simplicity, use the same dataset for train/val/test
        self.dataset = SingleVideoDataset(
            self.video_path, 
            transform=self.transform, 
            to_tensor=self.to_tensor,
            generate_dummy_data=self.generate_dummy_data
        )

    def train_dataloader(self):
        return DataLoader(
            self.dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers
        )

    def val_dataloader(self):
        return DataLoader(
            self.dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.val_workers
        )

    def test_dataloader(self):
        return DataLoader(
            self.dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers
        )
