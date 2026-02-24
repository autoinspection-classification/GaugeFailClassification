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

class MultiVideoIndependentDataset(Dataset):
    """
    A PyTorch Dataset for loading frame pairs from multiple independent video files.
    Each video is treated as a separate trajectory, but returns individual frame pairs
    for compatibility with the existing model.

    Args:
        video_paths (list): List of paths to video files
        transform (callable, optional): Optional transform to be applied on a frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        generate_dummy_data (bool): If True, generates dummy state/action data for Cosmos compatibility.
        frame_skip (int): Sample every Nth frame (default: 1 = all frames, 2 = every 2nd frame, etc.)

    Returns:
        dict: Contains individual frame pairs in Cosmos-compatible format.
    """
    def __init__(self, video_paths, transform=None, to_tensor=True, generate_dummy_data=True, frame_skip=1, validation_stride=1, debug=False):
        self.video_paths = [Path(p) for p in video_paths]
        self.transform = transform
        self.to_tensor = to_tensor
        self.generate_dummy_data = generate_dummy_data
        self.frame_skip = frame_skip
        self.validation_stride = validation_stride
        self.debug = debug
        self.valid_pairs = []
        for video_path in self.video_paths:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"Warning: Could not open video {video_path}")
                continue
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"Video: {video_path}, frame_count: {frame_count}")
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
                    self.valid_pairs.append((str(video_path), start_frame, next_frame))
            cap.release()
        self.total_frame_pairs = len(self.valid_pairs)
        if not self.valid_pairs:
            raise ValueError("No valid videos with at least 2 readable frames could be loaded")

    def __len__(self):
        return self.total_frame_pairs

    def _get_video_and_frame_index(self, global_idx):
        """
        Convert global index to video index and frame index within that video.
        """
        for i, (start_idx, video_info) in enumerate(zip(self.video_start_indices, self.video_data)):
            if global_idx < start_idx + video_info['effective_frame_pairs']:
                local_idx = global_idx - start_idx
                return i, local_idx
        return len(self.video_data) - 1, self.video_data[-1]['effective_frame_pairs'] - 1

    def __getitem__(self, idx):
        for attempt in range(5):  # Try up to 5 times to get a valid sample
            if len(self.valid_pairs) == 0:
                msg = "[WARNING] No valid samples left in dataset!"
                print(msg)
                with open("skipped_samples.log", "a") as f:
                    f.write(msg + "\n")
                return None
            video_path, start_frame, next_frame = self.valid_pairs[idx % len(self.valid_pairs)]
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
                # if self.debug:
                #     print("current_frame shape after resize:", current_frame.shape)

                if self.transform:
                    current_frame = self.transform(current_frame)
                    next_frame_data = self.transform(next_frame_data)

                if self.to_tensor:
                    # Convert to torch tensor and permute to (C, H, W)
                    current_frame = torch.from_numpy(current_frame).permute(2, 0, 1).float() / 255.0
                    next_frame_data = torch.from_numpy(next_frame_data).permute(2, 0, 1).float() / 255.0
                    # if self.debug:
                    #     print("current_frame shape after permute:", current_frame.shape)
                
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
                
                # Return in the format expected by Cosmos model: (s_images, s_obs, a, s_images_next, s_obs_next)
                return current_images, state_obs, action, next_images, next_state_obs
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

class MultiVideoIndependentDataModule(pl.LightningDataModule):
    """
    A PyTorch Lightning DataModule for loading complete video trajectories as single training samples.
    Each video is treated as a complete trajectory, allowing the model to learn
    temporal patterns within each video independently.

    Args:
        video_paths (list): List of paths to video files (for training)
        batch_size (int): Batch size for DataLoader (should be 1 for trajectory-based training).
        num_workers (int): Number of workers for DataLoader.
        transform (callable, optional): Optional transform to be applied on a frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        generate_dummy_data (bool): If True, generates dummy state/action data for Cosmos compatibility.
        frame_skip (int): Sample every Nth frame (default: 1 = all frames, 2 = every 2nd frame, etc.)
    """
    def __init__(self, video_paths, batch_size=1, num_workers=4, val_workers=None, transform=None, to_tensor=True, generate_dummy_data=True, frame_skip=1, validation_stride=1, debug=False):
        super().__init__()
        self.video_paths = video_paths
        self.batch_size = batch_size  # Should be 1 for trajectory-based training
        self.num_workers = num_workers
        self.val_workers = val_workers if val_workers is not None else num_workers
        self.transform = transform
        self.to_tensor = to_tensor
        self.generate_dummy_data = generate_dummy_data
        self.frame_skip = frame_skip
        self.validation_stride = validation_stride
        self.debug = debug
        self.val_video_paths = None
        self.test_video_paths = None

    def setup(self, stage=None):
        # No-op: datasets are created in each dataloader for correct split
        pass

    def train_dataloader(self):
        return DataLoader(
            MultiVideoIndependentDataset(
                self.video_paths,
                transform=self.transform,
                to_tensor=self.to_tensor,
                generate_dummy_data=self.generate_dummy_data,
                frame_skip=self.frame_skip,
                debug=self.debug
            ),
            batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, collate_fn=safe_collate
        )

    def val_dataloader(self):
        val_paths = self.val_video_paths if self.val_video_paths is not None else self.video_paths
        return DataLoader(
            MultiVideoIndependentDataset(
                val_paths,
                transform=self.transform,
                to_tensor=self.to_tensor,
                generate_dummy_data=self.generate_dummy_data,
                frame_skip=self.frame_skip,
                validation_stride=self.validation_stride,
                debug=self.debug
            ),
            batch_size=self.batch_size, shuffle=False, num_workers=self.val_workers, collate_fn=safe_collate
        )

    def test_dataloader(self):
        test_paths = self.test_video_paths if self.test_video_paths is not None else self.video_paths
        return DataLoader(
            MultiVideoIndependentDataset(
                test_paths,
                transform=self.transform,
                to_tensor=self.to_tensor,
                generate_dummy_data=self.generate_dummy_data,
                frame_skip=self.frame_skip,
                debug=self.debug
            ),
            batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=safe_collate
        ) 

    def test_dataloader_labels(self):
        # Return a list of labels (stems) for the test videos
        from pathlib import Path
        test_paths = self.test_video_paths if self.test_video_paths is not None else self.video_paths
        return [Path(p).stem for p in test_paths] 