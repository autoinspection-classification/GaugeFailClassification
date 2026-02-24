import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import pytorch_lightning as pl
import json
import glob
import os
from tqdm import tqdm
import cv2


class MultiVideoDataset(Dataset):
    """
    A PyTorch Dataset for loading synchronized frames from multiple video files.
    
    This class also includes metadata analysis functionality for trajectory datasets
    with annotations.json files. See the static methods below for usage examples.

    Args:
        video_paths (list of str or Path): List of paths to .mp4 video files.
        transform (callable, optional): Optional transform to be applied on each frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        labels (list of str, optional): List of labels for each video (used as keys in output dict).

    Returns:
        frames (dict): Synchronized frames from all videos at the same index, keyed by label or index.
        
    Example Usage:
        # Basic multi-video loading
        dataset = MultiVideoDataset(['video1.mp4', 'video2.mp4'])
        
        # Metadata analysis for trajectory research
        results = MultiVideoDataset.analyze_metadata('/path/to/trajectories/')
        collision_trajectories = MultiVideoDataset.get_trajectories_by_category(
            '/path/to/trajectories/', category='collision'
        )
    """
    def __init__(self, video_paths, transform=None, to_tensor=True, labels=None):
        print("MultiVideoDataset __init__ called")
        self.video_paths = [Path(p) for p in video_paths]
        self.transform = transform
        self.to_tensor = to_tensor
        self.caps = []
        self.frame_counts = []
        for p in self.video_paths:
            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                print(f"Warning: Could not open video {p}")
                continue
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n > 0:
                self.caps.append(str(p))
                self.frame_counts.append(n)
            else:
                print(f"Warning: Video {p} has no frames and will be skipped.")
            cap.release()
        if not self.caps:
            raise ValueError("No valid video readers found! Check your video files.")
        self.n_frames = min(self.frame_counts)
        print(f"MultiVideoDataset __init__ finished, n_frames={self.n_frames}")
        if self.n_frames <= 0:
            raise ValueError("No frames found in the provided videos!")
        if labels is not None:
            assert len(labels) == len(self.caps), "labels must match number of valid videos"
            self.labels = labels
        else:
            self.labels = [str(i) for i in range(len(self.caps))]

    def __len__(self):
        print(f"MultiVideoDataset __len__ called, n_frames={getattr(self, 'n_frames', 'NOT SET')}")
        return self.n_frames

    def __getitem__(self, idx):
        frames = {}
        for label, video_path in zip(self.labels, self.caps):
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                raise IndexError(f"Could not read frame {idx} from {video_path}")
            if self.transform:
                frame = self.transform(frame)
            if self.to_tensor:
                frame = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            frames[label] = frame
        return frames

    def __del__(self):
        # Close all video readers when the dataset is deleted
        for cap in self.caps:
            try:
                cv2.VideoCapture(cap).release()
            except Exception:
                pass

    @staticmethod
    def analyze_metadata(data_dir, output_dir=None):
        """
        Analyze metadata and failure categories from trajectory directories.
        
        This function scans trajectory directories for annotations.json files and
        categorizes them by failure types. Useful for research and evaluation.
        
        Args:
            data_dir (str): Path to directory containing trajectory folders
            output_dir (str, optional): Directory to save category files. 
                                      If None, saves to './src/data/trajectories_by_category/'
        
        Returns:
            dict: Results dictionary with failure category counts and file lists
        """
        if output_dir is None:
            output_dir = "./src/data/trajectories_by_category/"
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Find all trajectory folders
        folders = glob.glob(os.path.join(data_dir, "*/"))
        
        if not folders:
            print(f"No folders found in {data_dir}")
            return {}
        
        # Get categories from the first annotation file
        try:
            first_anno_path = os.path.join(folders[0], "annotations.json")
            if os.path.exists(first_anno_path):
                with open(first_anno_path, 'r') as f:
                    annotations = json.load(f)
                cats = list(annotations.get("categories", {}).keys()) + ["ok"]
            else:
                print(f"No annotations.json found in {folders[0]}")
                return {}
        except Exception as e:
            print(f"Error reading first annotation file: {e}")
            return {}
        
        # Initialize results
        results = {cat: 0 for cat in cats}
        results_files = {cat: [] for cat in cats}
        
        # Process each folder
        successfully_loaded = 0
        for folder in tqdm(folders, desc="Analyzing metadata"):
            anno_path = os.path.join(folder, "annotations.json")
            
            try:
                with open(anno_path, 'r') as f:
                    annotations = json.load(f)
            except Exception as e:
                print(f"Error loading {anno_path}: {e}")
                continue
            
            # Skip non-Phase A or Phase B data (optional filter)
            if annotations.get("category") not in ["Phase A", "Phase B"]:
                continue
            
            # Check failure categories
            flag_ok = True
            for cat in cats:
                if cat == "ok":
                    continue
                
                if annotations.get("categories", {}).get(cat, False):
                    results[cat] += 1
                    results_files[cat].append(folder)
                    flag_ok = False
            
            # If no failures, mark as ok
            if flag_ok:
                results["ok"] += 1
                results_files["ok"].append(folder)
            
            successfully_loaded += 1
        
        # Print results
        print("\nMetadata Analysis Results:")
        print("=" * 40)
        for cat, count in results.items():
            percentage = (count / successfully_loaded * 100) if successfully_loaded > 0 else 0
            print(f"{cat}: {count} ({percentage:.2f}%)")
        
        # Save category files
        for cat, files in results_files.items():
            output_file = os.path.join(output_dir, f"{cat}.txt")
            with open(output_file, "w") as f:
                for file in files:
                    folder_name = os.path.basename(file.rstrip('/'))
                    f.write(folder_name + "\n")
        
        print(f"\nCategory files saved to: {output_dir}")
        print(f"Successfully processed {successfully_loaded} trajectories")
        
        return {
            'results': results,
            'results_files': results_files,
            'total_processed': successfully_loaded
        }

    @staticmethod
    def get_trajectories_by_category(data_dir, category=None):
        """
        Get list of trajectory folders filtered by failure category.
        
        Args:
            data_dir (str): Path to directory containing trajectory folders
            category (str, optional): Specific category to filter by. 
                                    If None, returns all categories.
        
        Returns:
            dict: Dictionary mapping categories to lists of trajectory paths
        """
        analysis = MultiVideoDataset.analyze_metadata(data_dir)
        
        if not analysis:
            return {}
        
        if category:
            return {category: analysis['results_files'].get(category, [])}
        else:
            return analysis['results_files']

class MultiVideoDataModule(pl.LightningDataModule):
    """
    A PyTorch Lightning DataModule for loading synchronized frames from multiple video files.

    Args:
        video_paths (list of str or Path): List of paths to .mp4 video files (for training).
        batch_size (int): Batch size for DataLoader.
        num_workers (int): Number of workers for DataLoader.
        transform (callable, optional): Optional transform to be applied on each frame.
        to_tensor (bool): If True, converts frames to torch.Tensor (default: True).
        labels (list of str, optional): List of labels for each video (used as keys in output dict).
    """
    def __init__(self, video_paths, batch_size=32, num_workers=4, val_workers=None, transform=None, to_tensor=True, labels=None):
        super().__init__()
        self.video_paths = video_paths
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_workers = val_workers if val_workers is not None else num_workers
        self.transform = transform
        self.to_tensor = to_tensor
        self.labels = labels
        self.val_video_paths = None
        self.test_video_paths = None

    def setup(self, stage=None):
        # No-op: datasets are created in each dataloader for correct split
        pass

    def train_dataloader(self):
        return DataLoader(
            MultiVideoDataset(
                self.video_paths, transform=self.transform, to_tensor=self.to_tensor, labels=self.labels
            ),
            batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers
        )

    def val_dataloader(self):
        val_paths = self.val_video_paths if self.val_video_paths is not None else self.video_paths
        return DataLoader(
            MultiVideoDataset(
                val_paths, transform=self.transform, to_tensor=self.to_tensor, labels=self.labels
            ),
            batch_size=self.batch_size, shuffle=False, num_workers=self.val_workers
        )

    def test_dataloader(self):
        test_paths = self.test_video_paths if self.test_video_paths is not None else self.video_paths
        return DataLoader(
            MultiVideoDataset(
                test_paths, transform=self.transform, to_tensor=self.to_tensor, labels=self.labels
            ),
            batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers
        )
