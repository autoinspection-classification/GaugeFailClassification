#!/usr/bin/env python3
"""
Simple test script to debug latent extraction issues.
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import src.utils.config as config
import src.utils.data as data
from src.models.cosmos_world import CosmosWorld
import torch
import cv2

def process_video_to_latents_debug(video_path, model, frame_skip=1):
    """
    Debug version of process_video_to_latents with more detailed output.
    """
    print(f"\n=== Processing {video_path.name} ===")
    
    # Load video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Could not open video {video_path}")
        return None
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
        frames.append(frame)
    cap.release()
    
    print(f"  Loaded {len(frames)} frames")
    
    if len(frames) == 0:
        print(f"ERROR: No frames loaded from {video_path}")
        return None
    
    # Get latent representations using frame pairs (as trained)
    device = next(model.parameters()).device
    feed_label = config.FEED_IMAGE_LABELS_TO_USE[0]
    latents = []
    
    with torch.no_grad():
        for i in range(0, min(len(frames) - frame_skip, 5), frame_skip):  # Only process first 5 frame pairs
            try:
                # Get current and next frame (with skip)
                f0 = data.normalize_image(frames[i]).unsqueeze(0).to(device)
                f1 = data.normalize_image(frames[i+frame_skip]).unsqueeze(0).to(device)
                s_obs = torch.zeros((1, config.STATE_OBS_DIM), dtype=torch.float32, device=device)
                a = torch.zeros((1, config.ACTION_DIM), dtype=torch.float32, device=device)
                s_images = {feed_label: f0}
                s_images_next = {feed_label: f1}
                
                # Get model outputs (as trained)
                z_images, z_images_delta, z_images_next, x_images_next_hat = model(s_images, s_obs, a)
                
                print(f"    Frame pair {i}: z_images shape: {z_images.shape}")
                
                # Extract latent representation from the chosen layer (z_images)
                z_flat = z_images.view(z_images.shape[0], -1)  # (1, C*H*W)
                print(f"    Frame pair {i}: z_flat shape: {z_flat.shape}")
                
                latent_1d = z_flat.cpu().numpy().flatten()  # Flatten to 1D vector
                print(f"    Frame pair {i}: latent_1d shape: {latent_1d.shape}, size: {latent_1d.size}")
                
                latents.append(latent_1d)
                
            except Exception as e:
                print(f"ERROR processing frame pair {i}: {e}")
                continue
    
    if len(latents) == 0:
        print(f"WARNING: No latents extracted from {video_path.name}")
        return None
    
    result = np.array(latents)
    print(f"  Final result shape: {result.shape}, size: {result.size}")
    print(f"  Result dtype: {result.dtype}")
    print(f"  Result min: {result.min():.6f}, max: {result.max():.6f}")
    
    return result

def main():
    # Load model
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CosmosWorld(use_unet=False, use_svd=False)
    
    checkpoint_path = "checkpoints/cosmos_world_epoch_100.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint, strict=False)
    model.to(device)
    model.eval()
    print(f"Model loaded on {device}")
    
    # Test with a single calibration video
    calib_dir = Path("src/data/video_categories/calibration")
    calib_videos = list(calib_dir.glob("*.mp4"))
    
    if not calib_videos:
        print("No calibration videos found!")
        return
    
    # Test with first video
    test_video = calib_videos[0]
    print(f"\nTesting with: {test_video}")
    
    # Process video
    latents = process_video_to_latents_debug(test_video, model, frame_skip=3)
    
    if latents is not None:
        print(f"\n=== Final Analysis ===")
        print(f"Latents shape: {latents.shape}")
        print(f"Latents size: {latents.size}")
        print(f"Expected shape: ({latents.shape[0]}, {latents.size // latents.shape[0]})")
        
        # Try reshape
        try:
            T, D = latents.shape[0], latents.size // latents.shape[0]
            reshaped = latents.reshape(T, D)
            print(f"Reshape successful: {reshaped.shape}")
        except Exception as e:
            print(f"Reshape failed: {e}")

if __name__ == "__main__":
    main() 