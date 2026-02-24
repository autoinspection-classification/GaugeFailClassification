#!/usr/bin/env python3
"""
Test script to debug process_video_to_latents function.
This will help us see exactly where the latent extraction is failing.
"""

import sys
from pathlib import Path
import torch
import cv2
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import src.utils.config as config
import src.utils.data as data
from src.models.cosmos_world import CosmosWorld

def process_video_to_latents_debug(model, video_path, frame_skip=1):
    """
    Debug version of process_video_to_latents with detailed logging.
    """
    print(f"\n=== DEBUGGING process_video_to_latents ===")
    print(f"Video path: {video_path}")
    print(f"Frame skip: {frame_skip}")
    print(f"Video path type: {type(video_path)}")
    print(f"Video path exists: {video_path.exists()}")
    print(f"Video path absolute: {video_path.absolute()}")
    
    # Load video
    print(f"\n1. Loading video...")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Could not open video {video_path}")
        return None
    
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
        frames.append(frame)
        frame_count += 1
        if frame_count <= 5:  # Show first few frame shapes
            print(f"  Frame {frame_count}: shape={frame.shape}, dtype={frame.dtype}")
    
    cap.release()
    print(f"Loaded {len(frames)} frames total")
    
    if len(frames) == 0:
        print(f"ERROR: No frames loaded from {video_path}")
        return np.array([])
    
    # Check frame_skip logic
    print(f"\n2. Frame skip analysis...")
    print(f"Total frames: {len(frames)}")
    print(f"Frame skip: {frame_skip}")
    valid_pairs = list(range(0, len(frames) - frame_skip, frame_skip))
    print(f"Valid frame pairs: {valid_pairs}")
    print(f"Number of pairs: {len(valid_pairs)}")
    
    if len(valid_pairs) == 0:
        print(f"ERROR: No valid frame pairs with frame_skip={frame_skip}")
        return np.array([])
    
    # Get latent representations using frame pairs
    print(f"\n3. Model inference...")
    device = next(model.parameters()).device
    feed_label = config.FEED_IMAGE_LABELS_TO_USE[0]
    print(f"Device: {device}")
    print(f"Feed label: {feed_label}")
    
    latents = []
    
    with torch.no_grad():
        for i in valid_pairs[:3]:  # Test first 3 pairs only
            try:
                print(f"\n  Processing frame pair {i} -> {i+frame_skip}")
                
                # Get current and next frame (with skip)
                f0 = data.normalize_image(frames[i]).unsqueeze(0).to(device)
                f1 = data.normalize_image(frames[i+frame_skip]).unsqueeze(0).to(device)
                
                print(f"    f0 shape: {f0.shape}, dtype: {f0.dtype}, device: {f0.device}")
                print(f"    f1 shape: {f1.shape}, dtype: {f1.dtype}, device: {f1.device}")
                
                s_obs = torch.zeros((1, config.STATE_OBS_DIM), dtype=torch.float32, device=device)
                a = torch.zeros((1, config.ACTION_DIM), dtype=torch.float32, device=device)
                
                print(f"    s_obs shape: {s_obs.shape}, device: {s_obs.device}")
                print(f"    a shape: {a.shape}, device: {a.device}")
                
                s_images = {feed_label: f0}
                s_images_next = {feed_label: f1}
                
                print(f"    s_images keys: {list(s_images.keys())}")
                print(f"    s_images_next keys: {list(s_images_next.keys())}")
                
                # Get model outputs
                print(f"    Calling model...")
                z_images, z_images_delta, z_images_next, x_images_next_hat = model(s_images, s_obs, a)
                
                print(f"    Model outputs:")
                print(f"      z_images: {type(z_images)}, shape: {z_images.shape if hasattr(z_images, 'shape') else 'N/A'}")
                print(f"      z_images_delta: {type(z_images_delta)}, shape: {z_images_delta.shape if hasattr(z_images_delta, 'shape') else 'N/A'}")
                print(f"      z_images_next: {type(z_images_next)}, shape: {z_images_next.shape if hasattr(z_images_next, 'shape') else 'N/A'}")
                print(f"      x_images_next_hat: {type(x_images_next_hat)}")
                
                if isinstance(x_images_next_hat, dict):
                    print(f"      x_images_next_hat keys: {list(x_images_next_hat.keys())}")
                    for k, v in x_images_next_hat.items():
                        print(f"        {k}: {type(v)}, shape: {v.shape if hasattr(v, 'shape') else 'N/A'}")
                
                # Extract latent representation
                print(f"    Extracting latent from z_images...")
                if hasattr(z_images, 'view'):
                    z_flat = z_images.view(z_images.shape[0], -1)
                    print(f"      z_flat shape: {z_flat.shape}")
                    latent_np = z_flat.cpu().numpy().flatten()
                    print(f"      latent_np shape: {latent_np.shape}, dtype: {latent_np.dtype}")
                    latents.append(latent_np)
                    print(f"      Successfully processed frame pair {i}")
                else:
                    print(f"      ERROR: z_images has no 'view' method: {type(z_images)}")
                    continue
                
            except Exception as e:
                print(f"      ERROR processing frame pair {i}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"\n4. Results...")
    print(f"Extracted {len(latents)} frame-pair latent vectors")
    
    if len(latents) == 0:
        print(f"ERROR: No latents extracted from {video_path.name}")
        return np.array([])
    
    # Convert to numpy array
    latents_array = np.array(latents)
    print(f"Final latents array shape: {latents_array.shape}")
    print(f"Latents dtype: {latents_array.dtype}")
    
    return latents

def test_single_video(video_path, model_checkpoint, frame_skip=3):
    """Test process_video_to_latents on a single video."""
    print(f"Testing process_video_to_latents on: {video_path}")
    
    # Load model
    print("Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CosmosWorld(use_unet=False, use_svd=False)
    
    checkpoint = torch.load(model_checkpoint, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint, strict=False)
    model.to(device)
    model.eval()
    print(f"Model loaded on {device}")
    
    # Test the function
    result = process_video_to_latents_debug(model, video_path, frame_skip)
    
    if result is not None and len(result) > 0:
        print(f"\nSUCCESS: Extracted {len(result)} latent vectors")
    else:
        print(f"\nFAILED: No latents extracted")
    
    return result

def main():
    # Test with the same video that worked in reconstruction error
    video_path = Path("src/data/video_categories/success/success_calibration/success9_samsung.mp4")
    model_checkpoint = "assets/models/CosmosWorld/007_success_8-22.ckpt"
    frame_skip = 3
    
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return
    
    if not Path(model_checkpoint).exists():
        print(f"Model checkpoint not found: {model_checkpoint}")
        return
    
    print(f"Testing with:")
    print(f"  Video: {video_path}")
    print(f"  Model: {model_checkpoint}")
    print(f"  Frame skip: {frame_skip}")
    print("=" * 60)
    
    result = test_single_video(video_path, model_checkpoint, frame_skip)
    
    print("\n" + "=" * 60)
    if result is not None and result.size > 0:
        print("SUCCESS: process_video_to_latents is working!")
    else:
        print("FAILURE: process_video_to_latents is broken!")
        print("Check the debug output above to see where it's failing.")

if __name__ == "__main__":
    main() 