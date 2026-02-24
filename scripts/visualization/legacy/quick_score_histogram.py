#!/usr/bin/env python3
"""
Quick Score Distribution Histogram

Simple script to create histograms comparing success vs OOD anomaly scores.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import sys
from tqdm import tqdm

# Add project root and evaluation dir to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))

from score_distribution_analysis import extract_scores_from_video, collect_scores_from_directory
import cv2
import torch
import src.utils.config as config
import src.utils.data as data


def extract_scores_from_video_direct(model, video_path, score_type='mahalanobis', frame_skip=1, validation_stride=1, max_frames_per_video=100):
    """
    Fast video processing function - compute anomaly scores for individual frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
        frames.append(frame)
    cap.release()
    
    if len(frames) == 0:
        return None
    
    # Process every Nth frame according to validation_stride
    indices = list(range(0, len(frames), validation_stride))
    
    # Apply max_frames_per_video limit if specified (0 means all frames)
    if max_frames_per_video > 0:
        indices = indices[:max_frames_per_video]
    
    print(f"  Processing {len(indices)} individual frames from {len(frames)} total frames (validation_stride={validation_stride}, max_frames_per_video={max_frames_per_video})")
    
    device = next(model.parameters()).device
    feed_label = config.FEED_IMAGE_LABELS_TO_USE[0]
    scores = []
    
    with torch.no_grad():
        for i in indices:
            # Process individual frame
            f0 = data.normalize_image(frames[i]).unsqueeze(0).to(device)
            s_obs = torch.zeros((1, config.STATE_OBS_DIM), dtype=torch.float32, device=device)
            a = torch.zeros((1, config.ACTION_DIM), dtype=torch.float32, device=device)
            s_images = {feed_label: f0}
            
            # Get latent representation
            z_images, _, _, x_images_hat = model(s_images, s_obs, a)
            
            # Compute score based on type
            if score_type == 'mahalanobis':
                # For Mahalanobis distance, we need to compare to nominal distribution
                # This is a simplified approach - ideally you'd have pre-computed nominal statistics
                # For now, use L2 norm of latent as a proxy for anomaly
                score = torch.norm(z_images.view(z_images.shape[0], -1), dim=1)
            elif score_type == 'reconstruction':
                # MSE reconstruction error
                score = torch.mean((x_images_hat[feed_label] - f0) ** 2)
            elif score_type == 'gauge':
                # Gauge scoring requires frame pairs - not supported in single-frame mode
                raise ValueError(f"Score type {score_type} requires frame pairs (not supported in single-frame mode)")
            elif score_type == 'hybrid':
                # Hybrid scoring requires frame pairs - not supported in single-frame mode
                raise ValueError(f"Score type {score_type} requires frame pairs (not supported in single-frame mode)")
            else:
                raise ValueError(f"Unknown score type: {score_type}")
            
            scores.append(score[0].detach().cpu().item() if hasattr(score, '__len__') else score.item())
    
    return np.array(scores)


def create_simple_histogram(success_scores, ood_scores, score_type, output_path, bins=50, plot_max_per_trajectory=False):
    """Create a simple histogram comparing success vs OOD scores."""
    
    if plot_max_per_trajectory:
        # Plot maximum score per trajectory
        success_max = [np.max(scores) if len(scores) > 0 else 0 for scores in success_scores if scores is not None]
        ood_max = [np.max(scores) if len(scores) > 0 else 0 for scores in ood_scores if scores is not None]
        
        success_flat = np.array(success_max)
        ood_flat = np.array(ood_max)
        
        title_suffix = " (Max per Trajectory)"
        xlabel = 'Maximum Anomaly Score per Video'
    else:
        # Flatten all scores
        success_flat = np.concatenate([scores for scores in success_scores if scores is not None]) if success_scores else np.array([])
        ood_flat = np.concatenate([scores for scores in ood_scores if scores is not None]) if ood_scores else np.array([])
        
        title_suffix = ""
        xlabel = 'Anomaly Score'
    
    if len(success_flat) == 0 or len(ood_flat) == 0:
        print("Warning: No scores collected for one or both classes")
        return
    
    # Create histogram
    plt.figure(figsize=(12, 8))
    
    # Plot histograms
    plt.hist(success_flat, bins=bins, alpha=0.7, label='Success', color='green', density=True)
    plt.hist(ood_flat, bins=bins, alpha=0.7, label='OOD', color='red', density=True)
    
    # Labels and title
    plt.xlabel(xlabel)
    plt.ylabel('Density')
    plt.title(f'Score Distribution: {score_type.upper()}{title_suffix}\nSuccess vs OOD')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add statistics text
    success_mean = np.mean(success_flat)
    ood_mean = np.mean(ood_flat)
    success_std = np.std(success_flat)
    ood_std = np.std(ood_flat)
    
    if plot_max_per_trajectory:
        stats_text = f'Success: μ={success_mean:.3f}, σ={success_std:.3f} ({len(success_flat)} videos)\nOOD: μ={ood_mean:.3f}, σ={ood_std:.3f} ({len(ood_flat)} videos)'
    else:
        stats_text = f'Success: μ={success_mean:.3f}, σ={success_std:.3f}\nOOD: μ={ood_mean:.3f}, σ={ood_std:.3f}'
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Histogram saved to: {output_path}")
    if plot_max_per_trajectory:
        print(f"Success: {len(success_flat)} videos, max scores - mean={success_mean:.3f}, std={success_std:.3f}")
        print(f"OOD: {len(ood_flat)} videos, max scores - mean={ood_mean:.3f}, std={ood_std:.3f}")
    else:
        print(f"Success: {len(success_flat)} frames, mean={success_mean:.3f}, std={success_std:.3f}")
        print(f"OOD: {len(ood_flat)} frames, mean={ood_mean:.3f}, std={ood_std:.3f}")


def main():
    parser = argparse.ArgumentParser(description='Quick score distribution histogram')
    parser.add_argument('--success_dir', type=str, required=True, help='Success videos directory')
    parser.add_argument('--ood_dir', type=str, required=True, help='OOD videos directory')
    parser.add_argument('--model_checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--score_type', type=str, default='mahalanobis', 
                       choices=['mahalanobis', 'reconstruction', 'gauge', 'hybrid'],
                       help='Score type (default: mahalanobis)')
    parser.add_argument('--output', type=str, default='score_histogram.png', help='Output image path')
    parser.add_argument('--bins', type=int, default=50, help='Number of histogram bins')
    parser.add_argument('--frame_skip', type=int, default=3, help='Frame skip interval')
    parser.add_argument('--validation_stride', type=int, default=1, help='Use every Nth frame pair (default: 1 = all pairs, 10 = every 10th pair)')
    parser.add_argument('--max_frames_per_video', type=int, default=100, help='Maximum frames to process per video (default: 100, use 0 for all frames)')
    parser.add_argument('--use_unet', action='store_true', help='Use UNet compression')
    parser.add_argument('--use_svd', action='store_true', help='Use SVD compression')
    parser.add_argument('--svd_compression_ratio', type=float, default=1.0, help='SVD compression ratio')
    parser.add_argument('--max_per_trajectory', action='store_true', help='Plot maximum score per trajectory instead of all frame scores')
    
    args = parser.parse_args()
    
    # Import and load model
    from src.models.cosmos_world import CosmosWorld
    import torch
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CosmosWorld(
        use_unet=args.use_unet,
        use_svd=args.use_svd,
        svd_compression_ratio=args.svd_compression_ratio if args.use_svd else None
    )
    
    # Initialize LPIPS if needed for hybrid scoring
    if args.score_type == 'hybrid':
        try:
            import lpips
            model._lpips_fn = lpips.LPIPS(net='alex').to(device)
            model._lpips_fn.eval()
            print("LPIPS initialized successfully")
        except ImportError:
            print("Warning: lpips not available, hybrid scoring may be limited")
    
    checkpoint = torch.load(args.model_checkpoint, map_location=device)
    
    # Load checkpoint with strict=False to ignore unexpected keys
    try:
        model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint, strict=False)
        print("Model loaded successfully (some keys were ignored)")
    except Exception as e:
        print(f"Warning: Error loading state dict: {e}")
        # Try loading just the main model weights
        if 'state_dict' in checkpoint:
            # Filter out LPIPS-related keys
            filtered_state_dict = {k: v for k, v in checkpoint['state_dict'].items() 
                                 if not k.startswith('_lpips_fn')}
            model.load_state_dict(filtered_state_dict, strict=False)
            print("Model loaded with filtered state dict")
        else:
            # Filter out LPIPS-related keys
            filtered_state_dict = {k: v for k, v in checkpoint.items() 
                                 if not k.startswith('_lpips_fn')}
            model.load_state_dict(filtered_state_dict, strict=False)
            print("Model loaded with filtered state dict")
    
    model = model.to(device)
    model.eval()
    
    # Process videos one at a time for speed (like classification_success.py)
    print("Processing videos one at a time for speed...")
    
    # Collect success scores with incremental saving
    print("Collecting success scores...")
    success_scores = []
    success_video_paths = list(Path(args.success_dir).rglob('*.mp4')) + list(Path(args.success_dir).rglob('*.avi'))
    print(f"Found {len(success_video_paths)} success videos")
    
    # Create output directory for intermediate results
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    success_cache_file = output_dir / f"success_scores_{args.score_type}.npy"
    ood_cache_file = output_dir / f"ood_scores_{args.score_type}.npy"
    
    # Load existing results if available
    if success_cache_file.exists():
        print(f"Loading cached success scores from {success_cache_file}")
        success_scores = list(np.load(success_cache_file, allow_pickle=True))
        print(f"Loaded {len(success_scores)} cached success videos")
    
    # Process remaining success videos
    for i, video_path in enumerate(tqdm(success_video_paths, desc="Processing success videos")):
        if i < len(success_scores) and success_scores[i] is not None:
            print(f"Skipping {video_path.name} - already processed")
            continue
            
        print(f"Processing {video_path.name} ({i+1}/{len(success_video_paths)})")
        scores = extract_scores_from_video_direct(model, video_path, args.score_type, args.frame_skip, args.validation_stride, args.max_frames_per_video)
        
        if scores is not None and len(scores) > 0:
            if i >= len(success_scores):
                success_scores.append(scores)
            else:
                success_scores[i] = scores
            
            # Save incrementally every 5 videos
            if (i + 1) % 5 == 0:
                np.save(success_cache_file, success_scores, allow_pickle=True)
                print(f"Saved progress: {i+1}/{len(success_video_paths)} success videos processed")
        else:
            if i >= len(success_scores):
                success_scores.append(None)
            else:
                success_scores[i] = None
    
    # Final save of success scores
    np.save(success_cache_file, success_scores, allow_pickle=True)
    print(f"Completed success videos: {len([s for s in success_scores if s is not None])}/{len(success_video_paths)}")
    
    # Collect OOD scores with incremental saving
    print("Collecting OOD scores...")
    ood_scores = []
    ood_video_paths = list(Path(args.ood_dir).rglob('*.mp4')) + list(Path(args.ood_dir).rglob('*.avi'))
    print(f"Found {len(ood_video_paths)} OOD videos")
    
    # Load existing OOD results if available
    if ood_cache_file.exists():
        print(f"Loading cached OOD scores from {ood_cache_file}")
        ood_scores = list(np.load(ood_cache_file, allow_pickle=True))
        print(f"Loaded {len(ood_scores)} cached OOD videos")
    
    # Process remaining OOD videos
    for i, video_path in enumerate(tqdm(ood_video_paths, desc="Processing OOD videos")):
        if i < len(ood_scores) and ood_scores[i] is not None:
            print(f"Skipping {video_path.name} - already processed")
            continue
            
        print(f"Processing {video_path.name} ({i+1}/{len(ood_video_paths)})")
        scores = extract_scores_from_video_direct(model, video_path, args.score_type, args.frame_skip, args.validation_stride, args.max_frames_per_video)
        
        if scores is not None and len(scores) > 0:
            if i >= len(ood_scores):
                ood_scores.append(scores)
            else:
                ood_scores[i] = scores
        else:
            if i >= len(ood_scores):
                ood_scores.append(None)  # Placeholder for failed videos
            else:
                ood_scores[i] = None  # Placeholder for failed videos
            
            # Save incrementally every 5 videos
            if (i + 1) % 5 == 0:
                np.save(ood_cache_file, ood_scores, allow_pickle=True)
                print(f"Saved progress: {i+1}/{len(ood_video_paths)} OOD videos processed")
    
    # Final save of OOD scores
    np.save(ood_cache_file, ood_scores, allow_pickle=True)
    print(f"Completed OOD videos: {len([s for s in ood_scores if s is not None])}/{len(ood_video_paths)}")
    
    # Create histogram
    create_simple_histogram(success_scores, ood_scores, args.score_type, args.output, args.bins, args.max_per_trajectory)


if __name__ == "__main__":
    main() 