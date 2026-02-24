#!/usr/bin/env python3
"""
Reconstruct videos using a trained world model for visual sanity checking.

Loads a trained CosmosWorld checkpoint and runs each video through the model,
saving side-by-side or reconstructed-only output videos. Useful for verifying
that the model has learned to predict frames accurately.

Usage:
    python scripts/inference/reconstruct_videos.py \
        --model_checkpoint path/to/model.ckpt \
        --video_dir examples/success/train \
        --output_dir outputs/reconstructions
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Add project root to path so 'src' is importable when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import cv2
import numpy as np
import torch

from src.models.cosmos_world import CosmosWorld
import src.utils.config as config


def reconstruct_videos(model, video_dir, output_dir, max_videos=None):
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    video_paths = sorted([str(p) for p in video_dir.iterdir() if p.suffix.lower() in video_extensions])
    if not video_paths:
        print(f"No video files found in {video_dir}")
        return
    if max_videos:
        video_paths = video_paths[:max_videos]

    model_device = next(model.parameters()).device
    model.eval()

    for vid_idx, video_path in enumerate(video_paths):
        print(f"Reconstructing video {vid_idx+1}/{len(video_paths)}: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()

        if len(frames) < 2:
            print(f"  [WARNING] Not enough frames, skipping.")
            continue

        reconstructed_frames = []
        for i in range(len(frames) - 1):
            current_resized = cv2.resize(frames[i], (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
            next_resized = cv2.resize(frames[i+1], (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))

            current_tensor = torch.from_numpy(current_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            next_tensor = torch.from_numpy(next_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            s_obs = torch.zeros((1, config.STATE_OBS_DIM), dtype=torch.float32)
            a = torch.zeros((1, config.ACTION_DIM), dtype=torch.float32)

            current_tensor = current_tensor.to(model_device)
            next_tensor = next_tensor.to(model_device)
            s_obs = s_obs.to(model_device)
            a = a.to(model_device)

            s_images = {label: current_tensor for label in config.FEED_IMAGE_LABELS_TO_USE}
            s_images_next = {label: next_tensor for label in config.FEED_IMAGE_LABELS_TO_USE}

            with torch.no_grad():
                z_images, z_images_delta, z_images_next, s_images_next_hat = model.forward(s_images, s_obs, a)

            rec = s_images_next_hat[config.FEED_IMAGE_LABELS_TO_USE[0]][0].permute(1, 2, 0).cpu().numpy()
            rec = np.clip(rec * 255, 0, 255).astype(np.uint8)
            reconstructed_frames.append(rec)

        video_name = Path(video_path).stem
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        out_path = output_dir / f"reconstructed_{video_name}_{timestamp}.mp4"
        h, w, _ = reconstructed_frames[0].shape
        out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), 25, (w, h))
        for frame in reconstructed_frames:
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        out.release()
        print(f"  Saved: {out_path}")

    print(f"\nAll reconstructions saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Reconstruct videos using a trained world model (sanity check).")
    parser.add_argument('--model_checkpoint', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--video_dir', type=str, required=True, help='Directory of videos to reconstruct')
    parser.add_argument('--output_dir', type=str, default='outputs/reconstructions', help='Directory to save reconstructed videos (default: outputs/reconstructions)')
    parser.add_argument('--max_videos', type=int, default=None, help='Max number of videos to reconstruct (default: all)')
    args = parser.parse_args()

    if not os.path.exists(args.model_checkpoint):
        print(f"Error: Checkpoint not found: {args.model_checkpoint}")
        exit(1)
    if not os.path.isdir(args.video_dir):
        print(f"Error: Video directory not found: {args.video_dir}")
        exit(1)

    # Load model
    if torch.cuda.is_available():
        model = CosmosWorld.load_from_checkpoint(args.model_checkpoint)
        model = model.cuda()
    else:
        model = CosmosWorld.load_from_checkpoint(args.model_checkpoint, map_location=torch.device('cpu'))

    reconstruct_videos(model, args.video_dir, args.output_dir, max_videos=args.max_videos)


if __name__ == "__main__":
    main()
