#!/usr/bin/env python3
"""
Compute conformal prediction bands from calibration (success) videos.

Loads a trained CosmosWorld model, runs calibration videos through it, and
computes per-metric conformal prediction thresholds. Saves everything needed
for score_ood.py to score new test videos.

Usage:
    # All metrics
    python scripts/inference/calibrate.py \
        --model_checkpoint path/to/model.ckpt \
        --calibration_dir examples/success/test \
        --output_dir cp_bands

    # Specific metrics only
    python scripts/inference/calibrate.py \
        --model_checkpoint path/to/model.ckpt \
        --calibration_dir examples/success/test \
        --output_dir cp_bands \
        --metrics reconstruction_error,mahalanobis \
        --alpha 0.1

Available metrics:
    reconstruction_error   MSE between predicted and actual next frame
    training_loss          Model's training loss score (latent + perceptual + center)
    mahalanobis            Mahalanobis distance from calibration distribution
    l2_to_mean             L2 distance to calibration mean
    cosine_to_mean         1 - cosine similarity to calibration mean direction
    latent_pred_error      Temporal prediction error (||z_t - z_{t-1}||)
    latent_std             Temporal variability (mean per-dim std in window)
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import src.utils.config as config
import src.utils.data as data
from src.models.cosmos_world import CosmosWorld


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_METRICS = [
    'reconstruction_error',
    'training_loss',
    'mahalanobis',
    'l2_to_mean',
    'cosine_to_mean',
    'latent_pred_error',
    'latent_std',
]

MODEL_OUTPUT_METRICS = {'reconstruction_error', 'training_loss'}
LATENT_METRICS = {'mahalanobis', 'l2_to_mean', 'cosine_to_mean',
                  'latent_pred_error', 'latent_std'}
WINDOWED_METRICS = {'l2_to_mean', 'cosine_to_mean',
                    'latent_pred_error', 'latent_std'}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class VideoData:
    """Extracted data from a single video."""
    video_path: str
    latents: np.ndarray                          # (T, D)
    model_scores: Dict[str, np.ndarray] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def list_videos(root: Path) -> List[Path]:
    exts = ('.mp4', '.avi', '.mov', '.mkv', '.MP4', '.MOV')
    return sorted([p for p in root.rglob('*') if p.suffix in exts])


def ensure_length_300(arr: np.ndarray) -> np.ndarray:
    """Trim/pad to exactly 300 frames."""
    T = arr.shape[0]
    if T > 300:
        return arr[-300:]
    if T < 300:
        pad = np.repeat(arr[-1:, ...], 300 - T, axis=0)
        return np.concatenate([arr, pad], axis=0)
    return arr


def rolling_reduce(values: np.ndarray, window_size: int, reducer: str = 'mean') -> np.ndarray:
    """Sliding window aggregation over a 1D score array."""
    T = values.shape[0]
    if T < window_size:
        pad = np.repeat(values[-1:], window_size - T, axis=0)
        values = np.concatenate([values, pad], axis=0)
        T = values.shape[0]
    out = []
    for i in range(T - window_size + 1):
        w = values[i:i + window_size]
        if reducer == 'mean':
            out.append(float(w.mean()))
        else:
            out.append(float(w.max()))
    return np.asarray(out, dtype=np.float32)


def compute_threshold(calibration_scores: np.ndarray, alpha: float) -> float:
    """Conformal threshold at (1-alpha) quantile."""
    if calibration_scores.size == 0:
        return float('inf')
    q = 100.0 * (1.0 - alpha)
    try:
        return float(np.percentile(calibration_scores, q, method='higher'))
    except TypeError:
        return float(np.percentile(calibration_scores, q, interpolation='higher'))


# ---------------------------------------------------------------------------
# Video processing
# ---------------------------------------------------------------------------

def process_video(model, video_path: str, frame_skip: int,
                  need_model_scores: bool) -> Optional[VideoData]:
    """Run a single video through the model, extracting latents and model-output scores."""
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

    if len(frames) < frame_skip + 1:
        print(f'  [WARNING] Not enough frames in {video_path}, skipping.')
        return None

    device = next(model.parameters()).device
    feed_label = config.FEED_IMAGE_LABELS_TO_USE[0]

    latents = []
    recon_errors = []
    training_loss_scores = []

    with torch.no_grad():
        for i in range(0, len(frames) - frame_skip, frame_skip):
            f0 = data.normalize_image(frames[i]).unsqueeze(0).to(device)
            f1 = data.normalize_image(frames[i + frame_skip]).unsqueeze(0).to(device)
            s_obs = torch.zeros((1, config.STATE_OBS_DIM), dtype=torch.float32, device=device)
            a = torch.zeros((1, config.ACTION_DIM), dtype=torch.float32, device=device)
            s_images = {feed_label: f0}
            s_images_next = {feed_label: f1}

            z_images, z_images_delta, z_images_next, x_images_next_hat = model(s_images, s_obs, a)

            z_flat = z_images.view(z_images.shape[0], -1)
            latents.append(z_flat.cpu().numpy().flatten())

            if need_model_scores:
                recon = x_images_next_hat[feed_label][0].detach().cpu()
                target = f1[0].detach().cpu()
                mse = torch.mean((recon - target) ** 2).item()
                recon_errors.append(mse)

                hybrid_score = model.compute_hybrid_gauge_anomaly_score(
                    s_images_next, x_images_next_hat, z_images, z_images_next, s_images
                )
                training_loss_scores.append(hybrid_score[0].detach().cpu().item())

    if len(latents) == 0:
        return None

    model_scores = {}
    if need_model_scores:
        model_scores['reconstruction_error'] = np.array(recon_errors)
        model_scores['training_loss'] = np.array(training_loss_scores)

    return VideoData(
        video_path=str(video_path),
        latents=np.array(latents),
        model_scores=model_scores,
    )


# ---------------------------------------------------------------------------
# Calibration statistics
# ---------------------------------------------------------------------------

def compute_calibration_stats(all_calib_latents: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute statistics needed by latent-based metrics."""
    stats = {}

    mu = all_calib_latents.mean(axis=0)
    stats['mean'] = mu

    cov = np.cov(all_calib_latents.T)
    stats['cov_inv'] = np.linalg.inv(cov)

    Z_normed = all_calib_latents / (np.linalg.norm(all_calib_latents, axis=1, keepdims=True) + 1e-8)
    mu_dir = Z_normed.mean(axis=0)
    mu_dir /= (np.linalg.norm(mu_dir) + 1e-8)
    stats['unit_dir'] = mu_dir

    return stats


# ---------------------------------------------------------------------------
# Per-frame scoring functions (exact logic from existing scripts)
# ---------------------------------------------------------------------------

def score_mahalanobis(latents: np.ndarray, mean: np.ndarray, cov_inv: np.ndarray) -> np.ndarray:
    Z = latents.reshape(latents.shape[0], -1)
    diff = Z - mean
    return np.sum(diff @ cov_inv * diff, axis=1)


def score_l2_to_mean(latents: np.ndarray, mean: np.ndarray) -> np.ndarray:
    Z = latents.reshape(latents.shape[0], -1)
    diff = Z - mean[None, :]
    return np.linalg.norm(diff, axis=1)


def score_cosine_to_mean(latents: np.ndarray, unit_dir: np.ndarray) -> np.ndarray:
    Z = latents.reshape(latents.shape[0], -1)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    cos = Z @ unit_dir
    return 1.0 - np.clip(cos, -1.0, 1.0)


def score_latent_pred_error(latents: np.ndarray) -> np.ndarray:
    Z = latents.reshape(latents.shape[0], -1)
    if Z.shape[0] < 2:
        return np.zeros((1,), dtype=np.float32)
    diffs = Z[1:] - Z[:-1]
    return np.linalg.norm(diffs, axis=1)


def score_latent_std(latents: np.ndarray, window_size: int) -> np.ndarray:
    if latents.ndim < 2:
        raise ValueError(f'Expected latents with time as first dim, got shape {latents.shape}')
    T = latents.shape[0]
    if T < window_size:
        pad_count = window_size - T
        latents = np.concatenate([latents, np.repeat(latents[-1:, ...], pad_count, axis=0)], axis=0)
        T = latents.shape[0]
    Z = latents.reshape(T, -1)
    if window_size <= 1:
        return np.full((T,), 1e-8, dtype=np.float32)
    scores = []
    for i in range(T - window_size + 1):
        W = Z[i:i + window_size, :]
        std_vec = W.std(axis=0, ddof=1)
        scores.append(float(std_vec.mean()))
    return np.asarray(scores, dtype=np.float32)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_video_score(per_frame_scores: np.ndarray, metric_name: str,
                          window_size: int) -> float:
    if per_frame_scores.size == 0:
        return 0.0
    if metric_name in MODEL_OUTPUT_METRICS or metric_name == 'mahalanobis':
        return float(per_frame_scores.max())
    elif metric_name == 'latent_std':
        return float(per_frame_scores.max())
    elif metric_name in WINDOWED_METRICS:
        win_scores = rolling_reduce(per_frame_scores, window_size, 'mean')
        return float(win_scores.max())
    else:
        return float(per_frame_scores.max())


def compute_per_frame_scores(vd: VideoData, metric: str,
                             calib_stats: Dict[str, np.ndarray],
                             window_size: int) -> Optional[np.ndarray]:
    if metric in MODEL_OUTPUT_METRICS:
        return vd.model_scores.get(metric)
    elif metric == 'mahalanobis':
        return score_mahalanobis(vd.latents, calib_stats['mean'], calib_stats['cov_inv'])
    elif metric == 'l2_to_mean':
        return score_l2_to_mean(vd.latents, calib_stats['mean'])
    elif metric == 'cosine_to_mean':
        return score_cosine_to_mean(vd.latents, calib_stats['unit_dir'])
    elif metric == 'latent_pred_error':
        return score_latent_pred_error(vd.latents)
    elif metric == 'latent_std':
        return score_latent_std(vd.latents, window_size)
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Compute conformal prediction bands from calibration videos',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='\n'.join([
            'Available metrics:',
            '  reconstruction_error   MSE between predicted and actual next frame',
            '  training_loss          Training loss score (latent + perceptual + center)',
            '  mahalanobis            Mahalanobis distance from calibration distribution',
            '  l2_to_mean             L2 distance to calibration mean',
            '  cosine_to_mean         1 - cosine similarity to calibration mean direction',
            '  latent_pred_error      Temporal prediction error (||z_t - z_{t-1}||)',
            '  latent_std             Temporal variability (mean per-dim std in window)',
        ]))
    parser.add_argument('--model_checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--calibration_dir', type=str, required=True,
                        help='Directory of calibration (success) videos')
    parser.add_argument('--output_dir', type=str, default='cp_bands',
                        help='Output directory for CP bands (default: cp_bands)')
    parser.add_argument('--metrics', type=str, default='all',
                        help='Comma-separated metric names, or "all" (default: all)')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Significance level; 0.05 = 95th percentile threshold (default: 0.05)')
    parser.add_argument('--frame_skip', type=int, default=1,
                        help='Frame skip interval, should match training (default: 1)')
    parser.add_argument('--window_size', type=int, default=10,
                        help='Sliding window size for windowed metrics (default: 10)')
    args = parser.parse_args()

    # Parse metrics
    if args.metrics == 'all':
        selected_metrics = list(ALL_METRICS)
    else:
        selected_metrics = [m.strip() for m in args.metrics.split(',')]
        invalid = [m for m in selected_metrics if m not in ALL_METRICS]
        if invalid:
            print(f'Error: Unknown metrics: {invalid}')
            print(f'Available: {ALL_METRICS}')
            sys.exit(1)

    need_model_scores = bool(set(selected_metrics) & MODEL_OUTPUT_METRICS)
    need_latent_stats = bool(set(selected_metrics) & {'mahalanobis', 'l2_to_mean', 'cosine_to_mean'})

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load model ---
    print('Loading model...')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CosmosWorld(use_unet=False, use_svd=False)
    checkpoint = torch.load(args.model_checkpoint, map_location=device)
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    print(f'Model loaded on {device}')

    # --- Enumerate calibration videos ---
    calib_dir = Path(args.calibration_dir)
    calib_videos = list_videos(calib_dir)
    print(f'Found {len(calib_videos)} calibration videos')

    if len(calib_videos) == 0:
        print(f'Error: No videos found in {calib_dir}')
        sys.exit(1)

    print(f'Metrics: {selected_metrics}')
    print(f'Alpha: {args.alpha} ({(1 - args.alpha) * 100:.0f}th percentile threshold)')
    print(f'Frame skip: {args.frame_skip}, Window size: {args.window_size}')
    print()

    # --- Process calibration videos ---
    print('=== Processing calibration videos ===')
    calib_data: List[VideoData] = []
    for vp in tqdm(calib_videos, desc='Calibration', unit='video'):
        vd = process_video(model, str(vp), args.frame_skip, need_model_scores)
        if vd is not None:
            vd.latents = ensure_length_300(vd.latents)
            calib_data.append(vd)

    if not calib_data:
        print('Error: No valid calibration videos processed.')
        sys.exit(1)

    # --- Compute calibration statistics ---
    calib_stats = {}
    if need_latent_stats:
        print('\n=== Computing calibration statistics ===')
        all_calib_latents = np.concatenate([vd.latents for vd in calib_data], axis=0)
        print(f'Calibration latent matrix: {all_calib_latents.shape}')
        calib_stats = compute_calibration_stats(all_calib_latents)
        print('Calibration statistics computed.')

    # Save calibration statistics (needed by score_ood.py for latent-based metrics)
    if calib_stats:
        np.savez(output_dir / 'calibration_stats.npz', **calib_stats)

    # --- Compute thresholds per metric ---
    for metric in selected_metrics:
        print(f'\n=== Computing band: {metric} ===')
        metric_dir = output_dir / metric
        metric_dir.mkdir(parents=True, exist_ok=True)

        calib_video_max_scores = []
        for vd in calib_data:
            per_frame = compute_per_frame_scores(vd, metric, calib_stats, args.window_size)
            if per_frame is not None:
                score = aggregate_video_score(per_frame, metric, args.window_size)
                calib_video_max_scores.append(score)

        calib_scores_arr = np.array(calib_video_max_scores, dtype=np.float32)
        threshold = compute_threshold(calib_scores_arr, args.alpha)

        # Save per-metric outputs
        np.save(metric_dir / 'calibration_scores.npy', calib_scores_arr)
        with open(metric_dir / 'threshold.txt', 'w') as f:
            f.write(f'{threshold:.8f}\n')

        print(f'  Calibration videos: {len(calib_video_max_scores)}')
        print(f'  Threshold ({(1 - args.alpha) * 100:.0f}th pct): {threshold:.6f}')

    # --- Save config ---
    config_data = {
        'alpha': args.alpha,
        'frame_skip': args.frame_skip,
        'window_size': args.window_size,
        'metrics': selected_metrics,
        'model_checkpoint': args.model_checkpoint,
        'calibration_dir': args.calibration_dir,
        'num_calibration_videos': len(calib_data),
    }
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config_data, f, indent=2)

    print(f'\n=== Done ===')
    print(f'CP bands saved to: {output_dir}/')
    print(f'  config.json')
    if calib_stats:
        print(f'  calibration_stats.npz')
    for metric in selected_metrics:
        print(f'  {metric}/calibration_scores.npy, threshold.txt')
    print(f'\nRun classify.py with --bands_dir {output_dir} to score test videos.')


if __name__ == '__main__':
    main()
