#!/usr/bin/env python3
"""
Plot per-frame anomaly scores for a single video against CP thresholds.

Loads saved CP bands from calibrate.py, runs a single video through the model,
and produces a per-metric time-series plot showing exactly which frames exceed
the threshold.

Usage:
    python scripts/inference/plot_video_scores.py \
        --model_checkpoint path/to/model.ckpt \
        --video path/to/video.mp4 \
        --bands_dir cp_bands \
        --output_dir visualization_outputs
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

MODEL_OUTPUT_METRICS = {'reconstruction_error', 'training_loss'}
WINDOWED_METRICS = {'l2_to_mean', 'cosine_to_mean',
                    'latent_pred_error', 'latent_std'}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def ensure_length_300(arr: np.ndarray) -> np.ndarray:
    T = arr.shape[0]
    if T > 300:
        return arr[-300:]
    if T < 300:
        pad = np.repeat(arr[-1:, ...], 300 - T, axis=0)
        return np.concatenate([arr, pad], axis=0)
    return arr


def rolling_reduce(values: np.ndarray, window_size: int, reducer: str = 'mean') -> np.ndarray:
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


# ---------------------------------------------------------------------------
# Video processing
# ---------------------------------------------------------------------------

def process_video(model, video_path: str, frame_skip: int,
                  need_model_scores: bool):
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
        return None, None

    device = next(model.parameters()).device
    feed_label = config.FEED_IMAGE_LABELS_TO_USE[0]

    latents = []
    recon_errors = []
    training_loss_scores = []

    with torch.no_grad():
        for i in tqdm(range(0, len(frames) - frame_skip, frame_skip),
                      desc='Processing frames', unit='pair'):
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
        return None, None

    model_scores = {}
    if need_model_scores:
        model_scores['reconstruction_error'] = np.array(recon_errors)
        model_scores['training_loss'] = np.array(training_loss_scores)

    return np.array(latents), model_scores


# ---------------------------------------------------------------------------
# Per-frame scoring functions
# ---------------------------------------------------------------------------

def score_mahalanobis(latents, mean, cov_inv):
    Z = latents.reshape(latents.shape[0], -1)
    diff = Z - mean
    return np.sum(diff @ cov_inv * diff, axis=1)


def score_l2_to_mean(latents, mean):
    Z = latents.reshape(latents.shape[0], -1)
    diff = Z - mean[None, :]
    return np.linalg.norm(diff, axis=1)


def score_cosine_to_mean(latents, unit_dir):
    Z = latents.reshape(latents.shape[0], -1)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    cos = Z @ unit_dir
    return 1.0 - np.clip(cos, -1.0, 1.0)


def score_latent_pred_error(latents):
    Z = latents.reshape(latents.shape[0], -1)
    if Z.shape[0] < 2:
        return np.zeros((1,), dtype=np.float32)
    diffs = Z[1:] - Z[:-1]
    return np.linalg.norm(diffs, axis=1)


def score_latent_std(latents, window_size):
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


def compute_per_frame_scores(latents, model_scores, metric, calib_stats, window_size):
    if metric in MODEL_OUTPUT_METRICS:
        return model_scores.get(metric)
    elif metric == 'mahalanobis':
        return score_mahalanobis(latents, calib_stats['mean'], calib_stats['cov_inv'])
    elif metric == 'l2_to_mean':
        return score_l2_to_mean(latents, calib_stats['mean'])
    elif metric == 'cosine_to_mean':
        return score_cosine_to_mean(latents, calib_stats['unit_dir'])
    elif metric == 'latent_pred_error':
        return score_latent_pred_error(latents)
    elif metric == 'latent_std':
        return score_latent_std(latents, window_size)
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Plot per-frame anomaly scores for a single video against CP thresholds')
    parser.add_argument('--model_checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--video', type=str, required=True,
                        help='Path to a single video file')
    parser.add_argument('--bands_dir', type=str, required=True,
                        help='Directory of CP bands from calibrate.py')
    parser.add_argument('--output_dir', type=str, default='visualization_outputs',
                        help='Output directory (default: visualization_outputs)')
    parser.add_argument('--metrics', type=str, default=None,
                        help='Comma-separated metric names (default: all from bands_dir)')
    args = parser.parse_args()

    bands_dir = Path(args.bands_dir)
    output_dir = Path(args.output_dir)
    video_path = Path(args.video)

    if not video_path.exists():
        print(f'Error: Video not found: {video_path}')
        sys.exit(1)

    # --- Load calibration config ---
    config_path = bands_dir / 'config.json'
    if not config_path.exists():
        print(f'Error: No config.json found in {bands_dir}. Run calibrate.py first.')
        sys.exit(1)

    with open(config_path) as f:
        cal_config = json.load(f)

    frame_skip = cal_config['frame_skip']
    window_size = cal_config['window_size']
    alpha = cal_config['alpha']
    available_metrics = cal_config['metrics']

    if args.metrics:
        selected_metrics = [m.strip() for m in args.metrics.split(',')]
        invalid = [m for m in selected_metrics if m not in available_metrics]
        if invalid:
            print(f'Error: Metrics {invalid} not in bands_dir. Available: {available_metrics}')
            sys.exit(1)
    else:
        selected_metrics = available_metrics

    # Load thresholds
    thresholds = {}
    for metric in selected_metrics:
        thresh_path = bands_dir / metric / 'threshold.txt'
        if not thresh_path.exists():
            print(f'Error: No threshold for {metric} in {bands_dir}')
            sys.exit(1)
        with open(thresh_path) as f:
            thresholds[metric] = float(f.read().strip())

    # Load calibration statistics
    calib_stats = {}
    stats_path = bands_dir / 'calibration_stats.npz'
    if stats_path.exists():
        loaded = np.load(stats_path)
        calib_stats = {k: loaded[k] for k in loaded.files}

    need_model_scores = bool(set(selected_metrics) & MODEL_OUTPUT_METRICS)

    print(f'Video: {video_path.name}')
    print(f'Metrics: {selected_metrics}')
    print(f'Frame skip: {frame_skip}, Window size: {window_size}')

    # --- Load model ---
    print('\nLoading model...')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CosmosWorld(use_unet=False, use_svd=False)
    checkpoint = torch.load(args.model_checkpoint, map_location=device)
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    print(f'Model loaded on {device}')

    # --- Process video ---
    print('\nProcessing video...')
    latents, model_scores = process_video(model, str(video_path), frame_skip, need_model_scores)

    if latents is None:
        print('Error: Could not process video.')
        sys.exit(1)

    latents = ensure_length_300(latents)
    print(f'Latent sequence: {latents.shape}')

    # --- Compute per-frame scores for each metric ---
    all_scores = {}
    for metric in selected_metrics:
        scores = compute_per_frame_scores(latents, model_scores, metric, calib_stats, window_size)
        if scores is not None:
            all_scores[metric] = scores

    # --- Create output directory ---
    video_name = video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Save per-frame scores CSV ---
    csv_path = output_dir / f'{video_name}_scores.csv'
    max_len = max(len(s) for s in all_scores.values())
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame_idx'] + list(all_scores.keys()))
        for i in range(max_len):
            row = [i]
            for metric in all_scores:
                scores = all_scores[metric]
                row.append(f'{scores[i]:.6f}' if i < len(scores) else '')
            w.writerow(row)
    print(f'\nPer-frame scores saved to: {csv_path}')

    # --- Plot ---
    n_metrics = len(all_scores)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(14, 3.5 * n_metrics),
                             sharex=True, squeeze=False)

    for idx, (metric, scores) in enumerate(all_scores.items()):
        ax = axes[idx, 0]
        threshold = thresholds[metric]
        x = np.arange(len(scores))

        # Plot scores
        ax.plot(x, scores, color='#2196F3', linewidth=1.2, label='Score')

        # Threshold line
        ax.axhline(threshold, color='red', linestyle='--', linewidth=1.5,
                    label=f'Threshold ({(1 - alpha) * 100:.0f}th pct): {threshold:.4f}')

        # Shade frames exceeding threshold
        exceed_mask = scores > threshold
        if np.any(exceed_mask):
            ax.fill_between(x, scores, threshold,
                            where=exceed_mask, color='red', alpha=0.2)
            # Mark first exceedance
            first_exceed = np.argmax(exceed_mask)
            ax.axvline(first_exceed, color='orange', linestyle=':', linewidth=1,
                       label=f'First exceedance: frame {first_exceed}')

        n_exceed = int(np.sum(exceed_mask))
        ax.set_ylabel('Score')
        ax.set_title(f'{metric}  ({n_exceed}/{len(scores)} frames exceed threshold)')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel('Frame index')
    fig.suptitle(f'{video_name}', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    plot_path = output_dir / f'{video_name}_scores.png'
    fig.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Plot saved to: {plot_path}')

    # --- Print summary ---
    print(f'\n=== Summary ===')
    for metric, scores in all_scores.items():
        threshold = thresholds[metric]
        max_score = float(scores.max())
        n_exceed = int(np.sum(scores > threshold))
        status = 'OOD' if max_score > threshold else 'IN-DISTRIBUTION'
        print(f'  {metric}: max={max_score:.6f}, threshold={threshold:.6f}, '
              f'exceeding={n_exceed}/{len(scores)} -> {status}')


if __name__ == '__main__':
    main()
