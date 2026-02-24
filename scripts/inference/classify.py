#!/usr/bin/env python3
"""
Score test videos for OOD-ness using saved conformal prediction bands.

Loads CP bands produced by calibrate.py, runs test videos through the model,
and flags videos as OOD if their scores exceed the calibration thresholds.

Usage:
    python scripts/inference/score_ood.py \
        --model_checkpoint path/to/model.ckpt \
        --test_dir examples/known_failure/test \
        --bands_dir cp_bands \
        --output_dir ood_results
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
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
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class VideoData:
    video_path: str
    latents: np.ndarray
    model_scores: Dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class VideoScore:
    video_path: str
    max_score: float
    is_ood: bool
    exceeding_frames: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def list_videos(root: Path) -> List[Path]:
    exts = ('.mp4', '.avi', '.mov', '.mkv', '.MP4', '.MOV')
    return sorted([p for p in root.rglob('*') if p.suffix in exts])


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
                  need_model_scores: bool) -> Optional[VideoData]:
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
# Per-frame scoring functions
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
# Output helpers
# ---------------------------------------------------------------------------

def save_metric_results(metric_name: str, calib_scores: np.ndarray,
                        test_results: List[VideoScore], threshold: float,
                        output_dir: Path, alpha: float):
    metric_dir = output_dir / metric_name
    metric_dir.mkdir(parents=True, exist_ok=True)

    # Results CSV
    csv_path = metric_dir / 'results.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['video_path', 'max_score', 'is_ood', 'num_exceeding_frames', 'exceeding_frames'])
        for r in test_results:
            frames_str = ','.join(str(f) for f in r.exceeding_frames) if r.exceeding_frames else ''
            w.writerow([r.video_path, f'{r.max_score:.6f}', int(r.is_ood),
                        len(r.exceeding_frames), frames_str])

    # Histogram: calibration vs test
    plt.figure(figsize=(8, 5))
    test_scores = np.array([r.max_score for r in test_results]) if test_results else np.array([])
    all_scores = np.concatenate([calib_scores, test_scores]) if test_scores.size > 0 else calib_scores
    use_log = all_scores.size > 0 and np.max(all_scores) > 100 * (np.median(all_scores) + 1e-12)
    if use_log:
        # Log-scale bins for heavily skewed distributions (e.g. Mahalanobis)
        pos_scores = all_scores[all_scores > 0]
        if pos_scores.size > 0:
            log_bins = np.logspace(np.log10(pos_scores.min()), np.log10(pos_scores.max()), 30)
        else:
            log_bins = 30
        if calib_scores.size > 0:
            plt.hist(calib_scores[calib_scores > 0], bins=log_bins,
                     alpha=0.6, density=True, label='Calibration')
        if test_scores.size > 0:
            plt.hist(test_scores[test_scores > 0], bins=log_bins,
                     alpha=0.6, density=True, label='Test')
        plt.xscale('log')
    else:
        if calib_scores.size > 0:
            plt.hist(calib_scores, bins=max(10, len(calib_scores) // 2),
                     alpha=0.6, density=True, label='Calibration')
        if test_scores.size > 0:
            plt.hist(test_scores, bins=max(10, len(test_scores) // 2),
                     alpha=0.6, density=True, label='Test')
    plt.axvline(threshold, linestyle='--', color='red',
                label=f'Threshold ({(1 - alpha) * 100:.0f}th pct)')
    plt.xlabel('Score')
    plt.ylabel('Density')
    plt.title(f'{metric_name} distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(metric_dir / 'distribution.png', dpi=150, bbox_inches='tight')
    plt.close()


def save_summary_csv(all_test_results: Dict[str, List[VideoScore]], output_dir: Path):
    if not all_test_results:
        return

    first_metric = next(iter(all_test_results))
    video_paths = [r.video_path for r in all_test_results[first_metric]]
    metrics = list(all_test_results.keys())

    csv_path = output_dir / 'summary.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        header = ['video_path']
        for m in metrics:
            header.extend([f'{m}_score', f'{m}_ood', f'{m}_num_exceeding'])
        w.writerow(header)

        for i, vp in enumerate(video_paths):
            row = [vp]
            for m in metrics:
                r = all_test_results[m][i]
                row.extend([f'{r.max_score:.6f}', int(r.is_ood), len(r.exceeding_frames)])
            w.writerow(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Score test videos for OOD-ness using saved CP bands')
    parser.add_argument('--model_checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--test_dir', type=str, required=True,
                        help='Directory of test videos to score')
    parser.add_argument('--bands_dir', type=str, required=True,
                        help='Directory of CP bands from calibrate.py')
    parser.add_argument('--output_dir', type=str, default='ood_results',
                        help='Output directory for results (default: ood_results)')
    parser.add_argument('--metrics', type=str, default=None,
                        help='Comma-separated metric names to score (default: all from bands_dir)')
    args = parser.parse_args()

    bands_dir = Path(args.bands_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    # Determine which metrics to score
    if args.metrics:
        selected_metrics = [m.strip() for m in args.metrics.split(',')]
        invalid = [m for m in selected_metrics if m not in available_metrics]
        if invalid:
            print(f'Error: Metrics {invalid} not in bands_dir. Available: {available_metrics}')
            sys.exit(1)
    else:
        selected_metrics = available_metrics

    need_model_scores = bool(set(selected_metrics) & MODEL_OUTPUT_METRICS)

    # --- Load calibration data ---
    # Thresholds per metric
    thresholds = {}
    calib_scores_per_metric = {}
    for metric in selected_metrics:
        metric_dir = bands_dir / metric
        thresh_path = metric_dir / 'threshold.txt'
        scores_path = metric_dir / 'calibration_scores.npy'

        if not thresh_path.exists():
            print(f'Error: No threshold for {metric} in {bands_dir}')
            sys.exit(1)

        with open(thresh_path) as f:
            thresholds[metric] = float(f.read().strip())
        calib_scores_per_metric[metric] = np.load(scores_path)

    # Calibration statistics for latent-based metrics
    calib_stats = {}
    stats_path = bands_dir / 'calibration_stats.npz'
    if stats_path.exists():
        loaded = np.load(stats_path)
        calib_stats = {k: loaded[k] for k in loaded.files}

    print(f'Loaded CP bands from: {bands_dir}')
    print(f'Metrics: {selected_metrics}')
    print(f'Alpha: {alpha} ({(1 - alpha) * 100:.0f}th percentile threshold)')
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

    # --- Process test videos ---
    test_dir = Path(args.test_dir)
    test_videos = list_videos(test_dir)
    print(f'\nFound {len(test_videos)} test videos')

    if len(test_videos) == 0:
        print(f'Error: No videos found in {test_dir}')
        sys.exit(1)

    print('\n=== Processing test videos ===')
    test_data: List[VideoData] = []
    for vp in tqdm(test_videos, desc='Test', unit='video'):
        vd = process_video(model, str(vp), frame_skip, need_model_scores)
        if vd is not None:
            vd.latents = ensure_length_300(vd.latents)
            test_data.append(vd)

    # --- Score per metric ---
    all_test_results: Dict[str, List[VideoScore]] = {}

    for metric in selected_metrics:
        threshold = thresholds[metric]
        print(f'\n=== Scoring: {metric} (threshold: {threshold:.6f}) ===')

        test_results: List[VideoScore] = []
        for vd in test_data:
            per_frame = compute_per_frame_scores(vd, metric, calib_stats, window_size)
            if per_frame is not None:
                score = aggregate_video_score(per_frame, metric, window_size)
                is_ood = bool(score > threshold)
                exceeding = np.where(per_frame > threshold)[0].tolist()
                test_results.append(VideoScore(vd.video_path, score, is_ood, exceeding))

        all_test_results[metric] = test_results

        ood_count = sum(1 for r in test_results if r.is_ood)
        total = len(test_results)
        pct = (ood_count / total * 100) if total > 0 else 0
        print(f'  OOD detected: {ood_count}/{total} ({pct:.1f}%)')

        # Save per-metric results + histogram
        save_metric_results(metric, calib_scores_per_metric[metric],
                            test_results, threshold, output_dir, alpha)

    # --- Summary ---
    save_summary_csv(all_test_results, output_dir)

    print(f'\n=== Done ===')
    print(f'Results saved to: {output_dir}/')
    for metric in selected_metrics:
        print(f'  {metric}/results.csv, distribution.png')
    print(f'  summary.csv')


if __name__ == '__main__':
    main()
