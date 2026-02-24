import argparse
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
import time

from src.models.cosmos_world import CosmosWorld
from src.data.simple_datasets.multi_video_independent_dataset import MultiVideoIndependentDataModule
import src.utils.config as config
import src.utils.data as data
import src.data.simple_datasets.multi_video_independent_dataset as mv_dataset
mv_dataset.DEBUG = False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize model reconstructions after training.")
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint (.ckpt)')
    parser.add_argument('--video_dir', type=str, required=True, help='Directory containing video file(s)')
    args = parser.parse_args()

    # Find all video files in the directory
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    video_dir = Path(args.video_dir)
    video_paths = [str(p) for p in video_dir.iterdir() if p.suffix.lower() in video_extensions]
    if not video_paths:
        raise FileNotFoundError(f"No video files found in {args.video_dir}")
    # print(f"Found {len(video_paths)} video files: {video_paths}")  # Suppressed debug print

    # Load model
    model = CosmosWorld.load_from_checkpoint(args.checkpoint)
    model.eval()

    # Load data
    dm = MultiVideoIndependentDataModule(
        video_paths=video_paths,
        batch_size=1,
        num_workers=0,
        frame_skip=1,
        debug=False
    )
    dm.setup()
    dl = dm.train_dataloader()

    # Get a batch
    batch = next(iter(dl))
    s_images, s_obs, a, s_images_next, s_obs_next = batch

    # Run model
    with torch.no_grad():
        z_images, z_images_delta, z_images_next, s_images_next_hat = model.forward(s_images, s_obs, a)

    # Visualization (robust axes handling)
    num_rows = 3
    num_cols = model.hparams.num_feeds
    fig, axs = plt.subplots(num_rows, num_cols, figsize=(num_cols * 2.5, num_rows * 2.5))
    if num_rows == 1 and num_cols == 1:
        axs = np.array([[axs]])
    elif num_rows == 1:
        axs = axs[np.newaxis, :]
    elif num_cols == 1:
        axs = axs[:, np.newaxis]

    idx = 0  # Pick a sample from the batch
    for i, key in enumerate(config.FEED_IMAGE_LABELS_TO_USE):
        axs[0, i].imshow(data.denormalize_image(s_images[key][idx].cpu().detach()))
        axs[0, i].set_title(f"Original ({key})")
        axs[0, i].axis('off')
        axs[1, i].imshow(data.denormalize_image(s_images_next[key][idx].cpu().detach()))
        axs[1, i].set_title(f"Next ({key})")
        axs[1, i].axis('off')
        axs[2, i].imshow(data.denormalize_image(s_images_next_hat[key][idx].cpu().detach()))
        axs[2, i].set_title(f"Reconstructed ({key})")
        axs[2, i].axis('off')

    plt.tight_layout()
    # Save to nicely named folder with timestamp
    output_dir = Path("visualization_outputs")
    output_dir.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_path = output_dir / f"reconstruction_visualization_{timestamp}.png"
    plt.savefig(output_path)
    print(f"Saved visualization to {output_path}")
    # plt.show()  # Disabled for headless environments 