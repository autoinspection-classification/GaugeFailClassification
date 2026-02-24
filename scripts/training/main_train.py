import argparse
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import os
import sys
from pathlib import Path
import torch
import cv2
import numpy as np
import time

# Add project root to path so 'src' is importable when running as a script
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.simple_datasets.multi_video_independent_dataset import MultiVideoIndependentDataModule
from src.models.cosmos_world import CosmosWorld
import src.utils.logging as logging_utils
from src.utils.logging import get_timestamp
import src.utils.config as config
import matplotlib.pyplot as plt
import csv

def get_consistent_trainer(max_epochs, model_name, wandb_entity=None, wandb_project=None):
    """
    Create a PyTorch Lightning Trainer with consistent configuration.
    
    Args:
        max_epochs (int): Maximum number of training epochs
        model_name (str): Name of the model for logging and checkpointing
        wandb_entity (str, optional): Weights & Biases entity name
        wandb_project (str, optional): Weights & Biases project name
        
    Returns:
        pl.Trainer: Configured PyTorch Lightning Trainer with early stopping and checkpointing
    """
    import torch
    
    early_stopping_callback = EarlyStopping(
        monitor='val/loss',
        patience=15,  # Good balance for 20 datapoints - not too aggressive, not too lenient
        verbose=True,
        mode='min',
        min_delta=1e-5,  # Even finer detection for larger dataset
    )

    output_path = f'{logging_utils.get_assets_folder()}/models/{model_name}'
    
    # Only set up wandb logger if entity and project are provided
    logger = None
    if wandb_entity and wandb_project:
        logger = logging_utils.get_wandb_logger(wandb_entity, wandb_project, model_name)
    
    # Detect if CUDA is available and choose appropriate accelerator
    if torch.cuda.is_available():
        accelerator = "gpu"
        devices = 1
    else:
        accelerator = "cpu"
        devices = "auto"
        print("CUDA not available, using CPU for training")
    
    return pl.Trainer(
        logger=logger,
        max_epochs=max_epochs,
        gradient_clip_val=1.0,
        num_sanity_val_steps=0,
        default_root_dir=output_path,
        devices=devices,
        accelerator=accelerator,
        val_check_interval=1.0,  # Validate every epoch (default)
        callbacks=[
            ModelCheckpoint(
                dirpath=output_path, 
                filename=f'{model_name}_min_val_loss', 
                monitor='val/loss', 
                mode='min',
                save_top_k=1,
            ),
            early_stopping_callback,
        ],
        log_every_n_steps=1,
        profiler="simple",
    )

def find_video_files(data_dir):
    """
    Find all video files in the given directory.
    
    Args:
        data_dir (str): Path to directory containing video files
        
    Returns:
        list: List of paths to video files
    """
    data_path = Path(data_dir)
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    
    for ext in video_extensions:
        video_files.extend(data_path.glob(f'*{ext}'))
        video_files.extend(data_path.glob(f'*{ext.upper()}'))
    
    if not video_files:
        raise ValueError(f"No video files found in {data_dir}")
    
    return sorted([str(f) for f in video_files])

def reconstruct_videos(model, video_dir, max_videos=None, stride=1):
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    video_dir = Path(video_dir)
    video_paths = [str(p) for p in video_dir.iterdir() if p.suffix.lower() in video_extensions]
    if not video_paths:
        print(f"No video files found in {video_dir}")
        return
    # Apply stride if needed
    if stride > 1:
        video_paths = video_paths[::stride]
    if max_videos:
        video_paths = video_paths[:max_videos]
    model_device = next(model.parameters()).device
    for vid_idx, video_path in enumerate(video_paths):
        print(f"Reconstructing video {vid_idx+1}/{len(video_paths)}: {video_path}")
        # Load frames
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
            print(f"[WARNING] Not enough frames in {video_path} to reconstruct.")
            continue
        reconstructed_frames = []
        for i in range(len(frames) - 1):
            current_frame = frames[i]
            next_frame = frames[i+1]
            current_frame_resized = cv2.resize(current_frame, (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
            next_frame_resized = cv2.resize(next_frame, (config.FEED_IMAGE_WIDTH, config.FEED_IMAGE_HEIGHT))
            current_tensor = torch.from_numpy(current_frame_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            next_tensor = torch.from_numpy(next_frame_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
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
        output_dir = Path("visualization_outputs")
        output_dir.mkdir(exist_ok=True)
        video_name = Path(video_path).stem
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        output_path = output_dir / f"reconstructed_{video_name}_{timestamp}.mp4"
        h, w, _ = reconstructed_frames[0].shape
        out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), 25, (w, h))
        for frame in reconstructed_frames:
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        out.release()
        print(f"Saved reconstructed video to {output_path}")

def main():
    start_time = time.time()
    """
    Main training script for video-based world models.

    Trains on directories of video files with explicit train/val splits.

    Usage:
        # Training
        python main_train.py --train_data_dir /path/to/train --val_data_dir /path/to/val --batch_size 1 --epochs 10

        # Training + sanity check reconstruction
        python main_train.py --train_data_dir /path/to/train --reconstruct_dir /path/to/videos

        # With Weights & Biases logging
        python main_train.py --train_data_dir /path/to/train --wandb_entity your_entity --wandb_project your_project
    """
    parser = argparse.ArgumentParser(description="Train world model on video data.")
    parser.add_argument('--data_dir', type=str, help='Path to directory containing videos (deprecated, use --train_data_dir)')
    parser.add_argument('--train_data_dir', type=str, help='Path to directory containing training videos')
    parser.add_argument('--val_data_dir', type=str, help='Path to directory containing validation videos')
    parser.add_argument('--reconstruct_dir', type=str, help='Optional: directory of videos to reconstruct after training (sanity check)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of DataLoader workers for training')
    parser.add_argument('--val_workers', type=int, default=1, help='Number of DataLoader workers for validation (default: 1)')
    parser.add_argument('--wandb_entity', type=str, help='Weights & Biases entity name (optional)')
    parser.add_argument('--wandb_project', type=str, help='Weights & Biases project name (optional)')
    parser.add_argument('--model_checkpoint', type=str, help='Path to existing model checkpoint to resume training from')
    parser.add_argument('--use_unet', action='store_true', help='Use UNet compression layer (default: False)')
    parser.add_argument('--use_svd', nargs='?', type=float, const=0.5, help='Use SVD compression layer with compression ratio (e.g., 0.5 for 50%% compression, 0.25 for 75%% compression). If no value provided, uses 0.5')
    parser.add_argument('--frame_skip', type=int, default=1, help='Sample every Nth frame (default: 1 = all frames, 2 = every 2nd frame, etc.)')
    parser.add_argument('--validation_stride', type=int, default=3, help='For validation, use every Nth frame pair (default: 3 = every 3rd pair)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay for regularization (default: 1e-4)')
    args = parser.parse_args()

    # Set up data
    train_dir = args.train_data_dir or args.data_dir
    if not train_dir:
        raise ValueError("Provide --train_data_dir with a directory of video files.")
    val_dir = args.val_data_dir or train_dir
    if args.data_dir and not args.train_data_dir:
        print("[WARNING] --data_dir is deprecated. Use --train_data_dir instead.")
    train_video_paths = find_video_files(train_dir)
    val_video_paths = find_video_files(val_dir)
    print(f"Found {len(train_video_paths)} training videos: {train_video_paths}")
    print(f"Found {len(val_video_paths)} validation videos: {val_video_paths}")
    dm = MultiVideoIndependentDataModule(
        video_paths=train_video_paths,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_workers=args.val_workers,
        frame_skip=args.frame_skip,
        validation_stride=args.validation_stride,
    )
    dm.val_video_paths = val_video_paths
    dm.setup()

    # Initialize model and trainer
    desired_model_class = CosmosWorld
    
    # Build model arguments
    model_kwargs = {
        'use_unet': args.use_unet,
        'use_svd': args.use_svd is not None,
        'weight_decay': args.weight_decay,
    }
    
    # Only add svd_compression_ratio if SVD is being used
    if args.use_svd is not None:
        model_kwargs['svd_compression_ratio'] = args.use_svd
    
    model = desired_model_class(**model_kwargs)
    model_name = f"{model.__class__.__name__}_{get_timestamp()}.ckpt"
    
    # Print training configuration
    print(f"Training configuration:")
    print(f"  - Weight decay: {args.weight_decay}")
    print(f"  - Learning rate: {model.hparams.lr}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Training workers: {args.num_workers}")
    print(f"  - Validation workers: {args.val_workers}")
    print(f"  - Frame skip: {args.frame_skip}")
    print(f"  - Validation stride: {args.validation_stride}")
    if args.use_unet:
        print(f"  - Using UNet compression")
    if args.use_svd is not None:
        print(f"  - Using SVD compression with ratio: {args.use_svd}")
    # Generate a unique run folder name
    run_timestamp = get_timestamp()
    run_folder = f"{logging_utils.get_assets_folder()}/models/CosmosWorld/{run_timestamp}"
    os.makedirs(run_folder, exist_ok=True)

    # Update model checkpoint and output paths to use the run_folder
    model_filepath = run_folder

    # Initialize lists to store loss values
    train_losses = []
    val_losses = []

    class LossLoggerCallback(pl.Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            loss = trainer.callback_metrics.get('train/loss')
            if loss is not None:
                train_losses.append(loss.cpu().item() if hasattr(loss, 'cpu') else float(loss))
        def on_validation_epoch_end(self, trainer, pl_module):
            loss = trainer.callback_metrics.get('val/loss')
            if loss is not None:
                val_losses.append(loss.cpu().item() if hasattr(loss, 'cpu') else float(loss))
        def on_train_end(self, trainer, pl_module):
            # Save CSV
            model_name = pl_module.__class__.__name__
            output_dir = f"{logging_utils.get_assets_folder()}/models/{model_name}"
            os.makedirs(output_dir, exist_ok=True)
            csv_path = os.path.join(run_folder, "loss_log.csv")
            with open(csv_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["epoch", "train_loss", "val_loss"])
                for i in range(max(len(train_losses), len(val_losses))):
                    t = train_losses[i] if i < len(train_losses) else ''
                    v = val_losses[i] if i < len(val_losses) else ''
                    writer.writerow([i+1, t, v])
            # Plot
            plt.figure()
            plt.plot(range(1, len(train_losses)+1), train_losses, label='Train Loss')
            plt.plot(range(1, len(val_losses)+1), val_losses, label='Val Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.title('Training and Validation Loss')
            plt.grid(True)
            png_path = os.path.join(run_folder, "loss_curve.png")
            plt.savefig(png_path)
            plt.close()

    trainer = get_consistent_trainer(
        max_epochs=args.epochs, 
        model_name=model.__class__.__name__,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project
    )
    # Add the loss logger callback
    trainer.callbacks.append(LossLoggerCallback())

    # Train
    try:
        trainer.fit(model, datamodule=dm)
    except KeyboardInterrupt:
        print("Training interrupted...")

    # Optional: reconstruct videos as a sanity check
    if args.reconstruct_dir:
        print(f"\nReconstructing videos from {args.reconstruct_dir} for sanity check...")
        reconstruct_videos(model, args.reconstruct_dir)
    end_time = time.time()
    elapsed = end_time - start_time
    print(f"Total run time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")

if __name__ == "__main__":
    main()

# Usage examples:

# Training:
# python main_train.py --train_data_dir examples/success/train --val_data_dir examples/success/train --batch_size 1 --epochs 10 --frame_skip 10

# Training + sanity check reconstruction:
# python main_train.py --train_data_dir examples/success/train --reconstruct_dir examples/success/train --batch_size 1 --epochs 10 --frame_skip 10

# Training with compression:
# python main_train.py --train_data_dir examples/success/train --use_unet --batch_size 1 --epochs 10
# python main_train.py --train_data_dir examples/success/train --use_svd 0.5 --batch_size 1 --epochs 10