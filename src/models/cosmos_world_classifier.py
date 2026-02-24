from huggingface_hub import login, snapshot_download
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import matplotlib as mpl
import tempfile
import wandb
import math
import piq
from sklearn.manifold import TSNE
from PIL import Image
from tqdm.auto import tqdm
import io
import time
from cosmos_tokenizer.video_lib import CausalVideoTokenizer
from cosmos_tokenizer.image_lib import ImageTokenizer
from sklearn.decomposition import TruncatedSVD

from src.models.general import SSIMLoss, _check_batch_shape_and_keys
import src.utils.config as config
import src.utils.logging as logging
import src.utils.data as data
from src.data.complex_datasets.trajectory import Trajectory

from src.models.latent_world import LatentWorld
from src.models.unet_autoencoder import UNetAutoencoder
from src.models.svd_autoencoder import SVDAutoencoder

class CosmosWorldClassifier(pl.LightningModule):
    """
    Video binary classification model using NVIDIA Cosmos tokenizer and world modeling.
    
    This model combines NVIDIA's pre-trained Cosmos tokenizer with custom world modeling
    components to classify videos as success (0) or failure (1). It supports multiple
    synchronized video feeds and optional compression layers.
    
    Architecture:
        Input Images → Cosmos Encoder → (Optional Compression) → Latent World → 
        Classification Head → Binary Logit
    
    Args:
        num_feeds (int): Number of synchronized video feeds to process
        lr (float): Learning rate for training
        use_unet (bool): Whether to use UNet compression layer
        use_svd (bool): Whether to use SVD compression layer
        svd_compression_ratio (float): Compression ratio for SVD (if use_svd=True)
    
    Example:
        >>> model = CosmosWorldClassifier(num_feeds=4, use_unet=True, use_svd=False)
        >>> logits = model(x_images, x_obs, a)
    """
    def __init__(
        self, 
        num_feeds=config.NUM_FEEDS,
        lr=config.LEARNING_RATE,
        use_unet=False,
        use_svd=False,
        svd_compression_ratio=None,
    ):
        super().__init__()
        self.save_hyperparameters()

        # These are the options for the cosmos backbone
        model_names = [
            "Cosmos-0.1-Tokenizer-CI16x16",
        ]
        # Download everything
        for model_name in model_names:
            hf_repo = f"nvidia/{model_name}"
            local_dir = f"{logging.get_assets_folder()}/pretrained_cosmos_ckpts/{model_name}"
            # Check if it exists
            if not os.path.exists(local_dir):
                # Download the model
                os.makedirs(local_dir, exist_ok=True)
                print(f"Downloading {model_name} to {local_dir}...")
                snapshot_download(repo_id=hf_repo, local_dir=local_dir)
        
        cosmos_model_name = "Cosmos-0.1-Tokenizer-CI16x16"
        
        # Check if CUDA is available and set device accordingly
        import torch
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
            print("CUDA not available, using CPU for Cosmos models")
        
        self.cosmos_encoder = ImageTokenizer(
            checkpoint_enc=f'{logging.get_assets_folder()}/pretrained_cosmos_ckpts/{cosmos_model_name}/encoder.jit',
            device=device
        )
        self.cosmos_decoder = ImageTokenizer(
            checkpoint_dec=f'{logging.get_assets_folder()}/pretrained_cosmos_ckpts/{cosmos_model_name}/decoder.jit',
            device=device
        )
        spatial_compression = (16, 16)
        self.cosmos_compressed_height = config.FEED_IMAGE_HEIGHT // spatial_compression[0]
        self.cosmos_compressed_width = config.FEED_IMAGE_WIDTH // spatial_compression[1]
        self.cosmos_channels = 16 
        self.single_cosmos_latent_shape = (self.cosmos_channels, self.cosmos_compressed_height, self.cosmos_compressed_width)
        self.combined_cosmos_latent_shape = (self.cosmos_channels * num_feeds, self.cosmos_compressed_height, self.cosmos_compressed_width)

        # Don't want to train the NVIDIA models, so freeze them
        for param in self.cosmos_encoder.parameters():
            param.requires_grad = False
        for param in self.cosmos_decoder.parameters():
            param.requires_grad = False
        self.cosmos_encoder.eval()
        self.cosmos_decoder.eval()

        # To clarify, up to here it's like this:
        # - images come in, we cosmos encode them
        # - we get a latent representation of each of the images
        # - we stack them in the channels dimension
        # - the shape is now 'combined_cosmos_latent_shape' 
        
        # We could predict the world model right now, but further compression is likely needed
        final_latent_shape = self.combined_cosmos_latent_shape

        if use_unet:
            # Create a Unet that reduces the size of the latent space
            self.unet = UNetAutoencoder(
                input_output_dim=final_latent_shape,
                compressed_dim=(self.cosmos_channels//2, self.cosmos_compressed_height//2, self.cosmos_compressed_width//2),
            )
            # The final shape is now different
            final_latent_shape = self.unet.compressed_dim
            print(f"Latent shape after unet compression: {self.unet.compressed_dim}")

        if use_svd:
            if svd_compression_ratio is None:
                raise ValueError("svd_compression_ratio must be provided when use_svd=True")
            # Create a svd autoencoder
            self.svd = SVDAutoencoder(
                input_output_dim=final_latent_shape,
                spatial_compression_ratio=svd_compression_ratio,
            )
            # The final shape is now different
            final_latent_shape = self.svd.compressed_dim
            print(f"Latent shape after svd compression: {self.svd.compressed_dim}")
            print(f"SVD compression ratio: {svd_compression_ratio}")

        # Can now save the final
        self.final_latent_shape = final_latent_shape

        # Now we need a latent world predictor
        self.latent_world = LatentWorld(
            input_output_dim=final_latent_shape,
            action_dim=config.ACTION_DIM,
            state_obs_dim=config.STATE_OBS_DIM,
        )            

        # Add classification head
        # Flatten the latent representation for classification
        flattened_dim = np.prod(final_latent_shape)
        self.classifier = nn.Sequential(
            nn.Linear(flattened_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),  # Increased dropout for stronger regularization
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),  # Increased dropout for stronger regularization
            nn.Linear(128, 1)  # Single logit for binary classification
            # nn.Linear(flattened_dim, 128),
            # nn.ReLU(),
            # nn.Dropout(0.5),  # Increased dropout for stronger regularization
            # nn.Linear(128, 1)  # Single logit for binary classification
        )

        # Binary cross entropy with logits loss
        self.loss_fn = nn.BCEWithLogitsLoss()

        # Makes it easy to determine device later on
        self._dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, x_images, x_obs, a):
        # Ensure that all data is on the same device as the model
        x_images = { key: x_images[key].to(self._dummy_param.device) for key in config.FEED_IMAGE_LABELS_TO_USE }
        x_obs = x_obs.to(self._dummy_param.device)
        a = a.to(self._dummy_param.device)
        B = x_obs.shape[0]

        # Cosmos encode all the images
        cosmos_images = { key: self.cosmos_encoder.encode(x_images[key].to(torch.bfloat16))[0].to(torch.float32) for key in config.FEED_IMAGE_LABELS_TO_USE }
        
        for key in config.FEED_IMAGE_LABELS_TO_USE:
            # Ensure that the output is the right size
            assert cosmos_images[key].shape == (B, *self.single_cosmos_latent_shape), f"Expected cosmos_images[{key}] shape {(B, *self.single_cosmos_latent_shape)}, got {cosmos_images[key].shape}"
        
        # Now stack them in the channels dimension
        cosmos_images_stacked = torch.cat([cosmos_images[key] for key in config.FEED_IMAGE_LABELS_TO_USE], dim=1)
        assert cosmos_images_stacked.shape == (B, *self.combined_cosmos_latent_shape), f"Expected cosmos_images_stacked shape {(B, *self.combined_cosmos_latent_shape)}, got {cosmos_images_stacked.shape}"

        # These images will now be compressed           
        z = cosmos_images_stacked

        # If the unet was requested, encode with it
        if self.hparams.use_unet:  # type: ignore
            z, unet_skips = self.unet.encode(z)
            assert z.shape == (B, *self.unet.compressed_dim), f"Expected z shape {(B, *self.unet.compressed_dim)}, got {z.shape}"
        
        # If the svd was requested, encode with it
        if self.hparams.use_svd:  # type: ignore
            z, Vt_w_trunc, Vt_h_trunc = self.svd.encode(z)
            assert z.shape == (B, *self.svd.compressed_dim), f"Expected z shape {(B, *self.svd.compressed_dim)}, got {z.shape}"

        # Pass through the latent world
        z_next, z_delta = self.latent_world(z, x_obs, a)
        assert z.shape == (B, *self.final_latent_shape), f"z shape: {z.shape}, expected: {(B, *self.final_latent_shape)}"
        assert z_next.shape == (B, *self.final_latent_shape), f"z_next shape: {z_next.shape}, expected: {(B, *self.final_latent_shape)}"
        assert z_delta.shape == (B, *self.final_latent_shape), f"z_delta shape: {z_delta.shape}, expected: {(B, *self.final_latent_shape)}"

        # Use the final latent representation for classification
        # Flatten the latent representation
        z_flat = z_next.view(B, -1)
        
        # Pass through classification head
        logits = self.classifier(z_flat)
        
        return logits.squeeze(-1)  # Remove last dimension to get (B,)

    def _generic_step(self, batch, batch_idx, name):
        # Check the batch shape and keys and put into a s, a, s' format
        s_images, s_obs, a, s_images_next, s_obs_next, labels = _check_batch_shape_and_keys_classifier(batch)

        # Get the classification logits
        logits = self.forward(s_images, s_obs, a)

        # Compute binary cross entropy loss
        loss = self.loss_fn(logits, labels.float())

        # Compute accuracy
        predictions = (logits > 0).float()
        accuracy = (predictions == labels).float().mean()

        # This helper logs metrics consistently 
        def log_metric(metric_name, metric_val):
            self.log(f"{name}/{metric_name}", metric_val, prog_bar=True, logger=True, on_epoch=True)

        # Log metrics
        log_metric("loss", loss)
        log_metric("accuracy", accuracy)
        
        # Log some statistics about the logits
        log_metric("logits_mean", logits.mean())
        log_metric("logits_std", logits.std())
        
        return {
            "loss": loss,
            "accuracy": accuracy,
            "logits": logits.detach()
        }

    def get_device(self):
        return self._dummy_param.device
    
    def training_step(self, batch, batch_idx):
        return self._generic_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self._generic_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        return self._generic_step(batch, batch_idx, "test")

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)  # type: ignore
        
        # Add learning rate scheduler for better convergence
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,  # Reduce LR by half when plateau is reached
            patience=10,  # Wait 10 epochs before reducing LR
            min_lr=1e-7   # Minimum learning rate
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",  # Monitor validation loss
                "frequency": 1  # Check every epoch
            }
        }


def _check_batch_shape_and_keys_classifier(batch):
    """
    Check batch shape and keys for classifier training.
    Expects batch to contain: s_images, s_obs, a, s_images_next, s_obs_next, labels
    """
    if isinstance(batch, dict):
        # If batch is already a dict, extract the components
        s_images = batch['s_images']
        s_obs = batch['s_obs']
        a = batch['a']
        s_images_next = batch['s_images_next']
        s_obs_next = batch['s_obs_next']
        labels = batch['labels']
    else:
        # If batch is a list/tuple, unpack it
        s_images, s_obs, a, s_images_next, s_obs_next, labels = batch
    
    return s_images, s_obs, a, s_images_next, s_obs_next, labels 