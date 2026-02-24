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

# Login to HF - Note: You need to set your HF_TOKEN in environment or create keys.py
# login(token=keys_utils.HF_TOKEN, add_to_git_credential=False)

class CosmosWorld(pl.LightningModule):
    """
    Video anomaly detection model using NVIDIA Cosmos tokenizer and world modeling.
    
    This model combines NVIDIA's pre-trained Cosmos tokenizer with custom world modeling
    components to predict future video frames and detect anomalies. It supports multiple
    synchronized video feeds and optional compression layers.
    
    Architecture:
        Input Images → Cosmos Encoder → (Optional Compression) → Latent World → 
        (Optional Decompression) → Cosmos Decoder → Output Images
    
    Args:
        num_feeds (int): Number of synchronized video feeds to process
        lr (float): Learning rate for training
        use_unet (bool): Whether to use UNet compression layer
        use_svd (bool): Whether to use SVD compression layer
    
    Example:
        >>> model = CosmosWorld(num_feeds=4, use_unet=True, use_svd=False)
        >>> z_images, z_delta, z_next, s_next_hat = model(x_images, x_obs, a)
    """
    def __init__(
        self, 
        num_feeds=config.NUM_FEEDS,
        lr=config.LEARNING_RATE,
        weight_decay=1e-4,
        use_unet=False,
        use_svd=False,
        svd_compression_ratio=None,
    ):
        super().__init__()
        self.save_hyperparameters()

        # These are the options for the cosmos backbone
        model_names = [
            # "Cosmos-0.1-Tokenizer-CI8x8",
            "Cosmos-0.1-Tokenizer-CI16x16",
            # "Cosmos-0.1-Tokenizer-CV4x8x8",
            # "Cosmos-0.1-Tokenizer-CV8x8x8",
            # "Cosmos-0.1-Tokenizer-CV8x16x16",
            # "Cosmos-0.1-Tokenizer-DI8x8",
            # "Cosmos-0.1-Tokenizer-DI16x16",
            # "Cosmos-0.1-Tokenizer-DV4x8x8",
            # "Cosmos-0.1-Tokenizer-DV8x8x8",
            # "Cosmos-0.1-Tokenizer-DV8x16x16",
            # # 1.0s
            # "Cosmos-1.0-Tokenizer-CV8x8x8",
            # "Cosmos-1.0-Tokenizer-DV8x16x16",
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
        # I --> images, with the reported spatial compression in the height and width dimensions
        # V --> video, with the reported spatial compression in the temporal, height and width dimensions
        # C --> continuous
        # D --> discrete
        # We don't want temporal compression, so we'll use an image model, and we want continuous
        # latents, so we'll use the continuous model, with the max compression possible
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

        # From: https://huggingface.co/nvidia/Cosmos-0.1-Tokenizer-CI16x16
        # When we pass an input of shape 
        # [B, C, H, W] to the encoder, it will be compressed to
        # [B, 16, H / spatial_compression[0], W / spatial_compression[1]], and vice versa for
        # the decoder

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
        # print(f"Latent shape before any requested additional compression: {final_latent_shape}")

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

        self.loss_computer_mse = nn.MSELoss(reduction='mean')
        self.loss_computer_ssim = SSIMLoss()
        self.loss_computer_weighted = lambda x, y: self.loss_computer_mse(x, y) + 1 * self.loss_computer_ssim(x, y)

        # Makes it easy to determine device later on
        self._dummy_param = nn.Parameter(torch.empty(0))

        # Put on the right device
        # self.cosmos_encoder.to(self._dummy_param.device)
        # self.cosmos_decoder.to(self._dummy_param.device)
        # self.latent_world.to(self._dummy_param.device)

    def forward(self, x_images, x_obs, a):
        # print("[forward] start")
        # Ensure that all data is on the same device as the model
        x_images = { key: x_images[key].to(self._dummy_param.device) for key in config.FEED_IMAGE_LABELS_TO_USE }
        x_obs = x_obs.to(self._dummy_param.device)
        a = a.to(self._dummy_param.device)
        B = x_obs.shape[0]
        # print("[forward] after device move")

        # Cosmos encode all the images
        cosmos_images = { key: self.cosmos_encoder.encode(x_images[key].to(torch.bfloat16))[0].to(torch.float32) for key in config.FEED_IMAGE_LABELS_TO_USE }
        # print("[forward] after cosmos encode")
        for key in config.FEED_IMAGE_LABELS_TO_USE:
            # Ensure that the output is the right size
            assert cosmos_images[key].shape == (B, *self.single_cosmos_latent_shape), f"Expected cosmos_images[{key}] shape {(B, *self.single_cosmos_latent_shape)}, got {cosmos_images[key].shape}"
        
        # Now stack them in the channels dimension
        cosmos_images_stacked = torch.cat([cosmos_images[key] for key in config.FEED_IMAGE_LABELS_TO_USE], dim=1)
        # print("[forward] after stack")
        assert cosmos_images_stacked.shape == (B, *self.combined_cosmos_latent_shape), f"Expected cosmos_images_stacked shape {(B, *self.combined_cosmos_latent_shape)}, got {cosmos_images_stacked.shape}"

        # These images will now be compressed           
        z = cosmos_images_stacked

        # If the unet was requested, encode with it
        if self.hparams.use_unet:  # type: ignore
            z, unet_skips = self.unet.encode(z)
            # print("[forward] after unet encode")
            assert z.shape == (B, *self.unet.compressed_dim), f"Expected z shape {(B, *self.unet.compressed_dim)}, got {z.shape}"
        
        # If the svd was requested, encode with it
        if self.hparams.use_svd:  # type: ignore
            z, Vt_w_trunc, Vt_h_trunc = self.svd.encode(z)
            # print("[forward] after svd encode")
            assert z.shape == (B, *self.svd.compressed_dim), f"Expected z shape {(B, *self.svd.compressed_dim)}, got {z.shape}"

        # Pass through the latent world
        # print("[forward] before latent world")
        z_next, z_delta = self.latent_world(z, x_obs, a)
        # print("[forward] after latent world")
        # print("[forward] before assertion 1 (z)")
        # print("z shape:", z.shape, "expected:", (B, *self.final_latent_shape))
        assert z.shape == (B, *self.final_latent_shape), f"z shape: {z.shape}, expected: {(B, *self.final_latent_shape)}"
        # print("[forward] after assertion 1 (z)")
        # print("[forward] before assertion 2 (z_next)")
        # print("z_next shape:", z_next.shape, "expected:", (B, *self.final_latent_shape))
        assert z_next.shape == (B, *self.final_latent_shape), f"z_next shape: {z_next.shape}, expected: {(B, *self.final_latent_shape)}"
        # print("[forward] after assertion 2 (z_next)")
        # print("[forward] before assertion 3 (z_delta)")
        # print("z_delta shape:", z_delta.shape, "expected:", (B, *self.final_latent_shape))
        assert z_delta.shape == (B, *self.final_latent_shape), f"z_delta shape: {z_delta.shape}, expected: {(B, *self.final_latent_shape)}"
        # print("[forward] after assertion 3 (z_delta)")

        # Now we need to decode the latents back into images
        # If the svd was used, decode with it
        if self.hparams.use_svd:  # type: ignore
            # print("[forward] before svd decode")
            z_next = self.svd.decode(z_next, Vt_w_trunc, Vt_h_trunc)
            # print("[forward] after svd decode")
            # print("z_next shape after svd decode:", z_next.shape)
            assert z_next.shape == (B, *self.svd.input_output_dim), f"z_next shape after svd decode: {z_next.shape}, expected: {(B, *self.svd.input_output_dim)}"

        # If the unet was used, decode with it
        if self.hparams.use_unet:  # type: ignore
            # print("[forward] before unet decode")
            z_next = self.unet.decode(z_next, unet_skips)
            # print("[forward] after unet decode")
            # print("z_next shape after unet decode:", z_next.shape)
            assert z_next.shape == (B, *self.unet.input_output_dim), f"z_next shape after unet decode: {z_next.shape}, expected: {(B, *self.unet.input_output_dim)}"

        # These uncompressed images can now be cosmos-decoded
        z_cosmos_next_stacked = z_next
        # print("[forward] before unstack")
        cosmos_latents_next = {}
        for i, key in enumerate(config.FEED_IMAGE_LABELS_TO_USE):
            C = self.cosmos_channels
            cosmos_latents_next[key] = z_cosmos_next_stacked[:, i*C:(i+1)*C, :, :].reshape(B, *self.single_cosmos_latent_shape)
        # print("[forward] after unstack")
        
        # Now decode the latents back into images
        x_images_next = {}
        for key in config.FEED_IMAGE_LABELS_TO_USE:
            latents = cosmos_latents_next[key].to(torch.bfloat16)
            # print(f"[forward] before cosmos decode for {key}")
            # Under the hood the decode function has a torch.no_grad() context manager:
            # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/image_lib.py,
            # so we work around that
            x_images_next[key] = self.cosmos_decoder._dec_model(latents)  # type: ignore
            x_images_next[key] = x_images_next[key].to(torch.float32)
            # print(f"[forward] after cosmos decode for {key}")
            # print(f"x_images_next[{key}] shape after decode:", x_images_next[key].shape)
            assert x_images_next[key].shape == (B, *config.FEED_IMAGE_SHAPE), f"Expected x_images_next[{key}] shape {(B, *config.FEED_IMAGE_SHAPE)}, got {x_images_next[key].shape}"

        # print("[forward] end")
        # Return the z_t, z_t+1, and the reconstructed images (note that the z's returned are the deepest z's)
        return z, z_delta, z_next, x_images_next

    def forward_chen_baselines(self, x_images_t, x_images_t_plus_1, x_obs_t, a_t):
        """
        Forward pass that outputs all required tensors for Chen et al. baseline anomaly scores.
        
        Args:
            x_images_t: Current frame images
            x_images_t_plus_1: Actual next frame images  
            x_obs_t: Current observations
            a_t: Action taken between t and t+1
            
        Returns:
            dict containing:
                'z_t': latent encoding of current frame
                'z_t_plus_1_enc': latent encoding of actual next frame
                'z_t_plus_1_pred': predicted latent of next frame
                'x_t_plus_1_pred': reconstructed next frame from prediction
                'x_t_plus_1_actual': actual next frame (for convenience)
                'a_t': action (for convenience)
                'mu': predicted mean for z_t_plus_1 (optional, for predictive variance)
                'sigma': predicted std for z_t_plus_1 (optional, for NLL)
        """
        # Ensure all data is on the same device
        x_images_t = {key: x_images_t[key].to(self._dummy_param.device) for key in config.FEED_IMAGE_LABELS_TO_USE}
        x_images_t_plus_1 = {key: x_images_t_plus_1[key].to(self._dummy_param.device) for key in config.FEED_IMAGE_LABELS_TO_USE}
        x_obs_t = x_obs_t.to(self._dummy_param.device)
        a_t = a_t.to(self._dummy_param.device)
        B = x_obs_t.shape[0]
        
        # 1. Encode current frame to get z_t
        cosmos_images_t = {key: self.cosmos_encoder.encode(x_images_t[key].to(torch.bfloat16))[0].to(torch.float32) 
                          for key in config.FEED_IMAGE_LABELS_TO_USE}
        cosmos_images_t_stacked = torch.cat([cosmos_images_t[key] for key in config.FEED_IMAGE_LABELS_TO_USE], dim=1)
        
        z_t = cosmos_images_t_stacked
        if self.hparams.use_unet:  # type: ignore
            z_t, unet_skips_t = self.unet.encode(z_t)
        if self.hparams.use_svd:  # type: ignore
            z_t, Vt_w_trunc_t, Vt_h_trunc_t = self.svd.encode(z_t)
        
        # 2. Encode actual next frame to get z_t_plus_1_enc
        cosmos_images_t_plus_1 = {key: self.cosmos_encoder.encode(x_images_t_plus_1[key].to(torch.bfloat16))[0].to(torch.float32) 
                                 for key in config.FEED_IMAGE_LABELS_TO_USE}
        cosmos_images_t_plus_1_stacked = torch.cat([cosmos_images_t_plus_1[key] for key in config.FEED_IMAGE_LABELS_TO_USE], dim=1)
        
        z_t_plus_1_enc = cosmos_images_t_plus_1_stacked
        if self.hparams.use_unet:  # type: ignore
            z_t_plus_1_enc, unet_skips_t_plus_1 = self.unet.encode(z_t_plus_1_enc)
        if self.hparams.use_svd:  # type: ignore
            z_t_plus_1_enc, Vt_w_trunc_t_plus_1, Vt_h_trunc_t_plus_1 = self.svd.encode(z_t_plus_1_enc)
        
        # 3. Predict next latent using dynamics model to get z_t_plus_1_pred
        z_t_plus_1_pred, z_delta = self.latent_world(z_t, x_obs_t, a_t)
        
        # 4. Decode predicted latent to get x_t_plus_1_pred
        z_next_for_decode = z_t_plus_1_pred.clone()
        
        # Reverse the compression layers for decoding
        if self.hparams.use_svd:  # type: ignore
            z_next_for_decode = self.svd.decode(z_next_for_decode, Vt_w_trunc_t, Vt_h_trunc_t)
        if self.hparams.use_unet:  # type: ignore
            z_next_for_decode = self.unet.decode(z_next_for_decode, unet_skips_t)
        
        # Cosmos decode to get reconstructed images
        cosmos_latents_next = {}
        for i, key in enumerate(config.FEED_IMAGE_LABELS_TO_USE):
            C = self.cosmos_channels
            cosmos_latents_next[key] = z_next_for_decode[:, i*C:(i+1)*C, :, :].reshape(B, *self.single_cosmos_latent_shape)
        
        x_t_plus_1_pred = {}
        for key in config.FEED_IMAGE_LABELS_TO_USE:
            latents = cosmos_latents_next[key].to(torch.bfloat16)
            x_t_plus_1_pred[key] = self.cosmos_decoder._dec_model(latents)  # type: ignore
            x_t_plus_1_pred[key] = x_t_plus_1_pred[key].to(torch.float32)
        
        # 5. Optional: Compute mu and sigma for predictive variance/NLL baselines
        # For now, we'll use the prediction as mu and compute sigma from training statistics
        mu = z_t_plus_1_pred  # Mean prediction
        
        # Simple approach: use fixed sigma based on training dynamics
        # In a more sophisticated implementation, you'd learn this
        sigma = torch.ones_like(z_t_plus_1_pred) * 0.1  # Fixed small variance
        
        return {
            'z_t': z_t,
            'z_t_plus_1_enc': z_t_plus_1_enc,
            'z_t_plus_1_pred': z_t_plus_1_pred,
            'x_t_plus_1_pred': x_t_plus_1_pred,
            'x_t_plus_1_actual': x_images_t_plus_1,
            'a_t': a_t,
            'mu': mu,
            'sigma': sigma,
            'z_delta': z_delta
        }

    def compute_gauge_presence_anomaly_score(self, z_images, z_images_next, s_images, s_images_next):
        """
        Compute anomaly score based on gauge presence/visibility in latent space.
        
        This method detects when gauges go out of view or are partially occluded
        by analyzing activation magnitudes and spatial feature presence in the
        Cosmos latent representations.
        
        Args:
            z_images: Current latent representations (B, C, H, W)
            z_images_next: Next latent representations (B, C, H, W)
            s_images: Current input images (for fallback analysis)
            s_images_next: Next input images (for fallback analysis)
            
        Returns:
            anomaly_score: Higher values indicate gauge absence/occlusion
        """
        B, C, H, W = z_images.shape
        
        # 1. Activation magnitude analysis
        current_magnitude = torch.norm(z_images, dim=1)  # (B, H, W)
        next_magnitude = torch.norm(z_images_next, dim=1)  # (B, H, W)
        
        # Sudden drops in activation magnitude indicate object disappearance
        magnitude_drop = F.relu(current_magnitude - next_magnitude)
        magnitude_anomaly = magnitude_drop.mean(dim=(-2, -1))  # (B,)
        
        # 2. Spatial feature presence (focus on center region where gauge typically is)
        center_h_start, center_h_end = H//4, 3*H//4
        center_w_start, center_w_end = W//4, 3*W//4
        
        # Extract center region activations
        center_current = z_images[:, :, center_h_start:center_h_end, center_w_start:center_w_end]
        center_next = z_images_next[:, :, center_h_start:center_h_end, center_w_start:center_w_end]
        
        # Low activations in center region = potential gauge absence
        center_presence_current = torch.norm(center_current, dim=1).mean(dim=(-2, -1))  # (B,)
        center_presence_next = torch.norm(center_next, dim=1).mean(dim=(-2, -1))  # (B,)
        
        # Inverse presence score (low presence = high anomaly)
        presence_anomaly_current = 1.0 / (center_presence_current + 1e-6)
        presence_anomaly_next = 1.0 / (center_presence_next + 1e-6)
        
        # 3. Edge/feature detection in latent space
        def compute_edge_strength(z):
            grad_h = torch.diff(z, dim=-2, prepend=z[..., :1, :])
            grad_w = torch.diff(z, dim=-1, prepend=z[..., :, :1])
            edge_strength = torch.sqrt(grad_h**2 + grad_w**2)
            return edge_strength.mean(dim=(1, 2, 3))  # (B,)
        
        edge_strength_current = compute_edge_strength(z_images)
        edge_strength_next = compute_edge_strength(z_images_next)
        edge_drop = F.relu(edge_strength_current - edge_strength_next)
        
        # 4. Combine anomaly signals
        total_anomaly = (
            magnitude_anomaly * 0.4 +  # Activation magnitude changes
            presence_anomaly_current * 0.3 +  # Current frame gauge presence
            presence_anomaly_next * 0.2 +     # Next frame gauge presence  
            edge_drop * 0.1                   # Edge feature changes
        )
        
        return total_anomaly  # (B,)

    def compute_hybrid_gauge_anomaly_score(self, x_images_actual, x_images_pred, z_images_current, z_images_predicted, s_images=None, z_images_actual_encoded=None):
        """
        Compute hybrid anomaly score combining latent prediction error, perceptual error, and center region analysis.
        
        This method combines (ChatGPT's recommendation):
        1. Latent prediction error (primary) - dynamics prediction quality
        2. Perceptual reconstruction error (secondary) - semantic readability  
        3. Center region analysis (tertiary) - spatial gauge presence
        
        Args:
            x_images_actual: Actual next frame images
            x_images_pred: Predicted next frame images
            z_images_current: Current latent representations
            z_images_predicted: Predicted next latent representations
            s_images: Current input images (for fallback analysis)
            z_images_actual_encoded: Actual encoded next frame latents (optional, computed if None)
            
        Returns:
            anomaly_score: Combined latent + perceptual + center anomaly score
        """
        try:
            import lpips
        except ImportError:
            print("Warning: lpips not available, falling back to MSE")
            # Fallback to standard gauge presence score
            return self.compute_gauge_presence_anomaly_score(z_images_current, z_images_predicted, s_images, x_images_actual)
        
        # Initialize LPIPS if not already done
        if not hasattr(self, '_lpips_fn'):
            self._lpips_fn = lpips.LPIPS(net='alex').to(self._dummy_param.device)
            self._lpips_fn.eval()
        
        B, C, H, W = z_images_current.shape
        feed_label = config.FEED_IMAGE_LABELS_TO_USE[0]
        
        # 1. Compute latent prediction error (primary signal)
        if z_images_actual_encoded is None:
            # Encode the actual next frame if not provided
            cosmos_images_actual = {key: self.cosmos_encoder.encode(x_images_actual[key].to(torch.bfloat16))[0].to(torch.float32) 
                                  for key in config.FEED_IMAGE_LABELS_TO_USE}
            cosmos_images_actual_stacked = torch.cat([cosmos_images_actual[key] for key in config.FEED_IMAGE_LABELS_TO_USE], dim=1)
            
            z_images_actual_encoded = cosmos_images_actual_stacked
            if self.hparams.use_unet:  # type: ignore
                z_images_actual_encoded, _ = self.unet.encode(z_images_actual_encoded)
            if self.hparams.use_svd:  # type: ignore
                z_images_actual_encoded, _, _ = self.svd.encode(z_images_actual_encoded)
        
        # Latent prediction error: how well did we predict the next latent state?
        latent_pred_error = F.mse_loss(z_images_predicted, z_images_actual_encoded, reduction='none').mean(dim=(1,2,3))  # (B,)
        
        # 2. Perceptual reconstruction error (secondary signal)
        with torch.no_grad():
            # LPIPS expects images in [-1, 1] range
            actual_norm = x_images_actual[feed_label] * 2.0 - 1.0
            pred_norm = x_images_pred[feed_label] * 2.0 - 1.0
            
            # Compute perceptual distance
            perceptual_error = self._lpips_fn(pred_norm, actual_norm).squeeze()  # (B,)
        
        # 3. Center region analysis (tertiary signal)
        center_h_start, center_h_end = H//4, 3*H//4
        center_w_start, center_w_end = W//4, 3*W//4
        
        # Extract center region activations from current frame
        center_current = z_images_current[:, :, center_h_start:center_h_end, center_w_start:center_w_end]
        
        # Compute center region presence score
        center_activation = torch.norm(center_current, dim=1).mean(dim=(-2, -1))  # (B,)
        
        # Low activations = potential gauge absence (invert to get error signal)
        center_error = 1.0 / (center_activation + 1e-6)
        
        # 4. Combine scores with ChatGPT's recommended weights
        # latent_pred_error + 0.5*perceptual_error + 0.01*center_error
        combined_score = (
            latent_pred_error * 1.0 +          # Dynamics prediction (primary)
            perceptual_error * 0.5 +           # Semantic quality (secondary)  
            center_error * 0.01                # Spatial presence (tertiary)
        )
        
        return combined_score  # (B,)

    def compute_mahalanobis_anomaly_score(self, z_images, z_images_next, s_images, s_images_next, 
                                         reference_mean=None, reference_cov=None):
        """
        Compute anomaly score using Mahalanobis distance in latent space.
        
        This method computes the Mahalanobis distance between the predicted and actual
        latent representations, accounting for the covariance structure of the data.
        Higher values indicate more anomalous predictions.
        
        Args:
            z_images: Current latent representations (B, C, H, W)
            z_images_next: Next latent representations (B, C, H, W)
            s_images: Current input images (for fallback analysis)
            s_images_next: Next input images (for fallback analysis)
            reference_mean: Reference mean for Mahalanobis distance (if None, computed from current batch)
            reference_cov: Reference covariance for Mahalanobis distance (if None, computed from current batch)
            
        Returns:
            anomaly_score: Mahalanobis distance-based anomaly score (B,)
        """
        B, C, H, W = z_images.shape
        
        # Flatten latent representations to (B, C*H*W) for covariance computation
        z_flat = z_images.view(B, -1)  # (B, C*H*W)
        z_next_flat = z_images_next.view(B, -1)  # (B, C*H*W)
        
        # Compute the difference vector
        z_diff = z_next_flat - z_flat  # (B, C*H*W)
        
        # Use provided reference statistics or compute from current batch
        if reference_mean is None:
            reference_mean = z_diff.mean(dim=0, keepdim=True)  # (1, C*H*W)
        
        if reference_cov is None:
            # Compute covariance matrix from current batch
            z_diff_centered = z_diff - reference_mean  # (B, C*H*W)
            reference_cov = torch.matmul(z_diff_centered.T, z_diff_centered) / (B - 1)  # (C*H*W, C*H*W)
            # Add small regularization to ensure positive definiteness
            reference_cov += torch.eye(reference_cov.shape[0], device=reference_cov.device) * 1e-6
        
        # Center the difference vector
        z_diff_centered = z_diff - reference_mean  # (B, C*H*W)
        
        # Compute Mahalanobis distance: sqrt((x-μ)ᵀ Σ⁻¹ (x-μ))
        try:
            # Use Cholesky decomposition for numerical stability
            L = torch.linalg.cholesky(reference_cov)  # L where LLᵀ = Σ
            # Solve L⁻¹(x-μ) = y
            y = torch.triangular_solve(z_diff_centered.T, L, upper=False)[0]  # (C*H*W, B)
            # Mahalanobis distance = ||y||₂
            mahal_dist = torch.norm(y, dim=0)  # (B,)
        except torch.linalg.LinAlgError:
            # Fallback to pseudo-inverse if Cholesky fails
            try:
                # Use pseudo-inverse for numerical stability
                cov_inv = torch.linalg.pinv(reference_cov, rcond=1e-6)
                mahal_dist = torch.sqrt(torch.sum(z_diff_centered * torch.matmul(z_diff_centered, cov_inv), dim=1))
            except:
                # Final fallback to Euclidean distance
                print("Warning: Mahalanobis computation failed, falling back to Euclidean distance")
                mahal_dist = torch.norm(z_diff_centered, dim=1)
        
        return mahal_dist  # (B,)

    def _generic_step(self, batch, batch_idx, name):
        print(f"[_generic_step] start {batch_idx}")
        # Check the batch shape and keys and put into a s, a, s' format
        s_images, s_obs, a, s_images_next, s_obs_next = _check_batch_shape_and_keys(batch)
        print(f"[_generic_step] after check_batch_shape_and_keys {batch_idx}")

        # Get the next step predictions
        z_images, z_images_delta, z_images_next, s_images_next_hat = self.forward(s_images, s_obs, a)
        print(f"[_generic_step] after forward {batch_idx}")

        # # NOTE this is for saving data for Liam
        # # What epoch is this?
        # epoch = self.current_epoch
        # if epoch == 16:
        #     # Create the folder for the name if it doesn't exist
        #     os.makedirs(f"{logging.get_assets_folder()}/embeddings/{name}/", exist_ok=True)
        #     # Save the latent space representations to a file, as a .pt file
        #     torch.save({
        #         "embeddings": z_images.detach().cpu(),
        #     }, f"{logging.get_assets_folder()}/embeddings/{name}/batch_{batch_idx}.pt")

        # This helper logs metrics consistently 
        def log_metric(metric_name, metric_val):
            self.log(f"{name}/{metric_name}", metric_val, prog_bar=True, logger=True, on_epoch=True)

        # See how close s_images_next are to s_images_next_hat
        reconstruction_error = 0
        reconstruction_error_cross_step = 0
        for key in config.FEED_IMAGE_LABELS_TO_USE:
            # Get the reconstruction error for the next step prediction (want this to be zero), 
            # and also check how far away we are from the previous timestep (want this to be small, not necessarily zero)
            reconstruction_error += self.loss_computer_weighted(
                s_images_next[key], # truth
                s_images_next_hat[key], # prediction
            )
            reconstruction_error_cross_step += self.loss_computer_weighted(
                s_images[key], # truth
                s_images_next_hat[key], # prediction
            )
        reconstruction_error /= len(config.FEED_IMAGE_LABELS_TO_USE)
        reconstruction_error_cross_step /= len(config.FEED_IMAGE_LABELS_TO_USE)
        
        # Compute hybrid gauge anomaly score (latent prediction + perceptual + center)
        hybrid_anomaly_score = self.compute_hybrid_gauge_anomaly_score(
            s_images_next, s_images_next_hat, z_images, z_images_next, s_images
        ).mean()  # Average over batch
        
        # When we reconstruct the loss we want the MSE of the next step prediction 
        # to be less than the MSE of the cross step prediction, and we want to 
        # minimize the reconstruction error
        reconstruction_error_delta = reconstruction_error - reconstruction_error_cross_step # If positive, then the reconstruction is more like the cross step than the next step (bad)
        
        # Combine traditional reconstruction loss with hybrid gauge anomaly detection
        # During training on success videos, hybrid_anomaly_score should be low
        loss_total = reconstruction_error + reconstruction_error_delta * 1 + hybrid_anomaly_score * 0.5

        # Monitor a few things
        log_metric("loss", loss_total)
        log_metric("reconstruction_error", reconstruction_error)
        log_metric("reconstruction_error_cross_step", reconstruction_error_cross_step)
        log_metric("reconstruction_error_delta", reconstruction_error_delta)
        log_metric("hybrid_anomaly_score", hybrid_anomaly_score)
        # The z delta should not be zero (otherwise we're just predicting what we're putting in)
        # TODO regularization
        log_metric("z_delta_mean", z_images_delta.mean())
        log_metric("z_delta_var", torch.var(z_images_delta).mean())
        # We also want to check in on the mean and the variance of the predictions in
        # the latent space
        log_metric("latent_mean", z_images.mean())
        log_metric("latent_var", torch.var(z_images).mean())
        log_metric("latent_next_mean", z_images_next.mean())
        log_metric("latent_next_var", torch.var(z_images_next).mean())

        # If we're validating or training, we want to log the images for specific batch(es) in the epoch
        # (Commented out to avoid plotting during training)
        # if (name == "val" or name == "train") and batch_idx % 100 == 0:
        #     # Pick a single instance in the batch randomly
        #     batch_size = s_obs.shape[0]
        #     idx = np.random.randint(0, batch_size)
        #
        #     # Top row will be the original images
        #     # Middle row will be the next images
        #     # Bottom row will be the reconstructed next images
        #     num_rows = 3
        #     num_cols = self.hparams.num_feeds  # type: ignore
        #     fig, axs = plt.subplots(num_rows, num_cols, figsize=(num_cols * 2.5, num_rows * 2.5))
        #     # Ensure axs is always 2D for consistent indexing
        #     if num_rows == 1 and num_cols == 1:
        #         axs = np.array([[axs]])
        #     elif num_rows == 1:
        #         axs = axs[np.newaxis, :]
        #     elif num_cols == 1:
        #         axs = axs[:, np.newaxis]
        #     # First row is original images
        #     # Images are (C,H,W), and we need to permute them to (H,W,C) for plotting
        #     for i, key in enumerate(config.FEED_IMAGE_LABELS_TO_USE):
        #         # Use num_rows and num_cols to get the right position
        #         axs[0, i].imshow(data.denormalize_image(s_images[key][idx].cpu().detach()))
        #         axs[0, i].axis('off')
        #     # Second row is next images
        #     for i, key in enumerate(config.FEED_IMAGE_LABELS_TO_USE):
        #         # Use num_rows and num_cols to get the right position
        #         axs[1, i].imshow(data.denormalize_image(s_images_next[key][idx].cpu().detach()))
        #         axs[1, i].axis('off')
        #     # Third row is reconstructed images
        #     for i, key in enumerate(config.FEED_IMAGE_LABELS_TO_USE):
        #         # Use num_rows and num_cols to get the right position
        #         axs[2, i].imshow(data.denormalize_image(s_images_next_hat[key][idx].cpu().detach()))
        #         axs[2, i].axis('off')
        #
        #     # Tighten the layout
        #     plt.tight_layout()
        #
        #     # Save the figure to a tempfile that will be deleted
        #     f = tempfile.NamedTemporaryFile(delete=False, suffix=".png", mode='w')
        #     plt.savefig(f.name)
        #     # Log the image to wandb
        #     self.logger.experiment.log({  # type: ignore
        #         # TODO can just put it straight in as io: https://docs.wandb.ai/ref/python/data-types/image/
        #         f"{name}/reconstructed_images": wandb.Image(f.name),
        #         "global_step": self.global_step,
        #     })
        #     plt.close(fig)
        #     f.close()
        #     os.remove(f.name)
            
        print(f"[_generic_step] end {batch_idx}")
        return {
            "loss": loss_total
        }

    # ----------------------------------------------------------------
    # pytorch lightning boiler plate code from here on out - does not need to be changed:
    # ----------------------------------------------------------------

    def get_device(self):
        return self._dummy_param.device
    
    def training_step(self, batch, batch_idx):
        print(f"[TRAINING] Epoch {self.current_epoch}, Batch {batch_idx}")
        # Uncomment the next line to test dummy loss speed
        # return torch.tensor(0.0, requires_grad=True)
        return self._generic_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        print(f"[VALIDATION] Epoch {self.current_epoch}, Batch {batch_idx}")
        return self._generic_step(batch, batch_idx, "val")

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        print(f"[TEST] Batch {batch_idx}")
        labels = self.trainer.datamodule.test_dataloader_labels()  # type: ignore
        return self.reconstruct_trajectory(f"test/{labels[dataloader_idx]}", batch[0], batch_idx)
    
    def reconstruct_trajectory(self, prefix, trajectory, trajectory_idx):
        # Make evaluation-mode (no gradients) predictions on every frame and
        # create a video from the frames

        # Determine a run path for saving/logging
        if hasattr(trajectory, 'filepath_run'):
            run_path = trajectory.filepath_run
        else:
            run_path = prefix  # fallback to prefix or label

        print(f"Reconstructing trajectory at {run_path}")

        # Use generic step to get the predictions
        images_by_key_hat_list = []
        images_by_key_list = []
        observation_hat_list = []
        observation_list = []
        action_list = []

        # Beyond making the video we need to log the latent space
        # representations to perform classification on
        z_images_list = []
        z_images_next_list = []

        time_per_inference = []

        for i in tqdm(range(len(trajectory) - 1), desc="Reconstructing trajectory and visualising", leave=False):
            s_images, s_obs, a, s_images_next, s_obs_next = trajectory.get_s_a_s_prime_triplet_at_index(i, preprocess_for_learning=True)

            # Make predictions with the model (needs to be 4D for inputs so unsqueeze)
            time_start = time.time()
            z_images, z_images_delta, z_images_next, s_images_next_hat = self.forward(
                {key: s_images[key].unsqueeze(0) for key in config.FEED_IMAGE_LABELS_TO_USE},
                s_obs.unsqueeze(0),
                a.unsqueeze(0)
            )
            time_end = time.time()
            time_per_inference.append(time_end - time_start)

            # Save the latent space representations
            z_images_list.append(z_images.squeeze(0).cpu().detach().numpy()) # <-- before the lookahead prediction
            z_images_next_list.append(z_images_next.squeeze(0).cpu().detach().numpy()) # <-- after the lookahead prediction

            # TODO actually predict:
            # Make up some stuff for the s_obs_hat
            s_obs_next_hat = torch.zeros_like(s_obs)

            # Save the predictions, but detach and numpy them so they can be used for vis
            images_by_key_hat_list.append({key: data.denormalize_image(s_images_next_hat[key].squeeze(0).cpu().detach())  for key in config.FEED_IMAGE_LABELS_TO_USE})
            images_by_key_list.append({key: data.denormalize_image(s_images_next[key].squeeze(0).cpu().detach()) for key in config.FEED_IMAGE_LABELS_TO_USE})
            observation_hat_list.append(s_obs_next_hat.squeeze(0).cpu().detach().numpy())
            observation_list.append(s_obs_next.cpu().detach().numpy())
            action_list.append(a.cpu().detach().numpy())

        # Report the average time per inference
        time_per_inference = np.mean(time_per_inference)
        print(f"Average time per inference: {time_per_inference:.4f} seconds")

        # Make a directory in the trajectories folder to save test results to
        results_folder = f"{run_path}/results/"
        os.makedirs(results_folder, exist_ok=True)
        # Save local numpy files of the latent space representations (this step and next)
        np.save(f"{results_folder}/z_images_list.npy", np.array(z_images_list))
        np.save(f"{results_folder}/z_images_next_list.npy", np.array(z_images_next_list))            
        # and the image predictions (what we actually observed and what we predicted)
        np.save(f"{results_folder}/images_by_key_list.npy", np.array(images_by_key_list))
        np.save(f"{results_folder}/images_by_key_hat_list.npy", np.array(images_by_key_hat_list))
        # As a helper save the timestep delta (in seconds)
        if hasattr(trajectory, 'timestamp_delta_s'):
            np.save(f"{results_folder}/timestamp_delta_s.npy", trajectory.timestamp_delta_s)
        else:
            np.save(f"{results_folder}/timestamp_delta_s.npy", 1.0)  # fallback value

        def reconstruct_and_log_helper(filename, images_by_key_list, observation_list, action_list, write_dict, label):
            # Get a temporary directory to save the video
            temp_dir = tempfile.TemporaryDirectory()
            temp_filepath = os.path.join(temp_dir.name, filename)

            # Use trajectory utils to create a video from the predictions @staticmethod
            if hasattr(trajectory, 'timestamp_delta_s'):
                timestamp_delta_s = trajectory.timestamp_delta_s
            else:
                timestamp_delta_s = 1.0
            Trajectory.render_general(
                filepath_out=temp_filepath,
                timestamp_delta_s=timestamp_delta_s,
                images_by_key_list=images_by_key_list,
                observation_list=observation_list,
                action_list=action_list, 
                write_dict=write_dict,
                overwrite=True, 
                verbose=False
            )

            # Log the video to wandb
            self.logger.experiment.log({  # type: ignore
                f"{prefix}/{label}_{trajectory_idx}": wandb.Video(temp_filepath),
                "global_step": self.global_step,
            })

            # Delete the temporary directory
            temp_dir.cleanup()

        # Reconstruct the actual and predicted
        reconstruct_and_log_helper(
            filename=f"pred.mp4",
            images_by_key_list=images_by_key_hat_list,
            observation_list=observation_hat_list,
            action_list=action_list,
            write_dict={
                "type": "pred",
                "run": os.path.basename(run_path),
                "global_step": self.global_step,
                "model": self.__class__.__name__,
                "num_params": sum(p.numel() for p in self.parameters()),
            },
            label="pred"
        )
        reconstruct_and_log_helper(
            filename=f"true.mp4",
            images_by_key_list=images_by_key_list,
            observation_list=observation_list,
            action_list=action_list,
            write_dict={
                "type": "true",
                "run": os.path.basename(run_path),
                "global_step": self.global_step,
            },
            label="true"
        )

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)  # type: ignore