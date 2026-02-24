import os
import numpy as np
import torch

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGENET_MEAN_TORCH = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
IMAGENET_STD_TORCH = torch.tensor(IMAGENET_STD).view(3, 1, 1)

def normalize_image(tensor):
    if tensor.ndim != 3 or tensor.shape[2] != 3:
        raise ValueError(f"Expected tensor shape (H, W, C=3), but got {tensor.shape}")

    # readies the image for machine learning
    tensor = (torch.tensor(tensor, dtype=torch.float32) / 255.0).permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
    tensor = (tensor - IMAGENET_MEAN_TORCH) / IMAGENET_STD_TORCH  # (C, H, W)
    # Note that now the images on average are centered around 0, with unit variance
    return tensor 

def denormalize_image(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected tensor, but got {type(tensor)}")
    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError(f"Expected tensor shape (C=3, H, W), but got {tensor.shape}")
    
    # readies the image for viewing/plotting
    tensor = tensor * IMAGENET_STD_TORCH + IMAGENET_MEAN_TORCH  # (C, H, W)
    tensor = tensor.permute(1, 2, 0)  # (C, H, W) -> (H, W, C)
    tensor = tensor.clamp(0, 1)  # Clamp to [0, 1]
    return (tensor * 255).byte().numpy().copy()  # Convert to uint8 and return as numpy array