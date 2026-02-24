import torch
import torch.nn as nn
import torch.nn.functional as F
import src.utils.config as config
import piq

DEBUG = False  # Set to True to enable debug prints

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(SeparableConv2d, self).__init__()
        # Depthwise convolution
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        # Pointwise convolution
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)

    def forward(self, x):
        return self.pointwise(F.relu(self.depthwise(x)))

class SeparableConv2dTranspose(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(SeparableConv2dTranspose, self).__init__()
        # Depthwise transposed convolution
        self.depthwise = nn.ConvTranspose2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        # Pointwise transposed convolution
        self.pointwise = nn.ConvTranspose2d(in_channels, out_channels, 1, 1, 0, bias=False)

    def forward(self, x):
        return self.pointwise(F.relu(self.depthwise(x)))

class SSIMLoss(nn.Module):
    """
    Structural Similarity Index (SSIM) loss for image reconstruction.
    
    This loss function measures the structural similarity between predicted and
    target images, which is often more perceptually meaningful than MSE loss.
    
    Note:
        Inputs are expected to be in range [-1, +1] and are automatically
        converted to [0, 1] for SSIM calculation.
    """
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        # Clamp to [-1, 1] if needed, then rescale to [0, 1]
        input = torch.clamp(input, -1.0, 1.0)
        target = torch.clamp(target, -1.0, 1.0)
        input = (input + 1.0) / 2.0
        target = (target + 1.0) / 2.0
        return 1 - piq.ssim(input, target, data_range=1.0).mean()

class ConstantSizeResidualBlock(nn.Module):
    """
    Residual block that maintains spatial dimensions.
    
    This block uses 5x5 convolutions with padding=2 to ensure the output
    has the same spatial dimensions as the input.
    
    Args:
        channels (int): Number of input/output channels
    """
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            # These kernel sizes and paddings cause the output to be the same size as the input
            nn.Conv2d(channels, channels, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(4, channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(4, channels),
        )

    def forward(self, x):
        return F.leaky_relu(x + self.block(x), negative_slope=0.2)

class ResBlock(nn.Module):
    """
    Standard residual block for convolutional networks.
    
    Uses 3x3 convolutions with GroupNorm and LeakyReLU for better training
    stability and gradient flow.
    
    Args:
        in_channels (int): Number of input/output channels
    """
    def __init__(self, in_channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.n1 = nn.GroupNorm(num_groups=4, num_channels=in_channels) # GroupNorm is better for residuals
        self.relu = nn.LeakyReLU(negative_slope=0.2, inplace=True) # LeakyReLU is better for residuals
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.n2 = nn.GroupNorm(num_groups=4, num_channels=in_channels) # GroupNorm is better for residuals

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.n1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.n2(x)
        return self.relu(x + residual)

class ResBlockLinear(nn.Module):
    def __init__(self, in_features):
        super(ResBlockLinear, self).__init__()
        self.fc1 = nn.Linear(in_features, in_features)
        self.n1 = nn.LayerNorm(in_features) # LayerNorm is better for linear residuals
        self.relu = nn.LeakyReLU(negative_slope=0.2, inplace=True) # LeakyReLU is better for residuals
        self.fc2 = nn.Linear(in_features, in_features)
        self.n2 = nn.LayerNorm(in_features) # LayerNorm is better for linear residuals

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.n1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.n2(x)
        return self.relu(x + residual)

def _check_batch_shape_and_keys(batch):
    # print("[DEBUG] _check_batch_shape_and_keys: type(batch):", type(batch))
    # if hasattr(batch, 'keys'):
    #     print("[DEBUG] batch.keys():", list(batch.keys()))
    # else:
    #     try:
    #         print("[DEBUG] batch indices: 0..{}".format(len(batch)-1))
    #     except Exception as e:
    #         print("[DEBUG] batch has no len():", e)
    # The batch object has 5 elements, some useful docs/shape stuff: 
    # For a batch size of 32 expect this:      
    # print(batch[0].keys()) => dict_keys(['chest_left', 'chest_right', 'top_right', 'top_left', \
    #   'left_wrist_stereo_right', 'left_wrist_stereo_left', 'right_wrist_stereo_left', 'right_wrist_stereo_right'])
    # print(batch[0]['left_wrist_stereo_left'].shape) => torch.Size([32, 640, 320, 3]) (same for all feeds)
    # print(batch[1].shape) => torch.Size([32, 47])
    # print(batch[2].shape) => torch.Size([32, 31])
    # print(batch[3].keys()) => dict_keys(['chest_left', 'chest_right', 'top_right', 'top_left', \
    #   'left_wrist_stereo_right', 'left_wrist_stereo_left', 'right_wrist_stereo_left', 'right_wrist_stereo_right'])
    # print(batch[4].shape) => torch.Size([32, 47])
    s_images_t          = batch[0]
    s_obs_t             = batch[1]
    a_t                 = batch[2]
    s_images_t_plus_1   = batch[3]
    s_obs_t_plus_1      = batch[4]

    # Comment out all debug/latent shape prints in this file
    # (No print statements should remain active)

    # Check that the data is complete and all the right sizes
    batch_size = s_obs_t.shape[0]
    expected_image_keys = config.FEED_IMAGE_LABELS_TO_USE
    for key in expected_image_keys:
        # if DEBUG:
        #     print(f"DEBUG: checking key {key}")
        #     print("DEBUG: s_images_t[key].shape:", s_images_t[key].shape, type(s_images_t[key].shape))
        #     print("DEBUG: expected shape:", (batch_size, *config.FEED_IMAGE_SHAPE), type((batch_size, *config.FEED_IMAGE_SHAPE)))
        #     print("DEBUG: shape equality:", s_images_t[key].shape == (batch_size, *config.FEED_IMAGE_SHAPE))
        assert s_images_t[key].shape == (batch_size, *config.FEED_IMAGE_SHAPE), f"Unexpected shape for {key} in 'images' batch (batch[0]), got {s_images_t[key].shape}"
        assert key in s_images_t_plus_1, f"Missing key {key} in next images batch (batch[3])"
        assert s_images_t_plus_1[key].shape == (batch_size, *config.FEED_IMAGE_SHAPE), f"Unexpected shape for {key} in 'next images' batch (batch[3]), got {s_images_t_plus_1[key].shape}"
    # Check the shape of the actions and observations
    assert a_t.shape == (batch_size, config.ACTION_DIM), f"Unexpected shape for actions batch (batch[2]), got {a_t.shape}"
    assert s_obs_t.shape == (batch_size, config.STATE_OBS_DIM), f"Unexpected shape for observations batch (batch[1]), got {s_obs_t.shape}"

    # Give back the data in a more useful format
    return s_images_t, s_obs_t, a_t, s_images_t_plus_1, s_obs_t_plus_1