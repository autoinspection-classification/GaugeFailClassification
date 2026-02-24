import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.general import ConstantSizeResidualBlock

# In the latent space, each image will be (16, 10, 20) => 3200 elements. This is too high
# of a dimension to predict the next timestep in, so we'll have a separate module here that
# 1) reduces dimensionality using convolutions
# 2) predicts the next timestep in the latent space
# 3) increases dimensionality back to the original size ready for decoding
class LatentWorld(nn.Module):
    """
    World model for predicting next latent state in compressed space.
    
    This module takes the current latent state, action, and observation to predict
    the next latent state. It uses residual blocks and optional FiLM conditioning
    for better predictions.
    
    Args:
        input_output_dim (tuple): Shape of latent space (C, H, W)
        action_dim (int): Dimension of action space
        state_obs_dim (int): Dimension of state observation space
    
    Example:
        >>> world_model = LatentWorld((16, 10, 20), action_dim=31, state_obs_dim=47)
        >>> z_next, z_delta = world_model(latent, observation, action)
    """
    def __init__(self, input_output_dim, action_dim, state_obs_dim):
        super(LatentWorld, self).__init__()
        self.input_output_dim = input_output_dim
        self.action_dim = action_dim
        self.state_obs_dim = state_obs_dim
        self.num_prediction_channels = input_output_dim[0] 

        # Make a predictor for the latent space that will predict the latent representation at the next timestep
        self.predictor = nn.Sequential(
            ConstantSizeResidualBlock(self.num_prediction_channels),
            ConstantSizeResidualBlock(self.num_prediction_channels),
            ConstantSizeResidualBlock(self.num_prediction_channels),
            # And finish off:
            # These settings ensure that the output is the same size as the input
            nn.Conv2d(self.num_prediction_channels, self.num_prediction_channels, kernel_size=5, stride=1, padding=2),
            nn.Tanh(),
        )

        # Post predictor we want a refinement step so we don't have such blocky outputs
        self.refinement = nn.Sequential(
            nn.Conv2d(self.input_output_dim[0], self.input_output_dim[0], kernel_size=3, padding=1),
            nn.GroupNorm(4, self.input_output_dim[0]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(self.input_output_dim[0], self.input_output_dim[0], kernel_size=3, padding=1),
            # NOTE: in-code documentation confirms that the dataspace for the cosmos models are in the range [-1, +1]:
            # https://github.com/NVIDIA/Cosmos-Tokenizer/blob/main/cosmos_tokenizer/image_lib.py
            nn.Tanh(),
        )

        # Condition on the action using FiLM modulation to produce scaling and
        # shifting parameters for feature maps, or use attention conditioning (1D vector qeruies over latent feature maps)
        self.film_generator = nn.Sequential(
            nn.Linear(action_dim + state_obs_dim, 128),  # action_dim + state_obs_dim
            nn.ReLU(),
            nn.Linear(128, 2 * self.num_prediction_channels)  # outputs gamma and beta
        )

    def forward(self, latent, observation, action):
        """
        latent: shape (B, C, H, W)
        observation: shape (B, observation_dim)
        action: shape (B, action_dim)
        """

        # Confirm that the action is the right shape
        B = latent.shape[0]
        assert action.shape == (B, self.action_dim), f"Expected action shape {(B, self.action_dim)}, got {action.shape}"
        assert observation.shape == (B, self.state_obs_dim), f"Expected observation shape {(B, self.state_obs_dim)}, got {observation.shape}"

        # Generate FiLM parameters
        # film_params = self.film_generator(torch.cat((action, observation), dim=1))  # shape: (B, 2 * C)
        # gamma, beta = torch.chunk(film_params, 2, dim=1)  # each shape: (B, C)
        # gamma = gamma.unsqueeze(2).unsqueeze(3)  # shape: (B, C, 1, 1)
        # beta = beta.unsqueeze(2).unsqueeze(3)

        # Apply FiLM to latent features
        # TODO: investigate errors with film modulation
        # latent = gamma * latent + beta

        # Prediction and refinement
        z_delta = self.predictor(latent)
        z_next = latent + z_delta
        refined = self.refinement(z_next)

        return z_next, z_delta
