import torch
import torch.nn as nn
import pytorch_lightning as pl
from nflows.flows import Flow
from nflows.distributions import StandardNormal
from nflows.transforms import CompositeTransform, ReversePermutation
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform

# Two things in this file:
# 1) a FeatureCompressor that takes U-net compressed COSMOS latents 
#    and compresses them to a dimension that is tenebale for a normalizing flow
# 2) the LatentNormalizingFlow class that learns the distribution of the latents

class FeatureCompressor(nn.Module):
    def __init__(self, input_shape=(16, 5, 10), latent_dim=128):
        super().__init__()
        C, H, W = input_shape
        self.encoder = nn.Sequential(
            nn.Conv2d(C, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        dummy_input = torch.zeros(1, *input_shape)
        flat_dim = self.encoder(dummy_input).shape[-1]
        self.fc = nn.Linear(flat_dim, latent_dim)

    def forward(self, x):
        x = self.encoder(x)
        return self.fc(x)


class LatentNormalizingFlow(pl.LightningModule):
    def __init__(self, input_shape=(16, 5, 10), latent_dim=128, lr=1e-3, num_flow_layers=5, hidden_features=256):
        super().__init__()
        self.save_hyperparameters()
        self.compressor = FeatureCompressor(input_shape, latent_dim)
        self.flow = self._create_flow(latent_dim, num_flow_layers, hidden_features)

    def _create_flow(self, latent_dim, num_layers, hidden_features):
        transforms = []
        for _ in range(num_layers):
            transforms.append(ReversePermutation(features=latent_dim))
            transforms.append(MaskedAffineAutoregressiveTransform(
                features=latent_dim,
                hidden_features=hidden_features,
            ))
        transform = CompositeTransform(transforms)
        base_dist = StandardNormal([latent_dim])
        return Flow(transform, base_dist)

    def forward(self, x):
        # Through backpropagation, the compressor will be trained to compress the input
        # and the flow will be trained to minimize the negative log-likelihood of the compressed data
        # which is the same as maximizing the likelihood of the latents (i.e. learning the
        # distribution of the latents). We don't have to worry about mode collapse
        z = self.compressor(x)
        log_prob = self.flow.log_prob(z)
        return log_prob

    def training_step(self, batch, batch_idx):
        x = batch[0]
        z = self.compressor(x)
        loss = -self.flow.log_prob(z).mean()
        self.log("train_nll", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x = batch[0]
        z = self.compressor(x)
        loss = -self.flow.log_prob(z).mean()
        self.log("val_nll", loss)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

    def sample_latents(self, num_samples):
        return self.flow.sample(num_samples)

    def sample_feature_vectors(self, num_samples):
        z = self.sample_latents(num_samples)
        return z
