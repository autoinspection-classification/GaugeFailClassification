import torch
import torch.nn as nn
import math

class UNetAutoencoder(nn.Module):
    """
    U-Net based autoencoder for latent space compression.
    
    This module provides optional compression for Cosmos latents using a U-Net
    architecture with skip connections. It progressively downsamples and then
    upsamples the latent representations.
    
    Args:
        input_output_dim (tuple): Input/output shape (C, H, W)
        compressed_dim (tuple): Compressed shape (C', H', W')
    
    Note:
        H and W must shrink equally by power-of-two ratios for proper U-Net operation.
    
    Example:
        >>> unet = UNetAutoencoder((16, 10, 20), (8, 5, 10))
        >>> z_compressed, skips = unet.encode(z)
        >>> z_reconstructed = unet.decode(z_compressed, skips)
    """
    def __init__(self, input_output_dim, compressed_dim):
        super().__init__()
        self.input_output_dim = input_output_dim  # (C, H, W)
        self.compressed_dim = compressed_dim      # (C', H', W')
        num_prediction_channels = compressed_dim[0]

        in_c, in_h, in_w = input_output_dim
        out_c, out_h, out_w = compressed_dim

        halvings_h = int(math.log2(in_h / out_h))
        halvings_w = int(math.log2(in_w / out_w))
        assert halvings_h == halvings_w, "H and W must shrink equally by power-of-two"
        num_halving_layers = halvings_h
        print(f"Original input shape: (C={in_c}, H={in_h}, W={in_w})")
        print(f"Spatial compression ratio: {in_h / out_h:.3f} (H={in_h} -> H'={out_h})")
        print(f"Halvings needed: {num_halving_layers} (H={in_h} -> H'={out_h})")
        print(f"Halvings needed: {num_halving_layers} (W={in_w} -> W'={out_w})")
        print(f"Compressed shape: (C'={out_c}, H'={out_h}, W'={out_w})")

        encoder_layers = []
        decoder_layers = []

        

        # Encoder
        for i in range(num_halving_layers):
            input_channels = in_c if i == 0 else num_prediction_channels
            encoder_layers.extend([
                nn.Conv2d(input_channels, num_prediction_channels, kernel_size=4, stride=2, padding=1),
                nn.GroupNorm(4, num_prediction_channels),
                nn.LeakyReLU(0.2, inplace=True),
            ])

        # Decoder (reverse order)
        for i in range(num_halving_layers):
            is_last = i == (num_halving_layers - 1)
            out_channels = in_c if is_last else num_prediction_channels
            layer = [nn.ConvTranspose2d(num_prediction_channels, out_channels, kernel_size=4, stride=2, padding=1)]
            if not is_last:
                layer += [
                    nn.GroupNorm(4, out_channels),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            decoder_layers.extend(layer)

        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        B = x.shape[0]
        assert x.shape[1:] == self.input_output_dim, f"Expected input shape {(B, *self.input_output_dim)}, got {x.shape}"

        skips = []
        z = x
        for layer in self.encoder:
            #print(f"Before encoder layer: {layer.__class__.__name__}, output shape: {z.shape}")
            z = layer(z)
            if isinstance(layer, nn.LeakyReLU):
                #print(f"Encoder layer: {layer.__class__.__name__}, output shape: {z.shape}")
                skips.append(z)
        assert z.shape[1:] == self.compressed_dim, f"Expected compressed shape {(B, *self.compressed_dim)}, got {z.shape}"
        #print(f"Compressed shape: {z.shape}")
        return z, skips

    def decode(self, z, skips):
        x_hat = z
        skip_idx = len(skips) - 2  # skip last skip, same size as z
        for layer in self.decoder:
            x_hat = layer(x_hat)
            if isinstance(layer, nn.ConvTranspose2d) and skip_idx >= 0:
                #print(f"Decoder x_hat shape: {x_hat.shape}, skip shape: {skips[skip_idx].shape}")
                x_hat = x_hat + skips[skip_idx]
                skip_idx -= 1

        B = x_hat.shape[0]
        assert x_hat.shape[1:] == self.input_output_dim, f"Expected output shape {(B, *self.input_output_dim)}, got {x_hat.shape}"
        return x_hat

    def forward(self, x):
        z, skips = self.encode(x)
        x_hat = self.decode(z, skips)
        return x_hat, z
