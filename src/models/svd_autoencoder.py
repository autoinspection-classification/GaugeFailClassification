import torch
import torch.nn as nn

class SVDAutoencoder(nn.Module):
    """
    SVD-based autoencoder for spatial dimension compression.
    
    This module provides optional compression for Cosmos latents using truncated
    SVD along the height and width dimensions. It preserves channel information
    while compressing spatial dimensions.
    
    Args:
        input_output_dim (tuple): Input/output shape (C, H, W)
        spatial_compression_ratio (float): Fraction to keep in each spatial dimension (0, 1]
    
    Example:
        >>> svd = SVDAutoencoder((16, 10, 20), spatial_compression_ratio=0.5)
        >>> z_compressed, Vt_w, Vt_h = svd.encode(z)
        >>> z_reconstructed = svd.decode(z_compressed, Vt_w, Vt_h)
    """
    def __init__(self, input_output_dim, spatial_compression_ratio):
        """
        Args:
            input_output_dim: tuple (C, H, W)
            spatial_compression_ratio: float in (0,1], fraction to keep in each spatial dimension
        """
        super().__init__()
        self.input_output_dim = input_output_dim  # (C, H, W)
        assert 0 < spatial_compression_ratio <= 1, "compression ratio must be in (0,1]"

        C, H, W = input_output_dim
        self.compressed_height = max(1, int(H * spatial_compression_ratio))
        self.compressed_width = max(1, int(W * spatial_compression_ratio))

        self.compressed_dim = (C, self.compressed_height, self.compressed_width)

        print(f"Original input shape: (C={C}, H={H}, W={W})")
        print(f"Spatial compression ratio: {spatial_compression_ratio:.3f}")
        print(f"Compressed shape: {self.compressed_dim}")

    def encode(self, x):
        """
        Encode input via truncated SVD along width and height dimensions.

        Args:
            x: (B, C, H, W)

        Returns:
            z: (B, C, compressed_H, compressed_W)
            Vt_w_trunc: (B, C, compressed_W, W)
            Vt_h_trunc: (B, C, compressed_H, H)
        """
        B, C, H, W = x.shape
        comp_H = self.compressed_height
        comp_W = self.compressed_width

        z = torch.empty(B, C, comp_H, comp_W, device=x.device, dtype=x.dtype)
        Vt_w_trunc = torch.empty(B, C, comp_W, W, device=x.device, dtype=x.dtype)
        Vt_h_trunc = torch.empty(B, C, comp_H, H, device=x.device, dtype=x.dtype)

        for b in range(B):
            for c in range(C):
                x_bc = x[b, c]  # shape: (H, W)

                # Step 1: SVD on width (columns)
                U_w, S_w, Vh_w = torch.linalg.svd(x_bc, full_matrices=False)
                Vt_w_k = Vh_w[:comp_W, :]  # shape: (comp_W, W)
                x_w_comp = torch.matmul(x_bc, Vt_w_k.T)  # (H, W) @ (W, comp_W) = (H, comp_W)

                # Step 2: SVD on height (rows)
                U_h, S_h, Vh_h = torch.linalg.svd(x_w_comp.T, full_matrices=False)
                Vt_h_k = Vh_h[:comp_H, :]  # (comp_H, H)

                # Compress height: (comp_W, H) @ (H, comp_H) = (comp_W, comp_H)
                z_bc = torch.matmul(x_w_comp.T, U_h[:, :comp_H])  # (comp_W, comp_H)
                z[b, c] = z_bc.T  # (comp_H, comp_W)

                Vt_w_trunc[b, c] = Vt_w_k
                Vt_h_trunc[b, c] = Vt_h_k

        return z, Vt_w_trunc, Vt_h_trunc


    def decode(self, z, Vt_w_trunc, Vt_h_trunc):
        """
        Decode compressed representation.

        Args:
            z: (B, C, compressed_H, compressed_W)
            Vt_w_trunc: (B, C, compressed_W, W)
            Vt_h_trunc: (B, C, compressed_H, H)

        Returns:
            x_hat: (B, C, H, W)
        """
        B, C, comp_H, comp_W = z.shape
        _, _, _, W = Vt_w_trunc.shape
        _, _, _, H = Vt_h_trunc.shape

        assert (C, comp_H, comp_W) == self.compressed_dim, f"Input z shape mismatch: {z.shape[1:]} vs {self.compressed_dim}"

        x_hat = torch.empty(B, C, H, W, device=z.device, dtype=z.dtype)

        for b in range(B):
            for c in range(C):
                # reconstruct height dim first:
                # z shape: (comp_H, comp_W)
                # Vt_h_trunc: (comp_H, H)
                temp = torch.matmul(Vt_h_trunc[b, c].T, z[b, c])  # (H, comp_H) @ (comp_H, comp_W) = (H, comp_W)

                # reconstruct width dim second:
                # Vt_w_trunc: (comp_W, W)
                x_hat[b, c] = torch.matmul(temp, Vt_w_trunc[b, c])  # (H, comp_W) @ (comp_W, W) = (H, W)

        return x_hat

    def forward(self, x):
        z, Vt_w_trunc, Vt_h_trunc = self.encode(x)
        x_hat = self.decode(z, Vt_w_trunc, Vt_h_trunc)
        return x_hat, z