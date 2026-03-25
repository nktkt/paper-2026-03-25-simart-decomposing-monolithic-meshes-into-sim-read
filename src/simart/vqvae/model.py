"""Full Sparse 3D VQ-VAE model combining encoder, quantizer, and decoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import UNet3DDecoder
from .encoder import UNet3DEncoder
from .quantizer import VectorQuantizer


class SparseVQVAE(nn.Module):
    """Sparse 3D VQ-VAE for encoding meshes into discrete latent tokens.

    Pipeline:
        1. Encoder: 64^3 voxel grid -> 16^3 x C latent features
        2. Quantizer: latent features -> codebook indices (with zero-token for empty)
        3. Decoder: quantized features + skip connections -> reconstructed 64^3 voxels

    Args:
        in_channels: Input channels (1 for binary occupancy).
        latent_dim: Latent feature dimension (C=64 in paper).
        num_embeddings: Codebook size (4096 in paper, index 0 = zero token).
        base_channels: Base channel count for UNet.
        commitment_cost: VQ commitment loss weight.
    """

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 64,
        num_embeddings: int = 4096,
        base_channels: int = 32,
        commitment_cost: float = 0.25,
    ):
        super().__init__()
        self.encoder = UNet3DEncoder(in_channels, latent_dim, base_channels)
        self.quantizer = VectorQuantizer(num_embeddings, latent_dim, commitment_cost)
        self.decoder = UNet3DDecoder(latent_dim, in_channels, base_channels)

    def encode(
        self, x: torch.Tensor, occupancy_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Encode and quantize input voxels.

        Args:
            x: Input voxel grid (B, 1, 64, 64, 64).
            occupancy_mask: Optional downsampled occupancy mask (B, 1, 16, 16, 16).

        Returns:
            Tuple of (quantized features, codebook indices, VQ loss, skip connections).
        """
        z, skips = self.encoder(x)

        # Create occupancy mask from latent features if not provided
        if occupancy_mask is None:
            # Downsample input occupancy to latent resolution
            with torch.no_grad():
                occupancy_mask = F.max_pool3d(
                    x, kernel_size=4, stride=4
                )  # 64->16
                occupancy_mask = (occupancy_mask > 0).float()

        z_q, indices, vq_loss = self.quantizer(z, occupancy_mask)
        return z_q, indices, vq_loss, skips

    def decode(
        self, z_q: torch.Tensor, skips: list[torch.Tensor]
    ) -> torch.Tensor:
        """Decode quantized features to voxel grid.

        Args:
            z_q: Quantized latent features (B, C, 16, 16, 16).
            skips: Skip connections from encoder.

        Returns:
            Reconstructed voxel grid (B, 1, 64, 64, 64).
        """
        return self.decoder(z_q, skips)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass: encode -> quantize -> decode.

        Args:
            x: Input voxel grid (B, 1, 64, 64, 64).

        Returns:
            Tuple of (reconstruction, codebook indices, VQ loss).
        """
        z_q, indices, vq_loss, skips = self.encode(x)
        x_recon = self.decode(z_q, skips)
        return x_recon, indices, vq_loss

    def compute_loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        vq_loss: torch.Tensor,
        recon_weight: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute total training loss.

        Args:
            x: Original input (B, 1, 64, 64, 64).
            x_recon: Reconstruction (B, 1, 64, 64, 64).
            vq_loss: VQ loss from quantizer.
            recon_weight: Weight for reconstruction loss.

        Returns:
            Dict with 'total', 'recon', and 'vq' losses.
        """
        recon_loss = F.binary_cross_entropy_with_logits(x_recon, x)
        total = recon_weight * recon_loss + vq_loss
        return {"total": total, "recon": recon_loss, "vq": vq_loss}
