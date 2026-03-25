"""3D-UNet Decoder for Sparse VQ-VAE.

Reconstructs a 64^3 voxel grid from 16^3 x C quantized latent features.
"""

import torch
import torch.nn as nn

from .encoder import ConvBlock3D


class UpBlock3D(nn.Module):
    """Upsampling block: Upsample + Concatenate skip + ConvBlock3D."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.conv = ConvBlock3D(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet3DDecoder(nn.Module):
    """3D-UNet decoder that reconstructs 64^3 voxels from 16^3 x C latent features.

    Architecture (mirror of encoder):
        Level 2: 16^3 -> 32^3 (up + skip from level 1)
        Level 1: 32^3 -> 64^3 (up + skip from level 0)
        Final: 1x1 conv to output channels

    Args:
        latent_dim: Dimension of input latent features (C=64).
        out_channels: Number of output channels (1 for binary occupancy).
        base_channels: Base channel count (must match encoder).
    """

    def __init__(
        self,
        latent_dim: int = 64,
        out_channels: int = 1,
        base_channels: int = 32,
    ):
        super().__init__()

        # Level 2 -> 1: 16^3 -> 32^3
        self.up1 = UpBlock3D(latent_dim, base_channels * 2, base_channels * 2)

        # Level 1 -> 0: 32^3 -> 64^3
        self.up2 = UpBlock3D(base_channels * 2, base_channels, base_channels)

        # Final projection
        self.out_conv = nn.Conv3d(base_channels, out_channels, kernel_size=1)

    def forward(
        self, z: torch.Tensor, skips: list[torch.Tensor]
    ) -> torch.Tensor:
        """Decode quantized latent features to voxel grid.

        Args:
            z: Latent features of shape (B, C, 16, 16, 16).
            skips: Skip connections [level_0 (B, base, 64, 64, 64),
                                     level_1 (B, base*2, 32, 32, 32)].

        Returns:
            Reconstructed voxel grid of shape (B, 1, 64, 64, 64).
        """
        s0, s1 = skips

        x = self.up1(z, s1)   # (B, base*2, 32, 32, 32)
        x = self.up2(x, s0)   # (B, base, 64, 64, 64)
        x = self.out_conv(x)  # (B, 1, 64, 64, 64)
        return x
