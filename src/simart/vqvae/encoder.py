"""3D-UNet Encoder for Sparse VQ-VAE.

Maps a 64^3 voxel grid to a 16^3 x C latent feature grid using
a 3D U-Net architecture with skip connections.
"""

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    """Double 3D convolution block with batch norm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock3D(nn.Module):
    """Downsampling block: MaxPool3D + ConvBlock3D."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv = ConvBlock3D(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        return self.conv(x)


class UNet3DEncoder(nn.Module):
    """3D-UNet encoder that maps 64^3 input to 16^3 x C latent features.

    Architecture (for 64^3 input):
        Level 0: 64^3 -> 64^3 (conv block, channels: 1 -> base)
        Level 1: 64^3 -> 32^3 (down + conv, channels: base -> base*2)
        Level 2: 32^3 -> 16^3 (down + conv, channels: base*2 -> latent_dim)

    The encoder produces skip connections at each level for the decoder.

    Args:
        in_channels: Number of input channels (1 for binary occupancy).
        latent_dim: Dimension of the latent features (C=64 in paper).
        base_channels: Base channel count (doubled at each level).
    """

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 64,
        base_channels: int = 32,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Level 0: 64^3, 1 -> base
        self.inc = ConvBlock3D(in_channels, base_channels)

        # Level 1: 64^3 -> 32^3, base -> base*2
        self.down1 = DownBlock3D(base_channels, base_channels * 2)

        # Level 2 (bottleneck): 32^3 -> 16^3, base*2 -> latent_dim
        self.down2 = DownBlock3D(base_channels * 2, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode input voxel grid.

        Args:
            x: Input tensor of shape (B, 1, 64, 64, 64).

        Returns:
            Tuple of (latent features [B, C, 16, 16, 16], skip connections list).
        """
        # Level 0
        s0 = self.inc(x)  # (B, base, 64, 64, 64)

        # Level 1
        s1 = self.down1(s0)  # (B, base*2, 32, 32, 32)

        # Level 2 (bottleneck)
        z = self.down2(s1)  # (B, latent_dim, 16, 16, 16)

        skips = [s0, s1]
        return z, skips
