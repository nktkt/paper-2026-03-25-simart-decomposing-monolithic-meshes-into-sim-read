"""Sparse token serialization and deserialization.

Converts between codebook index grids and the sparse token format
described in the paper: each occupied voxel becomes a triplet
    <voxel> [xyz] [K]
where xyz = 64x + 8y + z (linearized 8x8x8 coordinate) and K is the codebook index.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SparseToken:
    """A single sparse voxel token."""

    x: int  # coordinate in [0, 7] within the 8x8x8 grid (= 16x16x16 / 2 per axis)
    y: int
    z: int
    xyz: int  # linearized: 64*x + 8*y + z
    codebook_index: int  # K in [1, 4095] (0 = zero/empty)


class SparseTokenizer:
    """Serializes and deserializes sparse voxel tokens.

    The 16x16x16 latent grid is conceptually divided into an 8x8x8 macro grid
    (each macro cell = 2x2x2 latent cells). For the MVP, we treat the full
    16x16x16 grid positions directly with coordinates mapped to [0,15] and
    linearized as xyz = 256*x + 16*y + z.

    NOTE: The paper describes 8x8x8 coordinates with xyz = 64x + 8y + z.
    We implement this exactly as specified, interpreting the 16x16x16 latent grid
    as being further downsampled or grouped into 8x8x8 positions for tokenization.
    In practice, for a 16x16x16 grid we use the 8x8x8 interpretation by taking
    every other position (stride 2).

    Args:
        grid_size: Size of the coordinate grid (default 8, for 8x8x8).
    """

    def __init__(self, grid_size: int = 8):
        self.grid_size = grid_size

    def _linearize(self, x: int, y: int, z: int) -> int:
        """Compute linearized index: grid_size^2 * x + grid_size * y + z."""
        gs = self.grid_size
        return gs * gs * x + gs * y + z

    def serialize(
        self, indices: torch.Tensor, occupancy_mask: torch.Tensor | None = None
    ) -> list[SparseToken]:
        """Convert a codebook index grid to a list of sparse tokens.

        Args:
            indices: Codebook indices of shape (D, H, W) or (B, D, H, W).
                     If batched, only the first element is processed.
            occupancy_mask: Optional binary mask. If None, non-zero indices
                            are considered occupied.

        Returns:
            List of SparseToken for occupied positions.
        """
        if indices.dim() == 4:
            indices = indices[0]
        if occupancy_mask is not None and occupancy_mask.dim() > 3:
            occupancy_mask = occupancy_mask.squeeze(0).squeeze(0)

        D, H, W = indices.shape
        gs = self.grid_size

        # Map from latent grid to tokenization grid
        stride_d = max(1, D // gs)
        stride_h = max(1, H // gs)
        stride_w = max(1, W // gs)

        tokens: list[SparseToken] = []

        for xi in range(gs):
            for yi in range(gs):
                for zi in range(gs):
                    # Map to latent grid position
                    di = xi * stride_d
                    hi = yi * stride_h
                    wi = zi * stride_w

                    if di >= D or hi >= H or wi >= W:
                        continue

                    k = int(indices[di, hi, wi].item())

                    # Check occupancy
                    if occupancy_mask is not None:
                        if not occupancy_mask[di, hi, wi].bool().item():
                            continue
                    else:
                        if k == 0:
                            continue

                    xyz = self._linearize(xi, yi, zi)
                    tokens.append(SparseToken(x=xi, y=yi, z=zi, xyz=xyz, codebook_index=k))

        return tokens

    def deserialize(
        self, tokens: list[SparseToken], latent_size: int = 16
    ) -> torch.Tensor:
        """Convert sparse tokens back to a codebook index grid.

        Args:
            tokens: List of SparseToken.
            latent_size: Size of the latent grid (default 16 for 16^3).

        Returns:
            Codebook indices of shape (latent_size, latent_size, latent_size).
        """
        gs = self.grid_size
        stride = max(1, latent_size // gs)

        indices = torch.zeros(latent_size, latent_size, latent_size, dtype=torch.long)

        for token in tokens:
            di = token.x * stride
            hi = token.y * stride
            wi = token.z * stride

            if di < latent_size and hi < latent_size and wi < latent_size:
                indices[di, hi, wi] = token.codebook_index

        return indices

    def tokens_to_text(self, tokens: list[SparseToken]) -> str:
        """Convert tokens to the text format used by the MLLM.

        Format: "<voxel> [xyz] [K]" per token, one per line.
        """
        lines = []
        for t in tokens:
            lines.append(f"<voxel> [{t.xyz}] [{t.codebook_index}]")
        return "\n".join(lines)

    def text_to_tokens(self, text: str) -> list[SparseToken]:
        """Parse tokens from text format.

        Expected format: "<voxel> [xyz] [K]" per line.
        """
        import re

        pattern = re.compile(r"<voxel>\s*\[(\d+)\]\s*\[(\d+)\]")
        tokens: list[SparseToken] = []
        gs = self.grid_size

        for line in text.strip().split("\n"):
            match = pattern.match(line.strip())
            if match:
                xyz = int(match.group(1))
                k = int(match.group(2))

                # Decode linearized coordinate
                x = xyz // (gs * gs)
                remainder = xyz % (gs * gs)
                y = remainder // gs
                z = remainder % gs

                tokens.append(SparseToken(x=x, y=y, z=z, xyz=xyz, codebook_index=k))

        return tokens
