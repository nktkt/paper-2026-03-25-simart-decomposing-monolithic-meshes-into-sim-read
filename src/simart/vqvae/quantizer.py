"""Vector Quantizer with zero-token mechanism for sparse 3D data.

Implements Equation 1 from the paper:
    z_hat_i = e_zero                                    if Voxel i is unoccupied
    z_hat_i = argmin_{e_j in C\\{e_zero}} ||z_i - e_j|| otherwise
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """Vector quantization with a dedicated zero token for unoccupied voxels.

    The codebook has `num_embeddings` entries. Index 0 is reserved as the
    zero token (e_zero) representing unoccupied space. Only features at
    occupied positions are quantized against the remaining codebook entries.

    Args:
        num_embeddings: Total codebook size (default 4096, index 0 = zero token).
        embedding_dim: Dimension of each codebook vector (default 64).
        commitment_cost: Weight for the commitment loss (beta).
    """

    def __init__(
        self,
        num_embeddings: int = 4096,
        embedding_dim: int = 64,
        commitment_cost: float = 0.25,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / num_embeddings, 1.0 / num_embeddings)

        # Zero token (index 0) initialized to zeros
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(
        self,
        z: torch.Tensor,
        occupancy_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize latent features with sparsity-aware zero-token mechanism.

        Args:
            z: Latent features of shape (B, C, D, H, W).
            occupancy_mask: Binary mask (B, 1, D, H, W) indicating occupied voxels.
                If None, all voxels are treated as occupied.

        Returns:
            Tuple of:
                - z_q: Quantized features (B, C, D, H, W)
                - indices: Codebook indices (B, D, H, W)
                - vq_loss: VQ loss (commitment + codebook)
        """
        B, C, D, H, W = z.shape

        # Reshape: (B, C, D, H, W) -> (B*D*H*W, C)
        z_flat = z.permute(0, 2, 3, 4, 1).contiguous().view(-1, C)

        if occupancy_mask is not None:
            mask_flat = occupancy_mask.view(-1).bool()
        else:
            mask_flat = torch.ones(B * D * H * W, dtype=torch.bool, device=z.device)

        # Initialize output with zero token
        z_q_flat = self.embedding.weight[0].unsqueeze(0).expand(B * D * H * W, -1).clone()
        indices_flat = torch.zeros(B * D * H * W, dtype=torch.long, device=z.device)

        if mask_flat.any():
            z_occupied = z_flat[mask_flat]  # (N_occ, C)

            # Compute distances to all non-zero codebook entries
            # codebook_active: entries 1..num_embeddings-1
            codebook_active = self.embedding.weight[1:]  # (num_embeddings-1, C)

            # (N_occ, num_embeddings-1)
            distances = (
                torch.sum(z_occupied**2, dim=1, keepdim=True)
                + torch.sum(codebook_active**2, dim=1)
                - 2 * z_occupied @ codebook_active.t()
            )

            # Nearest codebook entry (offset by 1 since we excluded index 0)
            min_indices = distances.argmin(dim=1) + 1  # (N_occ,)
            z_q_occupied = self.embedding(min_indices)  # (N_occ, C)

            # Straight-through estimator
            z_q_occupied_st = z_occupied + (z_q_occupied - z_occupied).detach()

            z_q_flat[mask_flat] = z_q_occupied_st
            indices_flat[mask_flat] = min_indices

            # VQ losses (only on occupied voxels)
            codebook_loss = F.mse_loss(z_q_occupied, z_occupied.detach())
            commitment_loss = F.mse_loss(z_occupied, z_q_occupied.detach())
            vq_loss = codebook_loss + self.commitment_cost * commitment_loss
        else:
            vq_loss = torch.tensor(0.0, device=z.device)

        # Reshape back
        z_q = z_q_flat.view(B, D, H, W, C).permute(0, 4, 1, 2, 3).contiguous()
        indices = indices_flat.view(B, D, H, W)

        return z_q, indices, vq_loss
