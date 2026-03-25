"""Tests for the Sparse 3D VQ-VAE components."""

import torch

from simart.vqvae.decoder import UNet3DDecoder
from simart.vqvae.encoder import UNet3DEncoder
from simart.vqvae.model import SparseVQVAE
from simart.vqvae.quantizer import VectorQuantizer
from simart.vqvae.tokenizer import SparseToken, SparseTokenizer


class TestEncoder:
    def test_output_shape(self):
        encoder = UNet3DEncoder(in_channels=1, latent_dim=64, base_channels=16)
        x = torch.randn(1, 1, 64, 64, 64)
        z, skips = encoder(x)
        assert z.shape == (1, 64, 16, 16, 16)
        assert len(skips) == 2

    def test_skip_shapes(self):
        encoder = UNet3DEncoder(in_channels=1, latent_dim=64, base_channels=16)
        x = torch.randn(1, 1, 64, 64, 64)
        z, skips = encoder(x)
        assert skips[0].shape == (1, 16, 64, 64, 64)  # level 0
        assert skips[1].shape == (1, 32, 32, 32, 32)   # level 1

    def test_batch_size(self):
        encoder = UNet3DEncoder(in_channels=1, latent_dim=32, base_channels=8)
        x = torch.randn(2, 1, 64, 64, 64)
        z, skips = encoder(x)
        assert z.shape[0] == 2


class TestDecoder:
    def test_output_shape(self):
        encoder = UNet3DEncoder(in_channels=1, latent_dim=64, base_channels=16)
        decoder = UNet3DDecoder(latent_dim=64, out_channels=1, base_channels=16)

        x = torch.randn(1, 1, 64, 64, 64)
        z, skips = encoder(x)
        recon = decoder(z, skips)
        assert recon.shape == (1, 1, 64, 64, 64)


class TestQuantizer:
    def test_output_shapes(self):
        vq = VectorQuantizer(num_embeddings=256, embedding_dim=32)
        z = torch.randn(1, 32, 4, 4, 4)
        z_q, indices, loss = vq(z)
        assert z_q.shape == z.shape
        assert indices.shape == (1, 4, 4, 4)
        assert loss.shape == ()

    def test_zero_token_mask(self):
        vq = VectorQuantizer(num_embeddings=256, embedding_dim=32)
        z = torch.randn(1, 32, 4, 4, 4)

        # Create mask with half occupied
        mask = torch.zeros(1, 1, 4, 4, 4)
        mask[0, 0, :2, :, :] = 1.0

        z_q, indices, loss = vq(z, mask)

        # Unoccupied positions should have index 0
        assert (indices[0, 2:, :, :] == 0).all()
        # Occupied positions should have non-zero indices
        assert (indices[0, :2, :, :] != 0).all()

    def test_zero_token_is_zero(self):
        vq = VectorQuantizer(num_embeddings=256, embedding_dim=32)
        assert torch.all(vq.embedding.weight[0] == 0)

    def test_gradient_flows(self):
        vq = VectorQuantizer(num_embeddings=256, embedding_dim=32)
        z = torch.randn(1, 32, 4, 4, 4, requires_grad=True)
        z_q, indices, loss = vq(z)
        loss.backward()
        assert z.grad is not None


class TestTokenizer:
    def test_serialize_deserialize_roundtrip(self):
        tokenizer = SparseTokenizer(grid_size=8)

        # Create a simple index grid with some occupied positions
        indices = torch.zeros(16, 16, 16, dtype=torch.long)
        indices[0, 0, 0] = 42
        indices[2, 4, 6] = 100
        indices[14, 14, 14] = 500

        tokens = tokenizer.serialize(indices)
        reconstructed = tokenizer.deserialize(tokens, latent_size=16)

        # Check occupied positions are preserved
        assert reconstructed[0, 0, 0] == 42
        assert reconstructed[2, 4, 6] == 100
        assert reconstructed[14, 14, 14] == 500

    def test_text_roundtrip(self):
        tokenizer = SparseTokenizer(grid_size=8)
        tokens = [
            SparseToken(x=0, y=0, z=0, xyz=0, codebook_index=42),
            SparseToken(x=1, y=2, z=3, xyz=64 + 16 + 3, codebook_index=100),
        ]

        text = tokenizer.tokens_to_text(tokens)
        parsed = tokenizer.text_to_tokens(text)

        assert len(parsed) == 2
        assert parsed[0].xyz == 0
        assert parsed[0].codebook_index == 42
        assert parsed[1].codebook_index == 100

    def test_empty_grid_no_tokens(self):
        tokenizer = SparseTokenizer(grid_size=8)
        indices = torch.zeros(16, 16, 16, dtype=torch.long)
        tokens = tokenizer.serialize(indices)
        assert len(tokens) == 0

    def test_text_format(self):
        tokenizer = SparseTokenizer(grid_size=8)
        tokens = [SparseToken(x=0, y=0, z=1, xyz=1, codebook_index=10)]
        text = tokenizer.tokens_to_text(tokens)
        assert text == "<voxel> [1] [10]"


class TestSparseVQVAE:
    def test_forward(self):
        model = SparseVQVAE(
            in_channels=1, latent_dim=32, num_embeddings=256, base_channels=8
        )
        x = torch.randn(1, 1, 64, 64, 64)
        x_recon, indices, vq_loss = model(x)
        assert x_recon.shape == x.shape
        assert indices.shape == (1, 16, 16, 16)

    def test_loss_computation(self):
        model = SparseVQVAE(
            in_channels=1, latent_dim=32, num_embeddings=256, base_channels=8
        )
        x = torch.randn(1, 1, 64, 64, 64)
        x_recon, indices, vq_loss = model(x)
        losses = model.compute_loss(x, x_recon, vq_loss)
        assert "total" in losses
        assert "recon" in losses
        assert "vq" in losses
        assert losses["total"].requires_grad

    def test_encode_decode(self):
        model = SparseVQVAE(
            in_channels=1, latent_dim=32, num_embeddings=256, base_channels=8
        )
        x = torch.randn(1, 1, 64, 64, 64)
        z_q, indices, vq_loss, skips = model.encode(x)
        x_recon = model.decode(z_q, skips)
        assert x_recon.shape == x.shape
