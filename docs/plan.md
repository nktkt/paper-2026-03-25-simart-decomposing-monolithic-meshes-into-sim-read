# SIMART MVP Implementation Plan

## Summary

SIMART (Decomposing Monolithic Meshes into Sim-ready Articulated Assets via MLLM) is a unified
multimodal framework that transforms static 3D meshes into simulation-ready articulated assets.
The core contributions are:

1. **Sparse 3D VQ-VAE**: Encodes 64^3 voxel grids into 16^3 latent grids with a 4096-entry codebook,
   using a zero-token mechanism to skip unoccupied voxels (~70% token reduction).
2. **Unified MLLM**: Qwen3-VL-8B backbone that jointly processes visual, geometric, and text tokens
   to perform part-level decomposition and kinematic prediction.
3. **Sim-ready Asset Pipeline**: Graph-based mesh segmentation from decoded seed points + URDF generation.

## MVP Scope

The full SIMART system requires fine-tuning Qwen3-VL-8B on 32 A100 GPUs with 960k QA pairs, which
is infeasible here. Our MVP implements all **algorithmic components** that can run independently:

### In Scope
- Sparse 3D VQ-VAE architecture (3D-UNet encoder/decoder, vector quantization, zero-token mechanism)
- Mesh voxelization pipeline (mesh -> 64^3 binary voxel grid)
- Sparse token serialization/deserialization (voxel -> `<voxel> [xyz] [K]` triplets)
- Graph-based surface segmentation (Gaussian probability + graph smoothing + majority voting)
- URDF generation from part segmentation + kinematic parameters
- Evaluation metrics (Type Accuracy, Axis Error, Origin Error, IoU, Chamfer Distance)
- End-to-end demo with synthetic articulated objects
- Unit and integration tests

### Explicit Non-goals
- Fine-tuning or inference with Qwen3-VL-8B (requires 32 A100 GPUs)
- Training the VQ-VAE on PhysXNet/PartNet-Mobility (requires 8 A100 GPUs, proprietary data)
- SIMART-Bench benchmark reproduction
- VR/AR application integration
- SAM3D integration

## Architecture

```
Input Mesh (.obj/.ply)
    |
    v
[Voxelization] -> 64^3 binary voxel grid
    |
    v
[Sparse 3D VQ-VAE Encoder] -> 16^3 latent features
    |
    v
[Vector Quantization] -> sparse codebook indices (zero-token for empty)
    |
    v
[Token Serialization] -> <voxel> [xyz] [K] triplets
    |
    v
[Sparse 3D VQ-VAE Decoder] -> reconstructed 64^3 voxels
    |
    v
[Mesh Segmentation] -> per-vertex/face part labels (from seed points)
    |
    v
[URDF Generation] -> URDF file with kinematic chain
```

## File Plan

```
src/simart/
    __init__.py
    vqvae/
        __init__.py
        encoder.py          # 3D-UNet encoder
        decoder.py          # 3D-UNet decoder
        quantizer.py        # Vector quantization with zero-token
        model.py            # Full VQ-VAE model
        tokenizer.py        # Sparse token serialization/deserialization
    mesh/
        __init__.py
        voxelization.py     # Mesh -> voxel grid
        io.py               # Mesh I/O utilities
    segmentation/
        __init__.py
        graph_segment.py    # Graph-based surface segmentation
    urdf/
        __init__.py
        generator.py        # URDF file generation
    metrics/
        __init__.py
        evaluation.py       # All evaluation metrics
    pipeline.py             # End-to-end pipeline
tests/
    test_vqvae.py
    test_voxelization.py
    test_segmentation.py
    test_urdf.py
    test_metrics.py
    test_pipeline.py
examples/
    demo_pipeline.py        # End-to-end demo
docs/
    plan.md
    assumptions.md
    review.md
```

## Test Plan

1. **VQ-VAE tests**: encoder output shape, quantization correctness, zero-token behavior,
   decoder reconstruction shape, token serialization round-trip
2. **Voxelization tests**: known geometry -> expected voxels, resolution handling
3. **Segmentation tests**: synthetic mesh with known parts, probability computation,
   graph smoothing convergence
4. **URDF tests**: valid XML output, joint type encoding, round-trip parse
5. **Metrics tests**: perfect predictions -> expected scores, known error cases
6. **Integration test**: full pipeline on synthetic box with lid

## Risks

1. **VQ-VAE quality**: Without pretrained weights, the VQ-VAE won't produce meaningful
   geometry encodings. We verify architecture correctness via shape/gradient tests.
2. **3D-UNet complexity**: The exact 3D-UNet architecture is not fully specified.
   We implement a standard 3D-UNet based on the paper's constraints (64^3 -> 16^3).
3. **Segmentation accuracy**: Without MLLM-generated seed points, segmentation quality
   depends on synthetic seed points. We demonstrate the algorithm works correctly.
4. **No sparse convolution library**: We use standard PyTorch 3D convolutions rather
   than MinkowskiEngine/torchsparse for portability.

## Dependencies

- Python >= 3.9
- PyTorch >= 2.0
- numpy
- trimesh (mesh I/O and processing)
- scipy (spatial operations)
- lxml (URDF XML generation)
