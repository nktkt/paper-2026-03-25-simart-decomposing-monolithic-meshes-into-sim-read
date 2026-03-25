# Assumptions and Limitations

## Assumptions

### Architecture
1. **3D-UNet structure**: The paper references a "3D-Unet" for the VQ-VAE but does not provide
   full architectural details (number of layers, channels, etc.). We implement a standard
   3D-UNet with 4 downsampling stages (64->32->16->8->16 with skip connections) based on the
   constraint that input is 64^3 and latent is 16^3.

2. **Codebook initialization**: The paper states weights are initialized from TRELLIS VAE.
   We use standard random initialization since TRELLIS weights are not publicly available
   for this specific configuration.

3. **Feature dimension**: The paper specifies C=64 for latent features and 4096 codebook entries
   with index 0 reserved as zero token. We implement this exactly.

4. **Voxel grid**: Input meshes are discretized to 64^3 binary occupancy grids. The paper does
   not specify the exact voxelization method; we use surface voxelization via trimesh.

### Sparse Token Format
5. **Serialization**: Each occupied voxel is serialized as `<voxel> [xyz] [K]` where
   `xyz = 64x + 8y + z` for coordinates in an 8x8x8 grid, and K is the codebook index.
   This is implemented exactly as described.

### Segmentation
6. **Graph smoothing**: The paper mentions "iterative graph-smoothing operator" without
   specifying the exact algorithm. We implement label propagation on the mesh adjacency
   graph with Gaussian-weighted probabilities, which is a standard approach.

7. **Sigma parameter**: σ is described as "scale hyperparameter relative to the mesh bounding box."
   We default to 0.1 * bounding_box_diagonal.

### URDF Generation
8. **Joint types**: The paper mentions revolute, prismatic, and fixed joints. We support
   all three with configurable axes, limits, and origins.

9. **Material properties**: The paper mentions material density, surface friction. We include
   these as optional URDF parameters with sensible defaults.

## Known Limitations

1. **No pretrained weights**: The VQ-VAE and MLLM cannot produce meaningful outputs without
   training on the paper's datasets (PhysXNet, PartNet-Mobility). The architecture is
   verified via unit tests for correctness.

2. **No MLLM integration**: The Qwen3-VL-8B backbone requires fine-tuning on 32 A100 GPUs
   with 960k QA pairs. This is far beyond the scope of an MVP.

3. **Standard convolutions**: We use dense PyTorch 3D convolutions rather than sparse
   convolution libraries (MinkowskiEngine). This is less efficient but more portable.

4. **Voxelization fidelity**: Simple surface voxelization may not match the quality of
   the paper's undisclosed voxelization pipeline.

5. **Segmentation seeds**: In the full system, seed points come from the MLLM's decoded
   voxel tokens. In our MVP, seeds are provided manually or synthetically generated.

6. **No multi-view rendering**: The visual encoder path (ViT on rendered images) is not
   implemented as it requires the full MLLM pipeline.

## Verification Status

| Component | Architecture Verified | Functionally Tested | Matches Paper |
|-----------|----------------------|--------------------:|--------------|
| 3D-UNet Encoder | Yes (shape tests) | Yes | Partial (exact arch unknown) |
| Vector Quantizer | Yes | Yes | Yes (Eq. 1) |
| 3D-UNet Decoder | Yes (shape tests) | Yes | Partial |
| Token Serializer | Yes | Yes | Yes (xyz = 64x+8y+z) |
| Voxelization | Yes | Yes | Partial (method unspecified) |
| Graph Segmentation | Yes | Yes | Yes (Eq. 2) |
| URDF Generator | Yes | Yes | Yes |
| Metrics | Yes | Yes | Yes |
