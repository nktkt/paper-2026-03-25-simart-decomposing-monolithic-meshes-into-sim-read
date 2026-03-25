# SIMART: Decomposing Monolithic Meshes into Sim-ready Articulated Assets via MLLM

**Unofficial MVP implementation** of the paper:

> Chuanrui Zhang, Minghan Qin, Yuang Wang, Baifeng Xie, Hang Li, Ziwei Wang.
> "SIMART: Decomposing Monolithic Meshes into Sim-ready Articulated Assets via MLLM."
> arXiv:2603.23386, March 2026. ByteDance Seed & NTU.
>
> [Paper](https://arxiv.org/abs/2603.23386) | [Project Page](https://simart-mllm.github.io/)

## What This Project Implements

This is a minimum viable implementation of the core algorithmic components described in the SIMART paper. SIMART transforms static 3D meshes into simulation-ready articulated assets by jointly performing part-level decomposition and kinematic prediction.

### Implemented Components

| Component | Paper Section | Status |
|-----------|--------------|--------|
| Sparse 3D VQ-VAE (encoder, decoder, quantizer) | Sec 3.3, Fig 3 | Architecture implemented |
| Zero-token sparsity mechanism (Eq. 1) | Sec 3.3 | Fully implemented |
| Sparse token serialization (`<voxel> [xyz] [K]`) | Sec 3.3 | Fully implemented |
| Mesh voxelization (64^3 grid) | Sec 3.2 | Fully implemented |
| Graph-based surface segmentation (Eq. 2) | Sec 3.4 | Fully implemented |
| URDF generation with kinematic chain | Sec 3.4 | Fully implemented |
| Evaluation metrics (Type, Axis, Origin, IoU, CD) | Sec 4.1 | Fully implemented |
| End-to-end pipeline | Full paper | Fully implemented |

### Intentionally Omitted

- **MLLM backbone (Qwen3-VL-8B)**: Requires fine-tuning on 32 A100 GPUs with 960k QA pairs
- **VQ-VAE training**: Requires 8 A100 GPUs with PhysXNet/PartNet-Mobility datasets
- **SIMART-Bench benchmark**: Requires proprietary datasets
- **VR/AR integration**: Application-level feature
- **SAM3D integration**: External dependency

## Project Structure

```
src/simart/
    vqvae/
        encoder.py          # 3D-UNet encoder (64^3 -> 16^3 x C)
        decoder.py          # 3D-UNet decoder (16^3 x C -> 64^3)
        quantizer.py        # Vector quantization with zero-token (Eq. 1)
        tokenizer.py        # Sparse token serialization/deserialization
        model.py            # Full VQ-VAE model
    mesh/
        voxelization.py     # Mesh -> 64^3 voxel grid
        io.py               # Mesh I/O + synthetic mesh creation
    segmentation/
        graph_segment.py    # Gaussian-weighted graph segmentation (Eq. 2)
    urdf/
        generator.py        # URDF file generation
    metrics/
        evaluation.py       # Type Accuracy, Axis/Origin Error, IoU, CD
    pipeline.py             # End-to-end pipeline
tests/                      # 60 unit and integration tests
examples/
    demo_pipeline.py        # Demo on synthetic cabinet
docs/
    plan.md                 # Implementation plan
    assumptions.md          # Assumptions and limitations
    review.md               # Quality review results
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- numpy >= 1.24
- scipy >= 1.10
- trimesh >= 4.0

## Installation

```bash
# Clone the repository
git clone https://github.com/<user>/paper-2026-03-25-simart-decomposing-monolithic-meshes-into-sim-read.git
cd paper-2026-03-25-simart-decomposing-monolithic-meshes-into-sim-read

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install with dev dependencies
pip install -e ".[dev]"
```

## Usage

### End-to-End Pipeline

```python
import numpy as np
from simart.mesh.io import create_box_mesh
from simart.pipeline import SIMARTPipeline, PartSpec

# Create or load a mesh
vertices, faces = create_box_mesh(center=(0, 0, 0), size=(0.5, 0.6, 0.4))

# Define part specifications (in full SIMART, these come from the MLLM)
part_specs = [
    PartSpec(
        part_id=0, name="base", seed_points=vertices,
        joint_type="fixed",
    ),
    PartSpec(
        part_id=1, name="door", seed_points=door_vertices,
        joint_type="revolute", parent_id=0,
        joint_axis=(0, 0, 1), joint_limits=(-1.57, 0),
    ),
]

# Run pipeline
pipeline = SIMARTPipeline(use_vqvae=True)
result = pipeline.run(vertices, faces, part_specs, object_name="cabinet")

# Access results
print(result.vertex_labels)      # Per-vertex part labels
print(result.face_labels)        # Per-face part labels
print(result.urdf_string)        # Generated URDF
print(result.sparse_tokens_text) # Sparse VQ-VAE tokens
```

### Individual Components

```python
# VQ-VAE
from simart.vqvae import SparseVQVAE, SparseTokenizer
model = SparseVQVAE(latent_dim=64, num_embeddings=4096)
x_recon, indices, vq_loss = model(voxel_tensor)

# Tokenizer
tokenizer = SparseTokenizer(grid_size=8)
tokens = tokenizer.serialize(indices)
text = tokenizer.tokens_to_text(tokens)

# Segmentation
from simart.segmentation import GraphSegmenter
segmenter = GraphSegmenter(sigma_scale=0.1)
vertex_labels, face_labels = segmenter.segment(vertices, faces, seed_points)

# Metrics
from simart.metrics import chamfer_distance, compute_iou
cd = chamfer_distance(pred_points, gt_points)
iou = compute_iou(pred_labels, gt_labels)
```

## Example

```bash
# Run the demo on a synthetic cabinet
python examples/demo_pipeline.py --output-dir output/demo_cabinet

# Skip VQ-VAE for faster segmentation-only demo
python examples/demo_pipeline.py --no-vqvae
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test module
python -m pytest tests/test_vqvae.py -v

# Lint
ruff check src/ tests/
```

## Limitations

1. **No pretrained weights**: The VQ-VAE and MLLM require training on large-scale datasets
   (PhysXNet: 39,600 objects, PartNet-Mobility) using 8-32 A100 GPUs, which is beyond the
   scope of this implementation. Without trained weights, the VQ-VAE produces untrained outputs.

2. **No MLLM integration**: The core innovation of SIMART is the unified MLLM (Qwen3-VL-8B)
   that jointly reasons about geometry, vision, and language. This requires fine-tuning with
   960k QA pairs on 32 A100 GPUs.

3. **Seed points are manual**: In the full system, seed points for segmentation are generated
   by the MLLM's decoded voxel tokens. In this MVP, they must be provided externally.

4. **Standard convolutions**: We use dense PyTorch 3D convolutions rather than sparse
   convolution libraries (MinkowskiEngine/torchsparse) for portability.

## Future Work

- Integrate with Qwen3-VL or similar MLLM for end-to-end inference
- Train VQ-VAE on publicly available 3D datasets (ShapeNet, Objaverse)
- Add sparse convolution support for efficiency
- Implement the full SIMART-Bench evaluation suite
- Add physics simulation integration (Isaac Sim, PyBullet)

## Disclaimer

This is an **unofficial implementation** created for educational and research purposes.
It is not affiliated with ByteDance Seed, NTU, or the original authors.
The implementation is based solely on the publicly available paper and does not include
pretrained weights or proprietary datasets.
