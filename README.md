<h1 align="center">DGCFusion</h1>
<p align="center"><strong>Coupled Learning of Depth Geometry and Image Representations for Infrared and Visible Image Fusion</strong></p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.6.0">
</p>

DGCFusion takes a registered infrared and visible image pair and produces a fused luminance image. It estimates relative depth separately for each input, uses depth and appearance features to exchange information across the two images, and reconstructs a color result with the visible image's chrominance. Training uses depth estimates from a frozen teacher and requires no ground-truth depth maps.

## Release contents

| Component | Where to find it |
| --- | --- |
| Model and training code | [Model](model/system.py) · [Training](train.py) · [Configuration](config.py) |
| Pretrained MSRS fusion model | [Final checkpoint](CHECKPOINT/dual_stream_coupled_fusion_depth/final_model.pth) |
| Depth Anything V2 Small teacher | [Verified weight download](scripts/download_depth.py) |
| Inference and diagnostics | [Inference](test.py) · [Depth diagnostics](diagnostics.py) |
| Implementation tests | [Test suite](tests/) |

## Installation

The recorded CPU test environment used Python 3.12, PyTorch 2.6.0 and torchvision 0.21.0. From a fresh Python environment, clone the repository and install the dependencies. For CUDA, install the PyTorch and torchvision builds that match your system first.

```bash
git clone https://github.com/jiazhuangdiandian/DGCFusion.git
cd DGCFusion
python -m pip install -r requirements.txt
python scripts/download_depth.py
```

The last command downloads the official teacher to `weights/depth_anything_v2_vits.pth` and checks its SHA-256 digest. The separate DGCFusion checkpoint is included in `CHECKPOINT/`.

## Inference

Use one RGB visible image and one 8-bit infrared image per scene. Pairs must be spatially registered, have identical dimensions, and have matching paths and filename stems relative to their modality folders. The extensions may differ. Supply your own paired images in this layout:

```text
datasets/MSRS/
├── test/
│   ├── vi/scene_001.jpg
│   └── ir/scene_001.png
└── train/
    ├── vi/scene_002.jpg
    └── ir/scene_002.png
```

Run these commands from the repository root to check the pairs and fuse them with the included checkpoint:

```bash
python scripts/check_dataset.py --vis-dir datasets/MSRS/test/vi --ir-dir datasets/MSRS/test/ir
python test.py --vis-dir datasets/MSRS/test/vi --ir-dir datasets/MSRS/test/ir --output OUTPUT/MSRS
```

The default device setting selects CUDA when available and otherwise runs on CPU. To choose explicitly, add `--device cpu` or `--device cuda:0`. Inference computes the two relative-depth priors online by default. If you have already prepared a compatible test-set cache, pass its directory with `--cache-dir`.

| Output under `OUTPUT/MSRS/` | Contents |
| --- | --- |
| `y/` | Fused luminance PNG for each pair |
| `rgb/` | Fused luminance combined with visible-image chrominance |
| `depth_comparison/`, `depth_numeric/` | Visual comparisons and numerical arrays for the two teacher priors and model predictions |
| `report.json` | Per-image timing and loss diagnostics |

Add `--no-save-diagnostics` to skip the depth exports. The depth maps use a relative scale. The losses in `report.json` describe the training objectives and should be interpreted separately from benchmark fusion-quality scores.

## How DGCFusion works

```mermaid
flowchart LR
    V[Visible RGB] --> VT[Visible image and depth streams]
    I[Infrared] --> IT[Infrared image and depth streams]
    V --> VP[Visible depth prior]
    I --> IP[Infrared depth prior]
    VP --> VT
    IP --> IT
    VT --> X[Geometry-conditioned window exchange]
    IT --> X
    X --> V2[Next visible coupling stage]
    X --> I2[Next infrared coupling stage]
    V2 --> D[Fusion decoder]
    I2 --> D
    D --> Y[Fused luminance]
```

The frozen Depth Anything V2 Small teacher produces each prior independently. Within each modality, image and depth-task features interact. Across modalities, the network uses both feature types to match corresponding windows and exchanges image features in both directions. Each depth branch learns from its own teacher's local depth ordering and a tolerance band. A fusion-priority gradient policy handles conflicts between the main fusion objective and the auxiliary depth objective. See the [architecture notes](docs/ARCHITECTURE.md) and [supervision and gradient policy](docs/ROBUST_SUPERVISION.md) for the details.

## Training and verification

Start a separate run to preserve the supplied checkpoint. Training prepares the depth cache on the first run and reuses matching entries on subsequent runs.

```bash
python train.py --vis-dir datasets/MSRS/train/vi --ir-dir datasets/MSRS/train/ir --run-dir CHECKPOINT/my_run
python test.py --checkpoint CHECKPOINT/my_run/final_model.pth --vis-dir datasets/MSRS/test/vi --ir-dir datasets/MSRS/test/ir --output OUTPUT/my_run
```

To inspect the available training options or run the implementation checks on synthetic fixtures:

```bash
python train.py --help
python smoke_test.py
```

## Acknowledgments

DGCFusion uses [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) as its frozen relative-depth teacher. The bundled upstream code is accompanied by its [license](third_party/DEPTH_ANYTHING_V2_LICENSE). The image–task interaction draws on [MRFS](https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_MRFS_Mutually_Reinforcing_Image_Fusion_and_Segmentation_CVPR_2024_paper.html); the [method comparison](docs/MRFS_MAPPING.md) explains how DGCFusion uses a depth task in each modality.
