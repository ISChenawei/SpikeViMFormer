## SpikeViMFormer 2025 [[Paper](https://arxiv.org/pdf/2512.19365)] [[Models](#pre-trained-checkpoints)] [[Cite](#citation)]

<p align="left">
  <img src="access/1.png" alt="SpikeViMFormer overview" style="width:80%;">
</p>

<h1 align="center">Efficient Spike-driven Transformer for High-performance Drone-View Geo-Localization</h1>

<h3 align="center">
  <strong>Zhongwei Chen</strong><sup>1,2</sup>,
  <strong>Hai-Jun Rong</strong><sup>1,2</sup>,
  <strong>Xu, Longrun</strong><sup>3</sup>,
  <strong>Lu, Jie</strong><sup>3</sup>,
  <strong>Zou, Zhuo</strong><sup>3</sup>,
  <strong>Zhao-Xu Yang*</strong><sup>1,2</sup>,
  <strong>Guoqi Li*</strong><sup>4,5</sup>
</h3>

<div align="center">
  <sup>1</sup>School of Aerospace Engineering, Xi'an Jiaotong University, China<br>
  <sup>2</sup>State Key Laboratory for Strength and Vibration of Mechanical Structures<br>
  <sup>3</sup>College of Future Information Technology, Fudan University, China<br>
  <sup>4</sup>Institute of Automation, Chinese Academy of Sciences, China<br>
  <sup>5</sup>Peng Cheng Laboratory<br>
  <sup>*</sup>Corresponding authors
</div>

<div align="center">
  <p>
    <a href="https://ieeexplore.ieee.org/abstract/document/11622533/"><img src="https://img.shields.io/badge/Paper-IEEE-00629B?logo=ieee&logoColor=white" alt="IEEE paper"></a>
    <a href="https://arxiv.org/abs/2512.19365"><img src="https://img.shields.io/badge/arXiv-2512.19365-B31B1B?logo=arxiv&logoColor=white" alt="arXiv paper"></a>
    <a href="#pre-trained-checkpoints"><img src="https://img.shields.io/badge/Model-Download-2E8B57" alt="Download model"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-D22128" alt="Apache 2.0 license"></a>
  </p>
</div>

## <a id="motivation"></a>💡 Motivation
<p align="center">
  <img src="access/2.svg" alt="SpikeViMFormer framework" style="width:100%;">
  <img src="access/3.svg" alt="SpikeViMFormer results" style="width:100%;">
</p>

## <a id="method-overview"></a>🧩 Method Overview
<p align="center">
  <img src="access/4.svg" alt="SpikeViMFormer visualization" style="width:100%;">
</p>
This repository provides the official PyTorch implementation of **Efficient Spike-driven
Transformer for High-performance Drone-View Geo-Localization**. SpikeViMFormer is a
hardware-friendly spiking neural network framework for drone-view geo-localization (DVGL).
It combines a lightweight spike-driven Transformer backbone with Spike-Driven Selective
Attention (SSA), a Spike-Driven Hybrid State-Space block (SHS), and Hierarchical Re-ranking
Alignment Learning (HRAL).

The implementation supports the experiments on
[University-1652](https://github.com/layumi/University1652-Baseline) and
[SUES-200](https://github.com/Reza-Zhu/SUES-200-Benchmark).

## <a id="news"></a>🔥 News

- **July 19, 2026:** SpikeViMFormer was accepted by IEEE TCSVT 2026. 🎉
- **July 11, 2026:** Training code, evaluation code, and pre-trained checkpoints were released.

---

## <a id="table-of-contents"></a>📚 Table of Contents
- [Motivation](#motivation)
- [Method Overview](#method-overview)
- [Highlights](#highlights)
- [TODOs](#todos)
- [Installation](#installation)
- [Required Backbone Pre-training](#required-backbone-pre-training)
- [Dataset Access](#dataset-access)
- [Dataset Structure](#dataset-structure)
- [Project Structure](#project-structure)
- [Training](#training)
- [Evaluation](#evaluation)
- [Pre-trained Checkpoints](#pre-trained-checkpoints)
- [Python API](#python-api)
- [Testing](#testing)
- [License](#license)
- [Acknowledgments](#acknowledgments)
- [Citation](#citation)

## <a id="highlights"></a>✨ Highlights

- A shared dual-stream spike-driven Transformer for drone and satellite imagery.
- Direct initialization from the official E-SpikeFormer 10M and 19M ImageNet checkpoints.
- A self-contained Normalized Integer Leaky Integrate-and-Fire (NI-LIF) implementation.
- SSA for preserving critical local information under sparse spiking activation.
- SHS for capturing long-range dependencies with linear sequence complexity.
- HRAL for supervising the backbone with current-batch and historical neighborhood context.
- Lightweight inference: SSA and SHS are used during training and automatically bypassed
  after `model.eval()`.
- Unified training and evaluation commands for University-1652 and SUES-200.

## <a id="todos"></a>📜 TODOs

- [x] Release the training code.
- [x] Release the evaluation code.
- [x] Release the pre-trained SpikeViMFormer checkpoints.
- [ ] Add additional visualization and analysis tools.

## <a id="installation"></a>🛠️ Installation

Python 3.10 or later is recommended. Install the PyTorch build that matches your CUDA
environment, then install SpikeViMFormer in editable mode.

```bash
conda create -n spikevimformer python=3.10 -y
conda activate spikevimformer

# Install the appropriate PyTorch build for your CUDA environment first.
pip install torch torchvision
pip install -e .
```

For development and testing:

```bash
pip install -e ".[dev]"
```

The implementation depends on PyTorch, TorchVision, NumPy, Pillow, tqdm, and
Albumentations 2.x (which installs OpenCV) for the original data augmentation recipe.
The normalized integer spike operator is implemented in PyTorch. It clips activations
to `[0, 4]`, rounds, and divides by four, using the original straight-through gradient.

## <a id="required-backbone-pre-training"></a>📦 Required Backbone Pre-training

SpikeViMFormer is **not trained from a randomly initialized spike backbone**. A new DVGL
training run must initialize its backbone from the corresponding ImageNet-pretrained
[E-SpikeFormer](https://github.com/BICLab/Spike-Driven-Transformer-V3) checkpoint.

Download the base-model weights listed in the official
[E-SpikeFormer training guide](https://github.com/BICLab/Spike-Driven-Transformer-V3/blob/main/SDT_V3/Classification/Model_Base/Train_Base.md):

| SpikeViMFormer model | CLI variant | Required E-SpikeFormer backbone | Download |
| --- | --- | --- | --- |
| SpikeViMFormer-T | `tiny` | `V3_10.0M_1x4.pth` | [E-SpikeFormer](https://github.com/BICLab/Spike-Driven-Transformer-V3) |
| SpikeViMFormer-S | `small` | `V3_19.0M_1x4.pth` |[E-SpikeFormer](https://github.com/BICLab/Spike-Driven-Transformer-V3) |

Store the downloaded files locally, for example:

```text
pretrained/
├── V3_10.0M_1x4.pth
└── V3_19.0M_1x4.pth
```

Pass the matching file through `--backbone-checkpoint` when starting a new training run.
The loader discards the original ImageNet classification head and loads the complete
E-SpikeFormer feature extractor. It also rejects a 10M/19M checkpoint if it does not match
the selected `tiny`/`small` variant.

> `--backbone-checkpoint` is required for new training. It is not required with `--resume`
> because a SpikeViMFormer training checkpoint already contains the initialized backbone.

## <a id="dataset-access"></a>💾 Dataset Access

Please download and prepare the following datasets:

- [University-1652](https://github.com/layumi/University1652-Baseline)
- [SUES-200](https://github.com/Reza-Zhu/SUES-200-Benchmark)

The `--data-root` argument may point either to a parent directory containing the dataset
folders or directly to the selected dataset folder.

## <a id="dataset-structure"></a>📁 Dataset Structure

### University-1652

```text
data/
└── University-1652/
    ├── train/
    │   ├── drone/
    │   │   ├── 0001/
    │   │   ├── 0002/
    │   │   └── ...
    │   └── satellite/
    │       ├── 0001/
    │       ├── 0002/
    │       └── ...
    └── test/
        ├── query_drone/
        ├── gallery_drone/
        ├── query_satellite/
        └── gallery_satellite/
```

### SUES-200

```text
data/
└── SUES-200/
    ├── Training/
    │   ├── 150/
    │   │   ├── drone/<location_id>/*
    │   │   └── satellite/<location_id>/*
    │   ├── 200/
    │   ├── 250/
    │   └── 300/
    └── Testing/
        ├── 150/
        │   ├── query_drone/<location_id>/*
        │   ├── gallery_drone/<location_id>/*
        │   ├── query_satellite/<location_id>/*
        │   └── gallery_satellite/<location_id>/*
        ├── 200/
        ├── 250/
        └── 300/
```

The drone and satellite training folders must use matching location directory names. The
data loader automatically keeps shared identities and maps them to contiguous class labels.
For both retrieval directions, training pairs the first satellite image at each shared
location with every drone image there. The direction selects the evaluation query and
gallery folders. Evaluation preserves location names across both views. Evaluation can
run with the test folders alone.

Training applies a synchronized horizontal flip to each pair, followed by the original
view-specific JPEG compression, color jitter, blur/sharpening, and dropout augmentations.
Only satellite images receive random 90-degree rotations. Both views use ImageNet
normalization; evaluation uses only resizing and normalization. The active original
Albumentations recipe is ported to the 2.x API; optional weather experiments are not enabled.
Each training batch contains distinct location identities, avoiding false negatives in
the contrastive loss. The sampler randomizes groups with equal remaining sample counts
each time they are selected, so each location sees a wider range of negatives over an
epoch. It also shuffles the batch order and the sample order within each batch. The
effective batch size is capped by the number of shared locations and incomplete batches
are dropped.
Training requires at least two shared locations and `--batch-size` of at least two.

## <a id="project-structure"></a>🗂️ Project Structure

```text
SpikeViMFormer/
├── spikevimformer/
│   ├── data/                 # Dataset discovery and image transformations
│   ├── engine/               # Training and retrieval evaluation loops
│   ├── losses/               # InfoNCE, SSA alignment, and HRAL
│   ├── models/               # Spike quantization, backbone, SSA, SHS, and full model
│   └── utils/                # Checkpoint and reproducibility utilities
├── scripts/
│   ├── train.py              # Unified training entry point
│   └── evaluate.py           # Unified evaluation entry point
├── tests/
│   ├── test_data.py          # Dataset paths, pairing, labels, and transformations
│   ├── test_sampler.py       # Distinct-location contrastive batches
│   └── test_smoke.py         # Model and HRAL smoke tests
├── pyproject.toml
└── requirements.txt
```

## <a id="training"></a>🚀 Training

The portable training defaults follow the supplied original training script: 384 × 384
inputs, 5 epochs, batch size 64, AdamW with learning rate `1e-3` and weight decay `0.01`,
linear warmup for 10% of the planned steps, and cosine decay. The trainer uses
InfoNCE with 0.1 label smoothing, full spatial SSA alignment (weight 0.6), both
classification heads (weight 0.54), and sample-relation HRAL (`k=20`, weight 2).

The progress bar reports current loss, its epoch mean, each weighted loss term,
learning rate, and completed or skipped optimizer updates. The original historical
queue term uses detached embeddings and has no training gradient. Pass
`--history-samples 2048` to report it separately using occupied queue slots.

Two model variants are available:

| Paper name | CLI variant | Required backbone checkpoint | Descriptor dimension | Backbone parameters |
| --- | --- | --- | ---: | ---: |
| SpikeViMFormer-T | `tiny` | `V3_10.0M_1x4.pth` | 240 | 9.78 M |
| SpikeViMFormer-S | `small` | `V3_19.0M_1x4.pth` | 360 | 18.63 M |

### University-1652: Drone to Satellite

```bash
spikevimformer-train \
  --data-root ./data \
  --dataset University-1652 \
  --direction drone2satellite \
  --variant small \
  --backbone-checkpoint pretrained/V3_19.0M_1x4.pth \
  --output outputs/u1652-small-d2s
```

### University-1652: Satellite to Drone

```bash
spikevimformer-train \
  --data-root ./data \
  --dataset University-1652 \
  --direction satellite2drone \
  --variant small \
  --backbone-checkpoint pretrained/V3_19.0M_1x4.pth \
  --output outputs/u1652-small-s2d
```

### SUES-200

Use `--altitude` to select one of the four flight heights.

```bash
spikevimformer-train \
  --data-root ./data \
  --dataset SUES-200 \
  --direction drone2satellite \
  --altitude 300 \
  --variant small \
  --backbone-checkpoint pretrained/V3_19.0M_1x4.pth \
  --output outputs/sues200-300-small
```

If the package has not been installed in editable mode, run the module from the repository
root:

```bash
python -m scripts.train \
  --data-root ./data \
  --dataset University-1652 \
  --direction drone2satellite \
  --variant tiny \
  --backbone-checkpoint pretrained/V3_10.0M_1x4.pth
```

Each output directory contains:

- `config.json`: the complete experiment configuration;
- `last.pt`: the checkpoint from the latest epoch;
- `best.pt`: the checkpoint with the highest validation R@1.

Resume interrupted training with:

```bash
spikevimformer-train \
  --data-root ./data \
  --dataset University-1652 \
  --resume outputs/u1652-small-d2s/last.pt \
  --output outputs/u1652-small-d2s
```

Use the same model, dataset, and training schedule when resuming. Checkpoints written
by this training entry point include optimizer, scheduler, and applicable scaler state.

Use `--variant tiny` or reduce `--batch-size` if GPU memory is limited. Automatic mixed
precision is enabled on CUDA by default and can be disabled with `--no-amp`.
`--amp-dtype auto` (the default) prefers BF16 when every selected GPU supports it,
otherwise it uses FP16 with gradient scaling. BF16's wider numeric range helps avoid
overflow in spiking surrogate gradients. Use `--amp-dtype float16` to request FP16
explicitly. HRAL ranking always runs in float32 for stability.

### Four-GPU training

Select GPUs with `--gpu-ids`; setting `CUDA_VISIBLE_DEVICES` alone does not enable
multi-GPU execution. The following Bash command uses four GPUs with a total batch of
32 pairs (8 pairs per GPU):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m scripts.train \
  --data-root ./data \
  --dataset University-1652 \
  --direction drone2satellite \
  --variant small \
  --backbone-checkpoint pretrained/V3_19.0M_1x4.pth \
  --device cuda \
  --gpu-ids 0 1 2 3 \
  --batch-size 32 \
  --eval-batch-size 32 \
  --output outputs/u1652-small-d2s-4gpu
```

`--gpu-ids` uses logical device indices after `CUDA_VISIBLE_DEVICES` is applied.
For example, to use physical GPUs 4, 5, 6, and 7, set `CUDA_VISIBLE_DEVICES=4,5,6,7`
and keep `--gpu-ids 0 1 2 3`. This is a single-process DataParallel command; launch
with `python`, not `torchrun`. Training and validation forward passes are split
across the selected GPUs, while gathered descriptors retain the full batch for
the contrastive objectives. Checkpoints work with either single-GPU or multi-GPU runs.

The effective training batch (capped by the number of shared locations) must be a
multiple of the GPU count, with at least two pairs per GPU for BatchNorm. With four
GPUs, use a batch size such as 8, 16, 32, or 64. If memory is still insufficient,
reduce both `--batch-size` and `--eval-batch-size`.

## <a id="evaluation"></a>📊 Evaluation

### University-1652

```bash
spikevimformer-evaluate \
  --checkpoint outputs/u1652-small-d2s/best.pt \
  --data-root ./data \
  --dataset University-1652 \
  --direction drone2satellite
```

### SUES-200

```bash
spikevimformer-evaluate \
  --checkpoint outputs/sues200-300-small/best.pt \
  --data-root ./data \
  --dataset SUES-200 \
  --direction drone2satellite \
  --altitude 300
```

Evaluation reports Recall@1, Recall@5, Recall@10, and Average Precision (AP). The model
uses the original benchmark convention: gallery identities with no matching query
identity are excluded before scoring, and AP uses trapezoidal interpolation. The
model variant and class count are read from metadata or inferred from supported legacy
weights. External checkpoints can specify `--variant` and `--num-classes` explicitly.

## <a id="pre-trained-checkpoints"></a>🤗 Pre-trained Checkpoints

### E-SpikeFormer backbone initialization

The backbone weights required before DVGL training come from the official
[E-SpikeFormer repository](https://github.com/BICLab/Spike-Driven-Transformer-V3), not from
the SpikeViMFormer checkpoint folder:

| SpikeViMFormer model | CLI variant | Required E-SpikeFormer backbone | Download |
| --- | --- | --- | --- |
| SpikeViMFormer-T | `tiny` | `V3_10.0M_1x4.pth` | [Google Drive](https://drive.google.com/drive/folders/1l_cMkAlHdEytL7SCkZkynEiIRTKvcNBQ?usp=drive_link) |
| SpikeViMFormer-S | `small` | `V3_19.0M_1x4.pth` | [Google Drive](https://drive.google.com/drive/folders/1l_cMkAlHdEytL7SCkZkynEiIRTKvcNBQ?usp=drive_link) |

These files are passed to `spikevimformer-train` with `--backbone-checkpoint` and are only
used to initialize the spike backbone.

### Our SpikeViMFormer checkpoints

The following folder contains the final DVGL checkpoints used for evaluation:

- **Google Drive:**
  [SpikeViMFormer checkpoints](https://drive.google.com/drive/folders/1l_cMkAlHdEytL7SCkZkynEiIRTKvcNBQ?usp=drive_link)
- **Baidu Netdisk:** Coming soon.

Download a fine-tuned SpikeViMFormer checkpoint and pass its path to
`spikevimformer-evaluate` using the `--checkpoint` argument. Evaluation does not separately
load an E-SpikeFormer file because the backbone is already included in the fine-tuned
checkpoint.

The evaluator translates known original `model_1.*` keys and loads the model strictly.
The local 19M original checkpoints were checked against the restored parameter layout.
Training checkpoints from the earlier experimental refactor have different training
branches. Start a fresh training run from the matching ImageNet backbone when migrating.

The released training branches come from the original `SNN.py` and use the single-step
quantizer from the supplied backbone source. This entry point does not reproduce the
separate NI-LIF ablation scripts.

## <a id="python-api"></a>🐍 Python API

```python
import torch

from spikevimformer import build_model

model = build_model(num_classes=701, variant="small")
model.load_backbone_checkpoint("pretrained/V3_19.0M_1x4.pth")
model.eval()

images = torch.randn(2, 3, 384, 384)
with torch.inference_mode():
    descriptors = model(images).descriptor

print(descriptors.shape)  # torch.Size([2, 360])
```

Descriptors returned in evaluation mode are L2-normalized. During training, the model also
returns raw pooled descriptors, spatial SSA features, and logits from both classifiers.

## <a id="testing"></a>✅ Testing

Install the optional development dependencies and run:

```bash
python -m compileall -q spikevimformer scripts
pytest -q
```

Tests cover forward and backward passes, the original loss equations, mixed precision,
checkpoint loading, both datasets, and the original retrieval metric protocol.

## <a id="license"></a>🎫 License

This project is licensed under the [Apache License 2.0](LICENSE).

## <a id="acknowledgments"></a>🙏 Acknowledgments

This repository builds upon ideas and code from
[DAC](https://github.com/SummerpanKing/DAC),
[Meta-SpikeFormer](https://github.com/BICLab/Spike-Driven-Transformer-V2), and
[E-SpikeFormer](https://github.com/BICLab/Spike-Driven-Transformer-V3). We thank the authors
for making their excellent work publicly available.

## <a id="citation"></a>📌 Citation

If you find this work useful in your research, please cite:

```bibtex
@ARTICLE{11622533,
  author={Chen, Zhongwei and Rong, Hai-Jun and Xu, Longrun and Lu, Jie and Zou, Zhuo and Yang, Zhao-Xu and Li, Guoqi},
  journal={IEEE Transactions on Circuits and Systems for Video Technology}, 
  title={Efficient Spike-driven Transformer for High-performance Drone-View Geo-Localization}, 
  year={2026},
  volume={},
  number={},
  pages={1-1},
  keywords={Drones;Satellites;Educational institutions;Training;Modeling;Learning (artificial intelligence);Location awareness;Distance measurement;Neurons;Visualization;drone-view geo-localization;artificial neural networks;spiking neural network;re-ranking alignment},
  doi={10.1109/TCSVT.2026.3716422}}

```
