# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EdgeCrafter is a computer vision project for object detection, instance segmentation, and pose estimation using compact Vision Transformers (ViT) optimized for edge deployment. Based on RT-DETR architecture with task-specific distillation.

## Installation
```bash
conda create -n ec python=3.11 -y
conda activate ec
pip install -r requirements.txt
```

## Key Commands

### Training
```bash
cd ecdetseg

# Single GPU training
python train.py -c configs/ecdet/ecdet_{size}.yml --use-amp --seed=0

# Multi-GPU training (4 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/ecdet/ecdet_{size}.yml --use-amp --seed=0

# Fine-tuning from checkpoint
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/ecdet/ecdet_{size}.yml --use-amp --seed=0 -t /path/to/checkpoint.pth
```

### Few-Shot Domain Adaptation
```bash
# Available scripts: dior2ssdd, dior2isdd, hrrsd2isdd, aitod2isdd, isdd2ssdd
bash scripts/train_dior2ssdd_k_shot.sh

# Run ablation study
bash scripts/train_ablation.sh
```

### Evaluation
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  train.py -c configs/ecdet/ecdet_{size}.yml --test-only -r /path/to/model.pth
```

### Inference
```bash
# PyTorch inference
python tools/inference/torch_inf.py -c configs/ecdet/ecdet_l.yml -r ecdet_l.pth -i image.jpg

# ONNX inference
python tools/inference/onnx_inf.py -o ecdet_l.onnx -i image.jpg
```

## Architecture

### Model Types
- **ECDet**: Object detection (configs in `ecdet/`)
- **ECSeg**: Instance segmentation (configs in `ecseg/`)
- **ECPose**: Pose estimation (configs in `ecpose/`)

### Core Components
- **Backbone**: ViTAdapter (ECViT) - Efficient Vision Transformer adapter with interaction indexes
- **Encoder**: HybridEncoder - CSP-based feature fusion with intra/inter-channel attention
- **Decoder**: ECTransformer - DETR-style transformer with denoising queries
- **Criterion**: ECCriterion - Focal loss + bbox loss + GIoU + distribution focal loss

### Module Structure
```
ecdetseg/
├── engine/
│   ├── core/          # YAMLConfig, workspace, config loading
│   ├── data/          # Dataloader, datasets, transforms
│   ├── edgecrafter/   # Model components (ecvit.py, decoder.py, criterion.py)
│   ├── optim/         # Optimizer, LR scheduler
│   └── solver/        # ECSolver, training/validation loops
├── configs/
│   ├── ecdet/         # Detection configs (ecdet_s/m/l/x.yml)
│   ├── ecseg/         # Segmentation configs
│   ├── dataset/       # Dataset configs (COCO format)
│   └── ablation/      # Ablation study configs
├── tools/             # Inference, deployment scripts
└── train.py           # Entry point
```

## Dataset Configuration

Datasets use COCO format with `annotations.json` containing `images`, `annotations`, and `categories`. Update dataset paths in `configs/dataset/*.yml`.

### Domain Adaptation Datasets
Source→Target formats: `dior2ssdd`, `dior2isdd`, `hrrsd2isdd`, `aitod2isdd`, `isdd2ssdd`
- 3-shot, 5-shot, 10-shot configurations
- Optical to SAR ship detection scenarios
