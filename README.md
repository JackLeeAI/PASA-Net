# PASA-Net

> **Under review.** Full code, models, and documentation will be released upon paper acceptance.

**PASA-Net** is a lightweight framework for few-shot cross-modal ship detection (optical → SAR), built upon [EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter).

---

## 📦 Installation

```bash
conda create -n ec python=3.11 -y
conda activate ec
pip install -r requirements.txt
```

## 🚀 Quick Start

```bash
cd ecdetseg

# Training (DIOR → SSDD / ISDD)
bash scripts/train_dior2ssdd_k_shot.sh
bash scripts/train_dior2isdd_k_shot.sh
bash scripts/train_isdd2ssdd_k_shot.sh
bash scripts/train_ablation.sh
```

---

## 📄 License

[Apache 2.0](./LICENSE)

## 📚 Citation

```bibtex
@article{li2026pasanet,
  title={PASA-Net: Physics-Aware Spatial-Frequency Alignment for Few-Shot Cross-Modal Remote Sensing Ship Detection},
  author={Li, Chao and Zhang, Qi and Liang, Xiao and Xiao, Yuhang and Li, Shenzhi and Wang, Peng},
  journal={Under Review},
  year={2026}
}
```
