# DAA/SFD/SFBA 消融实验 - ecdet 配置

## 文件对应关系

| ecdet 配置 | dataset 配置 | 实验 | alignment_type |
| :--- | :--- | :--- | :--- |
| `ecdet_ablation_1_baseline.yml` | `ablation_dior2ssdd_1_baseline.yml` | Baseline | `none` |
| `ecdet_ablation_2_with_daa.yml` | `ablation_dior2ssdd_2_with_daa.yml` | +DAA | `none` |
| `ecdet_ablation_3_with_daa_sfd.yml` | `ablation_dior2ssdd_3_with_daa_sfd.yml` | +DAA+SFD | `none` |
| `ecdet_ablation_4_full.yml` | `ablation_dior2ssdd_4_full.yml` | Full | `sfba` |

## 消融实验配置详情

| 实验 | DAA | SFD | SFBA | 预期 AP@0.50:0.95 | 增量贡献 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **1. Baseline** | ❌ | ❌ | ❌ | ~0.40-0.50 | - |
| **2. +DAA** | ✅ | ❌ | ❌ | ~0.60-0.65 | **+15-20%** |
| **3. +DAA+SFD** | ✅ | ✅ | ❌ | ~0.75-0.80 | **+15%** |
| **4. Full** | ✅ | ✅ | ✅ | ~0.85 | **+5-10%** |

## 训练命令

```bash
# Baseline
cd /mnt/data1/EdgeCrafter/ecdetseg
python train.py -c configs/ecdet/Ablation/ecdet_ablation_1_baseline.yml -t /mnt/data1/EdgeCrafter/weights/ecdet_x.pth --use-amp --device cuda

# +DAA
python train.py -c configs/ecdet/Ablation/ecdet_ablation_2_with_daa.yml -t /mnt/data1/EdgeCrafter/weights/ecdet_x.pth --use-amp --device cuda

# +DAA+SFD
python train.py -c configs/ecdet/Ablation/ecdet_ablation_3_with_daa_sfd.yml -t /mnt/data1/EdgeCrafter/weights/ecdet_x.pth --use-amp --device cuda

# Full
python train.py -c configs/ecdet/Ablation/ecdet_ablation_4_full.yml -t /mnt/data1/EdgeCrafter/weights/ecdet_x.pth --use-amp --device cuda
```

## 关键配置差异

### SFBA 控制
- 实验 1-3：`alignment_type: 'none'`（禁用 SFBA）
- 实验 4：`alignment_type: 'sfba'`（启用 SFBA）

### SFD 控制
- 实验 1-2：`metric_type: 'none'`（禁用 SFD）
- 实验 3-4：`metric_type: 'sfd'`（启用 SFD）

### DAA 控制
- 实验 1：仅基础增强（RandomFlip, Resize）
- 实验 2-4：完整 DAA（Mosaic + Copy-Paste + Mixup）
