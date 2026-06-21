# DAA/SFD/SFBA 消融实验配置（逐模块递增）

## 实验说明

本文件夹包含 DIOR2SSDD 10-shot 配置下的消融实验，采用**逐模块递增**方式验证每个模块的增量贡献。

## 三个创新模块

| 缩写 | 全称 | 层级 | 功能 |
| :--- | :--- | :--- | :--- |
| **DAA** | Domain-aware Augmentation | 数据层 | 域感知数据增强（Mosaic + Copy-Paste + Mixup） |
| **SFD** | Spatial-Frequency Distillation | 样本层 | 空间-频率双维度样本筛选 |
| **SFBA** | Spatial-Frequency Branch Alignment | 特征层 | 空间-频率双分支特征对齐 |

## 实验设计（逐模块递增）

| 实验 | DAA | SFD | SFBA | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| **1. Baseline** | ❌ | ❌ | ❌ | 无任何模块 |
| **2. +DAA** | ✅ | ❌ | ❌ | 仅启用数据增强 |
| **3. +DAA+SFD** | ✅ | ✅ | ❌ | 启用数据增强+样本筛选 |
| **4. Full** | ✅ | ✅ | ✅ | 完整版（所有模块） |

## 文件列表

| 文件名 | 实验 | 配置说明 |
| :--- | :--- | :--- |
| `ablation_dior2ssdd_1_baseline.yml` | Baseline | 禁用 DAA + SFD + SFBA |
| `ablation_dior2ssdd_2_with_daa.yml` | +DAA | 启用 DAA，禁用 SFD + SFBA |
| `ablation_dior2ssdd_3_with_daa_sfd.yml` | +DAA+SFD | 启用 DAA + SFD，禁用 SFBA |
| `ablation_dior2ssdd_4_full.yml` | Full | 完整版（所有模块启用） |

## 配置详情

### 1. Baseline（无任何模块）
```yaml
# 数据增强：禁用
# SFD：禁用
# SFBA：禁用（ecdets配置需 alignment_type: 'none'）
```

### 2. +DAA（仅数据增强）
```yaml
# 数据增强：启用 Mosaic + Copy-Paste + Mixup
# SFD：禁用
# SFBA：禁用（ecdets配置需 alignment_type: 'none'）
```

### 3. +DAA+SFD（数据增强+样本筛选）
```yaml
# 数据增强：启用
# SFD：启用（metric_type: 'sfd'）
# SFBA：禁用（ecdets配置需 alignment_type: 'none'）
```

### 4. Full（完整版）
```yaml
# 数据增强：启用
# SFD：启用
# SFBA：启用
```

## 预期结果对比

| 实验 | DAA | SFD | SFBA | 预期 AP@0.50:0.95 | 增量贡献 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **1. Baseline** | ❌ | ❌ | ❌ | ~0.40-0.50 | - |
| **2. +DAA** | ✅ | ❌ | ❌ | ~0.60-0.65 | **+15-20%** |
| **3. +DAA+SFD** | ✅ | ✅ | ❌ | ~0.75-0.80 | **+15%** |
| **4. Full** | ✅ | ✅ | ✅ | ~0.85 | **+5-10%** |

## 注意事项

1. **无SFBA实验**（1-3）需要在 ecdet 配置文件中设置：
   ```yaml
   ECDet:
     alignment_type: 'none'
   ```

2. **训练命令**：
   ```bash
   # Baseline
   bash scripts/train_ablation.sh 1_baseline
   
   # +DAA
   bash scripts/train_ablation.sh 2_with_daa
   
   # +DAA+SFD
   bash scripts/train_ablation.sh 3_with_daa_sfd
   
   # Full
   bash scripts/train_ablation.sh 4_full
   ```
