#!/bin/bash

# ==========================================
# 核心路径配置 (由用户自行修改)
# ==========================================
# 1. 模型权重路径
WEIGHTS_PATH="/mnt/data1/EdgeCrafter/ecdetseg/outputs/DIOR2ISDD/ecdet_dior2isdd_10_shot_20260411_072620/best.pth"

# 2. 推理结果输出目录
OUTPUT_DIR="/mnt/data1/EdgeCrafter/ecdetseg/outputs/DIOR2ISDD/ecdet_dior2isdd_10_shot_20260411_072620/inference_vis"

# 3. 配置文件路径
CONFIG_PATH="configs/ecdet/ecdet_dior2isdd_10_shot.yml"

# 4. 可视化结果保存开关 (true: 保存, false: 不保存)
SAVE_VISUALIZATION=true

# 5. 运行时配置
CUDA_DEVICE=0
CODE_DIR="/mnt/data1/EdgeCrafter/ecdetseg"
CONDA_ENV="ec"

# ==========================================
# 执行逻辑
# ==========================================
export CUDA_VISIBLE_DEVICES=$CUDA_DEVICE
cd $CODE_DIR

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found. Please ensure NVIDIA driver is installed and accessible."
    exit 1
fi

if [ ! -f "$WEIGHTS_PATH" ]; then
    echo "Weights not found: $WEIGHTS_PATH"
    exit 1
fi

if [ ! -f "$CONFIG_PATH" ]; then
    echo "Config not found (relative to $CODE_DIR): $CONFIG_PATH"
    exit 1
fi

VIS_ARG=""
if [ "$SAVE_VISUALIZATION" = true ]; then
    VIS_ARG="--save-vis"
    echo "Starting inference with weight: $WEIGHTS_PATH (Visualization ENABLED)"
else
    echo "Starting inference with weight: $WEIGHTS_PATH (Visualization DISABLED)"
fi

echo "Results will be saved to: $OUTPUT_DIR"

# 确保输出目录存在
mkdir -p $OUTPUT_DIR

# 定义日志文件路径
LOG_FILE="${OUTPUT_DIR}/inference.log"
echo "Inference log will be saved to: $LOG_FILE"

# 运行推理命令
# 使用绝对路径调用 Python 避免环境干扰
# 使用 | tee $LOG_FILE 同时输出到屏幕和文件
PYTHON_EXEC="/home/jack/.conda/envs/${CONDA_ENV}/bin/python"

$PYTHON_EXEC train.py \
    -c $CONFIG_PATH \
    -t $WEIGHTS_PATH \
    --output-dir $OUTPUT_DIR \
    --test-only \
    $VIS_ARG 2>&1 | tee $LOG_FILE
