#!/bin/bash

# GPU Task Script - Generated for AI-TOD to ISDD Few-shot Training
# Created: $(date)

set -e  # Exit on error
set -u  # Exit on undefined variable
set -o pipefail

# 检查是否传入了 K 参数
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <k_shot_value>"
    echo "Example: $0 3   (for 3-shot training)"
    echo "Example: $0 5   (for 5-shot training)"
    echo "Example: $0 10  (for 10-shot training)"
    exit 1
fi

K_SHOT=$1
if [[ "${K_SHOT}" != "3" && "${K_SHOT}" != "5" && "${K_SHOT}" != "10" ]]; then
    echo "Error: k_shot_value must be one of {3, 5, 10}. Got: ${K_SHOT}"
    exit 1
fi
echo "========================================="
echo "Starting preparation for AITOD2ISDD ${K_SHOT}-shot training"
echo "========================================="

# 1. GPU Validation Section
echo "Checking GPU availability..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "Error: nvidia-smi not found. Please ensure NVIDIA drivers are installed."
    exit 1
fi

if ! nvidia-smi &> /dev/null; then
    echo "Error: Failed to communicate with NVIDIA driver."
    exit 1
fi

# Check CUDA version
echo "CUDA Status:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

# 设置 CUDA 设备，默认使用 0 号显卡
export CUDA_VISIBLE_DEVICES=0

# 进入训练代码目录
cd /mnt/data1/EdgeCrafter/ecdetseg

# 激活 conda 环境
CONDA_ENV="ec"

# 动态设置 K-shot 配置文件
CONFIG="configs/ecdet/ecdet_aitod2isdd_${K_SHOT}_shot.yml"
WEIGHTS="/mnt/data1/EdgeCrafter/weights/ecdet_x.pth"

# 检查对应的配置文件是否存在
if [ ! -f "$CONFIG" ]; then
    echo "Error: Configuration file $CONFIG does not exist."
    echo "Please ensure you have generated the config for ${K_SHOT}-shot."
    exit 1
fi

# 生成带时间戳的输出目录
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="outputs/AITOD2ISDD/ecdet_aitod2isdd_${K_SHOT}_shot_${TIMESTAMP}"

echo "Config: $CONFIG"
echo "Weights: $WEIGHTS"
echo "Output Directory: $OUTPUT_DIR"

# 确保输出目录存在
mkdir -p "$OUTPUT_DIR"

LOG_FILE="${OUTPUT_DIR}/train.log"

# 使用 conda 环境中的 python 绝对路径，并加上 -u 参数强制不缓存输出
PYTHON_EXEC=""
if [ -x "/home/jack/.conda/envs/${CONDA_ENV}/bin/python" ]; then
    PYTHON_EXEC="/home/jack/.conda/envs/${CONDA_ENV}/bin/python"
elif [ -x "$HOME/.conda/envs/${CONDA_ENV}/bin/python" ]; then
    PYTHON_EXEC="$HOME/.conda/envs/${CONDA_ENV}/bin/python"
elif command -v python >/dev/null 2>&1; then
    PYTHON_EXEC="python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_EXEC="python3"
else
    echo "Error: python not found."
    exit 1
fi

echo "Python: ${PYTHON_EXEC}"
${PYTHON_EXEC} - <<'PY'
import sys
try:
    import torch
except Exception as e:
    raise SystemExit(f"ERROR: PyTorch import failed: {e}")
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: torch.cuda.is_available() is False. Please install CUDA-enabled PyTorch.")
PY

WEIGHTS_OPT=()
if [ -f "$WEIGHTS" ]; then
    WEIGHTS_OPT=(-t "$WEIGHTS")
else
    echo "Warning: Weights file not found: $WEIGHTS"
    echo "Warning: Will start training without -t (tuning checkpoint)."
fi

# 3. Task Execution
echo "Executing training command with nohup (background)..."
if ! command -v nohup >/dev/null 2>&1; then
    echo "Error: nohup not found. Please install coreutils or run without nohup."
    exit 1
fi

nohup ${PYTHON_EXEC} -u train.py \
    -c "$CONFIG" \
    "${WEIGHTS_OPT[@]}" \
    --use-amp \
    --device cuda \
    --output-dir "$OUTPUT_DIR" > "$LOG_FILE" 2>&1 &

PID=$!
echo "Started background training. PID: ${PID}"
echo "Log file: ${LOG_FILE}"
echo "Monitor: tail -f ${LOG_FILE}"

echo "Training initialization finished."
echo "由于沙箱环境限制，请在 IDE 的终端中手动运行此脚本以使用 GPU。"
