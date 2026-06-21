import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from engine.core import YAMLConfig
from engine.data.dataset.osdafsd_dataset import OSDAFSDDataset
from engine.data.dataloader import DataLoader

def test_dataloader():
    config_path = '/mnt/data1/EdgeCrafter/ecdetseg/configs/ecdet/ecdet_osdafsd_3_shot.yml'
    cfg = YAMLConfig(config_path)
    
    # 获取数据加载器配置
    dataloader_cfg = cfg.yaml_cfg.get('train_dataloader', {})
    
    # 实例化数据加载器
    print("正在实例化 train_dataloader...")
    
    # 手动触发 registry 的 build 过程
    train_dataloader_obj = cfg.train_dataloader
    
    print("\n--- DataLoader 实例化成功 ---")
    print(f"Batch size: {train_dataloader_obj.batch_size}")
    
    # 获取一个 batch 的数据
    print("\n正在获取第一个 batch 的数据...")
    for i, (images, targets) in enumerate(train_dataloader_obj):
        print(f"\n--- Batch {i+1} ---")
        
        # 检查图像 Tensor 维度
        print(f"Images Tensor 维度 (B, C, H, W): {images.shape}")
        
        # 验证图像尺寸
        assert images.shape[2] == 640 and images.shape[3] == 640, f"图像尺寸错误，期望 640x640，实际为 {images.shape[2]}x{images.shape[3]}"
        print("✅ 图像尺寸统一验证通过：640x640")
        
        # 验证 Batch Size (期望值为 32，因为配置中 total_batch_size: 16，但 OSDAFSD 每次返回 2 张，所以 16*2=32)
        print(f"实际 Batch 大小: {images.shape[0]}")
        
        # 检查 Target
        print(f"Targets 数量: {len(targets)}")
        
        # 打印几个 Target 的信息以验证数据来源 (通过 image_id)
        print("样本 Target 信息示例:")
        for j in range(min(4, len(targets))):
            print(f"  Target {j}: image_id={targets[j].get('image_id')}")
        
        break  # 只测试第一个 batch

if __name__ == "__main__":
    test_dataloader()
