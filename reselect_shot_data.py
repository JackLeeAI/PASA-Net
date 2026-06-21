import json
import os
import random
import shutil

def select_shot_data(train_json_path, shot_counts):
    with open(train_json_path, 'r') as f:
        data = json.load(f)
    
    images = {img['id']: img for img in data['images']}
    annotations = data['annotations']
    
    # 统计每张图片的实例数量
    img_to_anns = {}
    for ann in annotations:
        img_id = ann['image_id']
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)
    
    # 筛选单图单实例的图片
    single_instance_img_ids = [img_id for img_id, anns in img_to_anns.items() if len(anns) == 1]
    
    # 如果单实例图片不足，则补充多实例图片（但尽量选实例少的）
    if len(single_instance_img_ids) < max(shot_counts):
        remaining_img_ids = sorted(img_to_anns.keys(), key=lambda x: len(img_to_anns[x]))
        for img_id in remaining_img_ids:
            if img_id not in single_instance_img_ids:
                single_instance_img_ids.append(img_id)
    
    # 为了考虑多样性，我们随机打乱（或者可以根据宽高比、面积等进一步筛选，这里先采用随机打乱以保证基础多样性）
    random.seed(42) # 固定随机种子以便复现
    random.shuffle(single_instance_img_ids)
    
    results = {}
    for count in shot_counts:
        selected_ids = single_instance_img_ids[:count]
        
        new_images = []
        new_annotations = []
        image_id_map = {}
        
        for i, img_id in enumerate(selected_ids):
            img = images[img_id].copy()
            old_id = img['id']
            img['id'] = i
            image_id_map[old_id] = i
            new_images.append(img)
            
            # 获取该图片的所有标注
            img_anns = img_to_anns[old_id]
            for ann in img_anns:
                new_ann = ann.copy()
                new_ann['image_id'] = i
                new_annotations.append(new_ann)
        
        # 重新分配标注ID
        for i, ann in enumerate(new_annotations):
            ann['id'] = i
            
        results[count] = {
            "info": data.get('info', {}),
            "licenses": data.get('licenses', []),
            "categories": data.get('categories', []),
            "images": new_images,
            "annotations": new_annotations
        }
    
    return results

def main():
    base_path = "/mnt/data1/EdgeCrafter/data/SSDD"
    train_json = os.path.join(base_path, "annotations/train.json")
    shot_counts = [1, 3, 5, 10]
    
    print(f"Selecting shot data from {train_json}...")
    shot_data = select_shot_data(train_json, shot_counts)
    
    # 准备源目录（从 train 和 test 中找，虽然通常从 train 选）
    source_dirs = [
        os.path.join(base_path, "train"),
        os.path.join(base_path, "test")
    ]
    
    for count, content in shot_data.items():
        # 1. 写入 JSON
        json_path = os.path.join(base_path, f"annotations/{count}_shot.json")
        with open(json_path, 'w') as f:
            json.dump(content, f, indent=2)
        print(f"Generated {json_path}")
        
        # 2. 清理并拷贝图片
        target_dir = os.path.join(base_path, f"images_{count}_shot")
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        os.makedirs(target_dir, exist_ok=True)
        
        copied = 0
        for img in content['images']:
            filename = img['file_name']
            found = False
            for s_dir in source_dirs:
                src_path = os.path.join(s_dir, filename)
                if os.path.exists(src_path):
                    shutil.copy(src_path, target_dir)
                    copied += 1
                    found = True
                    break
            if not found:
                print(f"Warning: {filename} not found in source dirs.")
        print(f"Copied {copied} images to {target_dir}")

if __name__ == "__main__":
    main()
