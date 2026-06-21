import json
import random
import os
import shutil

source_json = '/mnt/data1/EdgeCrafter/data/AI-TOD/annotations/aitod_trainval_v1.json'
target_json = '/mnt/data1/EdgeCrafter/data/AI-TOD/train_ship_2161.json'
target_img_dir = '/mnt/data1/EdgeCrafter/data/AI-TOD/ship_2500'
source_img_dirs = [
    '/mnt/data1/EdgeCrafter/data/AI-TOD/train/images/',
    '/mnt/data1/EdgeCrafter/data/AI-TOD/val/images/'
]

# Create target dir
if not os.path.exists(target_img_dir):
    os.makedirs(target_img_dir)

with open(source_json, 'r') as f:
    data = json.load(f)

# Find ship category id
ship_cat_id = None
for cat in data['categories']:
    if cat['name'] == 'ship':
        ship_cat_id = cat['id']
        break

if ship_cat_id is None:
    print("Error: 'ship' category not found.")
    exit(1)

# Find all image IDs that contain ships
ship_img_ids = set()
for ann in data['annotations']:
    if ann['category_id'] == ship_cat_id:
        ship_img_ids.add(ann['image_id'])

ship_img_ids = list(ship_img_ids)
print(f"Found {len(ship_img_ids)} images containing ships.")

# Randomly select 2161 images
if len(ship_img_ids) < 2161:
    print(f"Warning: Only {len(ship_img_ids)} images found, using all of them.")
    selected_img_ids = ship_img_ids
else:
    random.seed(42)
    selected_img_ids = random.sample(ship_img_ids, 2161)

selected_img_ids_set = set(selected_img_ids)

# Build new JSON
new_images = [img for img in data['images'] if img['id'] in selected_img_ids_set]
new_annotations = [ann for ann in data['annotations'] if ann['image_id'] in selected_img_ids_set and ann['category_id'] == ship_cat_id]

# Map category id to 0
for ann in new_annotations:
    ann['category_id'] = 0

new_data = {
    "info": data.get("info", {}),
    "licenses": data.get("licenses", []),
    "categories": [{"id": 0, "name": "ship", "supercategory": "none"}],
    "images": new_images,
    "annotations": new_annotations
}

# Save new JSON
with open(target_json, 'w') as f:
    json.dump(new_data, f)

print(f"Generated {target_json} with {len(new_images)} images and {len(new_annotations)} annotations.")

# Copy images
copied_count = 0
for img in new_images:
    found = False
    for source_img_dir in source_img_dirs:
        src_path = os.path.join(source_img_dir, img['file_name'])
        if os.path.exists(src_path):
            dst_path = os.path.join(target_img_dir, img['file_name'])
            shutil.copy(src_path, dst_path)
            copied_count += 1
            found = True
            break
    if not found:
        print(f"Warning: Image {img['file_name']} not found in any source directory.")

print(f"Copied {copied_count} images to {target_img_dir}.")
