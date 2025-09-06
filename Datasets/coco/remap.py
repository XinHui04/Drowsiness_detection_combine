import os
import json
import shutil

DATASETS = [
    ("dataset1.coco", "ds1"),
    ("dataset2.coco", "ds2")
]
SPLITS = ["train", "valid", "test"]
COMBINED = "combined_coco"

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

for split in SPLITS:
    split_out = os.path.join(COMBINED, split)
    ensure_dir(split_out)
    all_images = []
    all_annotations = []
    categories = None
    img_id = 1
    ann_id = 1
    img_map = {}

    for dataset, prefix in DATASETS:
        split_dir = os.path.join(dataset, split)
        ann_path = os.path.join(split_dir, "_annotations.coco.json")
        if not os.path.exists(ann_path):
            print(f"Warning: {ann_path} not found. Skipping.")
            continue
        with open(ann_path, "r") as f:
            coco = json.load(f)
        if categories is None:
            categories = coco["categories"]
        # Copy/rename images and collect info
        for img in coco["images"]:
            old_img_id = img["id"]
            new_file = f"{prefix}_{img['file_name']}"
            src_img_path = os.path.join(split_dir, img["file_name"])
            dst_img_path = os.path.join(split_out, new_file)
            if os.path.exists(src_img_path):
                shutil.copy(src_img_path, dst_img_path)
            new_img = img.copy()
            new_img["id"] = img_id
            new_img["file_name"] = new_file
            all_images.append(new_img)
            img_map[(prefix, old_img_id)] = img_id
            img_id += 1
        # Fix annotation image_ids and ids
        for ann in coco["annotations"]:
            new_ann = ann.copy()
            new_ann["id"] = ann_id
            new_ann["image_id"] = img_map[(prefix, ann["image_id"])]
            all_annotations.append(new_ann)
            ann_id += 1

    # Write merged JSON
    merged = {
        "images": all_images,
        "annotations": all_annotations,
        "categories": categories
    }
    with open(os.path.join(split_out, "_annotations.coco.json"), "w") as f:
        json.dump(merged, f)

print("Datasets combined in", COMBINED)