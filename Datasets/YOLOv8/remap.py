import os
import shutil

# Define your dataset folders and combined output folder
DATASET1 = "dataset1"
DATASET2 = "dataset2"
COMBINED = "combined"

# Prefixes for unique filenames
PREFIXES = [("ds1_", DATASET1), ("ds2_", DATASET2)]
SPLITS = ["train", "valid", "test"]

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

for split in SPLITS:
    img_dst = os.path.join(COMBINED, split, "images")
    lbl_dst = os.path.join(COMBINED, split, "labels")
    ensure_dir(img_dst)
    ensure_dir(lbl_dst)
    
    for prefix, ds in PREFIXES:
        img_src = os.path.join(ds, split, "images")
        lbl_src = os.path.join(ds, split, "labels")
        # Copy images
        if os.path.isdir(img_src):
            for f in os.listdir(img_src):
                src_path = os.path.join(img_src, f)
                new_name = prefix + f
                dst_path = os.path.join(img_dst, new_name)
                if not os.path.exists(dst_path):
                    shutil.copy(src_path, dst_path)
        # Copy labels
        if os.path.isdir(lbl_src):
            for f in os.listdir(lbl_src):
                src_path = os.path.join(lbl_src, f)
                new_name = prefix + f
                dst_path = os.path.join(lbl_dst, new_name)
                if not os.path.exists(dst_path):
                    shutil.copy(src_path, dst_path)

# Write the unified data.yaml
yaml_content = """train: train/images
val: val/images
test: test/images

nc: 3
names: ['Closed-Eye', 'Open-Eye', 'Yawn']
"""
with open(os.path.join(COMBINED, "data.yaml"), "w") as f:
    f.write(yaml_content)

print("Datasets have been combined and restructured with unique filenames!")