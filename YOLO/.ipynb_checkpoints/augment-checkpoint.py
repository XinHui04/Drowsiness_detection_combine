import os
import cv2
import random
from pathlib import Path
from tqdm import tqdm
import albumentations as A

# ---- CONFIG ----
PROJECT_ROOT = Path(r"C:\Users\VICTUS\Downloads\Drowsiness_detection")
DATASET_DIR = PROJECT_ROOT / "dataset"

YOLO_IMG_TRAIN = DATASET_DIR / "train" / "images"
YOLO_LABEL_TRAIN = DATASET_DIR / "train" / "labels"

AUGMENTED_DIR = PROJECT_ROOT / "augmented_train"
OUT_IMG_DIR = AUGMENTED_DIR / "images"
OUT_LABEL_DIR = AUGMENTED_DIR / "labels"

OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

# ---- AUGMENTOR ----
augmentor = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Rotate(limit=15, p=0.3),
    A.RandomScale(scale_limit=0.2, p=0.3),
    A.Resize(height=640, width=640)  # final size for YOLO
], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))


def augment_dataset(img_dir, label_dir, n_aug=1):
    img_paths = list(Path(img_dir).glob("*.jpg"))
    print(f"Found {len(img_paths)} training images")

    for img_path in tqdm(img_paths):
        label_path = Path(label_dir) / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Load labels
        bboxes, class_labels = [], []
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, x_c, y_c, bw, bh = parts
                floats = [float(x_c), float(y_c), float(bw), float(bh)]
                bboxes.append(floats)
                class_labels.append(int(cls))

        if not bboxes:
            continue

        # Apply augmentations
        for i in range(n_aug):
            aug = augmentor(image=img, bboxes=bboxes, class_labels=class_labels)
            aug_img, aug_boxes, aug_labels = aug["image"], aug["bboxes"], aug["class_labels"]

            out_img = OUT_IMG_DIR / f"{img_path.stem}_aug{i}.jpg"
            out_lbl = OUT_LABEL_DIR / f"{img_path.stem}_aug{i}.txt"

            cv2.imwrite(str(out_img), aug_img)
            with open(out_lbl, "w") as f:
                for box, cls in zip(aug_boxes, aug_labels):
                    f.write(f"{cls} {' '.join(map(str, box))}\n")

    print(f"✅ Augmentation done. Images saved in {AUGMENTED_DIR}")


if __name__ == "__main__":
    augment_dataset(YOLO_IMG_TRAIN, YOLO_LABEL_TRAIN, n_aug=2)  # generate 2 augmentations per image
