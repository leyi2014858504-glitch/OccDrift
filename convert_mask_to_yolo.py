"""Convert pixel-level masks to YOLO format bounding box annotations."""
import os
import sys
import cv2
import numpy as np
from pathlib import Path

CLASSES = {"oil": 0, "scratch": 1, "stain": 2}
MASK_DIRS = {"oil": "ground_truth_2", "scratch": "ground_truth_1"}
IMG_DIRS = {"oil": "test/oil", "scratch": "test/scratch", "stain": "test/stain"}


def mask_to_boxes(mask_path, min_area=16):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    binary = (mask > 10).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    boxes = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        boxes.append((x, y, w, h))
    return boxes


def convert_to_yolo(img_w, img_h, x, y, w, h):
    x_c = (x + w / 2) / img_w
    y_c = (y + h / 2) / img_h
    w_n = w / img_w
    h_n = h / img_h
    return x_c, y_c, w_n, h_n


def process_split(split="train", val_ratio=0.2, seed=42):
    out_dir = Path("datasets/msd") / split
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(seed)
    total_images = 0
    total_boxes = 0

    for defect_type in ["oil", "scratch", "stain"]:
        src_img_dir = Path(IMG_DIRS[defect_type])
        images = sorted(src_img_dir.glob("*.jpg"))
        n = len(images)
        n_val = int(n * val_ratio)
        n_train = n - n_val
        indices = np.random.permutation(n)
        if split == "train":
            selected = indices[:n_train]
        else:
            selected = indices[n_train:]

        class_id = CLASSES[defect_type]
        mask_dir = Path(MASK_DIRS.get(defect_type, ""))

        print(f"  {defect_type}/{split}: {len(selected)} images", flush=True)

        for idx in selected:
            img_path = images[idx]
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            out_img_path = img_dir / f"{defect_type}_{img_path.stem}.jpg"
            out_lbl_path = lbl_dir / f"{defect_type}_{img_path.stem}.txt"

            cv2.imwrite(str(out_img_path), img)

            boxes = []
            if mask_dir.exists():
                mask_path = mask_dir / img_path.name.replace(".jpg", ".png")
                if mask_path.exists():
                    boxes = mask_to_boxes(mask_path)

            with open(out_lbl_path, "w") as f:
                for bx, by, bw, bh in boxes:
                    x_c, y_c, w_n, h_n = convert_to_yolo(w, h, bx, by, bw, bh)
                    f.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}\n")
                    total_boxes += 1

            total_images += 1

    return total_images, total_boxes


def write_dataset_yaml():
    yaml_content = """path: datasets/msd
train: train/images
val: val/images

names:
  0: oil
  1: scratch
  2: stain
"""
    Path("datasets/msd").mkdir(parents=True, exist_ok=True)
    with open("datasets/msd/dataset.yaml", "w") as f:
        f.write(yaml_content)


if __name__ == "__main__":
    print("=== Converting masks to YOLO format ===", flush=True)
    for s in ["train", "val"]:
        print(f"\n--- {s} split ---", flush=True)
        n_img, n_box = process_split(s)
        print(f"  Total: {n_img} images, {n_box} boxes", flush=True)
    write_dataset_yaml()
    print("\nYAML saved to datasets/msd/dataset.yaml", flush=True)