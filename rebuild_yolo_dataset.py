"""
DEPRECATED: This script uses a single train/val split (80/20) and puts all stain images
into training (no test set). Use yolo_5fold_cv.py instead for proper 5-fold CV with
out-of-fold predictions that align with run_fair_comparison.py.
"""
import os
import sys
import shutil
import random
import argparse
from pathlib import Path
from PIL import Image

print("WARNING: rebuild_yolo_dataset.py is DEPRECATED. Use yolo_5fold_cv.py for 5-fold CV.", file=sys.stderr)


SRC = Path(__file__).parent
DST = SRC / "datasets" / "msd_fair"
CLASS_MAP = {
    "oil": {"img_dir": "oil", "gt_dir": "ground_truth_2", "prefix": "Oil_"},
    "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_"},
    "good": {"img_dir": "good", "gt_dir": None, "prefix": None},
}
CLASS_NAMES = ["oil", "scratch", "stain"]
NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def yolo_label_from_mask(mask_path: str, img_w: int, img_h: int, min_area: int = 16):
    import cv2
    import numpy as np
    mask = cv2.imread(mask_path, 0)
    if mask is None:
        return []
    mask_bin = (mask > 10).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=4)
    boxes = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        x_c = (x + w / 2) / img_w
        y_c = (y + h / 2) / img_h
        bw = w / img_w
        bh = h / img_h
        boxes.append((x_c, y_c, bw, bh))
    return boxes


def collect_images(defect_type: str, max_idx: int):
    info = CLASS_MAP[defect_type]
    img_dir = SRC / info["img_dir"]
    gt_dir = SRC / info["gt_dir"] if info["gt_dir"] else None
    ext = ".jpg" if defect_type != "good" else ".png"

    images = []
    if defect_type == "good":
        for f in sorted(img_dir.glob(f"*{ext}")):
            images.append((f, None, "good"))
    else:
        for f in sorted(img_dir.glob(f"{info['prefix']}*{ext}")):
            idx_str = f.stem.replace(info["prefix"], "")
            try:
                idx = int(idx_str)
            except ValueError:
                continue
            if idx > max_idx:
                continue
            gt_path = gt_dir / f"{f.stem}.png" if gt_dir else None
            images.append((f, gt_path, defect_type))
    return images


def process_image(img_path: Path, gt_path: Path, cls_name: str, dst_img: Path, dst_lbl: Path):
    with Image.open(img_path) as img:
        w, h = img.size
    shutil.copy2(img_path, dst_img)

    if cls_name == "good":
        return

    cls_id = NAME_TO_ID.get(cls_name)
    if cls_id is None:
        return

    if gt_path and gt_path.exists():
        boxes = yolo_label_from_mask(str(gt_path), w, h)
    else:
        boxes = []

    label_path = dst_lbl / (dst_img.stem + ".txt")
    with open(label_path, "w") as f:
        for x_c, y_c, bw, bh in boxes:
            f.write(f"{cls_id} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-start", type=int, default=40,
                        help="Images with index > test_start go to val (matches run_fair_comparison.py)")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="Ratio of train images to use as val")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    for split in ["train", "val"]:
        for subdir in ["images", "labels"]:
            os.makedirs(DST / split / subdir, exist_ok=True)

    train_pool = []
    val_images = []
    test_images = []

    for defect_type in ["oil", "scratch"]:
        all_imgs = collect_images(defect_type, max_idx=9999)
        for img_path, gt_path, cls_name in all_imgs:
            idx_str = img_path.stem.replace(CLASS_MAP[defect_type]["prefix"], "")
            try:
                idx = int(idx_str)
            except ValueError:
                continue
            if idx > args.test_start:
                test_images.append((img_path, gt_path, cls_name))
            else:
                train_pool.append((img_path, gt_path, cls_name))

    good_imgs = collect_images("good", max_idx=9999)
    random.shuffle(good_imgs)
    n_good = len(good_imgs)
    n_good_test = int(n_good * args.val_ratio)
    n_good_val = int(n_good * args.val_ratio)
    n_good_train = n_good - n_good_test - n_good_val
    train_pool.extend(good_imgs[:n_good_train])
    val_images.extend(good_imgs[n_good_train:n_good_train + n_good_val])
    test_images.extend(good_imgs[n_good_train + n_good_val:])

    stain_dir = SRC / "stain"
    if stain_dir.exists():
        for f in sorted(stain_dir.glob("*.jpg")):
            gt_path = SRC / "ground_truth" / f"{f.stem}.png"
            if not gt_path.exists():
                gt_path = None
            train_pool.append((f, gt_path, "stain"))

    random.shuffle(train_pool)
    n_train = int(len(train_pool) * (1 - args.val_ratio))
    yolo_train = train_pool[:n_train]
    yolo_val_extra = train_pool[n_train:]
    yolo_val = val_images + yolo_val_extra

    print(f"YOLO train: {len(yolo_train)} images")
    print(f"YOLO val:   {len(yolo_val)} images")
    print(f"Test set (test_start={args.test_start}): {len(test_images)} images (NOT used in training)")

    for img_path, gt_path, cls_name in yolo_train:
        dst_img = DST / "train" / "images" / img_path.name
        dst_lbl = DST / "train" / "labels"
        process_image(img_path, gt_path, cls_name, dst_img, dst_lbl)

    for img_path, gt_path, cls_name in yolo_val:
        dst_img = DST / "val" / "images" / img_path.name
        dst_lbl = DST / "val" / "labels"
        process_image(img_path, gt_path, cls_name, dst_img, dst_lbl)

    train_with_labels = len(list((DST / "train" / "labels").glob("*.txt")))
    val_with_labels = len(list((DST / "val" / "labels").glob("*.txt")))
    print(f"\nTrain: {len(yolo_train)} images, {train_with_labels} with labels")
    print(f"Val:   {len(yolo_val)} images, {val_with_labels} with labels")

    yaml_content = f"""path: {DST}
train: train/images
val: val/images

names:
  0: oil
  1: scratch
  2: stain
"""
    yaml_path = DST / "fair.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"\nYAML: {yaml_path}")
    print("Done!")


if __name__ == "__main__":
    main()
