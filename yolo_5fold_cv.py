import os
import sys
import json
import shutil
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

FROM = Path(__file__).parent
YOLO_CLS = ["oil", "scratch", "stain"]

DEFECT_CONFIG = {
    "oil": {"img_dir": FROM / "oil", "gt_dir": FROM / "ground_truth_2", "prefix": "Oil_"},
    "scratch": {"img_dir": FROM / "scratch", "gt_dir": FROM / "ground_truth_1", "prefix": "Scr_"},
    "stain": {"img_dir": FROM / "stain", "gt_dir": FROM / "test" / "ground_truth", "prefix": "Sta_"},
}


def yolo_label_from_mask(mask_path: str, img_w: int, img_h: int, cls_id: int, min_area: int = 16):
    mask = cv2.imread(mask_path, 0)
    if mask is None:
        return []
    mask_bin = (mask > 10).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=4)
    boxes = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        x_c = (x + w / 2) / img_w
        y_c = (y + h / 2) / img_h
        bw = w / img_w
        bh = h / img_h
        boxes.append((cls_id, x_c, y_c, bw, bh))
    return boxes


def collect_defect_images(defect_type: str) -> List[Tuple[Path, Path]]:
    cfg = DEFECT_CONFIG[defect_type]
    img_dir = cfg["img_dir"]
    gt_dir = cfg["gt_dir"]
    prefix = cfg["prefix"]
    ext = ".jpg"

    images = []
    for f in sorted(img_dir.glob(f"{prefix}*{ext}")):
        gt_path = gt_dir / f"{f.stem}.png"
        if gt_path.exists():
            images.append((f, gt_path))
    return images


def collect_normal_images() -> List[Path]:
    good_dir = FROM / "good"
    return sorted(good_dir.glob("*.png"))


def build_fold_dataset(
    fold_idx: int,
    train_indices: List[int],
    test_indices: List[int],
    defect_type: str,
    all_images: List[Tuple[Path, Path]],
    normal_images: List[Path],
    dst_root: Path,
    cls_id: int,
    normal_val_mask: List[int],
):
    fold_dir = dst_root / f"fold{fold_idx}"
    for split in ["train", "val"]:
        for sub in ["images", "labels"]:
            os.makedirs(fold_dir / split / sub, exist_ok=True)
        cache_file = fold_dir / split / "labels.cache"
        if cache_file.exists():
            os.remove(cache_file)

    # Normal images fold-isolated: each fold gets its own val segment
    normal_train = [p for i, p in enumerate(normal_images) if i not in normal_val_mask]
    normal_val = [normal_images[i] for i in normal_val_mask]

    for img_path in normal_train:
        shutil.copy2(img_path, fold_dir / "train" / "images" / img_path.name)
    for img_path in normal_val:
        shutil.copy2(img_path, fold_dir / "val" / "images" / img_path.name)

    for idx in train_indices:
        img_path, gt_path = all_images[idx]
        dst_img = fold_dir / "train" / "images" / img_path.name
        dst_lbl = fold_dir / "train" / "labels" / (img_path.stem + ".txt")
        shutil.copy2(img_path, dst_img)
        with Image.open(img_path) as img:
            w, h = img.size
        boxes = yolo_label_from_mask(str(gt_path), w, h, cls_id)
        with open(dst_lbl, "w") as f:
            for c, xc, yc, bw, bh in boxes:
                f.write(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    for idx in test_indices:
        img_path, gt_path = all_images[idx]
        dst_img = fold_dir / "val" / "images" / img_path.name
        dst_lbl = fold_dir / "val" / "labels" / (img_path.stem + ".txt")
        shutil.copy2(img_path, dst_img)
        with Image.open(img_path) as img:
            w, h = img.size
        boxes = yolo_label_from_mask(str(gt_path), w, h, cls_id)
        with open(dst_lbl, "w") as f:
            for c, xc, yc, bw, bh in boxes:
                f.write(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    yaml_content = f"""path: {fold_dir}
train: train/images
val: val/images

nc: 1
names:
  0: {defect_type}
"""
    yaml_path = fold_dir / "fold.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    return yaml_path


def train_fold(fold_idx: int, yaml_path: Path, epochs: int, batch: int, project: str):
    from ultralytics import YOLO
    model = YOLO("yolo11n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=batch,
        imgsz=640,
        device=0,
        project=project,
        name=f"fold{fold_idx}",
        exist_ok=True,
        patience=20,
        verbose=True,
        workers=2,
    )
    save_dir = Path(results.save_dir)
    return save_dir / "weights" / "best.pt"


def infer_fold(weights_path: Path, test_images: List[Tuple[Path, Path]], defect_type: str, cls_id: int) -> Dict:
    from ultralytics import YOLO
    model = YOLO(str(weights_path))

    cfg = DEFECT_CONFIG[defect_type]
    prefix = cfg["prefix"]

    predictions = {}
    for img_path, gt_path in test_images:
        results = model.predict(str(img_path), imgsz=640, conf=0.25, iou=0.5, device=0, verbose=False)
        boxes = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                pred_cls = int(box.cls[0].item())
                if pred_cls == cls_id:
                    boxes.append({
                        "x1": int(x1), "y1": int(y1),
                        "x2": int(x2), "y2": int(y2),
                        "conf": conf,
                    })
        predictions[img_path.name] = boxes
    return predictions


def main():
    parser = argparse.ArgumentParser(description="YOLO 5-Fold Cross-Validation")
    parser.add_argument("--defect", type=str, default="oil", choices=["oil", "scratch", "stain"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", type=str, default="runs/yolo_cv")
    parser.add_argument("--skip-train", action="store_true", help="Skip training, only run inference")
    parser.add_argument("--test-start", type=int, default=40,
                        help="Align with run_fair_comparison.py test_start (default: 40)")
    args = parser.parse_args()

    defect_type = args.defect
    cls_id = 0
    n_folds = args.n_folds
    test_start = args.test_start

    print(f"{'='*60}")
    print(f"YOLO {n_folds}-Fold CV: {defect_type} (class {cls_id})")
    print(f"{'='*60}")

    all_images = collect_defect_images(defect_type)
    normal_images = collect_normal_images()
    print(f"Defect images (total): {len(all_images)}")

    # ── Align with run_fair_comparison.py: only CV on evaluation images ──
    if test_start:
        all_images = all_images[test_start:]
    n = len(all_images)
    print(f"Defect images (eval): {n}  (test_start={test_start})")
    print(f"Normal images: {len(normal_images)}")

    # ── Fold-isolate normal images (shuffle + per-fold val segment) ──
    import random
    rng = random.Random(42)
    normal_shuffled = list(normal_images)
    rng.shuffle(normal_shuffled)
    n_norm = len(normal_shuffled)
    norm_fold_size = n_norm // n_folds

    fold_size = n // n_folds
    all_predictions = {}

    for fold_idx in range(n_folds):
        test_start_idx = fold_idx * fold_size
        test_end_idx = test_start_idx + fold_size if fold_idx < n_folds - 1 else n
        test_indices = list(range(test_start_idx, test_end_idx))
        train_indices = [i for i in range(n) if i not in test_indices]

        # Normal val: fold_idx's segment of shuffled normal images
        nv_start = fold_idx * norm_fold_size
        nv_end = nv_start + norm_fold_size if fold_idx < n_folds - 1 else n_norm
        normal_val_mask = list(range(nv_start, nv_end))

        print(f"\n--- Fold {fold_idx+1}/{n_folds}: train={len(train_indices)} test={len(test_indices)} "
              f"normal_val={len(normal_val_mask)} ---")

        dst_root = FROM / "datasets" / f"yolo_cv_{defect_type}"
        yaml_path = build_fold_dataset(
            fold_idx, train_indices, test_indices,
            defect_type, all_images, normal_shuffled, dst_root, cls_id, normal_val_mask,
        )
        print(f"  Dataset: {yaml_path}")

        weights_path = Path("runs/detect") / args.project / defect_type / f"fold{fold_idx}" / "weights" / "best.pt"
        if not weights_path.exists():
            weights_path = Path("runs/detect") / "runs" / args.project / defect_type / f"fold{fold_idx}" / "weights" / "best.pt"

        if not args.skip_train:
            t0 = time.time()
            print(f"  Training ({args.epochs} epochs)...")
            weights_path = train_fold(fold_idx, yaml_path, args.epochs, args.batch, str(Path(args.project) / defect_type))
            print(f"  Done in {time.time()-t0:.0f}s, weights: {weights_path}")

        if weights_path.exists():
            test_imgs = [all_images[i] for i in test_indices]
            print(f"  Inference on {len(test_imgs)} test images...")
            preds = infer_fold(weights_path, test_imgs, defect_type, cls_id)
            all_predictions.update(preds)
        else:
            print(f"  [WARN] weights not found: {weights_path}")

    out_path = FROM / "score_out" / f"yolo_cv_{defect_type}_predictions.json"
    os.makedirs(out_path.parent, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_predictions, f, indent=2)
    print(f"\nSaved {len(all_predictions)} predictions to {out_path}")
    print("Done!")


if __name__ == "__main__":
    main()
