#!/usr/bin/env python3
"""
Dense Occlusion Drift Map + Top-K Hit Rate evaluation.

For each sliding window position, occlude that region (median fill) and
measure the cosine drift of the FULL-IMAGE embedding before vs after
occlusion.  This is the same mechanism as Phase 2 verification, but
applied densely across the entire image instead of only at candidate
boxes.

Key difference from PatchCore-style comparison:
  - PatchCore: drift = 1 - cos(patch_emb, normal_mean)  → needs normal images
  - Occlusion Drift: drift = 1 - cos(feat_before, feat_after)  → NO normal images needed

This is the C3 experiment: quantitative evidence that occlusion drift
peaks spatially coincide with real defects, supporting unsupervised
pseudo-labeling.

Usage:
    python dense_drift_eval.py --dataset msd --defect oil
    python dense_drift_eval.py --dataset msd --defect scratch
    python dense_drift_eval.py --dataset mt
    python dense_drift_eval.py --dataset mvtec --category bottle
    python dense_drift_eval.py --dataset mvtec --category cable
    python dense_drift_eval.py --dataset msd --defect oil --win-sweep
"""
import sys
import time
import argparse
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Tuple
from scipy.ndimage import maximum_filter

FROM = Path(__file__).parent

from classifier import ClassifierInference
from textile_check import read_image_to_srgb
from verify_pipeline import occlude_median_fill
from dclp_proposer_v2 import detect_screen_mask

DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
TOP_K = [1, 3, 5, 10]
MAX_SIDE = 1200


def gt_mask_to_boxes(mask: np.ndarray, min_area: int = 16) -> List[Tuple]:
    if mask is None or mask.sum() < 10:
        return []
    mask_bin = (mask > 10).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=4)
    boxes = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        boxes.append((x, y, x + w, y + h))
    return boxes


def dense_occlusion_drift_map(clf: ClassifierInference,
                               img_rgb: np.ndarray,
                               layer: str = "avgpool",
                               win: int = 96,
                               stride: int = 48,
                               screen_mask: np.ndarray = None) -> np.ndarray:
    """
    Dense occlusion drift map: slide window, occlude each position,
    measure full-image embedding drift.

    For each window position (x, y):
      1. Occlude the region [y:y+win, x:x+win] with median fill
      2. Compute full-image embedding before and after occlusion
      3. drift = 1 - cos(feat_before, feat_after)

    feat_before is computed once per image; feat_after is computed
    for each window position.

    Returns:
        drift_map: HxW float32 array, higher = more likely defect
    """
    H, W = img_rgb.shape[:2]
    feat_before = clf.extract_features_multi(img_rgb, [layer])[layer]
    norm_b = np.linalg.norm(feat_before)
    if norm_b < 1e-8:
        return np.zeros((H, W), dtype=np.float32)

    score_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    for y in range(0, H - win + 1, stride):
        for x in range(0, W - win + 1, stride):
            if screen_mask is not None:
                cy, cx = y + win // 2, x + win // 2
                if cy < screen_mask.shape[0] and cx < screen_mask.shape[1]:
                    if screen_mask[cy, cx] == 0:
                        continue

            x2 = min(x + win, W)
            y2 = min(y + win, H)

            occluded = occlude_median_fill(img_rgb, x, y, x2, y2)
            feat_after = clf.extract_features_multi(occluded, [layer])[layer]

            norm_a = np.linalg.norm(feat_after)
            if norm_a < 1e-8 or norm_b < 1e-8:
                drift = 0.0
            else:
                cos_sim = np.dot(feat_before, feat_after) / (norm_b * norm_a)
                drift = 1.0 - cos_sim

            score_map[y:y2, x:x2] += drift
            count_map[y:y2, x:x2] += 1.0

    drift_map = score_map / (count_map + 1e-8)
    return drift_map


def extract_topk_peaks(drift_map: np.ndarray,
                       k: int = 10,
                       min_distance: int = 30) -> List[Tuple[int, int, float]]:
    local_max = maximum_filter(drift_map, size=min_distance)
    peaks_mask = (drift_map == local_max)
    ys, xs = np.where(peaks_mask)
    scores = drift_map[ys, xs]
    order = np.argsort(scores)[::-1]
    top_peaks = [(int(xs[i]), int(ys[i]), float(scores[i])) for i in order[:k]]
    return top_peaks


def point_in_gt_boxes(px: int, py: int, gt_boxes: List[Tuple]) -> bool:
    for (x1, y1, x2, y2) in gt_boxes:
        if x1 <= px <= x2 and y1 <= py <= y2:
            return True
    return False


def evaluate_dataset(clf, all_images, layer, win, stride,
                     use_screen_mask=False):
    hits = {k: 0 for k in TOP_K}
    total = 0
    per_img = []

    for idx, (img_path, gt_boxes, rgb, scale) in enumerate(all_images):
        if not gt_boxes:
            continue

        H, W = rgb.shape[:2]
        smask = None
        if use_screen_mask:
            bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8),
                               cv2.COLOR_RGB2BGR)
            smask = detect_screen_mask(bgr)
            smask = (smask > 0).astype(np.uint8)

        dmap = dense_occlusion_drift_map(clf, rgb, layer=layer,
                                         win=win, stride=stride,
                                         screen_mask=smask)

        min_dist = max(win // 3, 10)
        peaks = extract_topk_peaks(dmap, k=max(TOP_K), min_distance=min_dist)

        img_hit = {}
        for k in TOP_K:
            hit = any(point_in_gt_boxes(px, py, gt_boxes) for px, py, _ in peaks[:k])
            if hit:
                hits[k] += 1
            img_hit[k] = hit

        total += 1
        per_img.append({
            "image": img_path.name,
            "n_gt": len(gt_boxes),
            "n_peaks": len(peaks),
            "top1_score": peaks[0][2] if peaks else 0,
            "hits": img_hit,
        })

        if (idx + 1) % 10 == 0:
            print(f"  {idx + 1} processed", flush=True)

    return hits, total, per_img


def load_msd_images(defect_type: str, test_start: int = 40):
    info = {
        "oil":     {"img_dir": "oil",     "gt_dir": "ground_truth_2", "prefix": "Oil_", "ext": ".jpg"},
        "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_", "ext": ".jpg"},
    }[defect_type]
    img_dir = FROM / info["img_dir"]
    gt_dir = FROM / info["gt_dir"]
    img_paths = sorted(img_dir.glob(f"{info['prefix']}*{info['ext']}"))[test_start:]

    all_images = []
    for p in img_paths:
        rgb = read_image_to_srgb(str(p))
        H_orig, W_orig = rgb.shape[:2]
        scale = 1.0
        if max(H_orig, W_orig) > MAX_SIDE:
            scale = MAX_SIDE / max(H_orig, W_orig)
            rgb = cv2.resize(rgb, (int(W_orig * scale), int(H_orig * scale)),
                             interpolation=cv2.INTER_AREA)
        H, W = rgb.shape[:2]
        gt_path = gt_dir / p.name.replace(info["ext"], ".png")
        gt_mask = cv2.imread(str(gt_path), 0) if gt_path.exists() else None
        if gt_mask is not None and scale != 1.0:
            gt_mask = cv2.resize(gt_mask, (W, H), interpolation=cv2.INTER_NEAREST)
        gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []
        all_images.append((p, gt_boxes, rgb, scale))
    return all_images


def load_mt_images():
    mt_root = FROM / "Magentic Tile"
    defect_types = ["Blowhole", "Break", "Crack", "Fray", "Uneven"]
    all_images = []
    for dtype in defect_types:
        imgs_dir = mt_root / f"MT_{dtype}" / "Imgs"
        for p in sorted(imgs_dir.glob("*.jpg")):
            rgb = read_image_to_srgb(str(p))
            H_orig, W_orig = rgb.shape[:2]
            scale = 1.0
            if max(H_orig, W_orig) > MAX_SIDE:
                scale = MAX_SIDE / max(H_orig, W_orig)
                rgb = cv2.resize(rgb, (int(W_orig * scale), int(H_orig * scale)),
                                 interpolation=cv2.INTER_AREA)
            H, W = rgb.shape[:2]
            gt_path = p.with_suffix(".png")
            gt_mask = cv2.imread(str(gt_path), 0) if gt_path.exists() else None
            if gt_mask is not None and scale != 1.0:
                gt_mask = cv2.resize(gt_mask, (W, H), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []
            all_images.append((p, gt_boxes, rgb, scale))
    return all_images


def load_mvtec_images(category: str):
    mvtec_root = FROM / "MVTec"
    cat_dir = mvtec_root / category
    defect_types = sorted([d.name for d in (cat_dir / "test").iterdir()
                           if d.is_dir() and d.name != "good"])
    all_images = []
    for dtype in defect_types:
        test_dir = cat_dir / "test" / dtype
        gt_dir = cat_dir / "ground_truth" / dtype
        for p in sorted(test_dir.glob("*.png")):
            rgb = read_image_to_srgb(str(p))
            H_orig, W_orig = rgb.shape[:2]
            scale = 1.0
            if max(H_orig, W_orig) > MAX_SIDE:
                scale = MAX_SIDE / max(H_orig, W_orig)
                rgb = cv2.resize(rgb, (int(W_orig * scale), int(H_orig * scale)),
                                 interpolation=cv2.INTER_AREA)
            H, W = rgb.shape[:2]
            gt_name = p.stem + "_mask.png"
            gt_path = gt_dir / gt_name
            gt_mask = cv2.imread(str(gt_path), 0) if gt_path.exists() else None
            if gt_mask is not None and scale != 1.0:
                gt_mask = cv2.resize(gt_mask, (W, H), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []
            all_images.append((p, gt_boxes, rgb, scale))
    return all_images


def main():
    parser = argparse.ArgumentParser(description="Dense Occlusion Drift Map + Top-K Hit Rate")
    parser.add_argument("--dataset", required=True,
                        choices=["msd", "mt", "mvtec"])
    parser.add_argument("--defect", default="oil",
                        choices=["oil", "scratch"])
    parser.add_argument("--category", default="bottle",
                        choices=["bottle", "cable"])
    parser.add_argument("--layer", default="avgpool",
                        choices=["layer1", "layer2", "layer3", "layer4", "avgpool"])
    parser.add_argument("--win", type=int, default=96)
    parser.add_argument("--stride", type=int, default=0,
                        help="0 = auto (win//2)")
    parser.add_argument("--win-sweep", action="store_true",
                        help="Sweep WIN_SIZE for inverted-U curve")
    parser.add_argument("--max-imgs", type=int, default=0,
                        help="0 = all images")
    args = parser.parse_args()

    stride = args.stride if args.stride > 0 else args.win // 2
    clf = ClassifierInference.from_pretrained(num_classes=2)

    print(f"Loading {args.dataset} dataset...", flush=True)
    if args.dataset == "msd":
        all_images = load_msd_images(args.defect)
        use_screen_mask = True
        dataset_label = f"MSD/{args.defect}"
    elif args.dataset == "mt":
        all_images = load_mt_images()
        use_screen_mask = False
        dataset_label = "MagenticTile"
    else:
        all_images = load_mvtec_images(args.category)
        use_screen_mask = False
        dataset_label = f"MVTec/{args.category}"

    if args.max_imgs > 0:
        all_images = all_images[:args.max_imgs]

    n_with_gt = sum(1 for _, gb, _, _ in all_images if gb)
    print(f"  Total: {len(all_images)} images, {n_with_gt} with GT boxes")

    win_sizes = [32, 48, 64, 80, 96, 128, 160] if args.win_sweep else [args.win]

    lines = []
    lines.append(f"{'=' * 70}")
    lines.append(f"Dense Occlusion Drift Map — {dataset_label}")
    lines.append(f"{'=' * 70}")
    lines.append(f"  Mechanism: occlusion drift (1 - cos(feat_before, feat_after))")
    lines.append(f"  Normal images: NOT required (self-referential)")
    lines.append(f"  Layer: {args.layer}")
    lines.append(f"  Test images (with GT): {n_with_gt}")
    lines.append(f"  Screen mask: {use_screen_mask}")

    for win in win_sizes:
        s = win // 2
        print(f"\n  WIN_SIZE={win}, stride={s}", flush=True)
        t0 = time.time()

        hits, total, per_img = evaluate_dataset(
            clf, all_images,
            layer=args.layer, win=win, stride=s,
            use_screen_mask=use_screen_mask,
        )
        elapsed = time.time() - t0

        lines.append(f"\n  --- WIN_SIZE={win}, stride={s} ---")
        lines.append(f"  Evaluated: {total} images, {elapsed:.0f}s ({elapsed / max(total, 1) * 1000:.0f}ms/img)")
        for k in TOP_K:
            rate = hits[k] / total if total > 0 else 0
            lines.append(f"  Hit@{k:>2}: {hits[k]:>3}/{total} = {rate:.3f}")

        if not args.win_sweep:
            for pi in per_img:
                hit_str = " ".join(f"H@{k}={'Y' if pi['hits'][k] else 'N'}" for k in TOP_K)
                lines.append(f"    {pi['image']:<25} gt={pi['n_gt']} top1={pi['top1_score']:.4f} {hit_str}")

    report = "\n".join(lines)
    print(report)

    out_name = f"dense_drift_{dataset_label.replace('/', '_')}"
    if args.win_sweep:
        out_name += "_sweep"
    out_path = FROM / "score_out" / f"{out_name}.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
