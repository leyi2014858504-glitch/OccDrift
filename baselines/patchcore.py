#!/usr/bin/env python3
"""PatchCore 无监督异常检测基线。

NOTE: coreset 使用 MiniBatchKMeans 而非官方 PatchCore 的 greedy coreset subsampling。
K-Means 倾向于压缩到聚类中心，可能模糊边界特征，导致边缘 case 的 cos-distance 偏小。
在当前数据集上差异不显著，但如需严格复现官方 PatchCore，应替换为 greedy coreset。
"""
import os, sys, time, csv, argparse, pickle
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import cv2
import faiss
from sklearn.cluster import MiniBatchKMeans

from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
import torchvision.models as tv_models

FROM = Path(__file__).parent.parent
sys.path.insert(0, str(FROM))
from textile_check import read_image_to_srgb, compute_defect_score_from_rgb_srgb

MAX_SIDE = 1200
CORESET_RATIO = 0.10
BATCH_SIZE = 4


def resize_image(rgb: np.ndarray) -> np.ndarray:
    H, W = rgb.shape[:2]
    if max(H, W) > MAX_SIDE:
        scale = MAX_SIDE / max(H, W)
        rgb = cv2.resize(rgb, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    return rgb


class PatchCoreFeatureExtractor:
    def __init__(self, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        resnet.to(self.device)
        resnet.eval()

        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        self.layer2_feats = None
        self.layer3_feats = None

        def hook_l2(mod, inp, out):
            self.layer2_feats = out.clone()

        def hook_l3(mod, inp, out):
            self.layer3_feats = out.clone()

        self.h2 = resnet.layer2.register_forward_hook(hook_l2)
        self.h3 = resnet.layer3.register_forward_hook(hook_l3)

        self.resnet = resnet
        self.output_dim = None

    @torch.no_grad()
    def extract_patches(self, rgb_srgb: np.ndarray) -> np.ndarray:
        H, W = rgb_srgb.shape[:2]
        rgb_uint8 = (rgb_srgb * 255).astype(np.uint8)
        rgb_tensor = torch.from_numpy(rgb_uint8).float() / 255.0
        rgb_tensor = rgb_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        rgb_tensor = (rgb_tensor - self.mean) / self.std

        self.layer2_feats = None
        self.layer3_feats = None
        _ = self.resnet(rgb_tensor)

        f2 = self.layer2_feats[0]       # [C2, H2, W2]
        f3 = self.layer3_feats[0]       # [C3, H3, W3]

        H3, W3 = f3.shape[1], f3.shape[2]
        f2_up = nn.functional.interpolate(f2.unsqueeze(0), size=(H3, W3),
                                          mode="bilinear", align_corners=False)[0]

        f_cat = torch.cat([f2_up, f3], dim=0)   # [C2+C3, H3, W3]
        C, h, w = f_cat.shape
        patches = f_cat.reshape(C, h * w).permute(1, 0)  # [h*w, C]
        return patches.cpu().numpy().astype(np.float32)


def build_memory_bank(normal_dir: str, device="cuda") -> Tuple[np.ndarray, PatchCoreFeatureExtractor, float, faiss.Index]:
    extractor = PatchCoreFeatureExtractor(device)
    images = sorted(Path(normal_dir).glob("*.jpg")) + sorted(Path(normal_dir).glob("*.png"))
    if not images:
        raise FileNotFoundError(f"normal/ 目录无图像: {normal_dir}")

    all_patches = []
    print(f"  Building memory bank from {len(images)} normal images...")
    for i, img_path in enumerate(images):
        rgb = read_image_to_srgb(str(img_path))
        rgb = resize_image(rgb)
        patches = extractor.extract_patches(rgb)
        all_patches.append(patches)
        if (i + 1) % 20 == 0:
            print(f"    {i+1}/{len(images)}")

    memory_bank = np.concatenate(all_patches, axis=0)
    print(f"  Memory bank: {memory_bank.shape} ({memory_bank.shape[0]} patches × {memory_bank.shape[1]} dims)")

    # Pre-subsample if too many patches (avoid OOM in KMeans)
    MAX_RAW = 200_000
    if len(memory_bank) > MAX_RAW:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(memory_bank), MAX_RAW, replace=False)
        memory_bank = memory_bank[idx]
        print(f"  Pre-subsampled to {MAX_RAW} patches")

    n_coreset = max(1, int(len(memory_bank) * CORESET_RATIO))
    memory_bank = kmeans_coreset(memory_bank, n_coreset)
    print(f"  Coreset: {memory_bank.shape[0]} patches ({CORESET_RATIO*100:.0f}%)")

    index = build_faiss_index(memory_bank)

    all_train_dists = []
    for patches in all_patches:
        patches = np.ascontiguousarray(patches.astype(np.float32))
        dists, _ = index.search(patches, 1)
        all_train_dists.append(dists[:, 0])
    all_train_dists = np.concatenate(all_train_dists)
    norm_factor = float(np.median(all_train_dists)) if len(all_train_dists) > 0 else 1.0
    print(f"  Norm factor (median L2 on training): {norm_factor:.4f}")

    return memory_bank, extractor, norm_factor, index


def kmeans_coreset(features: np.ndarray, n_samples: int) -> np.ndarray:
    if n_samples >= len(features):
        return features
    kmeans = MiniBatchKMeans(n_clusters=n_samples, batch_size=4096,
                              random_state=42, n_init=1, max_iter=20,
                              reassignment_ratio=0.01, verbose=0)
    kmeans.fit(features)
    return kmeans.cluster_centers_.astype(np.float32)


def build_faiss_index(memory_bank: np.ndarray) -> faiss.IndexFlatL2:
    memory_bank = np.ascontiguousarray(memory_bank.astype(np.float32))
    index = faiss.IndexFlatL2(memory_bank.shape[1])
    index.add(memory_bank)
    return index


@torch.no_grad()
def anomaly_map_patchcore(rgb_srgb: np.ndarray, index: faiss.IndexFlatL2,
                          extractor: PatchCoreFeatureExtractor,
                          norm_factor: float = 1.0) -> np.ndarray:
    patches = np.ascontiguousarray(extractor.extract_patches(rgb_srgb).astype(np.float32))
    dists, _ = index.search(patches, 1)
    scores = dists[:, 0] / (norm_factor + 1e-8)

    _, C_out, H_sp, W_sp = extractor.layer3_feats.shape
    anomaly_map = scores.reshape(H_sp, W_sp)
    return anomaly_map


def anomaly_map_to_boxes(anomaly_map: np.ndarray, orig_shape: Tuple[int, int],
                         threshold: float = 0.0, min_area_ratio: float = 0.0001,
                         max_area_ratio: float = 0.6, max_boxes: int = 15,
                         percentile: float = 97.0,
                         nms_iou_thr: float = 0.35) -> List[Dict]:
    H_orig, W_orig = orig_shape
    amap_min = anomaly_map.min()
    amap_max = anomaly_map.max()
    amap = (anomaly_map - amap_min) / (amap_max - amap_min + 1e-8)
    amap_full = cv2.resize(amap, (W_orig, H_orig), interpolation=cv2.INTER_LINEAR)
    amap_full = cv2.GaussianBlur(amap_full, (5, 5), 0)

    if threshold > 0 and threshold <= 1.0:
        thr = threshold
    else:
        thr = float(np.percentile(amap_full, percentile))

    binary = (amap_full >= thr).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    boxes = []
    total_area = H_orig * W_orig
    for i in range(1, num_labels):
        x1 = int(stats[i, cv2.CC_STAT_LEFT])
        y1 = int(stats[i, cv2.CC_STAT_TOP])
        w  = int(stats[i, cv2.CC_STAT_WIDTH])
        h  = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        area_ratio = area / total_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        mask = (labels == i).astype(np.uint8)
        score = float(amap_full[mask > 0].max())
        boxes.append({"x1": x1, "y1": y1, "x2": x1 + w, "y2": y1 + h,
                      "score": score, "area_ratio": area_ratio})

    # NMS：合并同一缺陷被低分区域切割出的碎片框
    # cv2.dnn.NMSBoxes 要求 [x, y, w, h] 格式（左上角+宽高），非 x1y1x2y2
    if len(boxes) > 1:
        cv2_boxes = [[b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]] for b in boxes]
        scores_list = [b["score"] for b in boxes]
        indices = cv2.dnn.NMSBoxes(cv2_boxes, scores_list,
                                   score_threshold=0.0,
                                   nms_threshold=nms_iou_thr)
        if len(indices) > 0:
            indices = indices.flatten().tolist()
            boxes = [boxes[i] for i in indices]

    boxes.sort(key=lambda b: b["score"], reverse=True)
    return boxes[:max_boxes]


def evaluate_patchcore(defect_type: str, index: faiss.IndexFlatIP,
                       extractor: PatchCoreFeatureExtractor, threshold: float,
                       norm_factor: float = 1.0,
                       max_images: int = 0, test_start: int = 40,
                       iou_thr: float = 0.5) -> Tuple[List[Dict], float]:
    from screen_eval import DEFECT_TYPES, gt_mask_to_boxes, match_boxes
    from dclp_proposer_v2 import detect_screen_mask

    info = DEFECT_TYPES[defect_type]
    images = sorted((FROM / info["img_dir"]).glob(info["prefix"] + "*" + info["ext"]))
    if max_images and max_images < len(images):
        images = images[:max_images]
    if test_start:
        images = images[test_start:]

    t0 = time.time()
    all_results = []
    n_boxes_total = 0
    pixel_scores = []
    pixel_labels = []

    for i, img_path in enumerate(images):
        rgb = read_image_to_srgb(str(img_path))
        H_orig, W_orig = rgb.shape[:2]
        rgb = resize_image(rgb)

        gt_path = FROM / info["gt_dir"] / img_path.name.replace(info["ext"], ".png")
        gt_mask = cv2.imread(str(gt_path), 0) if gt_path.exists() else None
        if gt_mask is not None and max(H_orig, W_orig) > MAX_SIDE:
            scale = MAX_SIDE / max(H_orig, W_orig)
            gt_mask = cv2.resize(gt_mask, (rgb.shape[1], rgb.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
        gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []

        bgr_uint8 = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        screen_mask = detect_screen_mask(bgr_uint8)

        amap = anomaly_map_patchcore(rgb, index, extractor, norm_factor)
        boxes = anomaly_map_to_boxes(amap, (rgb.shape[0], rgb.shape[1]), threshold)

        if gt_mask is not None and gt_mask.sum() > 10:
            amap_full = cv2.resize(amap, (gt_mask.shape[1], gt_mask.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
            mask_bin = (gt_mask > 10).astype(int)
            pixel_scores.extend(amap_full.flatten().tolist())
            pixel_labels.extend(mask_bin.flatten().tolist())

        filtered = []
        for b in boxes:
            cx = (b["x1"] + b["x2"]) // 2
            cy = (b["y1"] + b["y2"]) // 2
            if screen_mask[cy, cx] > 0:
                filtered.append(b)
        boxes = filtered

        # iou_thr 通过参数传入，与 run_fair_comparison.py 的 IOU_THR 保持一致
        tp_set, _, fn_count = match_boxes(boxes, gt_boxes, iou_thr=iou_thr)
        for pi, b in enumerate(boxes):
            all_results.append({
                "image": img_path.name, "box_idx": pi, "is_tp": 1 if pi in tp_set else 0,
                "score": b.get("score", 0), "area_ratio": b.get("area_ratio", 0),
                "x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"],
            })
        for _ in range(fn_count):
            all_results.append({
                "image": img_path.name, "box_idx": -1, "is_tp": 0, "is_fn": 1,
                "score": 0, "area_ratio": 0,
                "x1": 0, "y1": 0, "x2": 0, "y2": 0,
            })
        n_boxes_total += len(boxes)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"  {defect_type} {i+1}/{len(images)} ({elapsed:.0f}s) boxes={n_boxes_total}")

    pixel_auroc = 0.0
    if len(np.unique(pixel_labels)) >= 2:
        pixel_auroc = roc_auc_score(pixel_labels, pixel_scores)
        print(f"  Pixel AUROC: {pixel_auroc:.4f}")

    return all_results, pixel_auroc


def main():
    parser = argparse.ArgumentParser(description="PatchCore 异常检测基线")
    parser.add_argument("--normal-dir", default="good", help="正常图像目录")
    parser.add_argument("--defect", default="oil", choices=["oil", "scratch"])
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="anomaly map 二值化阈值 (0=使用 percentile 自适应)")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    normal_dir = str(FROM / args.normal_dir)
    normal_has_imgs = Path(normal_dir).exists() and \
                      (list(Path(normal_dir).glob("*.jpg")) or list(Path(normal_dir).glob("*.png")))

    # Build or load memory bank
    normal_dir_name = Path(normal_dir).name if Path(normal_dir).name else "normal"
    cache_path = FROM / "score_out" / f"patchcore_memory_bank_{normal_dir_name}_r{CORESET_RATIO}_l2.npz"
    if cache_path.exists():
        print(f"Loading cached memory bank: {cache_path}")
        cache = np.load(cache_path)
        memory_bank = cache["memory_bank"]
        norm_factor = float(cache["norm_factor"][0])
        extractor = PatchCoreFeatureExtractor()
        index = build_faiss_index(memory_bank)
    else:
        if not normal_has_imgs:
            print(f"Normal directory not found or empty. Generating synthetic normal images...")
            import shutil
            if Path(normal_dir).exists():
                shutil.rmtree(normal_dir)
            generate_normal_images(str(FROM))
        memory_bank, extractor, norm_factor, index = build_memory_bank(normal_dir)
        os.makedirs(cache_path.parent, exist_ok=True)
        np.savez(cache_path, memory_bank=memory_bank, norm_factor=np.array([norm_factor]))
        print(f"Saved: {cache_path}")

    results, pixel_auroc = evaluate_patchcore(
        args.defect, index, extractor,
        threshold=args.threshold, norm_factor=norm_factor, max_images=args.max_images)

    # Save CSV
    csv_out = args.output or str(FROM / "score_out" / f"screen_{args.defect}_patchcore.csv")
    keys = ["image", "box_idx", "is_tp", "is_fn", "score", "area_ratio", "x1", "y1", "x2", "y2"]
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved: {csv_out}")

    # Stats
    tp = sum(1 for r in results if r["is_tp"])
    fp = sum(1 for r in results if not r["is_tp"] and not r.get("is_fn"))
    fn = sum(1 for r in results if r.get("is_fn"))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    print(f"\nPatchCore @ thr={args.threshold}: TP={tp} FP={fp} FN={fn} P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
    print(f"  Pixel AUROC (test set): {pixel_auroc:.4f}")
    print(f"  Norm factor (training median cos_dist): {norm_factor:.4f}")


def generate_normal_images(base_dir: str, n_images: int = 40):
    base = Path(base_dir)
    out_dir = base / "normal"
    out_dir.mkdir(exist_ok=True)

    defect_dirs = {
        "oil": (base / "oil", base / "ground_truth_2", "Oil_"),
        "scratch": (base / "scratch", base / "ground_truth_1", "Scr_"),
    }

    all_imgs = []
    for dtype, (img_dir, gt_dir, prefix) in defect_dirs.items():
        for p in sorted(img_dir.glob(f"{prefix}*.jpg")):
            gt_path = gt_dir / p.name.replace(".jpg", ".png")
            all_imgs.append((p, gt_path, dtype))

    rng = np.random.RandomState(42)
    chosen = rng.choice(len(all_imgs), min(n_images, len(all_imgs)), replace=False)

    print(f"Generating {len(chosen)} synthetic normal images (GT-aware median fill, no screen crop)...")
    for idx, ci in enumerate(chosen):
        img_path, gt_path, dtype = all_imgs[ci]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        if gt_path.exists():
            gt_mask = cv2.imread(str(gt_path), 0)
            if gt_mask is not None:
                defect_mask = (gt_mask > 10).astype(np.uint8) * 255
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31))
                defect_mask = cv2.dilate(defect_mask, kernel, iterations=1)
                inv_mask = cv2.bitwise_not(defect_mask)
                median_clean = cv2.medianBlur(bgr, 51)
                bgr = cv2.bitwise_and(bgr, bgr, mask=inv_mask) + \
                      cv2.bitwise_and(median_clean, median_clean, mask=defect_mask)

        cv2.imwrite(str(out_dir / f"clean_{idx:04d}.jpg"), bgr)
        if (idx + 1) % 20 == 0:
            print(f"  {idx+1}/{len(chosen)}")
    print(f"Done: {out_dir}")


if __name__ == "__main__":
    main()
