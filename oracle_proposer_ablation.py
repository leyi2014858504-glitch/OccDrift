#!/usr/bin/env python3
"""
Oracle Proposer Ablation — fully self-contained
GT boxes → drift scoring → Otsu filter → evaluate

Purpose: Determine drift signal upper bound. If Recall ~1.0 → bottleneck is proposer.
"""
import sys, os, time, traceback
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))


# ── Minimal ClassifierInference (avoid importing run_fair_comparison) ──

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_imagenet(rgb_f32, size=224):
    """HWC float32 [0,1] -> 1xCxHxW normalized tensor."""
    rgb_resized = cv2.resize(rgb_f32, (size, size), interpolation=cv2.INTER_LINEAR)
    chw = rgb_resized.transpose(2, 0, 1).copy()
    for c in range(3):
        chw[c] = (chw[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return torch.from_numpy(chw).float().unsqueeze(0)


class ClassifierInference:
    def __init__(self, model):
        self.model = model

    @staticmethod
    def from_pretrained():
        from torchvision import models
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        m.fc = torch.nn.Linear(m.fc.in_features, 2)
        m.eval()
        return ClassifierInference(m)

    def extract_feature(self, img_chw, layer="avgpool"):
        # img_chw: CHW float32 [0,1] — apply ImageNet normalization
        if img_chw.ndim == 3:
            rgb_hwc = img_chw.transpose(1, 2, 0)  # CHW -> HWC
        else:
            rgb_hwc = img_chw
        x = preprocess_imagenet(rgb_hwc)
        feat = {}
        def hook_fn(m, inp, out):
            feat["v"] = out.detach()
        h = self.model.avgpool.register_forward_hook(hook_fn)
        with torch.no_grad():
            self.model(x)
        h.remove()
        return feat["v"].flatten().numpy()


# ── Drift functions (copied from verify_pipeline.py to avoid import side effects) ──

def _drift_score(feat_base, feat_occ, mode="cosine"):
    a = feat_base.astype(np.float64).flatten()
    b = feat_occ.astype(np.float64).flatten()
    diff = b - a
    cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    cos_drift = 1.0 - cos_sim
    l2_ratio = float(np.linalg.norm(diff) / (np.linalg.norm(a) + 1e-8))
    return {"cos_drift": cos_drift, "l2_drift": l2_ratio, "drift_score": cos_drift if mode == "cosine" else l2_ratio}


def _otsu_threshold(values, n_bins=128):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float(np.median(values)) if len(values) > 0 else 0.0
    vmin, vmax = float(values.min()), float(values.max())
    if vmax - vmin < 1e-12:
        return vmin
    hist, bin_edges = np.histogram(values, bins=n_bins, range=(vmin, vmax))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    total = int(hist.sum())
    if total == 0:
        return float(np.median(values))
    sum_total = np.sum(hist * bin_centers)
    sum_bg = 0.0; weight_bg = 0; max_var = 0.0; best = float(np.median(values))
    for i in range(n_bins):
        weight_bg += hist[i]
        if weight_bg == 0: continue
        weight_fg = total - weight_bg
        if weight_fg == 0: break
        sum_bg += hist[i] * bin_centers[i]
        var = weight_bg * weight_fg * ((sum_bg / weight_bg) - ((sum_total - sum_bg) / weight_fg)) ** 2
        if var > max_var:
            max_var = var; best = bin_centers[i]
    return best


def occlude_median_fill(rgb_f32, x1, y1, x2, y2):
    """Occlude a box region with median color of surrounding pixels."""
    H, W = rgb_f32.shape[:2]
    x1c, y1c, x2c, y2c = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    out = rgb_f32.copy()
    pad = 10
    rx1, ry1 = max(0, x1c - pad), max(0, y1c - pad)
    rx2, ry2 = min(W, x2c + pad), min(H, y2c + pad)
    ring = rgb_f32[ry1:ry2, rx1:rx2].copy()
    mask_inner = np.zeros(ring.shape[:2], dtype=bool)
    mask_inner[max(0, y1c-ry1):max(0, y2c-ry1), max(0, x1c-rx1):max(0, x2c-rx1)] = True
    ring[mask_inner] = 0
    n_ring = (~mask_inner).sum()
    if n_ring > 0:
        for c in range(3):
            ch = ring[:, :, c]
            median_val = float(ch[~mask_inner].mean())
            out[y1c:y2c, x1c:x2c, c] = median_val
    else:
        out[y1c:y2c, x1c:x2c] = 0.5
    return out


# ── Image utilities ──

def resize_image_max_side(img, max_side=1200):
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_LINEAR)


def read_image_to_srgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def gt_mask_to_boxes(mask, min_area=16):
    mask_bin = (mask > 10).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=4)
    boxes = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        boxes.append((x, y, x+w, y+h))
    return boxes


def box_iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / (a1 + a2 - inter + 1e-8)


# ── Config ──

DEFECT_TYPES = {
    "oil":     {"img_dir": "oil",     "gt_dir": "ground_truth_2", "prefix": "Oil_", "ext": ".jpg"},
    "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_", "ext": ".jpg"},
    "stain":   {"img_dir": "stain",   "gt_dir": "test/ground_truth", "prefix": "Sta_", "ext": ".jpg"},
}
IOU_THR = 0.2
FROM = Path(__file__).parent


# ── Main loop ──

out = []

for defect_type in ["oil", "scratch", "stain"]:
    info = DEFECT_TYPES[defect_type]
    img_dir = FROM / info["img_dir"]
    gt_dir = FROM / info["gt_dir"]
    images = sorted(img_dir.glob(f"{info['prefix']}*{info['ext']}"))

    out.append(f"\n{'='*75}")
    out.append(f"ORACLE PROPOSER ABLATION: {defect_type}")
    out.append(f"{'='*75}")
    out.append(f"  Test images: {len(images)}")

    clf = ClassifierInference.from_pretrained()
    results = []
    all_gt_drifts = []
    per_image_recalls = []    # per-image Otsu Recall (for images with >= 2 GT boxes)
    per_image_single = 0      # count of images with only 1 GT box (Otsu impossible)
    t0 = time.time()

    for i, img_path in enumerate(images):
        rgb = read_image_to_srgb(str(img_path))
        rgb_r = resize_image_max_side(rgb)
        H_r, W_r = rgb_r.shape[:2]

        gt_path = gt_dir / img_path.name.replace(info["ext"], ".png")
        gt_mask = cv2.imread(str(gt_path), 0)
        if gt_mask is None:
            results.append({"n_gt": 0, "tp": 0, "fp": 0, "fn": 0})
            continue
        if gt_mask.shape[0] != H_r or gt_mask.shape[1] != W_r:
            gt_mask = cv2.resize(gt_mask, (W_r, H_r), interpolation=cv2.INTER_NEAREST)
        gt_boxes = gt_mask_to_boxes(gt_mask)
        if not gt_boxes:
            results.append({"n_gt": 0, "tp": 0, "fp": 0, "fn": 0})
            continue

        # Oracle: each GT box → occlude → drift score
        feat_base = clf.extract_feature(rgb_r.transpose(2, 0, 1), "avgpool")
        scored = []
        for (x1, y1, x2, y2) in gt_boxes:
            occ = occlude_median_fill(rgb_r, x1, y1, x2, y2)
            feat_occ = clf.extract_feature(occ.transpose(2, 0, 1), "avgpool")
            dr = _drift_score(feat_base, feat_occ, mode="cosine")
            scored.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "drift_score": dr["drift_score"]})
            all_gt_drifts.append(dr["drift_score"])

        # Otsu filter (per-image)
        drifts_arr = np.array([b["drift_score"] for b in scored])
        if len(drifts_arr) >= 2:
            thr = _otsu_threshold(drifts_arr)
            kept = [b for b in scored if b["drift_score"] >= thr]
            # Per-image Otsu Recall: fraction of GT boxes preserved
            per_image_recalls.append(len(kept) / len(scored))
        else:
            kept = scored
            per_image_single += 1

        # Match kept boxes against GT (self-match)
        matched_gt = set()
        tp = 0
        for pb in kept:
            pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
            for gi, gb in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                if box_iou(pt, gb) >= IOU_THR:
                    tp += 1
                    matched_gt.add(gi)
                    break
        fp = len(kept) - tp
        fn = len(gt_boxes) - len(matched_gt)
        results.append({"n_gt": len(gt_boxes), "tp": tp, "fp": fp, "fn": fn})

        if (i + 1) % 100 == 0:
            out.append(f"  [{i+1}/{len(images)}] {time.time()-t0:.0f}s")

    elapsed = time.time() - t0
    tp_t = sum(r["tp"] for r in results)
    fp_t = sum(r["fp"] for r in results)
    fn_t = sum(r["fn"] for r in results)
    prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
    rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    all_gt_drifts = np.array(all_gt_drifts)

    out.append(f"  Elapsed: {elapsed:.1f}s")
    out.append(f"")
    out.append(f"  ORACLE: GT boxes + drift/Otsu")
    out.append(f"  TP={tp_t}  FP={fp_t}  FN={fn_t}")
    out.append(f"  Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}")
    out.append(f"")
    out.append(f"  GT drift distribution:")
    out.append(f"    min={all_gt_drifts.min():.6f}  p25={np.percentile(all_gt_drifts,25):.6f}")
    out.append(f"    p50={np.percentile(all_gt_drifts,50):.6f}  p75={np.percentile(all_gt_drifts,75):.6f}")
    out.append(f"    max={all_gt_drifts.max():.6f}  mean={all_gt_drifts.mean():.6f}")
    out.append(f"")
    out.append(f"  Per-image Otsu Recall distribution ({len(per_image_recalls)} images with >=2 GT boxes; skipped {per_image_single} with 1 GT):")
    recalls_arr = np.array(per_image_recalls)
    out.append(f"    min={recalls_arr.min():.3f}  p25={np.percentile(recalls_arr,25):.3f}")
    out.append(f"    p50={np.percentile(recalls_arr,50):.3f}  p75={np.percentile(recalls_arr,75):.3f}")
    out.append(f"    max={recalls_arr.max():.3f}  mean={recalls_arr.mean():.3f}")
    out.append(f"    Recall=0.0: {(recalls_arr==0).sum()} images (Otsu rejects all boxes)")
    out.append(f"    Recall=1.0: {(recalls_arr==1.0).sum()} images (Otsu keeps all boxes)")
    out.append(f"    Recall>=0.8: {(recalls_arr>=0.8).sum()} images (Otsu preserves >=80% GT boxes)")
    out.append(f"")
    out.append(f"  Interpretation:")
    out.append(f"    Aggregate Recall={rec:.3f}: {rec*100:.1f}% of GT boxes have drift >= Otsu threshold")
    out.append(f"    Median per-image Recall={np.median(recalls_arr):.3f}: typical image retains this fraction of GT boxes")
    out.append(f"    If Recall~1.0 and FP~0 → drift signal perfect, bottleneck is proposer")
    out.append(f"    If Recall<1.0 → drift itself misses some defects (diffuse/stain-like)")

report = "\n".join(out)
os.makedirs(FROM / "score_out", exist_ok=True)
with open(FROM / "score_out" / "oracle_proposer_ablation.txt", "w") as f:
    f.write(report)
print(report, flush=True)