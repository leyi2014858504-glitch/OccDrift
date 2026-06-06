#!/usr/bin/env python3
"""
Screen defect evaluation — 3-mode drift comparison.

Dataset layout:
    oil/          Oil_*.jpg         (defect images)
    scratch/      Scr_*.jpg         (defect images)
    stain/        Sta_*.jpg         (defect images, no GT)
    ground_truth_1/  Scr_*.png      (binary masks, 113=defect)
    ground_truth_2/  Oil_*.png      (binary masks, 113=defect)

For each defect image:
  1. Downsample → compute score map → candidate boxes
  2. For each box: occlude → extract feat → compute 3 drift scores
  3. Report TP/FP separation per mode + norm_ratio distribution
  4. Save per-box CSV
"""

import os
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import cv2
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

FROM = Path(__file__).parent

from classifier import ClassifierInference
from textile_check import read_image_to_srgb, estimate_foreground_mask_from_srgb, erode_mask
from verify_pipeline import occlude_median_fill, drift_score, otsu_threshold, verify_boxes
from dclp_proposer_v2 import dclp_proposer

DRIFT_MODES = ["cosine", "cosine_weighted", "cosine_log"]
LAYERS = ["layer1", "layer2", "layer3", "layer4", "avgpool"]
MAX_SIDE = 1200
MAX_BOXES = 15

def get_active_layers(classifier: ClassifierInference) -> List[str]:
    return ["avgpool"] if getattr(classifier, "embedding_backbone_name", "resnet18") != "resnet18" else LAYERS


# Dataset mapping
DEFECT_TYPES = {
    "oil":     {"img_dir": "oil",     "gt_dir": "ground_truth_2", "prefix": "Oil_", "ext": ".jpg"},
    "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_", "ext": ".jpg"},
    "stain":   {"img_dir": "stain",   "gt_dir": None,            "prefix": "Sta_", "ext": ".jpg"},
}


def gt_mask_to_boxes(mask: np.ndarray, min_area: int = 16) -> List[Tuple]:
    """Convert binary GT mask to bounding boxes via connected components."""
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
        boxes.append((x, y, x + w, y + h))
    return boxes


def box_iou(b1: Tuple, b2: Tuple) -> float:
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-8)


def match_boxes(pred_boxes: List[Dict], gt_boxes: List[Tuple], iou_thr=0.2):
    if not gt_boxes:
        return set(), set(range(len(pred_boxes))), 0
    if not pred_boxes:
        return set(), set(), len(gt_boxes)

    n = len(gt_boxes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if box_iou(gt_boxes[i], gt_boxes[j]) >= 0.3:
                union(i, j)

    roots = sorted(set(find(i) for i in range(n)))
    root_to_id = {r: idx for idx, r in enumerate(roots)}
    box_to_defect = [root_to_id[find(i)] for i in range(n)]

    detected_defects = set()
    tp_set = set()
    matched_gt = set()
    for pi, pb in enumerate(pred_boxes):
        pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
        best_iou, best_gi = 0.0, -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(pt, gb)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_iou >= iou_thr:
            defect_id = box_to_defect[best_gi]
            if defect_id not in detected_defects:
                detected_defects.add(defect_id)
                tp_set.add(pi)
            matched_gt.add(best_gi)
    fp_set = set(range(len(pred_boxes))) - tp_set
    num_defects = len(set(box_to_defect))
    fn = num_defects - len(detected_defects)
    return tp_set, fp_set, fn


def eval_one_image(img_path: str, gt_path: str, classifier: ClassifierInference,
                   defect_type: str = "oil") -> List[Dict]:
    if not os.path.exists(img_path):
        return []

    rgb = read_image_to_srgb(img_path)
    H_orig, W_orig = rgb.shape[:2]
    scale = 1.0
    if max(H_orig, W_orig) > MAX_SIDE:
        scale = MAX_SIDE / max(H_orig, W_orig)
        rgb = cv2.resize(rgb, (int(W_orig * scale), int(H_orig * scale)),
                         interpolation=cv2.INTER_AREA)

    gt_mask = cv2.imread(gt_path, 0) if os.path.exists(gt_path) else None

    _, raw_boxes = dclp_proposer(rgb, max_boxes=MAX_BOXES)

    gt_boxes = []
    if gt_mask is not None and scale != 1.0:
        gt_mask = cv2.resize(gt_mask, (rgb.shape[1], rgb.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
    if gt_mask is not None:
        gt_boxes = gt_mask_to_boxes(gt_mask)

    active_layers = get_active_layers(classifier)
    if not raw_boxes:
        n_gt = len(gt_boxes)
        results: List[Dict] = []
        for fn_idx in range(n_gt):
            for layer in active_layers:
                for mode in DRIFT_MODES:
                    results.append({
                        "image": os.path.basename(img_path),
                        "box_idx": -(fn_idx + 1),
                        "x1": 0, "y1": 0, "x2": 0, "y2": 0,
                        "conf": 0.0,
                        "area_ratio": 0.0,
                        "box_area": 0,
                        "is_tp": 0,
                        "is_fn": 1,
                        "n_gt": n_gt,
                        "layer": layer,
                        "drift_mode": mode,
                        "drift_score": 0.0,
                        "cos_drift": 0.0,
                        "l2_drift": 0.0,
                        "norm_before": 0.0,
                        "norm_after": 0.0,
                        "norm_ratio": 0.0,
                    })
        return results

    feat_base = classifier.extract_features_multi(rgb, active_layers)
    H, W = rgb.shape[:2]
    tp_set, fp_set, fn_count = match_boxes(raw_boxes, gt_boxes, iou_thr=0.2)
    n_gt = len(gt_boxes)

    results: List[Dict] = []
    for pi, box in enumerate(raw_boxes):
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        occluded = occlude_median_fill(rgb, x1, y1, x2, y2)
        feat_occ = classifier.extract_features_multi(occluded, active_layers)

        area = (x2 - x1) * (y2 - y1)
        area_ratio = area / (H * W + 1e-8)
        is_tp = pi in tp_set

        entry_base = {
            "image": os.path.basename(img_path),
            "box_idx": pi,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "conf": box.get("conf", 1.0),
            "area_ratio": round(area_ratio, 6),
            "box_area": int(area),
            "is_tp": int(is_tp),
            "is_fn": 0,
            "n_gt": n_gt,
        }

        for layer in active_layers:
            for mode in DRIFT_MODES:
                dr = drift_score(feat_base[layer], feat_occ[layer], mode=mode)
                results.append({
                    **entry_base,
                    "layer": layer,
                    "drift_mode": mode,
                    "drift_score": round(dr["drift_score"], 8),
                    "cos_drift": round(dr["cos_drift"], 8),
                    "l2_drift": round(dr["l2_drift"], 6),
                    "norm_before": round(dr["norm_before"], 2),
                    "norm_after": round(dr["norm_after"], 2),
                    "norm_ratio": round(dr["norm_ratio"], 6),
                })

    for fn_idx in range(fn_count):
        for layer in active_layers:
            for mode in DRIFT_MODES:
                results.append({
                    "image": os.path.basename(img_path),
                    "box_idx": -(fn_idx + 1),
                    "x1": 0, "y1": 0, "x2": 0, "y2": 0,
                    "conf": 0.0,
                    "area_ratio": 0.0,
                    "box_area": 0,
                    "is_tp": 0,
                    "is_fn": 1,
                    "n_gt": n_gt,
                    "layer": layer,
                    "drift_mode": mode,
                    "drift_score": 0.0,
                    "cos_drift": 0.0,
                    "l2_drift": 0.0,
                    "norm_before": 0.0,
                    "norm_after": 0.0,
                    "norm_ratio": 0.0,
                })

    return results


def run_threshold_mode_eval(
    images: List[Path],
    gt_dir: Path,
    info: Dict,
    classifier: ClassifierInference,
    *,
    threshold_mode: str,
    global_box_threshold: float = None,
    global_image_threshold: float = None,
    embedding_backbone: str = "resnet18",
    drift_mode: str = "cosine",
    extract_layer: str = "avgpool",
    reference_boxes_per_proposal: int = 1,
    reference_box_percentile: float = 95.0,
    reference_image_percentile: float = 100.0,
    reference_image_margin: float = 0.0,
    proposal_min_bc_boxes: int = 8,
    proposal_log_eps: float = 1e-9,
    proposal_bc_threshold: float = 0.555,
    proposal_skew_threshold: float = 0.5,
) -> Dict[str, float]:
    tp_total, fp_total, fn_total = 0, 0, 0
    for img_path in images:
        rgb = read_image_to_srgb(str(img_path))
        H_orig, W_orig = rgb.shape[:2]
        scale = 1.0
        if max(H_orig, W_orig) > MAX_SIDE:
            scale = MAX_SIDE / max(H_orig, W_orig)
            rgb = cv2.resize(rgb, (int(W_orig * scale), int(H_orig * scale)),
                             interpolation=cv2.INTER_AREA)

        gt_path = (gt_dir / img_path.name.replace(info["ext"], ".png")) if gt_dir else None
        gt_mask = cv2.imread(str(gt_path), 0) if (gt_path is not None and gt_path.exists()) else None
        if gt_mask is not None and scale != 1.0:
            gt_mask = cv2.resize(gt_mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []

        _, raw_boxes = dclp_proposer(rgb, max_boxes=MAX_BOXES)
        if not raw_boxes:
            fn_total += len(gt_boxes)
            continue

        roi_mask = erode_mask(estimate_foreground_mask_from_srgb(rgb), erode_ksize=21, erode_iter=1)
        kept, _, _ = verify_boxes(
            rgb,
            raw_boxes,
            classifier,
            iterative=True,
            use_embedding=True,
            threshold_mode=threshold_mode,
            global_box_threshold=global_box_threshold,
            global_image_threshold=global_image_threshold,
            drift_mode=drift_mode,
            extract_layer=extract_layer,
            reference_roi_mask=roi_mask,
            reference_boxes_per_proposal=reference_boxes_per_proposal,
            reference_box_percentile=reference_box_percentile,
            reference_image_percentile=reference_image_percentile,
            reference_image_margin=reference_image_margin,
            proposal_min_bc_boxes=proposal_min_bc_boxes,
            proposal_log_eps=proposal_log_eps,
            proposal_bc_threshold=proposal_bc_threshold,
            proposal_skew_threshold=proposal_skew_threshold,
            verbose=False,
        )
        tp_set, fp_set, fn = match_boxes(kept, gt_boxes, iou_thr=0.2)
        tp_total += len(tp_set)
        fp_total += len(fp_set)
        fn_total += fn

    prec = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    rec = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp_total, "fp": fp_total, "fn": fn_total}


def compute_separation(tp_scores: List[float], fp_scores: List[float]) -> Dict:
    if not tp_scores or not fp_scores:
        return {"tp_mean": 0.0, "fp_mean": 0.0, "separation": 0.0,
                "cohens_d": 0.0, "tp_n": len(tp_scores), "fp_n": len(fp_scores)}
    tp_arr = np.array(tp_scores)
    fp_arr = np.array(fp_scores)
    tp_mean = float(tp_arr.mean())
    fp_mean = float(fp_arr.mean())
    pooled = np.sqrt((tp_arr.var() + fp_arr.var()) / 2 + 1e-8)
    d = (tp_mean - fp_mean) / pooled
    return {"tp_mean": tp_mean, "fp_mean": fp_mean,
            "separation": tp_mean - fp_mean,
            "tp_std": float(tp_arr.std()), "fp_std": float(fp_arr.std()),
            "cohens_d": float(d), "tp_n": len(tp_scores), "fp_n": len(fp_scores)}


def main(defect_type: str = "oil", max_images: int = 0, test_start: int = 40,
         threshold_mode: str = "normal_calibrated",
         global_box_threshold: float = None,
         global_image_threshold: float = None,
         embedding_backbone: str = "resnet18",
         reference_boxes_per_proposal: int = 1,
         reference_box_percentile: float = 95.0,
         reference_image_percentile: float = 100.0,
         reference_image_margin: float = 0.0,
         proposal_min_bc_boxes: int = 8,
         proposal_log_eps: float = 1e-9,
         proposal_bc_threshold: float = 0.555,
         proposal_skew_threshold: float = 0.5):
    info = DEFECT_TYPES.get(defect_type)
    if not info:
        print(f"Unknown defect type: {defect_type}, known: {list(DEFECT_TYPES)}")
        return

    img_dir = FROM / info["img_dir"]
    gt_dir = FROM / info["gt_dir"] if info["gt_dir"] else None

    images = sorted(img_dir.glob(f"{info['prefix']}*{info['ext']}"))
    if not images:
        print(f"No images found in {img_dir}")
        return
    if max_images and max_images < len(images):
        images = images[:max_images]
    if test_start:
        images = images[test_start:]

    imgs_with_gt = 0
    for img_path in images:
        gt_path = gt_dir / img_path.name.replace(info["ext"], ".png") if gt_dir else None
        if gt_path and gt_path.exists():
            imgs_with_gt += 1

    print(f"\nDefect type: {defect_type}")
    print(f"Images: {len(images)}  (with GT: {imgs_with_gt})")

    t0 = time.time()
    clf = ClassifierInference.from_pretrained(num_classes=2, embedding_backbone=embedding_backbone)
    active_layers = get_active_layers(clf)
    print(f"Classifier loaded ({time.time()-t0:.1f}s)")

    all_results: List[Dict] = []
    for i, img_path in enumerate(images):
        gt_path = str(gt_dir / img_path.name.replace(info["ext"], ".png")) if gt_dir else "no_gt"
        results = eval_one_image(str(img_path), gt_path, clf, defect_type=defect_type)
        all_results.extend(results)
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(images)}] {img_path.name} → {len(results)//len(DRIFT_MODES)} boxes")

    if not all_results:
        print("No results.")
        return

    # ── Layer Ablation (all drift modes) ──
    lines = []
    lines.append(f"\n{'='*75}")
    lines.append(f"Screen Defect: {defect_type} — Layer Ablation")
    lines.append(f"{'='*75}")

    best_per_mode: Dict[str, Tuple[str, float, float]] = {}

    for mode in DRIFT_MODES:
        lines.append(f"\n  Mode: {mode}")
        lines.append(f"  {'Layer':<10} {'TP_mean':>10} {'FP_mean':>10} {'Sep':>10} "
                     f"{'Cohen_d':>8} {'TP_n':>6} {'FP_n':>6} {'AUROC':>7} {'AP':>7}")
        lines.append(f"  {'-'*65}")

        best_layer, best_d = None, -999
        best_auroc, best_ap = 0.0, 0.0
        for layer in active_layers:
            layer_rows = [r for r in all_results
                          if r["layer"] == layer and r["drift_mode"] == mode and not r.get("is_fn", 0)]
            tp_s = [r["cos_drift"] for r in layer_rows if r["is_tp"]]
            fp_s = [r["cos_drift"] for r in layer_rows if not r["is_tp"]]
            m = compute_separation(tp_s, fp_s)

            y_true = np.array([r["is_tp"] for r in layer_rows], dtype=int)
            y_score = np.array([r["drift_score"] for r in layer_rows], dtype=float)
            if len(np.unique(y_true)) >= 2:
                auroc = roc_auc_score(y_true, y_score)
                ap = average_precision_score(y_true, y_score)
            else:
                auroc, ap = 0.0, 0.0

            lines.append(f"  {layer:<10} {m['tp_mean']:>10.6f} {m['fp_mean']:>10.6f} "
                         f"{m['separation']:>10.6f} {m['cohens_d']:>8.3f} "
                         f"{m['tp_n']:>6d} {m['fp_n']:>6d} {auroc:>7.4f} {ap:>7.4f}")
            if m["cohens_d"] > best_d:
                best_d = m["cohens_d"]
                best_layer = layer
                best_auroc = auroc
                best_ap = ap

        lines.append(f"  Best layer: {best_layer} (Cohen's d={best_d:.3f}, AUROC={best_auroc:.4f})")
        best_per_mode[mode] = (best_layer, best_auroc, best_ap)

    # ── Cross-mode comparison ──
    lines.append(f"\n{'='*75}")
    lines.append(f"Cross-mode best layer comparison")
    lines.append(f"{'='*75}")
    lines.append(f"  {'Mode':<18} {'Best Layer':<12} {'AUROC':>7} {'AP':>7}")
    lines.append(f"  {'-'*45}")
    for mode in DRIFT_MODES:
        bl, ba, bp = best_per_mode[mode]
        lines.append(f"  {mode:<18} {bl:<12} {ba:>7.4f} {bp:>7.4f}")

    # ── Per-layer multi-threshold evaluation (all drift modes) ──
    for mode in DRIFT_MODES:
        for layer in active_layers:
            layer_mode = [r for r in all_results
                          if r["layer"] == layer and r["drift_mode"] == mode and not r.get("is_fn", 0)]
            tp_mode = [r for r in layer_mode if r["is_tp"]]
            fp_mode = [r for r in layer_mode if not r["is_tp"]]
            total_tp = len(tp_mode)
            total_fp = len(fp_mode)

            if total_tp == 0:
                continue

            lines.append(f"\n{'='*75}")
            lines.append(f"Layer: {layer} / Mode: {mode} — Multi-threshold ({defect_type})")
            lines.append(f"{'='*75}")
            lines.append(f"  {'Threshold':>10} {'Recall':>10} {'FP_rate':>10} "
                         f"{'TP_kept':>8} {'FP_kept':>8} {'Total_TP':>8} {'Total_FP':>8}")
            lines.append(f"  {'-'*65}")

            for thr in [0.005, 0.010, 0.015]:
                tp_kept = sum(1 for r in tp_mode if r["drift_score"] >= thr)
                fp_kept = sum(1 for r in fp_mode if r["drift_score"] >= thr)
                recall = tp_kept / total_tp if total_tp > 0 else 0.0
                fp_rate = fp_kept / total_fp if total_fp > 0 else 0.0
                lines.append(f"  {thr:>10.3f} {recall:>10.3f} {fp_rate:>10.3f} "
                             f"{tp_kept:>8d} {fp_kept:>8d} {total_tp:>8d} {total_fp:>8d}")

    # ── Fixed-structure pseudo-positive filter (only for avgpool cosine) ──
    fp_suspect = [r for r in all_results
                  if r["layer"] == "avgpool"
                  and r["drift_mode"] == "cosine"
                  and not r.get("is_fn", 0)
                  and not r["is_tp"]
                  and 0.0013 <= r["area_ratio"] <= 0.0020
                  and r["cos_drift"] < 0.005]
    if fp_suspect:
        suspect_areas = [r["area_ratio"] for r in fp_suspect]
        lines.append(f"\nFixed-structure pseudo-positives detected: {len(fp_suspect)} boxes")
        lines.append(f"  area_ratio range: [{min(suspect_areas):.6f}, {max(suspect_areas):.6f}]")
        lines.append(f"  These are high-conf + low-drift → structural features (camera, home button)")

    otsu_summary: Dict[Tuple[str, str], Dict[str, float]] = {}

    # ── Per-image Otsu adaptive threshold analysis ──
    lines.append(f"\n{'='*75}")
    lines.append(f"Per-Image Otsu Adaptive Threshold Analysis")
    lines.append(f"{'='*75}")
    for mode in DRIFT_MODES:
        for layer in LAYERS:
            layer_mode = [r for r in all_results if r["layer"] == layer and r["drift_mode"] == mode]
            if len(layer_mode) < 2:
                continue
            images_in = sorted(set(r["image"] for r in layer_mode))
            tp_total, fp_total, fn_total = 0, 0, 0
            for img_name in images_in:
                img_rows = [r for r in layer_mode if r["image"] == img_name]
                candidate_rows = [r for r in img_rows if not r.get("is_fn", 0)]
                fn_phase1 = sum(r.get("is_fn", 0) for r in img_rows)
                drifts_img = np.array([r["cos_drift"] for r in candidate_rows])
                labels_img = np.array([1 if r["is_tp"] else 0 for r in candidate_rows])
                n_gt = int(labels_img.sum()) + fn_phase1
                if len(drifts_img) < 2:
                    pred_img = np.zeros(len(drifts_img), dtype=int)
                else:
                    otsu_thr = otsu_threshold(drifts_img, n_bins=min(128, len(drifts_img)))
                    pred_img = (drifts_img >= otsu_thr).astype(int)
                tp_i = ((pred_img == 1) & (labels_img == 1)).sum()
                fp_i = ((pred_img == 1) & (labels_img == 0)).sum()
                fn_i = n_gt - tp_i
                tp_total += tp_i
                fp_total += fp_i
                fn_total += fn_i
            prec_o = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0
            rec_o = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0
            f1_o = 2 * prec_o * rec_o / (prec_o + rec_o + 1e-8)
            n_tp_phase1 = sum(1 for r in layer_mode if r["is_tp"] and not r.get("is_fn", 0))
            n_fp_phase1 = sum(1 for r in layer_mode if (not r["is_tp"]) and not r.get("is_fn", 0))
            tp_lost = n_tp_phase1 - tp_total
            fp_removed = n_fp_phase1 - fp_total
            cost_100 = (tp_lost / fp_removed * 100) if fp_removed > 0 else float('inf')
            otsu_summary[(layer, mode)] = {
                "precision": prec_o,
                "recall": rec_o,
                "f1": f1_o,
                "tp": tp_total,
                "fp": fp_total,
                "fn": fn_total,
                "cost_100": cost_100,
            }
            lines.append(f"  {layer}/{mode}: P={prec_o:.3f} R={rec_o:.3f} F1={f1_o:.3f} TP={tp_total} FP={fp_total} FN={fn_total} Cost100={cost_100:.1f}")

    mode_summary = run_threshold_mode_eval(
        images, gt_dir, info, clf,
        threshold_mode=threshold_mode,
        global_box_threshold=global_box_threshold,
        global_image_threshold=global_image_threshold,
        embedding_backbone=embedding_backbone,
        drift_mode="cosine",
        extract_layer="avgpool",
        reference_boxes_per_proposal=reference_boxes_per_proposal,
        reference_box_percentile=reference_box_percentile,
        reference_image_percentile=reference_image_percentile,
        reference_image_margin=reference_image_margin,
        proposal_min_bc_boxes=proposal_min_bc_boxes,
        proposal_log_eps=proposal_log_eps,
        proposal_bc_threshold=proposal_bc_threshold,
        proposal_skew_threshold=proposal_skew_threshold,
    )
    mode_label = {"normal_calibrated": "Normal-Calibrated",
                  "in_image_reference": "In-Image-Reference",
                  "proposal_mad": "Proposal-MAD"}.get(threshold_mode, threshold_mode)
    lines.append(f"\n{'='*75}")
    lines.append(f"{mode_label} Evaluation")
    lines.append(f"{'='*75}")
    lines.append(f"  mode={threshold_mode} backbone={embedding_backbone} layer=avgpool drift=cosine")
    lines.append(f"  P={mode_summary['precision']:.3f} R={mode_summary['recall']:.3f} F1={mode_summary['f1']:.3f} "
                 f"TP={mode_summary['tp']} FP={mode_summary['fp']} FN={mode_summary['fn']}")

    elapsed = time.time() - t0
    lines.append(f"\nElapsed: {elapsed:.1f}s ({(elapsed/len(images)*1000):.0f}ms/img)")

    report = "\n".join(lines)

    # Print to stdout
    try:
        print(report)
    except UnicodeEncodeError:
        pass

    # Save report
    name_suffix = f"{embedding_backbone}_{threshold_mode}"
    report_path = FROM / "score_out" / f"screen_{defect_type}_{name_suffix}_report.txt"
    os.makedirs(report_path.parent, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nReport: {report_path}")

    # Save CSV
    csv_path = FROM / "score_out" / f"screen_{defect_type}_{name_suffix}_drift.csv"
    keys = ["image", "box_idx", "is_tp", "is_fn", "n_gt", "layer", "drift_mode", "drift_score",
            "cos_drift", "norm_ratio", "area_ratio", "conf"]
    with open(csv_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in all_results:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"CSV: {csv_path}")

    return {
        "report_path": str(report_path),
        "csv_path": str(csv_path),
        "otsu_summary": otsu_summary,
        "avgpool_cosine_otsu_f1": otsu_summary.get(("avgpool", "cosine"), {}).get("f1", 0.0),
        "threshold_mode_summary": mode_summary,
        "threshold_mode_label": mode_label,
        "normal_calibrated_summary": mode_summary if threshold_mode == "normal_calibrated" else None,
        "in_image_reference_summary": mode_summary if threshold_mode == "in_image_reference" else None,
        "proposal_mad_summary": mode_summary if threshold_mode == "proposal_mad" else None,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--defect", default="oil", choices=["oil", "scratch", "stain"])
    parser.add_argument("--max_n", type=int, default=0)
    parser.add_argument("--test_start", type=int, default=40)
    parser.add_argument("--threshold-mode", choices=["normal_calibrated", "in_image_reference"], default="normal_calibrated")
    parser.add_argument("--global-box-threshold", type=float, default=None)
    parser.add_argument("--global-image-threshold", type=float, default=None)
    parser.add_argument("--embedding-backbone", choices=["resnet18", "vit_b16", "dinov2_vits14"], default="resnet18")
    parser.add_argument("--reference-boxes-per-proposal", type=int, default=1)
    parser.add_argument("--reference-box-percentile", type=float, default=95.0)
    parser.add_argument("--reference-image-percentile", type=float, default=100.0)
    parser.add_argument("--reference-image-margin", type=float, default=0.0)
    parser.add_argument("--proposal-min-bc-boxes", type=int, default=8)
    parser.add_argument("--proposal-log-eps", type=float, default=1e-9)
    parser.add_argument("--proposal-bc-threshold", type=float, default=0.555)
    parser.add_argument("--proposal-skew-threshold", type=float, default=0.5)
    args = parser.parse_args()
    main(args.defect, args.max_n, args.test_start,
         threshold_mode=args.threshold_mode,
         global_box_threshold=args.global_box_threshold,
         global_image_threshold=args.global_image_threshold,
         embedding_backbone=args.embedding_backbone,
         reference_boxes_per_proposal=args.reference_boxes_per_proposal,
         reference_box_percentile=args.reference_box_percentile,
         reference_image_percentile=args.reference_image_percentile,
         reference_image_margin=args.reference_image_margin,
         proposal_min_bc_boxes=args.proposal_min_bc_boxes,
         proposal_log_eps=args.proposal_log_eps,
         proposal_bc_threshold=args.proposal_bc_threshold,
         proposal_skew_threshold=args.proposal_skew_threshold)
