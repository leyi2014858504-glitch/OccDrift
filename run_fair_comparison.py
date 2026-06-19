#!/usr/bin/env python3
"""
公平对比实验：
  System A: PatchCore 全流程（图像级 + 热力图→框）
  System B: PatchCore 图像级 + DCLP embedding drift 框级
共享 PatchCore memory bank 做图像级分类，仅框级策略不同。
"""

import sys, os, time, csv, json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import cv2
from sklearn.metrics import roc_auc_score, average_precision_score


class Tee:
    def __init__(self, path):
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout
    def write(self, s):
        self._stdout.write(s)
        self._file.write(s)
        self._file.flush()
    def flush(self):
        self._stdout.flush()
        self._file.flush()

sys.path.insert(0, ".")
sys.path.insert(0, str(Path(__file__).parent / "baselines"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

from baselines.patchcore import (
    PatchCoreFeatureExtractor, build_memory_bank, build_faiss_index,
    anomaly_map_patchcore, anomaly_map_to_boxes, resize_image,
)
from textile_check import read_image_to_srgb, compute_defect_score_from_rgb_srgb
from dclp_proposer_v2 import dclp_proposer, detect_screen_mask
from classifier import ClassifierInference
from verify_pipeline import (
    occlude_median_fill, drift_score, otsu_threshold,
    otsu_threshold_with_variance, spatial_clustering_gate,
    detect_drift_polarity,
)

try:
    from ultralytics import YOLO as YOLO_MODEL
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

FROM = Path(__file__).parent
MAX_SIDE = 1200
DCLP_MAX_BOXES = 15
IOU_THR = 0.5

DEFECT_TYPES = {
    "oil":     {"img_dir": "oil",     "gt_dir": "ground_truth_2", "prefix": "Oil_", "ext": ".jpg"},
    "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_", "ext": ".jpg"},
    "stain":   {"img_dir": "stain",   "gt_dir": "test/ground_truth", "prefix": "Sta_", "ext": ".jpg"},
}


# ──────────────── Utility ────────────────

def gt_mask_to_boxes(mask: np.ndarray, min_area: int = 16) -> List[Tuple]:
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
    inter = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    a1 = (b1[2] - b1[0] + 1) * (b1[3] - b1[1] + 1)
    a2 = (b2[2] - b2[0] + 1) * (b2[3] - b2[1] + 1)
    return inter / (a1 + a2 - inter + 1e-8)


def _greedy_nms(boxes: List[Dict], iou_thr: float) -> List[Dict]:
    """Greedy NMS: keeps highest-score box, suppresses overlapping ones."""
    if len(boxes) <= 1:
        return boxes
    idx_sorted = sorted(
        range(len(boxes)),
        key=lambda i: boxes[i].get("score", boxes[i].get("conf", boxes[i].get("drift_score", 0.0))),
        reverse=True,
    )
    keep = []
    for i in idx_sorted:
        b = boxes[i]
        pt = (b["x1"], b["y1"], b["x2"], b["y2"])
        suppressed = False
        for k in keep:
            kt = (boxes[k]["x1"], boxes[k]["y1"], boxes[k]["x2"], boxes[k]["y2"])
            if box_iou(pt, kt) >= iou_thr:
                suppressed = True
                break
        if not suppressed:
            keep.append(i)
    return [boxes[i] for i in sorted(keep)]


def match_boxes(pred_boxes, gt_boxes, iou_thr=0.5):
    tp_set = set()
    matched_gt = set()
    for pi, pb in enumerate(pred_boxes):
        if isinstance(pb, dict):
            pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
        else:
            pt = pb
        best_iou, best_gi = 0.0, -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(pt, gb)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_iou >= iou_thr:
            tp_set.add(pi)
            matched_gt.add(best_gi)
    fp_set = set(range(len(pred_boxes))) - tp_set
    fn = len(gt_boxes) - len(matched_gt)
    return tp_set, fp_set, fn


def match_boxes_with_scores(pred_boxes, gt_boxes, iou_thr=0.5, score_key="conf"):
    """Returns (tp_set, fp_set, fn, box_scores, box_labels) for AUROC computation."""
    tp_set = set()
    matched_gt = set()
    box_scores = []
    box_labels = []
    for pi, pb in enumerate(pred_boxes):
        if isinstance(pb, dict):
            pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
            conf = float(pb.get(score_key, pb.get("drift_score", pb.get("conf", 0.0))))
        else:
            pt = pb
            conf = 0.0
        best_iou, best_gi = 0.0, -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(pt, gb)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        is_tp = best_iou >= iou_thr
        if is_tp:
            tp_set.add(pi)
            matched_gt.add(best_gi)
        box_scores.append(conf)
        box_labels.append(1 if is_tp else 0)
    fp_set = set(range(len(pred_boxes))) - tp_set
    fn = len(gt_boxes) - len(matched_gt)
    return tp_set, fp_set, fn, box_scores, box_labels


# ──────────────── System A: PatchCore boxes ────────────────

def patchcore_generate_boxes(
    rgb_resized: np.ndarray,
    amap: np.ndarray,
    screen_mask: np.ndarray,
    percentile: float = 97.0,
    max_boxes: int = 15,
    nms_iou: float = 0.3,
) -> List[Dict]:
    boxes = anomaly_map_to_boxes(
        amap, (rgb_resized.shape[0], rgb_resized.shape[1]),
        threshold=0.0, percentile=percentile, max_boxes=max_boxes,
    )
    filtered = []
    for b in boxes:
        cx = (b["x1"] + b["x2"]) // 2
        cy = (b["y1"] + b["y2"]) // 2
        cx = np.clip(cx, 0, screen_mask.shape[1] - 1)
        cy = np.clip(cy, 0, screen_mask.shape[0] - 1)
        if screen_mask[cy, cx] > 0:
            filtered.append(b)

    # NMS: suppress fragmented boxes for the same defect
    if nms_iou > 0 and len(filtered) > 1:
        filtered = _greedy_nms(filtered, nms_iou)

    return filtered


# ──────────────── System B: DCLP + drift boxes ────────────────

def dclp_drift_generate_boxes(
    rgb_resized: np.ndarray,
    extractor: PatchCoreFeatureExtractor,
    classifier: ClassifierInference,
    screen_mask: np.ndarray,
    drift_mode: str = "cosine",
    drift_threshold: float = 0.0,
    otsu_var_ratio_threshold: float = 0.3,
    spatial_cluster_threshold: float = 0.2,
    use_triple_gate: bool = False,
    use_polarity_flip: bool = False,
    n_neg_boxes: int = 0,
    feature_layer: str = "avgpool",
    verbose: bool = False,
) -> Tuple[List[Dict], Dict]:
    _, raw_boxes = dclp_proposer(
        rgb_resized, max_boxes=DCLP_MAX_BOXES, use_screen_mask=True, random_state=42,
    )
    if not raw_boxes:
        return [], {"n_raw": 0, "n_kept": 0, "polarity": 0, "polarity_info": {}}

    feat_base = classifier.extract_feature(rgb_resized, feature_layer)
    H, W = rgb_resized.shape[:2]
    all_drifts = []

    for box in raw_boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        occluded = occlude_median_fill(rgb_resized, x1, y1, x2, y2)
        feat_occ = classifier.extract_feature(occluded, feature_layer)
        dr = drift_score(feat_base, feat_occ, mode=drift_mode)
        box["drift_score"] = dr["drift_score"]
        box["cos_drift"] = dr["cos_drift"]
        all_drifts.append(dr["drift_score"])

    # ── Inject negative (random) boxes for Otsu reference ──
    neg_drifts = np.array([], dtype=np.float64)
    if n_neg_boxes > 0:
        neg_drifts = _sample_random_ref_drifts(
            rgb_resized, classifier, n_samples=n_neg_boxes, drift_mode=drift_mode,
            feature_layer=feature_layer,
        )

    all_drifts = np.array(all_drifts, dtype=np.float64)
    # Combined drift array for Otsu (neg boxes only affect threshold, not output)
    otsu_drifts = np.concatenate([all_drifts, neg_drifts]) if len(neg_drifts) > 0 else all_drifts

    # ── Adaptive polarity detection ──
    polarity = +1
    polarity_info = {"polarity": +1, "reason": "disabled"}
    ref_median = 0.0
    if use_polarity_flip and len(otsu_drifts) >= 3:
        ref_drifts = _sample_random_ref_drifts(rgb_resized, classifier,
                                                 n_samples=5, drift_mode=drift_mode,
                                                 feature_layer=feature_layer)
        if len(ref_drifts) >= 3:
            polarity_info = detect_drift_polarity(otsu_drifts, ref_drifts)
            polarity = polarity_info["polarity"]
            ref_median = float(np.median(ref_drifts))

    # ── Signed drift: polarity flips low-drift boxes to positive excess ──
    if use_polarity_flip:
        if ref_median != 0.0:
            signed_drifts = polarity * (otsu_drifts - ref_median)
        else:
            signed_drifts = polarity * otsu_drifts
    else:
        signed_drifts = otsu_drifts

    if len(signed_drifts) < 2:
        kept = raw_boxes if (len(signed_drifts) > 0 and signed_drifts[0] > drift_threshold) else []
        info = {"n_raw": len(raw_boxes), "n_kept": len(kept), "threshold": drift_threshold,
                "n_neg_boxes": n_neg_boxes, "polarity": polarity, "polarity_info": polarity_info}
        return kept, info

    otsu_thr = otsu_threshold(signed_drifts, n_bins=min(128, len(signed_drifts)))
    # Only keep original candidate boxes (not negative boxes)
    n_candidates = len(all_drifts)
    candidate_signed = signed_drifts[:n_candidates]
    kept = [b for b, sd in zip(raw_boxes, candidate_signed) if sd >= otsu_thr]

    # Rewrite drift_score to signed version (for AUROC / NMS scoring)
    for b, sd in zip(raw_boxes, candidate_signed):
        b["drift_score"] = float(sd)

    info = {
        "n_raw": len(raw_boxes),
        "n_kept": len(kept),
        "otsu_threshold": float(otsu_thr),
        "drift_min": float(candidate_signed.min()) if len(candidate_signed) > 0 else 0.0,
        "drift_max": float(candidate_signed.max()) if len(candidate_signed) > 0 else 0.0,
        "drift_mean": float(candidate_signed.mean()) if len(candidate_signed) > 0 else 0.0,
        "n_neg_boxes": n_neg_boxes,
        "polarity": polarity,
        "polarity_info": polarity_info,
    }

    if use_triple_gate and kept:
        _, var_ratio = otsu_threshold_with_variance(
            signed_drifts, n_bins=min(128, len(signed_drifts))
        )
        info["gate1_var_ratio"] = float(var_ratio)

        if var_ratio < otsu_var_ratio_threshold:
            if verbose:
                print(f"    Gate1 REJECT: var_ratio={var_ratio:.4f} < {otsu_var_ratio_threshold}")
            kept = []
            info["gate1_rejected"] = True
        else:
            g2 = spatial_clustering_gate(kept, H, W,
                                         max_distance_ratio=spatial_cluster_threshold)
            info["gate2_dist_ratio"] = g2["distance_ratio"]
            info["gate2_passed"] = g2["passed"]

            if not g2["passed"]:
                if verbose:
                    print(f"    Gate2 REJECT: dist_ratio={g2['distance_ratio']:.3f}")
                kept = []
                info["gate2_rejected"] = True

        info["n_kept_after_gate"] = len(kept)

    return kept, info


def _sample_random_ref_drifts(
    rgb_resized: np.ndarray,
    classifier: ClassifierInference,
    n_samples: int = 5,
    box_size_ratio: float = 0.12,
    drift_mode: str = "cosine",
    feature_layer: str = "avgpool",
) -> np.ndarray:
    """Sample random boxes in the image and compute their drift values."""
    H, W = rgb_resized.shape[:2]
    bh = int(H * box_size_ratio)
    bw = int(W * box_size_ratio)
    if bh < 10 or bw < 10:
        return np.array([], dtype=np.float64)
    feat_base = classifier.extract_feature(rgb_resized, feature_layer)
    ref_drifts = []
    rng = np.random.default_rng(seed=42)
    for _ in range(n_samples):
        y1 = int(rng.integers(0, max(1, H - bh)))
        x1 = int(rng.integers(0, max(1, W - bw)))
        occluded = occlude_median_fill(rgb_resized, x1, y1, x1 + bw, y1 + bh)
        feat_occ = classifier.extract_feature(occluded, feature_layer)
        dr = drift_score(feat_base, feat_occ, mode=drift_mode)
        ref_drifts.append(dr["drift_score"])
    return np.array(ref_drifts, dtype=np.float64)


# ──────────────── System C: PatchCore boxes + drift/Otsu filter ────────────────

def trimodal_otsu(values, n_bins=256):
    hist, bin_edges = np.histogram(values, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    total = hist.sum()
    if total == 0:
        m = float(np.median(values))
        return m, m
    sum_total = float(np.sum(hist * bin_centers))
    best_var = -1.0
    best_t1, best_t2 = 0.0, 0.0
    for i in range(1, n_bins - 1):
        w0 = float(np.sum(hist[:i]))
        if w0 == 0:
            continue
        s0 = float(np.sum(hist[:i] * bin_centers[:i]))
        mu0 = s0 / w0
        for j in range(i + 1, n_bins):
            w1 = float(np.sum(hist[i:j]))
            if w1 == 0:
                continue
            w2 = float(total - w0 - w1)
            if w2 == 0:
                continue
            s1 = float(np.sum(hist[i:j] * bin_centers[i:j]))
            s2 = sum_total - s0 - s1
            mu1 = s1 / w1
            mu2 = s2 / w2
            mu_all = sum_total / total
            bv = w0*(mu0-mu_all)**2 + w1*(mu1-mu_all)**2 + w2*(mu2-mu_all)**2
            if bv > best_var:
                best_var = bv
                best_t1, best_t2 = bin_centers[i], bin_centers[j]
    return best_t1, best_t2


def patchcore_boxes_with_drift_filter(
    boxes_a: List[Dict],
    rgb_resized: np.ndarray,
    classifier: ClassifierInference,
    drift_mode: str = "cosine",
    use_trimodal: bool = False,
    use_polarity_flip: bool = False,
    n_neg_boxes: int = 0,
    feature_layer: str = "avgpool",
) -> Tuple[List[Dict], List[float], Dict]:
    if not boxes_a:
        return [], [], {"n_input": 0, "n_kept": 0, "n_neg_boxes": n_neg_boxes, "polarity": 0, "polarity_info": {}}
    feat_base = classifier.extract_feature(rgb_resized, feature_layer)
    all_drifts = []
    for box in boxes_a:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        occluded = occlude_median_fill(rgb_resized, x1, y1, x2, y2)
        feat_occ = classifier.extract_feature(occluded, feature_layer)
        dr = drift_score(feat_base, feat_occ, mode=drift_mode)
        box["drift_score"] = dr["drift_score"]
        box["cos_drift"] = dr["cos_drift"]
        all_drifts.append(dr["drift_score"])
    all_drifts = np.array(all_drifts, dtype=np.float64)

    # ── Inject negative (random) boxes for Otsu reference ──
    neg_drifts = np.array([], dtype=np.float64)
    if n_neg_boxes > 0:
        neg_drifts = _sample_random_ref_drifts(
            rgb_resized, classifier, n_samples=n_neg_boxes, drift_mode=drift_mode,
            feature_layer=feature_layer,
        )
    otsu_drifts = np.concatenate([all_drifts, neg_drifts]) if len(neg_drifts) > 0 else all_drifts

    # ── Adaptive polarity detection ──
    polarity = +1
    polarity_info = {"polarity": +1, "reason": "disabled"}
    ref_median = 0.0
    if use_polarity_flip and len(otsu_drifts) >= 3:
        ref_drifts = _sample_random_ref_drifts(rgb_resized, classifier,
                                                 n_samples=5, drift_mode=drift_mode,
                                                 feature_layer=feature_layer)
        if len(ref_drifts) >= 3:
            polarity_info = detect_drift_polarity(otsu_drifts, ref_drifts)
            polarity = polarity_info["polarity"]
            ref_median = float(np.median(ref_drifts))

    # ── Signed drift ──
    if use_polarity_flip:
        if ref_median != 0.0:
            signed_drifts = polarity * (otsu_drifts - ref_median)
        else:
            signed_drifts = polarity * otsu_drifts
    else:
        signed_drifts = otsu_drifts

    n_candidates = len(all_drifts)
    candidate_signed = signed_drifts[:n_candidates]

    if len(signed_drifts) < 2:
        kept = boxes_a
        info = {"n_input": len(boxes_a), "n_kept": len(kept),
                "otsu_threshold": float(signed_drifts[0]) if len(signed_drifts) > 0 else 0.0,
                "n_neg_boxes": n_neg_boxes, "polarity": polarity, "polarity_info": polarity_info}
        return kept, [float(d) for d in candidate_signed], info

    if use_trimodal:
        t1, t2 = trimodal_otsu(signed_drifts, n_bins=min(128, len(signed_drifts)))
        kept = [b for b in boxes_a if b["drift_score"] >= t1]
        info = {
            "n_input": len(boxes_a), "n_kept": len(kept),
            "trimodal_t1": float(t1), "trimodal_t2": float(t2),
            "drift_min": float(candidate_signed.min()) if len(candidate_signed) > 0 else 0.0,
            "drift_max": float(candidate_signed.max()) if len(candidate_signed) > 0 else 0.0,
            "n_neg_boxes": n_neg_boxes, "polarity": polarity, "polarity_info": polarity_info,
        }
    else:
        otsu_thr = otsu_threshold(signed_drifts, n_bins=min(128, len(signed_drifts)))
        kept = [b for b in boxes_a if b["drift_score"] >= otsu_thr]
        info = {
            "n_input": len(boxes_a), "n_kept": len(kept),
            "otsu_threshold": float(otsu_thr),
            "drift_min": float(candidate_signed.min()) if len(candidate_signed) > 0 else 0.0,
            "drift_max": float(candidate_signed.max()) if len(candidate_signed) > 0 else 0.0,
            "n_neg_boxes": n_neg_boxes, "polarity": polarity, "polarity_info": polarity_info,
        }
    # Rewrite drift_score to signed version
    for b, sd in zip(boxes_a, candidate_signed):
        b["drift_score"] = float(sd)
    return kept, [float(d) for d in candidate_signed], info


# ──────────────── System D: YOLO V11N ────────────────

def yolo_generate_boxes(
    img_path: str,
    yolo_model,
    conf_threshold: float = 0.25,
) -> List[Dict]:
    results = yolo_model.predict(img_path, imgsz=640, conf=conf_threshold, iou=0.5, device=0, verbose=False)
    boxes = []
    if len(results) > 0 and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = box.conf[0].item()
            boxes.append({
                "x1": int(x1), "y1": int(y1),
                "x2": int(x2), "y2": int(y2),
                "conf": conf,
            })
    return boxes


# ──────────────── Main comparison ────────────────

def run_comparison(
    defect_type: str = "oil",
    max_images: int = 0,
    test_start: int = 0,
    use_triple_gate: bool = False,
    patchcore_percentile: float = 97.0,
    verbose: bool = False,
    use_trimodal: bool = False,
    drift_mode: str = "l2",
    use_polarity_flip: bool = False,
    n_neg_boxes: int = 0,
    feature_layer: str = "avgpool",
    yolo_weights: str = "",
    yolo_predictions: str = "",
):
    info = DEFECT_TYPES[defect_type]
    img_dir = FROM / info["img_dir"]
    gt_dir = FROM / info["gt_dir"] if info["gt_dir"] else None

    images = sorted(img_dir.glob(f"{info['prefix']}*{info['ext']}"))
    print(f"  Glob: {img_dir} / {info['prefix']}*{info['ext']} → {len(images)} files")
    if test_start:
        images = images[test_start:]
    if max_images and max_images < len(images):
        images = images[:max_images]
    print(f"  After filter: {len(images)} images")

    print(f"\n{'='*75}")
    print(f"Fair Comparison: System A vs System B — {defect_type}")
    print(f"Test images: {len(images)}  (start={test_start})")
    print(f"{'='*75}")

    # ── Build PatchCore memory bank ──
    print("\n[Phase 1] Building PatchCore memory bank...")
    normal_dir = str(FROM / "good")
    cache_path = FROM / "score_out" / "patchcore_memory_bank_good_r0.1_l2.npz"

    if cache_path.exists():
        print(f"  Loading cached: {cache_path}")
        cache = np.load(str(cache_path))
        memory_bank = cache["memory_bank"]
        norm_factor = float(cache["norm_factor"][0])
        extractor = PatchCoreFeatureExtractor()
        index = build_faiss_index(memory_bank)
        print(f"  Loaded: {memory_bank.shape[0]} patches, norm_factor={norm_factor:.4f}")
    else:
        memory_bank, extractor, norm_factor, index = build_memory_bank(normal_dir)
        os.makedirs(cache_path.parent, exist_ok=True)
        np.savez(str(cache_path), memory_bank=memory_bank, norm_factor=np.array([norm_factor]))
        print(f"  Saved: {cache_path}")

    # ── Load classifier for System B ──
    print("\n[Phase 2] Loading classifier for DCLP drift...")
    clf = ClassifierInference.from_pretrained()

    # ── Load YOLO for System D ──
    yolo_model = None
    yolo_cv_preds = None
    use_yolo = bool(yolo_weights) or bool(yolo_predictions)

    if yolo_predictions:
        print(f"\n[Phase 2b] Loading YOLO CV predictions: {yolo_predictions}")
        with open(yolo_predictions) as f:
            yolo_cv_preds = json.load(f)
        print(f"  Loaded {len(yolo_cv_preds)} image predictions")
    elif yolo_weights and HAS_YOLO:
        print(f"\n[Phase 2b] Loading YOLO: {yolo_weights}")
        yolo_model = YOLO_MODEL(yolo_weights)
        print(f"  YOLO loaded OK")

    # ── Collect normal image scores (for image AUROC) ──
    print("\n[Phase 3] Scoring normal images...")
    normal_scores = []
    normal_files = sorted((FROM / "good").glob("*.png"))
    for nf in normal_files:
        rgb = read_image_to_srgb(str(nf))
        rgb_r = resize_image(rgb)
        amap = anomaly_map_patchcore(rgb_r, index, extractor, norm_factor)
        img_score = float(amap.max())
        normal_scores.append(img_score)
    print(f"  Normal images: {len(normal_scores)}, mean score={np.mean(normal_scores):.4f}")

    # ── Evaluate defect images ──
    print(f"\n[Phase 4] Evaluating {defect_type} images...", flush=True)

    results_a = []  # System A: PatchCore boxes
    results_b = []  # System B: DCLP + drift boxes
    results_c = []  # System C: PatchCore boxes + drift/Otsu filter
    results_d = []  # System D: YOLO V11N
    boxes_d = None
    box_scores_a_all = []  # For box-level AUROC
    box_labels_a_all = []
    box_scores_b_all = []
    box_labels_b_all = []
    box_scores_c_all = []
    box_labels_c_all = []
    box_scores_d_all = []
    box_labels_d_all = []

    image_labels = [0] * len(normal_scores)
    image_scores = list(normal_scores)
    image_names = [f.name for f in normal_files]

    t0 = time.time()
    for i, img_path in enumerate(images):
        try:
            rgb = read_image_to_srgb(str(img_path))
            H_orig, W_orig = rgb.shape[:2]
            rgb_r = resize_image(rgb)
            H_r, W_r = rgb_r.shape[:2]
            scale_x = W_r / W_orig
            scale_y = H_r / H_orig

            gt_path = gt_dir / img_path.name.replace(info["ext"], ".png") if gt_dir else None
            gt_mask = cv2.imread(str(gt_path), 0) if (gt_path and gt_path.exists()) else None
            if gt_mask is not None and (H_r != H_orig or W_r != W_orig):
                gt_mask = cv2.resize(gt_mask, (W_r, H_r), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []

            bgr = cv2.cvtColor((np.clip(rgb_r, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            screen_mask = detect_screen_mask(bgr)

            # PatchCore anomaly map
            amap = anomaly_map_patchcore(rgb_r, index, extractor, norm_factor)
            img_score = float(amap.max())
            image_scores.append(img_score)
            image_labels.append(1)
            image_names.append(img_path.name)

            # System A: PatchCore → boxes
            boxes_a = patchcore_generate_boxes(
                rgb_r, amap, screen_mask, percentile=patchcore_percentile,
            )
            tp_a, fp_a, fn_a, scores_a, labels_a = match_boxes_with_scores(
                boxes_a, gt_boxes, IOU_THR, score_key="conf",
            )
            box_scores_a_all.extend(scores_a)
            box_labels_a_all.extend(labels_a)
            results_a.append({
                "image": img_path.name,
                "n_gt": len(gt_boxes),
                "n_pred": len(boxes_a),
                "tp": len(tp_a),
                "fp": len(fp_a),
                "fn": fn_a,
                "img_score": img_score,
                "boxes": [b for b in boxes_a],
                "box_scores": scores_a,
                "box_labels": labels_a,
            })

            # System B: DCLP + drift → boxes
            boxes_b, info_b = dclp_drift_generate_boxes(
                rgb_r, extractor, clf, screen_mask,
                drift_mode=drift_mode,
                use_triple_gate=use_triple_gate,
                use_polarity_flip=use_polarity_flip,
                n_neg_boxes=n_neg_boxes,
                feature_layer=feature_layer,
                otsu_var_ratio_threshold=0.3,
                spatial_cluster_threshold=0.2,
                verbose=verbose,
            )
            tp_b, fp_b, fn_b, scores_b, labels_b = match_boxes_with_scores(
                boxes_b, gt_boxes, IOU_THR, score_key="drift_score",
            )
            box_scores_b_all.extend(scores_b)
            box_labels_b_all.extend(labels_b)
            results_b.append({
                "image": img_path.name,
                "n_gt": len(gt_boxes),
                "n_pred": len(boxes_b),
                "tp": len(tp_b),
                "fp": len(fp_b),
                "fn": fn_b,
                "info": info_b,
                "boxes": [b for b in boxes_b],
                "box_scores": scores_b,
                "box_labels": labels_b,
            })

            # System C: PatchCore boxes + drift/Otsu filter
            boxes_c, drift_scores_c, info_c = patchcore_boxes_with_drift_filter(
                boxes_a, rgb_r, clf, drift_mode=drift_mode,
                use_trimodal=use_trimodal, use_polarity_flip=use_polarity_flip,
                n_neg_boxes=n_neg_boxes,
                feature_layer=feature_layer,
            )
            tp_c, fp_c, fn_c, scores_c, labels_c = match_boxes_with_scores(
                boxes_c, gt_boxes, IOU_THR, score_key="drift_score",
            )
            box_scores_c_all.extend(scores_c)
            box_labels_c_all.extend(labels_c)
            results_c.append({
                "image": img_path.name,
                "n_gt": len(gt_boxes),
                "n_pred": len(boxes_c),
                "tp": len(tp_c),
                "fp": len(fp_c),
                "fn": fn_c,
                "info": info_c,
                "boxes": [b for b in boxes_c],
                "box_scores": scores_c,
                "box_labels": labels_c,
            })

            # System D: YOLO V11N
            if use_yolo:
                if yolo_cv_preds is not None and img_path.name in yolo_cv_preds:
                    boxes_d_raw = yolo_cv_preds[img_path.name]
                    boxes_d = []
                    for b in boxes_d_raw:
                        boxes_d.append({
                            "x1": int(b["x1"] * scale_x),
                            "y1": int(b["y1"] * scale_y),
                            "x2": int(b["x2"] * scale_x),
                            "y2": int(b["y2"] * scale_y),
                            "conf": b["conf"],
                        })
                elif yolo_model is not None:
                    boxes_d_raw = yolo_generate_boxes(str(img_path), yolo_model)
                    boxes_d = []
                    for b in boxes_d_raw:
                        boxes_d.append({
                            "x1": int(b["x1"] * scale_x),
                            "y1": int(b["y1"] * scale_y),
                            "x2": int(b["x2"] * scale_x),
                            "y2": int(b["y2"] * scale_y),
                            "conf": b["conf"],
                        })
                else:
                    boxes_d = []
                tp_d, fp_d, fn_d, scores_d, labels_d = match_boxes_with_scores(
                    boxes_d, gt_boxes, IOU_THR, score_key="conf",
                )
                box_scores_d_all.extend(scores_d)
                box_labels_d_all.extend(labels_d)
                results_d.append({
                    "image": img_path.name,
                    "n_gt": len(gt_boxes),
                    "n_pred": len(boxes_d),
                    "tp": len(tp_d),
                    "fp": len(fp_d),
                    "fn": fn_d,
                    "boxes": [b for b in boxes_d],
                    "box_scores": scores_d,
                    "box_labels": labels_d,
                })

            yolo_info = f" D:{len(boxes_d)}boxes" if (use_yolo and boxes_d is not None) else ""
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(images)}] A:{len(boxes_a)}boxes B:{len(boxes_b)}boxes C:{len(boxes_c)}boxes{yolo_info} "
                  f"gt={len(gt_boxes)} {elapsed:.0f}s", flush=True)

        except Exception as e:
            import traceback
            print(f"  [{i+1}/{len(images)}] ERROR: {e}", flush=True)
            traceback.print_exc()
            continue

    elapsed = time.time() - t0

    # ──────────────── Compute metrics ────────────────

    # Image-level AUROC
    if len(set(image_labels)) >= 2:
        img_auroc = roc_auc_score(image_labels, image_scores)
    else:
        img_auroc = 0.0

    # Box-level metrics
    def aggregate_box_metrics(results):
        tp = sum(r["tp"] for r in results)
        fp = sum(r["fp"] for r in results)
        fn = sum(r["fn"] for r in results)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        cost100 = (fn / fp * 100) if fp > 0 else float("inf")
        return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "cost100": cost100}

    m_a = aggregate_box_metrics(results_a)
    m_b = aggregate_box_metrics(results_b)
    m_c = aggregate_box_metrics(results_c)
    m_d = aggregate_box_metrics(results_d) if results_d else {"tp": 0, "fp": 0, "fn": 0, "precision": 0, "recall": 0, "f1": 0, "cost100": 0}

    # Box-level AUROC (per-image average ± std)
    def compute_per_image_auroc(results, score_key="drift_score"):
        aurocs = []
        for r in results:
            n_pred = r["n_pred"]
            if n_pred < 2:
                continue
            labels = r.get("box_labels", [])
            scores = r.get("box_scores", [])
            if len(labels) != len(scores) or len(labels) < 2:
                continue
            if len(set(labels)) < 2:
                continue
            try:
                aurocs.append(roc_auc_score(labels, scores))
            except:
                pass
        if not aurocs:
            return 0.0, 0.0, 0
        return float(np.mean(aurocs)), float(np.std(aurocs)), len(aurocs)

    box_auroc_a, box_auroc_std_a, box_auroc_n_a = compute_per_image_auroc(results_a, "conf")
    box_auroc_b, box_auroc_std_b, box_auroc_n_b = compute_per_image_auroc(results_b, "drift_score")
    box_auroc_c, box_auroc_std_c, box_auroc_n_c = compute_per_image_auroc(results_c, "drift_score")
    box_auroc_d, box_auroc_std_d, box_auroc_n_d = compute_per_image_auroc(results_d, "conf") if results_d else (0.0, 0.0, 0)

    # mAP@50: per-image Average Precision at IoU=0.5
    def compute_mAP(results):
        aps = []
        for r in results:
            labels = r.get("box_labels", [])
            scores = r.get("box_scores", [])
            if len(labels) != len(scores) or len(labels) == 0:
                aps.append(0.0)
                continue
            if len(set(labels)) < 2:
                aps.append(1.0 if all(v == 1 for v in labels) else 0.0)
                continue
            try:
                aps.append(average_precision_score(labels, scores))
            except:
                aps.append(0.0)
        return np.mean(aps) if aps else 0.0

    mAP50_a = compute_mAP(results_a)
    mAP50_b = compute_mAP(results_b)
    mAP50_c = compute_mAP(results_c)
    mAP50_d = compute_mAP(results_d) if results_d else 0.0

    # Per-defect-type detail
    oil_a = [r for r in results_a if "Oil_" in r["image"]]
    oil_b = [r for r in results_b if "Oil_" in r["image"]]
    scr_a = [r for r in results_a if "Scr_" in r["image"]]
    scr_b = [r for r in results_b if "Scr_" in r["image"]]

    # ──────────────── Report ────────────────

    lines = []
    lines.append(f"\n{'='*75}")
    lines.append(f"FAIR COMPARISON: System A/B/C{'/D' if use_yolo else ''} — {defect_type}")
    lines.append(f"{'='*75}")
    lines.append(f"  Test images: {len(images)}")
    lines.append(f"  Normal images (for AUROC): {len(normal_scores)}")
    lines.append(f"  IoU threshold: {IOU_THR}")
    lines.append(f"  PatchCore percentile: {patchcore_percentile}")
    lines.append(f"  Triple-gate: {'ON' if use_triple_gate else 'OFF'}")
    lines.append(f"  Polarity flip: {'ON' if use_polarity_flip else 'OFF'}")
    lines.append(f"  Neg boxes (ablation): {n_neg_boxes}")
    lines.append(f"  Feature layer: {feature_layer}")
    lines.append(f"  Elapsed: {elapsed:.1f}s ({elapsed/len(images)*1000:.0f}ms/img)")
    lines.append("")

    lines.append(f"{'─'*75}")
    lines.append(f"  IMAGE-LEVEL (shared PatchCore)")
    lines.append(f"{'─'*75}")
    lines.append(f"  Image AUROC: {img_auroc:.4f}")
    lines.append("")

    lines.append(f"{'─'*75}")
    lines.append(f"  BOX-LEVEL COMPARISON @ IoU={IOU_THR} (F1@IoU={IOU_THR}, mAP@{int(IOU_THR*100)})")
    lines.append(f"{'─'*75}")
    lines.append(f"  {'System':<25} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>7} {'Recall':>7} {'F1':>7} {'mAP@50':>7} {'Cost100':>8}")
    lines.append(f"  {'-'*78}")
    lines.append(f"  {'A: PatchCore heatmap':<25} {m_a['tp']:>5d} {m_a['fp']:>5d} {m_a['fn']:>5d} "
                 f"{m_a['precision']:>7.3f} {m_a['recall']:>7.3f} {m_a['f1']:>7.3f} {mAP50_a:>7.4f} {m_a['cost100']:>8.1f}")
    lines.append(f"  {'B: DCLP + drift':<25} {m_b['tp']:>5d} {m_b['fp']:>5d} {m_b['fn']:>5d} "
                 f"{m_b['precision']:>7.3f} {m_b['recall']:>7.3f} {m_b['f1']:>7.3f} {mAP50_b:>7.4f} {m_b['cost100']:>8.1f}")
    lines.append(f"  {'C: PatchCore + drift/Otsu':<25} {m_c['tp']:>5d} {m_c['fp']:>5d} {m_c['fn']:>5d} "
                 f"{m_c['precision']:>7.3f} {m_c['recall']:>7.3f} {m_c['f1']:>7.3f} {mAP50_c:>7.4f} {m_c['cost100']:>8.1f}")
    if use_yolo:
        lines.append(f"  {'D: YOLO V11N':<25} {m_d['tp']:>5d} {m_d['fp']:>5d} {m_d['fn']:>5d} "
                     f"{m_d['precision']:>7.3f} {m_d['recall']:>7.3f} {m_d['f1']:>7.3f} {mAP50_d:>7.4f} {m_d['cost100']:>8.1f}")
    lines.append("")

    lines.append(f"{'─'*75}")
    lines.append(f"  BOX-LEVEL AUROC @ IoU={IOU_THR}  (per-image mean ± std)")
    lines.append(f"{'─'*75}")
    lines.append(f"  A: PatchCore heatmap         Box AUROC = {box_auroc_a:.4f} ± {box_auroc_std_a:.4f}  (n={box_auroc_n_a})")
    lines.append(f"  B: DCLP + drift              Box AUROC = {box_auroc_b:.4f} ± {box_auroc_std_b:.4f}  (n={box_auroc_n_b})")
    lines.append(f"  C: PatchCore + drift/Otsu    Box AUROC = {box_auroc_c:.4f} ± {box_auroc_std_c:.4f}  (n={box_auroc_n_c})")
    if use_yolo:
        lines.append(f"  D: YOLO V11N                 Box AUROC = {box_auroc_d:.4f} ± {box_auroc_std_d:.4f}  (n={box_auroc_n_d})")
    lines.append("")

    # Per-image detail
    lines.append(f"  Per-image detail (top 15 by |F1_A - F1_C|):")
    header_d = f"{'D_tp':>4} {'D_fp':>4} {'D_fn':>4}" if use_yolo else ""
    lines.append(f"  {'Image':<20} {'GT':>3} {'A_tp':>4} {'A_fp':>4} {'A_fn':>4} "
                 f"{'B_tp':>4} {'B_fp':>4} {'B_fn':>4} "
                 f"{'C_tp':>4} {'C_fp':>4} {'C_fn':>4} {header_d}")
    lines.append(f"  {'-'*85}")
    diffs = []
    for idx_d, (ra, rb, rc) in enumerate(zip(results_a, results_b, results_c)):
        f1_a = ra["tp"] / (ra["tp"] + 0.5 * (ra["fp"] + ra["fn"]) + 1e-8)
        f1_b = rb["tp"] / (rb["tp"] + 0.5 * (rb["fp"] + rb["fn"]) + 1e-8)
        f1_c = rc["tp"] / (rc["tp"] + 0.5 * (rc["fp"] + rc["fn"]) + 1e-8)
        rd = results_d[idx_d] if (use_yolo and idx_d < len(results_d)) else {"tp": 0, "fp": 0, "fn": 0}
        diffs.append((abs(f1_a - f1_c), ra, rb, rc, rd, f1_c - f1_a))
    diffs.sort(key=lambda x: x[0], reverse=True)
    for _, ra, rb, rc, rd, delta in diffs[:15]:
        line = (f"  {ra['image']:<20} {ra['n_gt']:>3d} "
                f"{ra['tp']:>4d} {ra['fp']:>4d} {ra['fn']:>4d} "
                f"{rb['tp']:>4d} {rb['fp']:>4d} {rb['fn']:>4d} "
                f"{rc['tp']:>4d} {rc['fp']:>4d} {rc['fn']:>4d} "
                f"{delta:>+6.3f}")
        if use_yolo:
            line += f"  {rd['tp']:>3d} {rd['fp']:>3d} {rd['fn']:>3d}"
        lines.append(line)
    lines.append("")

    # Triple-gate stats (System B)
    if use_triple_gate:
        g1_rej = sum(1 for r in results_b if r.get("info", {}).get("gate1_rejected"))
        g2_rej = sum(1 for r in results_b if r.get("info", {}).get("gate2_rejected"))
        lines.append(f"  Triple-gate stats (System B):")
        lines.append(f"    Gate1 (OtsuVar) rejected: {g1_rej}/{len(results_b)}")
        lines.append(f"    Gate2 (Spatial) rejected: {g2_rej}/{len(results_b)}")

    report = "\n".join(lines)
    print(report)

    suffix = f"_{drift_mode}_neg{n_neg_boxes}_{feature_layer}"
    report_path = FROM / "score_out" / f"comparison_{defect_type}_pg{patchcore_percentile}{suffix}.txt"
    os.makedirs(report_path.parent, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nReport saved: {report_path}")

    # Save CSV
    csv_path = FROM / "score_out" / f"comparison_{defect_type}_pg{patchcore_percentile}{suffix}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["image", "n_gt",
                  "A_n_pred", "A_tp", "A_fp", "A_fn",
                  "B_n_pred", "B_tp", "B_fp", "B_fn",
                  "C_n_pred", "C_tp", "C_fp", "C_fn"]
        if use_yolo:
            header += ["D_n_pred", "D_tp", "D_fp", "D_fn"]
        writer.writerow(header)
        for idx_d, (ra, rb, rc) in enumerate(zip(results_a, results_b, results_c)):
            row = [
                ra["image"], ra["n_gt"],
                ra["n_pred"], ra["tp"], ra["fp"], ra["fn"],
                rb["n_pred"], rb["tp"], rb["fp"], rb["fn"],
                rc["n_pred"], rc["tp"], rc["fp"], rc["fn"],
            ]
            if use_yolo and idx_d < len(results_d):
                rd = results_d[idx_d]
                row += [rd["n_pred"], rd["tp"], rd["fp"], rd["fn"]]
            writer.writerow(row)
    print(f"CSV saved: {csv_path}")

    return {
        "defect_type": defect_type,
        "img_auroc": img_auroc,
        "box_auroc_a": box_auroc_a,
        "box_auroc_b": box_auroc_b,
        "box_auroc_c": box_auroc_c,
        "box_auroc_d": box_auroc_d if use_yolo else 0.0,
        "system_a": m_a,
        "system_b": m_b,
        "system_c": m_c,
        "system_d": m_d if use_yolo else None,
    }


if __name__ == "__main__":
    import argparse, traceback
    parser = argparse.ArgumentParser(description="Fair comparison: PatchCore vs DCLP+drift")
    parser.add_argument("--defect", default="oil", choices=["oil", "scratch", "stain"])
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--test-start", type=int, default=0,
                        help="Skip first N images. Set to 0 for YOLO CV alignment (CV covers all images).")
    parser.add_argument("--use-triple-gate", action="store_true", default=False)
    parser.add_argument("--patchcore-percentile", type=float, default=97.0)
    parser.add_argument("--verbose", action="store_true", default=False)
    parser.add_argument("--use-trimodal", action="store_true", default=False,
                        help="Use trimodal Otsu low threshold for System C")
    parser.add_argument("--drift-mode", default="l2", choices=["cosine", "cosine_weighted", "cosine_log", "l2"],
                        help="Drift metric mode (default: l2)")
    parser.add_argument("--use-polarity-flip", action="store_true", default=False,
                        help="Enable adaptive polarity detection for drift direction")
    parser.add_argument("--neg-boxes", type=int, default=0,
                        help="Number of random negative boxes to inject for Otsu reference (ablation)")
    parser.add_argument("--feature-layer", default="avgpool",
                        choices=["layer1", "layer2", "layer3", "layer4", "avgpool"],
                        help="Feature layer for drift computation (default: avgpool)")
    parser.add_argument("--yolo-weights", type=str, default="",
                        help="YOLO weights path for direct inference (single model)")
    parser.add_argument("--yolo-predictions", type=str, default="",
                        help="YOLO 5-fold CV predictions JSON (from yolo_5fold_cv.py)")
    args = parser.parse_args()

    try:
        run_comparison(
            defect_type=args.defect,
            max_images=args.max_images,
            test_start=args.test_start,
            use_triple_gate=args.use_triple_gate,
            patchcore_percentile=args.patchcore_percentile,
            verbose=args.verbose,
            use_trimodal=args.use_trimodal,
            drift_mode=args.drift_mode,
            use_polarity_flip=args.use_polarity_flip,
            n_neg_boxes=args.neg_boxes,
            feature_layer=args.feature_layer,
            yolo_weights=args.yolo_weights,
            yolo_predictions=args.yolo_predictions,
        )
    except Exception as e:
        traceback.print_exc()
        sys.exit(1)
