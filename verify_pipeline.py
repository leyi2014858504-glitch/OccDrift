#!/usr/bin/env python3
"""
Box Verification Pipeline — 分类器驱动的框清洗

核心思路：
  传统 CV 方法 (score map) 产生候选框 → 逐框遮挡 → CNN 分类器重新分类
  → 置信度显著下降的框 = 真缺陷 (保留)
  → 置信度不变的框 = 伪检 (剔除)

这实现了「分类 → 检测」的跨任务弱监督，不需要框标注数据。

Requirements: torch, opencv-python, numpy
"""

import os
import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import cv2

from classifier import ClassifierInference

# -----------------------
# 遮挡策略
# -----------------------
def occlude_median_fill(rgb_srgb: np.ndarray,
                        x1: int, y1: int, x2: int, y2: int,
                        border_pad: int = 3) -> np.ndarray:
    """
    用框边界外侧区域的中位数填充框内。

    思路：取框外围一圈像素的 per-channel 中位数，
    填充到框内。比均值更鲁棒（抗边界高光/阴影干扰）。
    """
    H, W = rgb_srgb.shape[:2]
    x1c = max(0, x1)
    y1c = max(0, y1)
    x2c = min(W - 1, x2)
    y2c = min(H - 1, y2)

    out = rgb_srgb.copy()

    # 收集边界外围像素
    xa = max(0, x1c - border_pad)
    xb = min(W, x2c + 1 + border_pad)
    ya = max(0, y1c - border_pad)
    yb = min(H, y2c + 1 + border_pad)

    # 取环形区域：整个外接矩，再排除内框
    ring_mask = np.zeros((H, W), dtype=bool)
    ring_mask[ya:yb, xa:xb] = True
    ring_mask[y1c:y2c + 1, x1c:x2c + 1] = False

    ring_pixels = out[ring_mask]
    if len(ring_pixels) == 0:
        # fallback: 全局中位数
        fill_color = np.median(out.reshape(-1, 3), axis=0)
    else:
        fill_color = np.median(ring_pixels, axis=0)

    out[y1c:y2c + 1, x1c:x2c + 1, :] = fill_color[None, None, :].astype(np.float32)
    return out


def occlude_gradient_masked(rgb_srgb: np.ndarray,
                            x1: int, y1: int, x2: int, y2: int,
                            border_pad: int = 3,
                            grad_thresh: float = 0.02,
                            dilate_ksize: int = 5,
                            dilate_iter: int = 1) -> np.ndarray:
    H, W = rgb_srgb.shape[:2]
    x1c = max(0, x1)
    y1c = max(0, y1)
    x2c = min(W - 1, x2)
    y2c = min(H - 1, y2)

    out = rgb_srgb.copy()

    gray = cv2.cvtColor((np.clip(rgb_srgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    grad_x = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    grad_y = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2) / 255.0

    box_grad = grad_mag[y1c:y2c + 1, x1c:x2c + 1]
    high_grad = (box_grad > grad_thresh).astype(np.uint8)
    if dilate_iter > 0 and high_grad.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_ksize, dilate_ksize))
        high_grad = cv2.dilate(high_grad, kernel, iterations=dilate_iter)

    if not high_grad.any():
        return occlude_median_fill(rgb_srgb, x1, y1, x2, y2, border_pad=border_pad)

    xa = max(0, x1c - border_pad)
    xb = min(W, x2c + 1 + border_pad)
    ya = max(0, y1c - border_pad)
    yb = min(H, y2c + 1 + border_pad)

    ring_mask = np.zeros((H, W), dtype=bool)
    ring_mask[ya:yb, xa:xb] = True
    ring_mask[y1c:y2c + 1, x1c:x2c + 1] = False

    ring_pixels = out[ring_mask]
    if len(ring_pixels) == 0:
        fill_color = np.median(out.reshape(-1, 3), axis=0)
    else:
        fill_color = np.median(ring_pixels, axis=0)

    fill_mask = high_grad.astype(bool)
    box_region = out[y1c:y2c + 1, x1c:x2c + 1]
    box_region[fill_mask] = fill_color[None, None, :].astype(np.float32)

    return out


def occlude_blur(rgb_srgb: np.ndarray,
                 x1: int, y1: int, x2: int, y2: int,
                 blur_ksize: int = 31) -> np.ndarray:
    """
    对框内做强高斯模糊，保持纹理一致性。
    """
    H, W = rgb_srgb.shape[:2]
    x1c = max(0, x1)
    y1c = max(0, y1)
    x2c = min(W - 1, x2)
    y2c = min(H - 1, y2)

    out = rgb_srgb.copy()
    patch = out[y1c:y2c + 1, x1c:x2c + 1, :]
    ph, pw = patch.shape[:2]
    k = min(blur_ksize, (min(ph, pw) // 2) * 2 + 1)
    k = max(3, k)
    blurred = cv2.GaussianBlur(patch, (k, k), 0)
    out[y1c:y2c + 1, x1c:x2c + 1, :] = blurred
    return out


OCCLUDE_FN_MAP = {
    "median": occlude_median_fill,
    "blur": occlude_blur,
    "gradient_masked": occlude_gradient_masked,
}


def otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    hist, bin_edges = np.histogram(values, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    total = hist.sum()
    if total == 0:
        return float(np.median(values))
    sum_total = np.sum(hist * bin_centers)
    sum_bg = 0.0
    weight_bg = 0
    max_variance = 0.0
    best_thr = float(np.median(values))
    for i in range(n_bins):
        weight_bg += hist[i]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += hist[i] * bin_centers[i]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            best_thr = bin_centers[i]
    return best_thr


def otsu_threshold_with_variance(values: np.ndarray, n_bins: int = 256) -> Tuple[float, float]:
    hist, bin_edges = np.histogram(values, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    total = hist.sum()
    if total == 0:
        return float(np.median(values)), 0.0
    total_var = float(np.var(values))
    if total_var < 1e-12:
        return float(np.median(values)), 0.0
    sum_total = np.sum(hist * bin_centers)
    sum_bg = 0.0
    weight_bg = 0
    max_variance = 0.0
    best_thr = float(np.median(values))
    for i in range(n_bins):
        weight_bg += hist[i]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += hist[i] * bin_centers[i]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            best_thr = bin_centers[i]
    sigma_b_sq = max_variance / (total * total)
    return best_thr, sigma_b_sq / total_var


def spatial_clustering_gate(
    boxes: List[Dict],
    H: int,
    W: int,
    *,
    max_distance_ratio: float = 0.2,
) -> Dict:
    if len(boxes) < 2:
        return {
            "passed": True,
            "n_boxes": len(boxes),
            "mean_centre_distance": 0.0,
            "distance_ratio": 0.0,
            "threshold_ratio": max_distance_ratio,
            "reason": "too_few_boxes",
        }
    centres = np.array([
        [(b["x1"] + b["x2"]) / 2.0, (b["y1"] + b["y2"]) / 2.0]
        for b in boxes
    ], dtype=np.float64)
    n = len(centres)
    all_dists = []
    for i in range(n):
        ci = centres[i]
        for j in range(i + 1, n):
            cj = centres[j]
            d = np.sqrt((ci[0] - cj[0]) ** 2 + (ci[1] - cj[1]) ** 2)
            all_dists.append(d)
    mean_dist = float(np.mean(all_dists)) if all_dists else 0.0
    diag = np.sqrt(H ** 2 + W ** 2)
    ratio = mean_dist / diag if diag > 0 else 0.0
    passed = ratio <= max_distance_ratio
    return {
        "passed": passed,
        "n_boxes": n,
        "mean_centre_distance": mean_dist,
        "img_diagonal": diag,
        "distance_ratio": ratio,
        "threshold_ratio": max_distance_ratio,
        "reason": "clustered" if passed else "scattered",
    }


def max_gap_threshold(scores: np.ndarray, min_boxes: int = 2) -> float:
    """Find the largest gap in sorted drift scores as the TP/FP split point.

    For a set of candidate boxes within one image, sort their drift scores
    in descending order and find the position where the gap between adjacent
    scores is maximized.  The threshold is set at the midpoint of that gap.

    This is a per-image unsupervised threshold: it assumes TP boxes have
    higher drift than FP boxes, and the natural gap between the two groups
    reveals the boundary.

    Args:
        scores: 1-D array of drift scores (cos_drift) for one image.
        min_boxes: minimum number of boxes required; if fewer, return `inf`
            so that singleton images do not produce forced true positives.

    Returns:
        Threshold value.  Boxes with score >= threshold are predicted TP.
    """
    if len(scores) < min_boxes:
        return float("inf") if len(scores) > 0 else 0.0

    sorted_s = np.sort(scores)[::-1]
    gaps = np.diff(sorted_s)
    if len(gaps) == 0:
        return float(sorted_s[0]) if len(sorted_s) > 0 else 0.0

    gap_idx = int(np.argmax(-gaps))  # gaps are negative (descending sort); -gaps finds largest |gap|
    thr = float((sorted_s[gap_idx] + sorted_s[gap_idx + 1]) / 2.0)
    return thr


def analyze_score_distribution(scores: np.ndarray) -> Dict[str, Optional[float]]:
    """Estimate simple shape statistics for per-image drift scores.

    We use a lightweight moment-based prior instead of any labeled calibration:
    - singleton / tiny samples are treated as insufficient evidence;
    - near-constant scores are treated as unimodal background noise;
    - otherwise compute skewness, excess kurtosis and the bimodality coefficient.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = int(scores.size)
    out: Dict[str, Optional[float]] = {
        "n_boxes": n,
        "mean": None,
        "std": None,
        "min": None,
        "max": None,
        "skewness": None,
        "excess_kurtosis": None,
        "bimodality_coefficient": None,
        "valid": False,
    }
    if n == 0:
        return out

    mean = float(np.mean(scores))
    std = float(np.std(scores))
    out.update({
        "mean": mean,
        "std": std,
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
    })

    if n < 4 or std < 1e-12:
        return out

    centered = scores - mean
    m2 = float(np.mean(centered ** 2))
    if m2 < 1e-12:
        return out
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    skewness = m3 / ((m2 ** 1.5) + 1e-12)
    excess_kurtosis = m4 / ((m2 ** 2) + 1e-12) - 3.0
    denom = excess_kurtosis + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))
    bc = None if denom <= 1e-12 else float((skewness ** 2 + 1.0) / denom)

    out.update({
        "skewness": float(skewness),
        "excess_kurtosis": float(excess_kurtosis),
        "bimodality_coefficient": bc,
        "valid": bc is not None,
    })
    return out


def should_accept_distribution(
    scores: np.ndarray,
    *,
    min_boxes: int = 2,
    bc_threshold: float = 0.555,
    skew_threshold: float = 0.5,
) -> Dict[str, Optional[float]]:
    """Gate adaptive thresholding with a simple unsupervised shape prior.

    Accept if the drift distribution has enough evidence and is either:
    - sufficiently bimodal by BC, or
    - strongly right-skewed (defect boxes as high-drift tail).
    """
    stats = analyze_score_distribution(scores)
    n_boxes = int(stats["n_boxes"] or 0)
    bc = stats.get("bimodality_coefficient")
    skewness = stats.get("skewness")

    accepted = True
    reason = "accepted"
    if n_boxes < min_boxes:
        accepted = False
        reason = "insufficient_boxes"
    elif not stats.get("valid", False):
        accepted = False
        reason = "degenerate_distribution"
    else:
        bc_pass = bc is not None and bc >= bc_threshold
        skew_pass = skewness is not None and skewness >= skew_threshold
        if not (bc_pass or skew_pass):
            accepted = False
            reason = "unimodal_background"

    stats.update({
        "accepted": accepted,
        "reason": reason,
        "bc_threshold": bc_threshold,
        "skew_threshold": skew_threshold,
        "min_boxes_required": min_boxes,
    })
    return stats


def _expand_box(x1: int, y1: int, x2: int, y2: int,
                H: int, W: int, pad: int = 0) -> Tuple[int, int, int, int]:
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(W - 1, x2 + pad),
        min(H - 1, y2 + pad),
    )


def sample_in_image_reference_boxes(
    proposal_boxes: List[Dict],
    H: int,
    W: int,
    *,
    roi_mask01: Optional[np.ndarray] = None,
    boxes_per_proposal: int = 1,
    exclusion_pad: int = 2,
    random_seed: int = 42,
    max_attempts_per_box: int = 50,
) -> List[Dict]:
    """Sample size-matched reference boxes from non-proposal regions in the ROI."""
    if not proposal_boxes:
        return []

    rng = random.Random(random_seed)
    roi_mask = np.ones((H, W), dtype=np.uint8) if roi_mask01 is None else (roi_mask01 > 0).astype(np.uint8)
    forbidden = np.zeros((H, W), dtype=np.uint8)

    for box in proposal_boxes:
        x1, y1, x2, y2 = _expand_box(
            int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"]),
            H, W, pad=exclusion_pad,
        )
        forbidden[y1:y2 + 1, x1:x2 + 1] = 1

    refs: List[Dict] = []
    for pi, box in enumerate(proposal_boxes):
        bw = int(box["x2"] - box["x1"] + 1)
        bh = int(box["y2"] - box["y1"] + 1)
        if bw <= 0 or bh <= 0 or bw > W or bh > H:
            continue

        for ref_idx in range(boxes_per_proposal):
            found = False
            for _ in range(max_attempts_per_box):
                x1 = rng.randint(0, W - bw)
                y1 = rng.randint(0, H - bh)
                x2 = x1 + bw - 1
                y2 = y1 + bh - 1

                if roi_mask[y1:y2 + 1, x1:x2 + 1].mean() < 0.99:
                    continue
                if forbidden[y1:y2 + 1, x1:x2 + 1].any():
                    continue

                refs.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "source_box_idx": pi,
                    "reference_idx": ref_idx,
                })
                x1e, y1e, x2e, y2e = _expand_box(x1, y1, x2, y2, H, W, pad=exclusion_pad)
                forbidden[y1e:y2e + 1, x1e:x2e + 1] = 1
                found = True
                break

            if not found:
                continue

    return refs


def compute_reference_drifts(
    rgb_srgb: np.ndarray,
    reference_boxes: List[Dict],
    classifier: ClassifierInference,
    *,
    occlude_fn,
    feat_base: np.ndarray,
    drift_mode: str,
    extract_layer: str,
) -> List[Dict]:
    ref_entries: List[Dict] = []
    for ref_box in reference_boxes:
        x1, y1, x2, y2 = ref_box["x1"], ref_box["y1"], ref_box["x2"], ref_box["y2"]
        occluded = occlude_fn(rgb_srgb, x1, y1, x2, y2)
        feat_occ = classifier.extract_feature(occluded, layer=extract_layer)
        drift = drift_score(feat_base, feat_occ, mode=drift_mode)
        ref_entries.append({
            **ref_box,
            "cos_drift": drift["cos_drift"],
            "drift_score": drift["drift_score"],
            "norm_ratio": drift["norm_ratio"],
        })
    return ref_entries


def adaptive_proposal_threshold(
    proposal_drifts: np.ndarray,
    *,
    min_bc_boxes: int = 8,
    eps: float = 1e-9,
    bc_threshold: float = 0.555,
    skew_threshold: float = 0.5,
) -> Dict[str, Optional[float]]:
    """Split FP/TP proposals without k-like tuning.

    Strategy:
      - n == 0: reject all
      - n == 1: keep the only box with a tiny margin
      - 2 <= n < min_bc_boxes: log-domain max-gap fallback
      - n >= min_bc_boxes:
          * if proposal distribution looks unimodal -> reject all
          * else find the valley to the right of the main peak in log domain
    """
    proposal_drifts = np.asarray(proposal_drifts, dtype=np.float64).reshape(-1)
    n = int(proposal_drifts.size)
    if n == 0:
        return {
            "box_threshold": float("inf"),
            "threshold_source": "no_proposals",
            "proposal_count": 0,
            "decision": "no_proposal",
            "distribution_stats": None,
        }

    if n == 1:
        thr = float(max(proposal_drifts[0] * 0.9, 0.0))
        return {
            "box_threshold": thr,
            "threshold_source": "single_box",
            "proposal_count": 1,
            "decision": "single_box",
            "distribution_stats": None,
        }

    log_d = np.log(np.maximum(proposal_drifts, eps))
    if n < min_bc_boxes:
        sorted_log = np.sort(log_d)[::-1]
        gaps = np.diff(sorted_log)
        if len(gaps) == 0:
            tau_log = float(sorted_log[0])
        else:
            gap_idx = int(np.argmax(-gaps))
            tau_log = float((sorted_log[gap_idx] + sorted_log[gap_idx + 1]) / 2.0)
        return {
            "box_threshold": float(np.exp(tau_log)),
            "threshold_source": "max_gap_fallback",
            "proposal_count": n,
            "decision": "max_gap_fallback",
            "log_threshold": tau_log,
            "distribution_stats": None,
        }

    stats = should_accept_distribution(
        proposal_drifts,
        min_boxes=min_bc_boxes,
        bc_threshold=bc_threshold,
        skew_threshold=skew_threshold,
    )
    if not stats.get("accepted", False):
        return {
            "box_threshold": float("inf"),
            "threshold_source": "unimodal_reject_all",
            "proposal_count": n,
            "decision": "unimodal_reject_all",
            "distribution_stats": stats,
        }

    n_bins = max(2, min(20, n // 2))
    counts, edges = np.histogram(log_d, bins=n_bins)
    centers = (edges[:-1] + edges[1:]) / 2
    peak_idx = int(np.argmax(counts))

    if peak_idx < len(counts) - 1:
        right_counts = counts[peak_idx + 1:]
        right_centers = centers[peak_idx + 1:]
        if len(right_counts) > 0:
            valley_rel_idx = int(np.argmin(right_counts))
            tau_log = float(right_centers[valley_rel_idx])
        else:
            tau_log = float(centers[-1])
    else:
        tau_log = float(centers[-1])

    return {
        "box_threshold": float(np.exp(tau_log)),
        "threshold_source": "valley_bimodal",
        "proposal_count": n,
        "decision": "valley_bimodal",
        "log_threshold": tau_log,
        "hist_counts": counts.tolist(),
        "hist_centers": centers.tolist(),
        "main_peak_idx": peak_idx,
        "distribution_stats": stats,
    }


def compute_proposal_shape_metrics(
    proposal_drifts: np.ndarray,
    ref_drifts: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Within-image relative drift shape statistics (Normal-free)."""
    proposal_drifts = np.asarray(proposal_drifts, dtype=np.float64).reshape(-1)
    n = int(proposal_drifts.size)
    if n == 0:
        return {
            "drift_median": 0.0,
            "drift_mad": 0.0,
            "spread_mad": 0.0,
            "max_over_median": 0.0,
            "ref_median_drift": 0.0,
            "excess_max": 0.0,
        }

    med = float(np.median(proposal_drifts))
    mad = float(np.median(np.abs(proposal_drifts - med)))
    ref_median = float(np.median(ref_drifts)) if ref_drifts is not None and len(ref_drifts) > 0 else med
    excess = proposal_drifts - ref_median
    return {
        "drift_median": med,
        "drift_mad": mad,
        "spread_mad": mad / (med + 1e-9),
        "max_over_median": float(np.max(proposal_drifts) / (med + 1e-9)),
        "ref_median_drift": ref_median,
        "excess_max": float(np.max(excess)),
    }


def resolve_embedding_thresholds(
    *,
    threshold_mode: str,
    proposal_boxes: List[Dict],
    proposal_drifts: np.ndarray,
    rgb_srgb: np.ndarray,
    classifier: ClassifierInference,
    occlude_fn,
    feat_base: np.ndarray,
    drift_mode: str,
    extract_layer: str,
    global_box_threshold: Optional[float],
    global_image_threshold: Optional[float],
    reference_roi_mask: Optional[np.ndarray],
    reference_boxes_per_proposal: int,
    reference_box_percentile: float,
    reference_image_percentile: float,
    reference_image_margin: float,
    reference_random_seed: int,
    reference_max_attempts: int,
    reference_exclusion_pad: int,
    proposal_min_bc_boxes: int = 8,
    proposal_log_eps: float = 1e-9,
    proposal_bc_threshold: float = 0.555,
    proposal_skew_threshold: float = 0.5,
    spread_mad_threshold: float = 1.0,
    excess_margin: float = 0.0,
) -> Dict:
    proposal_drifts = np.asarray(proposal_drifts, dtype=np.float32).reshape(-1)
    raw_max_drift = float(np.max(proposal_drifts)) if len(proposal_drifts) > 0 else 0.0

    if threshold_mode in ("relative_excess", "spread_mad"):
        H, W = rgb_srgb.shape[:2]
        ref_boxes = sample_in_image_reference_boxes(
            proposal_boxes,
            H,
            W,
            roi_mask01=reference_roi_mask,
            boxes_per_proposal=reference_boxes_per_proposal,
            exclusion_pad=reference_exclusion_pad,
            random_seed=reference_random_seed,
            max_attempts_per_box=reference_max_attempts,
        )
        ref_entries = compute_reference_drifts(
            rgb_srgb,
            ref_boxes,
            classifier,
            occlude_fn=occlude_fn,
            feat_base=feat_base,
            drift_mode=drift_mode,
            extract_layer=extract_layer,
        ) if ref_boxes else []
        ref_drifts = np.array([r["cos_drift"] for r in ref_entries], dtype=np.float32)
        shape = compute_proposal_shape_metrics(proposal_drifts, ref_drifts)

        if threshold_mode == "relative_excess":
            # --- Adaptive drift polarity detection ---
            polarity_info = detect_drift_polarity(proposal_drifts, ref_drifts)
            polarity = polarity_info["polarity"]  # +1 or -1

            ref_median = float(shape["ref_median_drift"])
            excess_drifts = polarity * (proposal_drifts - ref_median)
            # polarity=+1: high-drift → positive excess (defect, normal case)
            # polarity=-1: low-drift  → positive excess (defect, flipped stain case)

            if len(excess_drifts) >= 2:
                box_thr = float(otsu_threshold(excess_drifts, n_bins=min(128, len(excess_drifts))))
                threshold_source = "otsu_on_excess"
            elif len(excess_drifts) == 1:
                box_thr = float(max(excess_drifts[0] * 0.9, 0.0))
                threshold_source = "single_box_excess"
            else:
                box_thr = float("inf")
                threshold_source = "no_proposals"

            # Image gate: max of polarity-corrected excess
            image_gate_score = float(np.max(excess_drifts)) if len(excess_drifts) > 0 else 0.0
            image_thr = float(excess_margin)
            image_positive = image_gate_score > image_thr
            return {
                "threshold_mode": threshold_mode,
                "threshold_mode_label": "Relative-Excess",
                "box_threshold": box_thr,
                "image_threshold": image_thr,
                "image_gate_score": image_gate_score,
                "image_gate_pred_positive": image_positive,
                "comparison_mode": "excess",
                "ref_median_for_excess": shape["ref_median_drift"],
                "polarity": polarity,
                "polarity_info": polarity_info,
                "reference_boxes": ref_boxes,
                "reference_drifts": ref_entries,
                "proposal_stats": {
                    "threshold_source": threshold_source,
                    "proposal_count": int(len(proposal_drifts)),
                    "raw_max_drift": raw_max_drift,
                    **shape,
                },
                "reference_stats": {
                    "n_reference_boxes": len(ref_entries),
                    "reference_median_drift": shape["ref_median_drift"],
                },
            }

        # spread_mad
        if len(proposal_drifts) >= 2:
            box_thr = float(otsu_threshold(proposal_drifts, n_bins=min(128, len(proposal_drifts))))
            threshold_source = "otsu_on_proposals"
        elif len(proposal_drifts) == 1:
            box_thr = float(max(proposal_drifts[0] * 0.9, 0.0))
            threshold_source = "single_box"
        else:
            box_thr = float("inf")
            threshold_source = "no_proposals"

        image_gate_score = shape["spread_mad"]
        image_thr = float(global_image_threshold if global_image_threshold is not None
                          else spread_mad_threshold)
        image_positive = image_gate_score >= image_thr
        return {
            "threshold_mode": threshold_mode,
            "threshold_mode_label": "Spread-MAD",
            "box_threshold": box_thr,
            "image_threshold": image_thr,
            "image_gate_score": image_gate_score,
            "image_gate_pred_positive": image_positive,
            "comparison_mode": "raw",
            "ref_median_for_excess": None,
            "reference_boxes": ref_boxes,
            "reference_drifts": ref_entries,
            "proposal_stats": {
                "threshold_source": threshold_source,
                "proposal_count": int(len(proposal_drifts)),
                "raw_max_drift": raw_max_drift,
                **shape,
            },
            "reference_stats": {
                "n_reference_boxes": len(ref_entries),
                "spread_mad": shape["spread_mad"],
            },
        }

    if threshold_mode == "skip":
        return {
            "threshold_mode": "skip",
            "threshold_mode_label": "Skip (pass all)",
            "box_threshold": -1e9,
            "image_threshold": -1e9,
            "image_gate_score": 1.0,
            "image_gate_pred_positive": True,
            "image_gate_applies": False,
            "comparison_mode": "none",
            "ref_median_for_excess": None,
            "reference_boxes": [],
            "reference_drifts": [],
            "proposal_stats": {"threshold_source": "skip_all", "proposal_count": int(len(proposal_drifts))},
            "reference_stats": None,
        }

    image_gate_score = raw_max_drift

    if threshold_mode == "normal_calibrated":
        if global_box_threshold is None:
            raise ValueError(
                "threshold_mode='normal_calibrated' 需要显式提供 --global-box-threshold。"
                "该模式不再回退到硬编码 0.005；请先用正常图估计 box-level drift 阈值。"
            )
        box_thr = float(global_box_threshold)
        image_thr = None if global_image_threshold is None else float(global_image_threshold)
        image_positive = True if image_thr is None else image_gate_score >= image_thr
        return {
            "threshold_mode": threshold_mode,
            "threshold_mode_label": "Normal-Calibrated",
            "box_threshold": box_thr,
            "image_threshold": image_thr,
            "image_gate_score": image_gate_score,
            "image_gate_pred_positive": image_positive,
            "reference_boxes": [],
            "reference_drifts": [],
            "proposal_stats": {
                "threshold_source": "explicit_global_thresholds",
                "proposal_count": int(len(proposal_drifts)),
            },
            "reference_stats": None,
        }

    if threshold_mode != "in_image_reference":
        raise ValueError(
            f"未知 threshold_mode: {threshold_mode}, "
            f"可选: normal_calibrated, in_image_reference, relative_excess, spread_mad"
        )

    H, W = rgb_srgb.shape[:2]
    ref_boxes = sample_in_image_reference_boxes(
        proposal_boxes,
        H,
        W,
        roi_mask01=reference_roi_mask,
        boxes_per_proposal=reference_boxes_per_proposal,
        exclusion_pad=reference_exclusion_pad,
        random_seed=reference_random_seed,
        max_attempts_per_box=reference_max_attempts,
    )
    ref_entries = compute_reference_drifts(
        rgb_srgb,
        ref_boxes,
        classifier,
        occlude_fn=occlude_fn,
        feat_base=feat_base,
        drift_mode=drift_mode,
        extract_layer=extract_layer,
    ) if ref_boxes else []
    ref_drifts = np.array([r["cos_drift"] for r in ref_entries], dtype=np.float32)

    proposal_split = adaptive_proposal_threshold(
        proposal_drifts,
        min_bc_boxes=proposal_min_bc_boxes,
        eps=proposal_log_eps,
        bc_threshold=proposal_bc_threshold,
        skew_threshold=proposal_skew_threshold,
    )


    if len(ref_drifts) == 0 and global_image_threshold is None:
        return {
            "threshold_mode_label": "In-Image-Reference",
            "box_threshold": proposal_split["box_threshold"],
            "image_threshold": float("inf"),
            "image_gate_score": image_gate_score,
            "image_gate_pred_positive": False,
            "reference_boxes": ref_boxes,
            "reference_drifts": ref_entries,
            "proposal_stats": proposal_split,
            "reference_stats": {
                "n_reference_boxes": 0,
                "reason": "no_reference_boxes",
            },
        }

    box_thr = (float(global_box_threshold) if global_box_threshold is not None
               else float(proposal_split["box_threshold"]))
    if global_image_threshold is not None:
        image_base = float(global_image_threshold)
    elif len(ref_drifts) > 0:
        image_base = float(np.percentile(ref_drifts, reference_image_percentile)) + reference_image_margin
    else:
        image_base = float("inf")
    image_positive = image_gate_score >= image_base

    return {
        "threshold_mode": threshold_mode,
        "threshold_mode_label": "In-Image-Reference",
        "box_threshold": box_thr,
        "image_threshold": image_base,
        "image_gate_score": image_gate_score,
        "image_gate_pred_positive": image_positive,
        "reference_boxes": ref_boxes,
        "reference_drifts": ref_entries,
        "proposal_stats": proposal_split,
        "reference_stats": {
            "n_reference_boxes": len(ref_entries),
            "reference_image_percentile": reference_image_percentile,
            "reference_image_margin": reference_image_margin,
            "reference_mean_drift": float(np.mean(ref_drifts)),
            "reference_max_drift": float(np.max(ref_drifts)),
        },
    }


# -----------------------
# 置信度下降计算
# -----------------------
def compute_confidence_drop(
    logits_before: np.ndarray,
    logits_after: np.ndarray,
    defect_idx: int = 1,
    temperature: float = 1.0,
) -> Dict:
    """
    计算遮挡前后缺陷类置信度的下降量。
    
    Args:
        logits_before: 遮挡前 logits
        logits_after:  遮挡后 logits
        defect_idx:    缺陷类索引
        temperature:   softmax 温度
        
    Returns:
        dict with: prob_before, prob_after, delta_prob, delta_logit
    """
    def softmax(x, T):
        x_t = x / T
        x_t = x_t - np.max(x_t)  # 数值稳定
        e_x = np.exp(x_t)
        return e_x / np.sum(e_x)
    
    prob_before = softmax(logits_before, temperature)
    prob_after = softmax(logits_after, temperature)
    
    p_b = prob_before[defect_idx]
    p_a = prob_after[defect_idx]
    
    delta_prob = p_b - p_a
    delta_logit = logits_before[defect_idx] - logits_after[defect_idx]
    
    return {
        "prob_before": float(p_b),
        "prob_after": float(p_a),
        "delta_prob": float(delta_prob),
        "delta_logit": float(delta_logit),
    }


# -----------------------
# Embedding drift score (三模式)
# -----------------------
def drift_score(feat_before: np.ndarray,
                feat_after: np.ndarray,
                mode: str = "cosine_weighted") -> Dict:
    """
    计算遮挡前后 backbone embedding 的漂移分数。

    四模式：
      - cosine:          纯余弦距离 c = 1 - cos(e_before, e_after)
      - cosine_weighted: 模长比加权 d = c * ||e_after|| / ||e_before||
      - cosine_log:      log比值加权 d = c * (1 + log(||e_after|| / ||e_before||))
      - l2:              原始欧几里得距离 d = ||e_before - e_after||_2

    物理直觉：遮挡缺陷后 embedding 向"正常物品"方向移动，
    正常物品的 embedding 模长通常更大（分类器对正常样本更"自信"），
    因此 norm_ratio > 1 时放大漂移信号，< 1 时抑制。

    Args:
        feat_before: 遮挡前 embedding, shape [512], float32
        feat_after:  遮挡后 embedding, shape [512], float32
        mode:        漂移模式

    Returns:
        dict with: l1_drift, l2_drift, cos_drift, drift_score,
                   norm_before, norm_after, norm_ratio
    """
    diff = feat_before - feat_after
    l1_drift = float(np.linalg.norm(diff, ord=1))
    l2_drift = float(np.linalg.norm(diff, ord=2))

    norm_b = float(np.linalg.norm(feat_before, ord=2))
    norm_a = float(np.linalg.norm(feat_after, ord=2))
    denom = norm_b * norm_a
    if denom < 1e-8:
        cos_sim = 0.0
    else:
        cos_sim = float(np.dot(feat_before, feat_after) / denom)
    cos_drift = 1.0 - cos_sim

    norm_ratio = norm_a / (norm_b + 1e-8)

    if mode == "cosine":
        score = cos_drift
    elif mode == "cosine_weighted":
        score = cos_drift * norm_ratio
    elif mode == "cosine_log":
        log_ratio = np.log(norm_ratio + 1e-8)
        score = cos_drift * (1.0 + log_ratio)
    elif mode == "l2":
        score = l2_drift
    else:
        raise ValueError(f"未知 drift mode: {mode}, 可选: cosine, cosine_weighted, cosine_log, l2")

    return {
        "l1_drift": l1_drift,
        "l2_drift": l2_drift,
        "cos_drift": float(cos_drift),
        "drift_score": float(score),
        "norm_before": norm_b,
        "norm_after": norm_a,
        "norm_ratio": float(norm_ratio),
        "mode": mode,
    }


def detect_drift_polarity(
    proposal_drifts: np.ndarray,
    ref_drifts: np.ndarray,
    min_samples: int = 3,
) -> dict:
    """Auto-detect drift direction for the current image.

    Compares mean drift of proposal boxes vs. random reference boxes:
      - polarity = +1  → high-drift = defect  (normal case: oil/scratch)
      - polarity = -1  → low-drift  = defect  (flipped case: stain)

    Uses mean rather than median so that true-positive outliers
    (1-2 high-drift defects among mostly low-drift false positives)
    can pull the group statistic in the correct direction.

    Args:
        proposal_drifts: drift values of candidate boxes  [N]
        ref_drifts:      drift values of random reference boxes [M]
        min_samples:     minimum samples required per group

    Returns:
        dict with polarity, confidence, mean_proposal, mean_ref, reason
    """
    proposal_drifts = np.asarray(proposal_drifts, dtype=np.float64).reshape(-1)
    ref_drifts = np.asarray(ref_drifts, dtype=np.float64).reshape(-1)

    if len(proposal_drifts) < min_samples or len(ref_drifts) < min_samples:
        return {
            "polarity": +1,
            "confidence": 0.0,
            "mean_proposal": float(np.mean(proposal_drifts)) if len(proposal_drifts) > 0 else 0.0,
            "mean_ref": float(np.mean(ref_drifts)) if len(ref_drifts) > 0 else 0.0,
            "reason": "insufficient_samples",
        }

    mean_proposal = float(np.mean(proposal_drifts))
    mean_ref = float(np.mean(ref_drifts))

    # Normalise separation by combined MAD as scale
    combined = np.concatenate([proposal_drifts, ref_drifts])
    scale = float(np.median(np.abs(combined - np.median(combined)))) + 1e-9
    confidence = float(abs(mean_proposal - mean_ref) / scale)

    if mean_proposal >= mean_ref:
        polarity = +1
        reason = "proposal_higher"
    else:
        polarity = -1
        reason = "proposal_lower_flip"

    return {
        "polarity": polarity,
        "confidence": confidence,
        "mean_proposal": mean_proposal,
        "mean_ref": mean_ref,
        "reason": reason,
    }


def patch_drift_score(feat_before: np.ndarray, feat_after: np.ndarray,
                      box_x1: int, box_y1: int, box_x2: int, box_y2: int,
                      img_H: int, img_W: int,
                      mode: str = "cosine") -> Dict:
    C, fH, fW = feat_before.shape
    scale_y = fH / img_H
    scale_x = fW / img_W

    px1 = max(0, int(box_x1 * scale_x))
    py1 = max(0, int(box_y1 * scale_y))
    px2 = min(fW, int(box_x2 * scale_x) + 1)
    py2 = min(fH, int(box_y2 * scale_y) + 1)

    if px2 <= px1 or py2 <= py1:
        return {"drift_score": 0.0, "cos_drift": 0.0, "n_patches": 0}

    patches_before = feat_before[:, py1:py2, px1:px2].reshape(C, -1).T
    patches_after = feat_after[:, py1:py2, px1:px2].reshape(C, -1).T

    n_patches = patches_before.shape[0]
    drifts = []
    for pi in range(n_patches):
        pb = patches_before[pi]
        pa = patches_after[pi]
        norm_b = float(np.linalg.norm(pb))
        norm_a = float(np.linalg.norm(pa))
        denom = norm_b * norm_a
        if denom < 1e-8:
            drifts.append(0.0)
            continue
        cos_sim = float(np.dot(pb, pa) / denom)
        cos_drift = 1.0 - cos_sim
        if mode == "cosine":
            drifts.append(cos_drift)
        elif mode == "cosine_weighted":
            norm_ratio = norm_a / (norm_b + 1e-8)
            drifts.append(cos_drift * norm_ratio)
        elif mode == "cosine_log":
            norm_ratio = norm_a / (norm_b + 1e-8)
            drifts.append(cos_drift * (1.0 + np.log(norm_ratio + 1e-8)))
        else:
            drifts.append(cos_drift)

    max_drift = float(np.max(drifts)) if drifts else 0.0
    mean_drift = float(np.mean(drifts)) if drifts else 0.0
    mean_cos = mean_drift

    return {
        "drift_score": max_drift,
        "cos_drift": mean_cos,
        "n_patches": n_patches,
        "max_patch_drift": max_drift,
        "mean_patch_drift": mean_drift,
    }


# 保留旧接口作为兼容别名
def compute_embedding_drift(feat_before: np.ndarray,
                            feat_after: np.ndarray) -> Dict:
    return drift_score(feat_before, feat_after, mode="cosine_weighted")


def triple_gate_filter(
    kept_boxes: List[Dict],
    all_drifts: np.ndarray,
    rgb_srgb: np.ndarray,
    classifier,
    *,
    occlude_fn,
    H: int,
    W: int,
    defect_idx: int,
    temperature: float = 2.0,
    otsu_var_ratio_threshold: float = 0.3,
    spatial_cluster_threshold: float = 0.2,
    skip_otsu: bool = False,
    require_flip: bool = True,
    verbose: bool = True,
) -> Tuple[List[Dict], List[Dict], Dict]:
    all_drifts = np.asarray(all_drifts, dtype=np.float64).reshape(-1)
    gate_log = {
        "initial_kept": len(kept_boxes),
        "gate1_otsu_variance": None,
        "gate2_spatial_clustering": None,
        "gate3_iterative_flip": None,
        "final_kept": 0,
        "all_rejected": False,
    }

    current_kept = list(kept_boxes)

    if not current_kept:
        return [], [], gate_log

    # Gate 1: Otsu inter-class variance ratio (可跳过)
    if not skip_otsu:
        if len(all_drifts) >= 2:
            _, var_ratio = otsu_threshold_with_variance(
                all_drifts, n_bins=min(128, len(all_drifts))
            )
        else:
            var_ratio = 0.0

        gate1_pass = var_ratio >= otsu_var_ratio_threshold
        gate_log["gate1_otsu_variance"] = {
            "passed": gate1_pass,
            "otsu_var_ratio": var_ratio,
            "threshold": otsu_var_ratio_threshold,
            "n_drifts": int(len(all_drifts)),
        }

        if verbose:
            status = "PASS" if gate1_pass else "REJECT"
            print(f"  [TripleGate:1/3 OtsuVar] var_ratio={var_ratio:.4f} "
                  f"thr={otsu_var_ratio_threshold:.2f} → {status}")

        if not gate1_pass:
            gate_log["all_rejected"] = True
            return [], current_kept, gate_log
    elif verbose:
        print(f"  [TripleGate:1/3 OtsuVar] SKIPPED (drift noise / from_pretrained)")

    # Gate 2: Spatial clustering
    gate2_result = spatial_clustering_gate(
        current_kept, H, W, max_distance_ratio=spatial_cluster_threshold,
    )
    gate2_pass = gate2_result["passed"]
    gate_log["gate2_spatial_clustering"] = gate2_result

    if verbose:
        status = "PASS" if gate2_pass else "REJECT"
        print(f"  [TripleGate:2/3 Spatial] ratio={gate2_result['distance_ratio']:.3f} "
              f"thr={spatial_cluster_threshold:.2f} n={gate2_result['n_boxes']} → {status}")

    if not gate2_pass:
        gate_log["all_rejected"] = True
        return [], current_kept, gate_log

    # Gate 3: Iterative flip check
    if require_flip:
        all_occluded = rgb_srgb.copy()
        for box in current_kept:
            x1c = max(0, min(box["x1"], W - 1))
            y1c = max(0, min(box["y1"], H - 1))
            x2c = max(0, min(box["x2"], W - 1))
            y2c = max(0, min(box["y2"], H - 1))
            all_occluded = occlude_fn(all_occluded, x1c, y1c, x2c, y2c)

        prob_occ, pred_occ, logits_occ = classifier.predict_from_array(all_occluded)
        flipped = pred_occ != defect_idx

        gate3_result = {
            "passed": flipped,
            "flipped": flipped,
            "prediction_after_occlusion": classifier.class_names[pred_occ],
            "defect_prob_after": float(prob_occ),
        }
        gate_log["gate3_iterative_flip"] = gate3_result

        if verbose:
            status = "PASS (flipped→normal)" if flipped else "REJECT (not flipped)"
            print(f"  [TripleGate:3/3 Flip] "
                  f"defect_prob={prob_occ:.4f} → {status}")

        if not flipped:
            gate_log["all_rejected"] = True
            return [], current_kept, gate_log

    gate_log["final_kept"] = len(current_kept)
    return current_kept, [], gate_log


# -----------------------
# 主验证管线
# -----------------------
def verify_boxes(
    rgb_srgb: np.ndarray,
    boxes: List[Dict],
    classifier: ClassifierInference,
    *,
    occlude_mode: str = "median",
    delta_prob_threshold: float = 0.15,
    delta_logit_threshold: float = 1.0,
    temperature: float = 2.0,
    iterative: bool = True,
    use_embedding: bool = True,
    threshold_mode: str = "normal_calibrated",
    global_box_threshold: Optional[float] = None,
    global_image_threshold: Optional[float] = None,
    embedding_drift_threshold: float = 0.005,
    drift_mode: str = "cosine_weighted",
    extract_layer: str = "avgpool",
    reference_roi_mask: Optional[np.ndarray] = None,
    reference_boxes_per_proposal: int = 1,
    reference_box_percentile: float = 95.0,
    reference_image_percentile: float = 100.0,
    reference_image_margin: float = 0.0,
    reference_random_seed: int = 42,
    reference_max_attempts: int = 50,
    reference_exclusion_pad: int = 2,
    proposal_min_bc_boxes: int = 8,
    proposal_log_eps: float = 1e-9,
    proposal_bc_threshold: float = 0.555,
    proposal_skew_threshold: float = 0.5,
    spread_mad_threshold: float = 1.0,
    excess_margin: float = 0.0,
    image_gate_threshold: Optional[float] = None,
    use_shape_prior: bool = True,
    use_otsu: bool = True,
    use_max_gap: bool = False,
    shape_prior_min_boxes: int = 3,
    bimodality_threshold: float = 0.555,
    skewness_threshold: float = 0.5,
    use_triple_gate: bool = False,
    otsu_var_ratio_threshold: float = 0.3,
    spatial_cluster_threshold: float = 0.2,
    triple_gate_require_flip: bool = True,
    skip_otsu: bool = False,
    verbose: bool = True,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """
    对 score map 产生的候选框做分类器验证。

    算法流程：
      1. 取原图，分类器推理 → 得到 baseline logits (及可选 embedding)
      2. 按置信度对候选框排序（高分优先）
      3. 对每个框：
          a. 遮挡当前框
          b. 分类器重新推理
          c. 计算 delta_prob, delta_logit (及可选 embedding drift)
          d. 判断逻辑：
             - use_embedding=True:  cos_drift >= threshold → 保留
             - use_embedding=False: delta_prob >= threshold OR delta_logit >= threshold → 保留
      4. [可选] 迭代模式：若保留了至少一个框，将所有保留框同时遮挡后重新推理，
         确保每个保留框对最终分类判断有独立贡献

    Args:
        rgb_srgb:        原始 sRGB 图像 (HxWx3, float32, [0,1])
        boxes:           候选框列表 (来自 scoremap_to_pseudoboxes)
        classifier:      已加载的分类器
        occlude_mode:    遮挡方式 ("median" | "blur")
        delta_prob_threshold:  概率下降阈值 (超过此值认为是真缺陷)
        delta_logit_threshold: logit 下降阈值 (辅助判断, use_embedding=False 时生效)
        temperature:     softmax 温度 (越大 → 概率越平滑)
        iterative:       是否启用迭代遮挡验证
        use_embedding:   是否使用 embedding drift 作为主判断信号
        threshold_mode:  阈值模式:
                         - normal_calibrated: 使用外部正常图/图像级校准得到的全局阈值
                         - in_image_reference: 使用图内非提议区域参考框估计阈值
                         - relative_excess: 图内 excess drift + Otsu（图像 gate 用 excess_max）
                         - spread_mad: 图内 MAD/median spread gate + Otsu 框级
        global_box_threshold:  normal_calibrated 的框级全局阈值
        global_image_threshold: normal_calibrated 的图像级全局阈值
        embedding_drift_threshold: cos_drift 阈值 (use_embedding=True 时生效)
        drift_mode:    漂移模式 ("cosine" | "cosine_weighted" | "cosine_log")
        extract_layer:   提取 embedding 的层 ("layer1" | "layer2" | "layer3" | "layer4" | "avgpool")
        reference_roi_mask: in_image_reference 的可选 ROI mask
        reference_boxes_per_proposal: 每个 proposal 采样多少个参考框
        reference_box_percentile: 参考框 drift 分布的框级分位数阈值
        reference_image_percentile: 参考框 drift 分布的图像级分位数阈值
        reference_image_margin: 图像级阈值在分位数基础上的附加 margin
        reference_random_seed: 参考框采样随机种子
        reference_max_attempts: 每个参考框的最大采样尝试次数
        reference_exclusion_pad: 参考框与 proposal 之间的排斥边界
        proposal_min_bc_boxes: 触发 BC 判别所需的最少 proposal 数
        proposal_log_eps: log 域数值稳定项
        proposal_bc_threshold: proposal 分布 BC 阈值
        proposal_skew_threshold: proposal 分布右偏阈值
        spread_mad_threshold: spread_mad 模式的图像级 spread 阈值（默认 1.0）
        excess_margin: relative_excess 模式的图像级 excess 阈值（默认 0.0）
        image_gate_threshold: 兼容旧接口，等价于 global_image_threshold
        verbose:         是否打印详细日志

    Returns:
        kept_boxes:   保留的框 (真缺陷)
        removed_boxes: 剔除的框 (伪检)
        log:          完整验证日志
    """
    H, W = rgb_srgb.shape[:2]
    occlude_fn = OCCLUDE_FN_MAP.get(occlude_mode)
    if occlude_fn is None:
        raise ValueError(f"未知遮挡模式: {occlude_mode}, 可选: {list(OCCLUDE_FN_MAP.keys())}")

    # 确定缺陷类索引
    defect_idx = classifier.class_names.index("defect") if "defect" in classifier.class_names else 1

    if not boxes:
        if verbose:
            print("[verify] 无候选框，跳过验证")
        return [], [], {"baseline": None, "per_box": [], "iterative": None}

    # Step 1: baseline 推理
    if verbose:
        print(f"\n[verify] Baseline 推理...")
    prob_base, pred_base, logits_base = classifier.predict_from_array(rgb_srgb)

    feat_base = None
    if use_embedding:
        feat_base = classifier.extract_feature(rgb_srgb, layer=extract_layer)

    if verbose:
        emb_info = f", L2_norm={np.linalg.norm(feat_base):.4f}" if feat_base is not None else ""
        print(f"  Baseline: pred={classifier.class_names[pred_base]}, "
              f"defect_prob={prob_base:.4f}, logits={logits_base}{emb_info}")

    if pred_base != defect_idx:
        if verbose:
            print("  [WARN] 原图被分类为正常，所有框可能都是误检。继续验证以确认。")

    # Step 2: 逐框验证
    if iterative:
        boxes_sorted = sorted(boxes, key=lambda b: b.get("conf", 0.0), reverse=True)
    else:
        boxes_sorted = list(boxes)

    kept: List[Dict] = []
    removed: List[Dict] = []
    per_box_log: List[Dict] = []
    occluded_cumulative = rgb_srgb.copy()
    logits_cumulative = logits_base.copy()
    feat_cumulative = feat_base.copy() if feat_base is not None else None

    defect_idx_in_names = classifier.class_names.index("defect") if "defect" in classifier.class_names else 1

    all_drifts = []
    all_entries = []
    shape_prior_info = None
    threshold_info = None

    for i, box in enumerate(boxes_sorted):
        b_id = f"box_{i}"
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        conf = box.get("conf", 0.0)

        x1c = max(0, min(x1, W - 1))
        y1c = max(0, min(y1, H - 1))
        x2c = max(0, min(x2, W - 1))
        y2c = max(0, min(y2, H - 1))

        box_area = (x2c - x1c + 1) * (y2c - y1c + 1)
        img_area = H * W
        area_ratio = box_area / img_area if img_area > 0 else 0

        if area_ratio > 0.60:
            if verbose:
                print(f"  [{b_id}] 框面积占比 {area_ratio:.1%} > 60%, 跳过 (过大)")
            removed.append(box)
            per_box_log.append({
                "box": box, "status": "skipped_too_large",
                "area_ratio": area_ratio,
            })
            continue

        if box_area <= 0:
            removed.append(box)
            per_box_log.append({
                "box": box, "status": "skipped_zero_area",
            })
            continue

        if iterative and kept:
            occluded_img = occlude_fn(
                occluded_cumulative,
                x1c, y1c, x2c, y2c,
            )
            baseline_logits = logits_cumulative
            baseline_feat = feat_cumulative
        else:
            occluded_img = occlude_fn(rgb_srgb, x1c, y1c, x2c, y2c)
            baseline_logits = logits_base
            baseline_feat = feat_base

        prob_occ, pred_occ, logits_occ = classifier.predict_from_array(occluded_img)

        feat_occ = None
        if use_embedding:
            feat_occ = classifier.extract_feature(occluded_img, layer=extract_layer)

        delta = compute_confidence_drop(
            baseline_logits,
            logits_occ,
            defect_idx=defect_idx_in_names,
            temperature=temperature,
        )

        drift = None
        if use_embedding and baseline_feat is not None and feat_occ is not None:
            drift = drift_score(baseline_feat, feat_occ, mode=drift_mode)

        entry = {
            "box": box,
            "delta_prob": delta["delta_prob"],
            "delta_logit": delta["delta_logit"],
            "prob_before": delta["prob_before"],
            "prob_after": delta["prob_after"],
            "pred_occluded": classifier.class_names[pred_occ],
            "area_ratio": area_ratio,
            "occluded_img": occluded_img,
            "logits_occ": logits_occ,
            "feat_occ": feat_occ,
        }
        if drift is not None:
            entry["l1_drift"] = drift["l1_drift"]
            entry["l2_drift"] = drift["l2_drift"]
            entry["cos_drift"] = drift["cos_drift"]
            entry["drift_score"] = drift["drift_score"]
            entry["drift_mode"] = drift["mode"]
            entry["norm_before"] = drift["norm_before"]
            entry["norm_after"] = drift["norm_after"]
            entry["norm_ratio"] = drift["norm_ratio"]
            all_drifts.append(drift["cos_drift"])

        all_entries.append(entry)

    if global_box_threshold is None and threshold_mode not in (
        "normal_calibrated", "in_image_reference", "relative_excess", "spread_mad",
    ):
        global_box_threshold = embedding_drift_threshold
    if global_image_threshold is None and image_gate_threshold is not None:
        global_image_threshold = image_gate_threshold

    # Early validation: normal_calibrated mode requires an explicit box threshold
    if threshold_mode == "normal_calibrated" and global_box_threshold is None:
        raise ValueError(
            "threshold_mode='normal_calibrated' requires --global-box-threshold to be set. "
            "Run with --threshold-mode spread_mad or --threshold-mode relative_excess "
            "for a fully unsupervised alternative."
        )

    if use_embedding:
        threshold_info = resolve_embedding_thresholds(
            threshold_mode=threshold_mode,
            proposal_boxes=[entry["box"] for entry in all_entries],
            proposal_drifts=np.asarray(all_drifts, dtype=np.float32),
            rgb_srgb=rgb_srgb,
            classifier=classifier,
            occlude_fn=occlude_fn,
            feat_base=feat_base,
            drift_mode=drift_mode,
            extract_layer=extract_layer,
            global_box_threshold=global_box_threshold,
            global_image_threshold=global_image_threshold,
            reference_roi_mask=reference_roi_mask,
            reference_boxes_per_proposal=reference_boxes_per_proposal,
            reference_box_percentile=reference_box_percentile,
            reference_image_percentile=reference_image_percentile,
            reference_image_margin=reference_image_margin,
            reference_random_seed=reference_random_seed,
            reference_max_attempts=reference_max_attempts,
            reference_exclusion_pad=reference_exclusion_pad,
            proposal_min_bc_boxes=proposal_min_bc_boxes,
            proposal_log_eps=proposal_log_eps,
            proposal_bc_threshold=proposal_bc_threshold,
            proposal_skew_threshold=proposal_skew_threshold,
            spread_mad_threshold=spread_mad_threshold,
            excess_margin=excess_margin,
        )
        gap_thr = threshold_info["box_threshold"]
        image_gate_score = threshold_info["image_gate_score"]
        image_gate_pred_positive = threshold_info["image_gate_pred_positive"]

        if verbose:
            img_thr = threshold_info["image_threshold"]
            img_thr_str = "None" if img_thr is None else f"{img_thr:.6f}"
            state = "TP/continue" if image_gate_pred_positive else "TN/stop"
            mode_label = threshold_info.get("threshold_mode_label", threshold_mode)
            print(f"  [ThresholdMode:{mode_label}] image_score={image_gate_score:.6f} "
                  f"image_thr={img_thr_str} box_thr={gap_thr:.6f} -> {state}")
            if threshold_info.get("comparison_mode") == "excess":
                pinfo = threshold_info.get("polarity_info", {})
                print(f"  [Polarity] polarity={pinfo.get('polarity','?')} "
                      f"confidence={pinfo.get('confidence',0):.3f} "
                      f"reason={pinfo.get('reason','NA')} "
                      f"mean_proposal={pinfo.get('mean_proposal',0):.6f} "
                      f"mean_ref={pinfo.get('mean_ref',0):.6f}")
            if threshold_mode == "in_image_reference":
                ref_stats = threshold_info.get("reference_stats") or {}
                proposal_stats = threshold_info.get("proposal_stats") or {}
                print(f"  [Reference] n={ref_stats.get('n_reference_boxes', 0)} "
                      f"mean={ref_stats.get('reference_mean_drift', 0.0):.6f} "
                      f"max={ref_stats.get('reference_max_drift', 0.0):.6f}")
                print(f"  [ProposalSplit] n={proposal_stats.get('proposal_count', 0)} "
                      f"source={proposal_stats.get('threshold_source', 'NA')} "
                      f"decision={proposal_stats.get('decision', 'NA')} "
                      f"log_threshold={proposal_stats.get('log_threshold', None)}")
    else:
        gap_thr = embedding_drift_threshold
        image_gate_score = 0.0
        image_gate_pred_positive = None

    for entry in all_entries:
        box = entry["box"]
        drift_cos = entry.get("cos_drift", 0.0)
        conf = box.get("conf", 0.0)
        area_ratio = entry.get("area_ratio", 0.0)

        if use_embedding and image_gate_pred_positive is False:
            is_real = False
        elif use_embedding and "cos_drift" in entry:
            if threshold_info.get("comparison_mode") == "excess":
                ref_med = float(threshold_info.get("ref_median_for_excess") or 0.0)
                polarity = int(threshold_info.get("polarity", +1))
                score = polarity * (drift_cos - ref_med)
            else:
                score = drift_cos
            is_real = score >= gap_thr
        else:
            is_real = (
                entry["delta_prob"] >= delta_prob_threshold or
                entry["delta_logit"] >= delta_logit_threshold
            )

        entry["status"] = "kept" if is_real else "removed"
        entry["threshold_used"] = gap_thr if use_embedding else embedding_drift_threshold

        if is_real:
            kept.append(box)
            if iterative:
                occluded_cumulative = entry["occluded_img"].copy()
                logits_cumulative = entry["logits_occ"]
                if entry.get("feat_occ") is not None:
                    feat_cumulative = entry["feat_occ"].copy()
        else:
            removed.append(box)

        del entry["occluded_img"]
        del entry["logits_occ"]
        if "feat_occ" in entry:
            del entry["feat_occ"]

        per_box_log.append(entry)

        if verbose:
            b_id = f"box_{boxes_sorted.index(box)}"
            status = "[KEPT]" if is_real else "[REMOVED]"
            drift_str = ""
            if "cos_drift" in entry:
                drift_str = (f" L1={entry['l1_drift']:.2f} L2={entry['l2_drift']:.4f} "
                             f"drift_s={entry['drift_score']:.4f} cos={entry['cos_drift']:.4f} "
                             f"ratio={entry['norm_ratio']:.3f} |")
            print(f"  [{b_id}] {status} | conf={conf:.4f} |"
                  f"{drift_str} "
                  f"Δprob={entry['delta_prob']:+.4f} Δlogit={entry['delta_logit']:+.3f} | "
                  f"{entry['prob_before']:.4f} → {entry['prob_after']:.4f}")

    # Step 3: Triple-gate filter — 三道正交关过滤正常图 FP 框
    triple_gate_result = None
    if use_triple_gate and use_embedding and kept:
        if verbose:
            print(f"\n[verify] Triple-Gate 过滤: {len(kept)} 个保留框, {len(all_drifts)} 个 proposal drift ...")
        kept, rejected_by_gate, triple_gate_result = triple_gate_filter(
            kept,
            np.asarray(all_drifts, dtype=np.float32),
            rgb_srgb,
            classifier,
            occlude_fn=occlude_fn,
            H=H,
            W=W,
            defect_idx=defect_idx_in_names,
            temperature=temperature,
            otsu_var_ratio_threshold=otsu_var_ratio_threshold,
            spatial_cluster_threshold=spatial_cluster_threshold,
            skip_otsu=skip_otsu,
            require_flip=triple_gate_require_flip,
            verbose=verbose,
        )
        removed.extend(rejected_by_gate)
        if not kept and verbose:
            print(f"[verify] Triple-Gate: 所有框被拒绝 → 判定为正常图")

    # Step 4: 迭代验证（仅在未启用 triple-gate 时执行）
    iterative_result = None
    if iterative and kept and not use_triple_gate:
        if verbose:
            print(f"\n[verify] 迭代验证：同时遮挡全部 {len(kept)} 个保留框 ...")
        all_occluded = rgb_srgb.copy()
        for box in kept:
            x1c = max(0, min(box["x1"], W - 1))
            y1c = max(0, min(box["y1"], H - 1))
            x2c = max(0, min(box["x2"], W - 1))
            y2c = max(0, min(box["y2"], H - 1))
            all_occluded = occlude_fn(all_occluded, x1c, y1c, x2c, y2c)

        prob_all, pred_all, logits_all = classifier.predict_from_array(all_occluded)
        delta_all = compute_confidence_drop(
            logits_base, logits_all,
            defect_idx=defect_idx_in_names,
            temperature=temperature,
        )
        flipped = pred_all != defect_idx
        iterative_result = {
            "num_boxes_occluded": len(kept),
            "prob_before": delta_all["prob_before"],
            "prob_after": delta_all["prob_after"],
            "delta_prob": delta_all["delta_prob"],
            "delta_logit": delta_all["delta_logit"],
            "prediction_flipped": flipped,
            "pred_after": classifier.class_names[pred_all],
        }

        if verbose:
            flip_str = "[FLIPPED -> NORMAL]" if flipped else "[NOT FLIPPED]"
            print(f"  {flip_str} | "
                  f"defect_prob: {delta_all['prob_before']:.4f} → {delta_all['prob_after']:.4f} | "
                  f"Δprob={delta_all['delta_prob']:+.4f}")

    full_log = {
        "baseline": {
            "prob_defect": prob_base,
            "prediction": classifier.class_names[pred_base],
            "logits": logits_base.tolist(),
        },
        "per_box": per_box_log,
        "iterative": iterative_result,
        "triple_gate": triple_gate_result,
        "summary": {
            "total_boxes": len(boxes),
            "kept": len(kept),
            "removed": len(removed),
            "occlude_mode": occlude_mode,
            "delta_prob_threshold": delta_prob_threshold,
            "delta_logit_threshold": delta_logit_threshold,
            "use_embedding": use_embedding,
            "threshold_mode": threshold_mode if use_embedding else None,
            "threshold_mode_label": None if threshold_info is None else threshold_info.get("threshold_mode_label"),
            "global_box_threshold": global_box_threshold if use_embedding else None,
            "global_image_threshold": global_image_threshold if use_embedding else None,
            "embedding_drift_threshold": embedding_drift_threshold if use_embedding else None,
            "drift_mode": drift_mode if use_embedding else None,
            "extract_layer": extract_layer if use_embedding else None,
            "image_gate_threshold": global_image_threshold,
            "image_gate_score": image_gate_score if use_embedding else None,
            "image_gate_pred_positive": image_gate_pred_positive,
            "reference_stats": None if threshold_info is None else threshold_info.get("reference_stats"),
            "proposal_stats": None if threshold_info is None else threshold_info.get("proposal_stats"),
            "reference_boxes": [] if threshold_info is None else threshold_info.get("reference_boxes", []),
            "reference_drifts": [] if threshold_info is None else threshold_info.get("reference_drifts", []),
            "legacy_use_shape_prior": use_shape_prior,
            "legacy_use_otsu": use_otsu,
            "legacy_use_max_gap": use_max_gap,
            "shape_prior": shape_prior_info,
        },
    }

    return kept, removed, full_log


# -----------------------
# DCLP image-level gate (Normal-free, unsupervised)
# -----------------------
def dclp_image_gate(
    rgb_srgb: np.ndarray,
    threshold: float = 12.0,
    *,
    max_boxes: int = 15,
    random_state: int = 42,
) -> Tuple[bool, float, np.ndarray]:
    from dclp_proposer_v2 import dclp_proposer

    MAX_SIDE = 1200
    h, w = rgb_srgb.shape[:2]
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        rgb_srgb = cv2.resize(
            rgb_srgb,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    score_map, _ = dclp_proposer(
        rgb_srgb,
        max_boxes=max_boxes,
        use_screen_mask=True,
        random_state=random_state,
    )
    score_f = score_map.astype(np.float32) / 255.0
    gate_score = float(score_f.max() / (score_f.mean() + 1e-9))
    return gate_score >= threshold, gate_score, score_map


# -----------------------
# 便捷入口：从 score map 到最终框
# -----------------------
def full_pipeline(
    rgb_srgb: np.ndarray,
    score_map: np.ndarray,
    classifier: ClassifierInference,
    *,
    box_mode: str = "recall",
    occlude_mode: str = "median",
    delta_prob_threshold: float = 0.15,
    delta_logit_threshold: float = 1.0,
    temperature: float = 2.0,
    max_boxes: int = 10,
    use_embedding: bool = True,
    threshold_mode: str = "normal_calibrated",
    global_box_threshold: Optional[float] = None,
    global_image_threshold: Optional[float] = None,
    embedding_drift_threshold: float = 0.005,
    drift_mode: str = "cosine_weighted",
    extract_layer: str = "avgpool",
    reference_boxes_per_proposal: int = 1,
    reference_box_percentile: float = 95.0,
    reference_image_percentile: float = 100.0,
    reference_image_margin: float = 0.0,
    reference_random_seed: int = 42,
    reference_max_attempts: int = 50,
    reference_exclusion_pad: int = 2,
    proposal_min_bc_boxes: int = 8,
    proposal_log_eps: float = 1e-9,
    proposal_bc_threshold: float = 0.555,
    proposal_skew_threshold: float = 0.5,
    spread_mad_threshold: float = 1.0,
    excess_margin: float = 0.0,
    image_gate_threshold: Optional[float] = None,
    use_shape_prior: bool = True,
    shape_prior_min_boxes: int = 4,
    bimodality_threshold: float = 0.555,
    skewness_threshold: float = 0.5,
    use_dclp_gate: bool = False,
    dclp_gate_threshold: float = 12.0,
    use_triple_gate: bool = False,
    otsu_var_ratio_threshold: float = 0.3,
    spatial_cluster_threshold: float = 0.2,
    triple_gate_require_flip: bool = True,
    skip_otsu: bool = False,
    verbose: bool = True,
) -> Tuple[List[Dict], List[Dict], Dict]:
    """
    一站式管线：score map → 候选框 → 分类器验证 → 清洗后框。

    Args:
        rgb_srgb:      sRGB 原图 (HxWx3, float32, [0,1])
        score_map:     缺陷分数图 (HxW, float32, [0,1])
        classifier:    已加载的分类器
        box_mode:      候选框模式 ("recall" 多框 / "precision" 少框)
        use_embedding: 是否使用 embedding drift 作为主判断信号
        threshold_mode:
          - normal_calibrated: 使用外部正常图/图像级校准得到的全局阈值
          - in_image_reference: 使用图内非提议区域参考框估计阈值
          - relative_excess: 图内 excess drift + Otsu
          - spread_mad: spread/MAD 图像 gate + Otsu 框级
        global_box_threshold/global_image_threshold: normal_calibrated 的全局阈值
        embedding_drift_threshold: cos_drift 阈值
        drift_mode:    漂移模式 ("cosine" | "cosine_weighted" | "cosine_log")
        extract_layer:   提取 embedding 的层 ("layer1" | "layer2" | "layer3" | "layer4" | "avgpool")
        reference_*: in_image_reference 的参考框采样与分位数配置
        proposal_*: in_image_reference 的 proposal 自适应分裂配置
        use_dclp_gate: 是否启用 DCLP score map 图像级 gate（默认 False）
        dclp_gate_threshold: DCLP gate 的 max_over_mean 阈值（默认 12.0）
        image_gate_threshold: 旧接口别名，等价于 global_image_threshold
        其余:          传递给 verify_boxes

    Returns:
        kept_boxes, removed_boxes, full_log
    """
    from textile_check import scoremap_to_pseudoboxes

    # Phase 1: score map → boxes
    raw_boxes, box_debug = scoremap_to_pseudoboxes(
        score_map,
        rgb_srgb=rgb_srgb,
        mode=box_mode,
        max_boxes=max_boxes,
        return_debug=True,
    )

    if verbose:
        print(f"[pipeline] Phase 1: score map 产生 {len(raw_boxes)} 个候选框")

    if not raw_boxes:
        return [], [], {"phase1_boxes": 0, "phase2_kept": 0, "phase2_removed": 0}

    if use_dclp_gate:
        is_defect, gate_score, _ = dclp_image_gate(
            rgb_srgb, threshold=dclp_gate_threshold,
        )
        if verbose:
            status = "PASS" if is_defect else "BLOCK"
            print(f"[pipeline] DCLP gate: score={gate_score:.2f} thr={dclp_gate_threshold:.1f} → {status}")
        if not is_defect:
            full_log = {
                "phase1": {"num_boxes": len(raw_boxes)},
                "phase2": {"summary": {
                    "total_boxes": len(raw_boxes),
                    "kept": 0, "removed": len(raw_boxes),
                    "dclp_gate_blocked": True,
                    "dclp_gate_score": gate_score,
                    "dclp_gate_threshold": dclp_gate_threshold,
                }},
            }
            return [], raw_boxes, full_log

    # Phase 2: 分类器验证
    kept, removed, verify_log = verify_boxes(
        rgb_srgb,
        raw_boxes,
        classifier,
        occlude_mode=occlude_mode,
        delta_prob_threshold=delta_prob_threshold,
        delta_logit_threshold=delta_logit_threshold,
        temperature=temperature,
        iterative=True,
        use_embedding=use_embedding,
        threshold_mode=threshold_mode,
        global_box_threshold=global_box_threshold,
        global_image_threshold=global_image_threshold,
        embedding_drift_threshold=embedding_drift_threshold,
        drift_mode=drift_mode,
        extract_layer=extract_layer,
        reference_roi_mask=box_debug.get("roi") if box_debug else None,
        reference_boxes_per_proposal=reference_boxes_per_proposal,
        reference_box_percentile=reference_box_percentile,
        reference_image_percentile=reference_image_percentile,
        reference_image_margin=reference_image_margin,
        reference_random_seed=reference_random_seed,
        reference_max_attempts=reference_max_attempts,
        reference_exclusion_pad=reference_exclusion_pad,
        proposal_min_bc_boxes=proposal_min_bc_boxes,
        proposal_log_eps=proposal_log_eps,
        proposal_bc_threshold=proposal_bc_threshold,
        proposal_skew_threshold=proposal_skew_threshold,
        spread_mad_threshold=spread_mad_threshold,
        excess_margin=excess_margin,
        image_gate_threshold=image_gate_threshold,
        use_shape_prior=use_shape_prior,
        shape_prior_min_boxes=shape_prior_min_boxes,
        bimodality_threshold=bimodality_threshold,
        skewness_threshold=skewness_threshold,
        use_triple_gate=use_triple_gate,
        otsu_var_ratio_threshold=otsu_var_ratio_threshold,
        spatial_cluster_threshold=spatial_cluster_threshold,
        triple_gate_require_flip=triple_gate_require_flip,
        skip_otsu=skip_otsu,
        verbose=verbose,
    )

    full_log = {
        "phase1": {
            "num_boxes": len(raw_boxes),
            "box_debug_t_low": box_debug.get("t_low") if box_debug else None,
            "box_debug_t_high": box_debug.get("t_high") if box_debug else None,
        },
        "phase2": verify_log,
    }
    if use_dclp_gate:
        full_log["dclp_gate"] = {
            "threshold": dclp_gate_threshold,
            "passed": True,
        }

    return kept, removed, full_log


# -----------------------
# CLI
# -----------------------
def main():
    parser = argparse.ArgumentParser(
        description="框验证管线 — 分类器驱动框清洗"
    )
    parser.add_argument("--image", required=True, help="输入图像路径")
    parser.add_argument("--checkpoint", default=None,
                        help="分类器模型权重 (.pth)，不提供则使用 ImageNet 预训练 ResNet18")
    parser.add_argument("--score-dir", default="score_out",
                        help="score map 输出目录 (默认: score_out)")
    parser.add_argument("--output-json", default=None,
                        help="验证日志输出 JSON 路径")
    parser.add_argument("--occlude-mode", choices=["median", "blur"], default="median")
    parser.add_argument("--delta-prob", type=float, default=0.15,
                        help="概率下降阈值 (默认 0.15)")
    parser.add_argument("--delta-logit", type=float, default=1.0,
                        help="logit 下降阈值 (默认 1.0)")
    parser.add_argument("--temperature", type=float, default=2.0,
                        help="softmax 温度 (默认 2.0)")
    parser.add_argument("--use-embedding", action="store_true", default=False,
                        help="启用 embedding drift 模式 (默认关闭)")
    parser.add_argument("--drift-threshold", type=float, default=0.005,
                        help="cos_drift 阈值 (默认 0.005, 仅 --use-embedding 时生效)")
    parser.add_argument("--drift-mode", choices=["cosine", "cosine_weighted", "cosine_log"],
                        default="cosine_weighted",
                        help="drift 模式 (默认 cosine_weighted)")
    parser.add_argument("--extract-layer", choices=["layer1", "layer2", "layer3", "layer4", "avgpool"],
                        default="avgpool",
                        help="提取 embedding 的层 (默认 avgpool)")
    parser.add_argument("--embedding-backbone",
                        choices=["resnet18", "vit_b16", "dinov2_vits14"],
                        default="resnet18",
                        help="用于 embedding drift 的特征 backbone；分类器仍使用 checkpoint 中的二分类模型")
    parser.add_argument("--threshold-mode",
                        choices=["normal_calibrated", "in_image_reference",
                                 "relative_excess", "spread_mad"],
                        default="normal_calibrated",
                        help="端到端阈值模式")
    parser.add_argument("--global-box-threshold", type=float, default=None,
                        help="normal_calibrated: 全局框级阈值")
    parser.add_argument("--global-image-threshold", type=float, default=None,
                        help="normal_calibrated: 全局图像级阈值")
    parser.add_argument("--reference-boxes-per-proposal", type=int, default=1,
                        help="in_image_reference: 每个 proposal 采样多少个参考框")
    parser.add_argument("--reference-box-percentile", type=float, default=95.0,
                        help="in_image_reference: 参考框 drift 的框级分位数阈值")
    parser.add_argument("--reference-image-percentile", type=float, default=100.0,
                        help="in_image_reference: 参考框 drift 的图像级分位数阈值")
    parser.add_argument("--reference-image-margin", type=float, default=0.0,
                        help="in_image_reference: 图像级阈值附加 margin")
    parser.add_argument("--reference-random-seed", type=int, default=42,
                        help="in_image_reference: 参考框采样随机种子")
    parser.add_argument("--reference-max-attempts", type=int, default=50,
                        help="in_image_reference: 每个参考框的最大采样尝试次数")
    parser.add_argument("--reference-exclusion-pad", type=int, default=2,
                        help="in_image_reference: 参考框与 proposal 的最小排斥边界")
    parser.add_argument("--proposal-min-bc-boxes", type=int, default=8,
                        help="in_image_reference: 启用 BC 判形态所需的最少 proposal 数")
    parser.add_argument("--proposal-log-eps", type=float, default=1e-9,
                        help="in_image_reference: log 域数值稳定项")
    parser.add_argument("--proposal-bc-threshold", type=float, default=0.555,
                        help="in_image_reference: proposal 分布 BC 阈值")
    parser.add_argument("--proposal-skew-threshold", type=float, default=0.5,
                        help="in_image_reference: proposal 分布右偏阈值")
    parser.add_argument("--spread-mad-threshold", type=float, default=1.0,
                        help="spread_mad: 图像级 spread/MAD 阈值")
    parser.add_argument("--excess-margin", type=float, default=0.0,
                        help="relative_excess: 图像级 excess 阈值")
    parser.add_argument("--use-dclp-gate", action="store_true", default=False,
                        help="启用 DCLP score map 图像级 gate（Normal-free）")
    parser.add_argument("--dclp-gate-threshold", type=float, default=12.0,
                        help="DCLP gate 的 max_over_mean 阈值（基于 Normal P95）")
    parser.add_argument("--use-triple-gate", action="store_true", default=False,
                        help="启用三道正交关过滤（Otsu方差+空间聚集+iterative flip）")
    parser.add_argument("--otsu-var-ratio-threshold", type=float, default=0.3,
                        help="Triple-Gate Gate1: Otsu 类间/总方差比阈值（默认 0.3，低于此值判为单峰）")
    parser.add_argument("--spatial-cluster-threshold", type=float, default=0.2,
                        help="Triple-Gate Gate2: 框中心平均距离/对角线阈值（默认 0.2）")
    parser.add_argument("--no-triple-gate-flip", action="store_true", default=False,
                        help="Triple-Gate Gate3: 关闭 flip 强制要求（默认开启）")
    parser.add_argument("--no-triple-gate-otsu", action="store_true", default=False,
                        help="Triple-Gate Gate1: 关闭 Otsu 方差检查（无 checkpoint 时自动开启）")

    args = parser.parse_args()

    # 加载分类器
    has_checkpoint = args.checkpoint is not None
    if has_checkpoint:
        clf = ClassifierInference(args.checkpoint, embedding_backbone=args.embedding_backbone)
    else:
        clf = ClassifierInference.from_pretrained(embedding_backbone=args.embedding_backbone)
        if args.use_triple_gate and not args.no_triple_gate_flip:
            print("[INFO] 无 checkpoint，Triple-Gate Gate3 (iterative flip) 自动关闭（分类头未微调）")
            args.no_triple_gate_flip = True
        if args.use_triple_gate and not args.no_triple_gate_otsu:
            print("[INFO] 无 checkpoint，Triple-Gate Gate1 (OtsuVar) 自动关闭（drift 为噪声）")
            args.no_triple_gate_otsu = True

    from textile_check import read_image_to_srgb, compute_defect_score_from_rgb_srgb

    # 读取原图
    rgb_srgb = read_image_to_srgb(args.image)
    score = compute_defect_score_from_rgb_srgb(rgb_srgb, mask=None, use_specular=False)

    kept, removed, log = full_pipeline(
        rgb_srgb, score, clf,
        box_mode="recall",
        occlude_mode=args.occlude_mode,
        delta_prob_threshold=args.delta_prob,
        delta_logit_threshold=args.delta_logit,
        temperature=args.temperature,
        max_boxes=10,
        use_embedding=args.use_embedding,
        threshold_mode=args.threshold_mode,
        global_box_threshold=args.global_box_threshold,
        global_image_threshold=args.global_image_threshold,
        embedding_drift_threshold=args.drift_threshold,
        drift_mode=args.drift_mode,
        extract_layer=args.extract_layer,
        reference_boxes_per_proposal=args.reference_boxes_per_proposal,
        reference_box_percentile=args.reference_box_percentile,
        reference_image_percentile=args.reference_image_percentile,
        reference_image_margin=args.reference_image_margin,
        reference_random_seed=args.reference_random_seed,
        reference_max_attempts=args.reference_max_attempts,
        reference_exclusion_pad=args.reference_exclusion_pad,
        proposal_min_bc_boxes=args.proposal_min_bc_boxes,
        proposal_log_eps=args.proposal_log_eps,
        proposal_bc_threshold=args.proposal_bc_threshold,
        proposal_skew_threshold=args.proposal_skew_threshold,
        spread_mad_threshold=args.spread_mad_threshold,
        excess_margin=args.excess_margin,
        use_dclp_gate=args.use_dclp_gate,
        dclp_gate_threshold=args.dclp_gate_threshold,
        use_triple_gate=args.use_triple_gate,
        otsu_var_ratio_threshold=args.otsu_var_ratio_threshold,
        spatial_cluster_threshold=args.spatial_cluster_threshold,
        triple_gate_require_flip=not args.no_triple_gate_flip,
        skip_otsu=args.no_triple_gate_otsu,
        verbose=True,
    )

    print(f"\n{'='*50}")
    print(f"结果: {len(kept)} 保留 / {len(removed)} 剔除 / {len(kept)+len(removed)} 总计")
    for i, b in enumerate(kept):
        print(f"  [KEPT] 保留框 {i}: ({b['x1']},{b['y1']})-({b['x2']},{b['y2']}), conf={b.get('conf',0):.4f}")
    for i, b in enumerate(removed):
        status = [e["status"] for e in log.get("phase2", {}).get("per_box", [])
                  if e["box"] is b]
        print(f"  [REMOVED] 剔除框 {i}: ({b['x1']},{b['y1']})-({b['x2']},{b['y2']}), "
              f"reason={status[0] if status else 'unknown'}")

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2, default=str)
        print(f"\n验证日志已保存至: {args.output_json}")


if __name__ == "__main__":
    main()
