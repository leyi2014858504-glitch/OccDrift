#!/usr/bin/env python3
"""
Textile Defect Detection - sRGB Pipeline (merged)

Requirements: rawpy, opencv-python, numpy, scipy, imageio

核心创新保持不变：
- Lab空间 + 局部统计(delta_ab) + 高频能量(laplace) + 亮度自适应色度归一(norm_chroma)
- mask内加权局部均值、mask内percentile归一化
- 高光项(spec_mask)可选开关（默认关闭）

改动点：
- 输入统一为 sRGB：RAW 通过 rawpy 渲染到 sRGB；JPEG 直接读取为 sRGB
- 计算Lab时先把 sRGB 解码到线性RGB，再复用原先 linear->Lab->score 的核心流程
- RAW 的 bright/exp_shift/exp_preserve_highlights 暴露为 CLI 参数
"""

import os
import argparse
import glob
from pathlib import Path

import rawpy
import cv2
import numpy as np
from scipy import ndimage
import imageio

EPS = 1e-6


# -----------------------
# sRGB <-> linear helpers
# -----------------------
def srgb_to_linear(srgb):
    """srgb: float32 in [0,1] -> linear RGB in [0,1]"""
    srgb = np.clip(srgb.astype(np.float32), 0.0, 1.0)
    mask = srgb <= 0.04045
    lin = np.empty_like(srgb, dtype=np.float32)
    lin[mask] = srgb[mask] / 12.92
    lin[~mask] = ((srgb[~mask] + 0.055) / 1.055) ** 2.4
    return lin


# -----------------------
# IO: RAW/JPEG to sRGB
# -----------------------
def read_raw_to_srgb(
    path_raw,
    output_bps=16,
    bright=1.0,
    exp_shift=2.0,
    exp_preserve_highlights=0.5,
    no_auto_bright=True,
):
    """
    读取RAW并输出 sRGB (0-1).
    - exp_shift: 线性曝光补偿（rawpy/LibRaw支持），配合 exp_preserve_highlights 可做一定高光保护
    - bright: 全局亮度缩放（更“线性可控”）
    """
    with rawpy.imread(path_raw) as raw:
        kwargs = dict(
            use_camera_wb=True,
            output_color=rawpy.ColorSpace.sRGB,
            output_bps=output_bps,
            no_auto_bright=bool(no_auto_bright),
            bright=float(bright),
        )

        # None 表示不启用曝光补偿
        if exp_shift is not None:
            kwargs["exp_shift"] = float(exp_shift)
            kwargs["exp_preserve_highlights"] = float(exp_preserve_highlights)

        rgb = raw.postprocess(**kwargs)

    denom = 65535.0 if output_bps == 16 else 255.0
    rgb = rgb.astype(np.float32) / denom
    return np.clip(rgb, 0.0, 1.0)


def read_image_to_srgb(path_img):
    """读取JPEG/PNG/TIFF等并输出 sRGB (0-1)."""
    img = cv2.imread(path_img)
    if img is None:
        raise ValueError(f"无法读取图像: {path_img}")
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    return np.clip(img, 0.0, 1.0)


# -----------------------
# linear RGB -> Lab
# -----------------------
def rgb_to_lab_linear(rgb_linear):
    """
    将线性RGB转换为Lab颜色空间（D65白点）。
    rgb_linear: float32, [0,1]
    """
    M = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    h, w, _ = rgb_linear.shape
    rgb_flat = rgb_linear.reshape(-1, 3)
    xyz = (M @ rgb_flat.T).T

    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz = xyz / white

    def f(t):
        mask = t > 0.008856
        ft = np.empty_like(t, dtype=np.float32)
        ft[mask] = t[mask] ** (1.0 / 3.0)
        ft[~mask] = 7.787 * t[~mask] + 16.0 / 116.0
        return ft

    fxyz = f(xyz)
    L = (116.0 * fxyz[:, 1] - 16.0).reshape(h, w)
    a = (500.0 * (fxyz[:, 0] - fxyz[:, 1])).reshape(h, w)
    b = (200.0 * (fxyz[:, 1] - fxyz[:, 2])).reshape(h, w)
    return L, a, b


def local_mean(img, sigma=15, mask=None):
    """
    计算局部均值（高斯滤波）。
    若提供 mask，则仅在 mask 内做加权均值：G(img*mask)/G(mask)，避免 mask 外影响 mask 内。
    """
    img = img.astype(np.float32)
    if mask is None:
        return ndimage.gaussian_filter(img, sigma=sigma)

    m = np.asarray(mask, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError("mask must be HxW")
    if img.shape[:2] != m.shape:
        raise ValueError(f"mask shape {m.shape} != image shape {img.shape[:2]}")

    num = ndimage.gaussian_filter(img * m, sigma=sigma)
    den = ndimage.gaussian_filter(m, sigma=sigma)
    return num / (den + EPS)


# -----------------------
# Core: compute score (keep your innovation)
# -----------------------
def compute_defect_score_from_rgb_linear(
    rgb_linear,
    mask=None,
    use_specular=False,
    use_brightness_residual=True,
    w5_brightness_weight=0.5,
    brightness_sigma=7,
    chroma_thresh=5.0,
    L_min=1.0,
    use_variance_anomaly=True,
    w6_variance_weight=0.8,
    use_sobel=True,
    w7_sobel_weight=0.8,
    skip_final_norm=False,
):
    """
    从线性RGB计算缺陷分数图（核心创新保持不变）

    Args:
        skip_final_norm: 若 True，跳过最后的 min-max 归一化，返回原始加权和，
                         保留跨图可比性
        use_brightness_residual: 是否加入局部亮度残差项 r_L = |L - G(L)| / (G(L) + eps)
        w5_brightness_weight:   亮度残差项权重
        brightness_sigma:       亮度局部平滑的sigma
    """
    if rgb_linear.ndim != 3 or rgb_linear.shape[2] != 3:
        raise ValueError("rgb_linear必须是HxWx3的RGB图像")

    h, w, _ = rgb_linear.shape

    if mask is None:
        mask = np.ones((h, w), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError(f"mask形状{mask.shape}与图像形状{(h, w)}不匹配")

    L, a, b = rgb_to_lab_linear(rgb_linear)

    L_safe = np.maximum(L, L_min)

    chroma = np.sqrt(a.astype(np.float32) ** 2 + b.astype(np.float32) ** 2)
    norm_chroma = chroma / (L_safe + EPS)

    chroma_weight = np.ones_like(chroma, dtype=np.float32)
    low_chroma = chroma < chroma_thresh
    chroma_weight[low_chroma] = chroma[low_chroma] / max(chroma_thresh, EPS)
    norm_chroma = norm_chroma * chroma_weight

    a_local = local_mean(a, sigma=9, mask=mask)
    b_local = local_mean(b, sigma=9, mask=mask)
    delta_ab = np.sqrt((a - a_local) ** 2 + (b - b_local) ** 2).astype(np.float32)

    lap = np.abs(ndimage.laplace(L.astype(np.float32)))
    lap_s = ndimage.gaussian_filter(lap, sigma=1).astype(np.float32)

    sobel_x = np.abs(cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    sobel_max = np.maximum(sobel_x, sobel_y)
    sobel_dir = ndimage.gaussian_filter(sobel_max, sigma=1).astype(np.float32)

    if use_specular:
        local_mean_L = local_mean(L, sigma=5, mask=mask)
        spec_mask = np.maximum(0.0, (L - local_mean_L)).astype(np.float32)
    else:
        spec_mask = np.zeros_like(L, dtype=np.float32)

    res_L = None
    if use_brightness_residual:
        local_L = local_mean(L, sigma=brightness_sigma, mask=mask)
        res_L = np.abs(L - local_L).astype(np.float32) / (local_L + EPS)

    delta_L_var = None
    if use_variance_anomaly:
        L_sq = (L.astype(np.float32)) ** 2
        local_L_sq = local_mean(L_sq, sigma=brightness_sigma, mask=mask)
        local_L_mean = local_mean(L.astype(np.float32), sigma=brightness_sigma, mask=mask)
        local_var_L = np.maximum(local_L_sq - local_L_mean ** 2, 0).astype(np.float32)
        global_var_mean = float(np.mean(local_var_L[mask])) if np.any(mask) else 0.0
        delta_L_var = np.abs(local_var_L - global_var_mean).astype(np.float32)

    def masked_percentile(arr, p):
        v = arr[mask]
        if v.size == 0:
            return 1.0
        return float(np.percentile(v, p))

    norm_chroma_98 = masked_percentile(norm_chroma, 98)
    delta_ab_98 = masked_percentile(delta_ab, 98)
    lap_s_98 = masked_percentile(lap_s, 98)
    spec_98 = masked_percentile(spec_mask, 98) if use_specular else 1.0
    res_L_98 = masked_percentile(res_L, 98) if use_brightness_residual else 1.0
    delta_L_var_98 = masked_percentile(delta_L_var, 98) if use_variance_anomaly else 1.0
    sobel_dir_98 = masked_percentile(sobel_dir, 98) if use_sobel else 1.0

    w1, w2, w3, w4 = 1.0, 1.2, 0.6, 0.8

    score = np.zeros((h, w), dtype=np.float32)
    score[mask] = (
        w1 * (norm_chroma[mask] / (norm_chroma_98 + EPS))
        + w2 * (delta_ab[mask] / (delta_ab_98 + EPS))
        + w3 * (lap_s[mask] / (lap_s_98 + EPS))
    )

    if use_brightness_residual:
        score[mask] += w5_brightness_weight * (res_L[mask] / (res_L_98 + EPS))

    if use_variance_anomaly:
        score[mask] += w6_variance_weight * (delta_L_var[mask] / (delta_L_var_98 + EPS))

    if use_specular:
        score[mask] += w4 * (spec_mask[mask] / (spec_98 + EPS))

    if use_sobel:
        score[mask] += w7_sobel_weight * (sobel_dir[mask] / (sobel_dir_98 + EPS))

    # 归一化到0-1（仅在mask内）
    if not skip_final_norm and np.any(mask):
        smin = float(score[mask].min())
        smax = float(score[mask].max())
        if smax > smin:
            score[mask] = (score[mask] - smin) / (smax - smin + EPS)

    score[~mask] = 0.0
    if skip_final_norm:
        return score
    return np.clip(score, 0.0, 1.0)


def compute_defect_score_from_rgb_srgb(
    rgb_srgb,
    mask=None,
    use_specular=False,
    use_brightness_residual=True,
    w5_brightness_weight=0.5,
    brightness_sigma=7,
    chroma_thresh=5.0,
    L_min=1.0,
    use_variance_anomaly=True,
    w6_variance_weight=0.8,
    use_sobel=True,
    w7_sobel_weight=0.8,
    skip_final_norm=False,
):
    rgb_linear = srgb_to_linear(rgb_srgb)
    return compute_defect_score_from_rgb_linear(
        rgb_linear,
        mask=mask,
        use_specular=use_specular,
        use_brightness_residual=use_brightness_residual,
        w5_brightness_weight=w5_brightness_weight,
        brightness_sigma=brightness_sigma,
        chroma_thresh=chroma_thresh,
        L_min=L_min,
        use_variance_anomaly=use_variance_anomaly,
        w6_variance_weight=w6_variance_weight,
        use_sobel=use_sobel,
        w7_sobel_weight=w7_sobel_weight,
        skip_final_norm=skip_final_norm,
    )


# -----------------------
# Save / Process
# -----------------------
def save_score_map(score, output_path, output_format="png16"):
    score = np.clip(score, 0.0, 1.0)

    if output_format == "png8":
        imageio.imwrite(output_path, (score * 255).astype(np.uint8))
    elif output_format == "png16":
        imageio.imwrite(output_path, (score * 65535).astype(np.uint16))
    elif output_format == "tiff16":
        imageio.imwrite(output_path, (score * 65535).astype(np.uint16), format="TIFF")
    else:
        raise ValueError(f"不支持的输出格式: {output_format}")

import json
from typing import List, Dict, Optional, Tuple

def _to_uint8(img01: np.ndarray) -> np.ndarray:
    img01 = np.clip(img01, 0.0, 1.0)
    return (img01 * 255.0 + 0.5).astype(np.uint8)

def estimate_foreground_mask_from_srgb(rgb_srgb: np.ndarray,
                                      close_ksize: int = 11,
                                      min_fg_area_ratio: float = 0.05) -> np.ndarray:
    """
    粗略估计前景(衣服)mask：适用于“主体在中心、背景较干净”的情况。
    返回 uint8 mask: 0/1
    """
    # 灰度
    gray = (0.299 * rgb_srgb[..., 0] + 0.587 * rgb_srgb[..., 1] + 0.114 * rgb_srgb[..., 2]).astype(np.float32)
    g8 = _to_uint8(gray)

    # Otsu 自动阈值（在很多“深背景+亮主体”的情况下够用）
    # 若背景更亮，可根据结果面积比例自动反转
    _, m = cv2.threshold(g8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    H, W = m.shape
    if m.sum() < min_fg_area_ratio * H * W:
        m = 1 - m

    # 闭运算填洞
    if close_ksize and close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k, iterations=1)

    # 仅保留最大连通域，避免把背景杂块当成前景
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if num <= 1:
        return m.astype(np.uint8)

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_id = 1 + int(np.argmax(areas))
    fg = (labels == max_id).astype(np.uint8)
    return fg

def erode_mask(mask01: np.ndarray, erode_ksize: int = 15, erode_iter: int = 1) -> np.ndarray:
    """把前景mask向内收缩，减少“外轮廓高亮”造成的大框。"""
    if erode_ksize <= 1 or erode_iter <= 0:
        return mask01.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_ksize, erode_ksize))
    return cv2.erode(mask01.astype(np.uint8), k, iterations=erode_iter)

def hysteresis_grow(score: np.ndarray,
                    t_low: float,
                    t_high: float,
                    roi_mask01: Optional[np.ndarray] = None) -> np.ndarray:
    """
    双阈值连通生长：只保留与高阈值种子连通的低阈值区域。
    返回 uint8 mask: 0/1
    """
    s = np.clip(score.astype(np.float32), 0.0, 1.0)
    low = (s >= float(t_low)).astype(np.uint8)
    high = (s >= float(t_high)).astype(np.uint8)

    if roi_mask01 is not None:
        r = (roi_mask01 > 0).astype(np.uint8)
        low = low & r
        high = high & r

    num, labels, stats, _ = cv2.connectedComponentsWithStats(low, connectivity=8)
    if num <= 1:
        return np.zeros_like(low, dtype=np.uint8)

    keep = np.zeros(num, dtype=bool)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area <= 0:
            continue
        lab_patch = labels[y:y+h, x:x+w]
        high_patch = high[y:y+h, x:x+w]
        if np.any((lab_patch == i) & (high_patch > 0)):
            keep[i] = True

    out = np.isin(labels, np.where(keep)[0]).astype(np.uint8)
    return out

def cleanup_mask(mask01: np.ndarray,
                 open_iter: int = 1,
                 close_iter: int = 1,
                 dilate_iter: int = 1,
                 ksize: int = 3) -> np.ndarray:
    """开运算去噪、闭运算补洞、轻微膨胀让框更“包住缺陷”。"""
    m = mask01.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if open_iter > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=int(open_iter))
    if close_iter > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=int(close_iter))
    if dilate_iter > 0:
        m = cv2.dilate(m, k, iterations=int(dilate_iter))
    return m

def boxes_nms(boxes: List[Dict], iou_thr: float = 0.4) -> List[Dict]:
    """对axis-aligned bbox做NMS。boxes里需包含x1,y1,x2,y2,conf。"""
    if not boxes:
        return []

    def iou(b1, b2):
        xa = max(b1["x1"], b2["x1"]); ya = max(b1["y1"], b2["y1"])
        xb = min(b1["x2"], b2["x2"]); yb = min(b1["y2"], b2["y2"])
        inter = max(0, xb - xa + 1) * max(0, yb - ya + 1)
        a1 = (b1["x2"] - b1["x1"] + 1) * (b1["y2"] - b1["y1"] + 1)
        a2 = (b2["x2"] - b2["x1"] + 1) * (b2["y2"] - b2["y1"] + 1)
        return inter / float(a1 + a2 - inter + 1e-6)

    boxes = sorted(boxes, key=lambda d: d["conf"], reverse=True)
    keep = []
    for b in boxes:
        ok = True
        for k in keep:
            if iou(b, k) > iou_thr:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep

def scoremap_to_pseudoboxes(score: np.ndarray,
                            rgb_srgb: Optional[np.ndarray] = None,
                            mode: str = "precision",
                            max_boxes: int = 3,
                            smooth_ksize: int = 5,
                            q_high: float = 99.7,
                            q_low: float = 98.0,
                            min_area: int = 30,
                            max_area_ratio: float = 0.15,
                            min_mean: float = 0.15,
                            min_high_ratio: float = 0.05,
                            inner_roi_erode_ksize: int = 21,
                            inner_roi_erode_iter: int = 1,
                            nms_iou: float = 0.4,
                            return_debug: bool = False) -> Tuple[List[Dict], Optional[Dict]]:
    """
    输入：
      score: HxW float32 [0,1]
      rgb_srgb: 可选，若提供可用于估计衣服前景mask并内缩成ROI
      mode:
        - "precision": 少框、高精度（默认）
        - "recall": 多框、高召回（用于学术对比）
    输出：
      boxes: list of dict(x1,y1,x2,y2, conf, area, mean, high_ratio)
      debug: (可选) 中间mask/阈值
    """
    H, W = score.shape[:2]
    s = np.clip(score.astype(np.float32), 0.0, 1.0)

    # 模式预设：recall更激进，precision更保守
    if mode == "recall":
        q_high_, q_low_ = min(q_high, 99.0), min(q_low, 96.0)
        max_boxes_ = max(max_boxes, 10)
        min_mean_ = min(min_mean, 0.10)
        min_high_ratio_ = min(min_high_ratio, 0.02)
        max_area_ratio_ = max(max_area_ratio, 0.30)
    else:
        q_high_, q_low_ = q_high, q_low
        max_boxes_ = max_boxes
        min_mean_ = min_mean
        min_high_ratio_ = min_high_ratio
        max_area_ratio_ = max_area_ratio

    # 0) smooth
    if smooth_ksize and smooth_ksize > 1:
        s_s = cv2.GaussianBlur(s, (smooth_ksize, smooth_ksize), 0)
    else:
        s_s = s

    # 1) ROI（可选但强烈建议：抑制衣服外轮廓巨框）
    roi = None
    if rgb_srgb is not None:
        fg = estimate_foreground_mask_from_srgb(rgb_srgb)
        roi = erode_mask(fg, erode_ksize=inner_roi_erode_ksize, erode_iter=inner_roi_erode_iter)

    # 2) percentiles -> thresholds
    t_high = float(np.percentile(s_s, q_high_))
    t_low = float(np.percentile(s_s, q_low_))
    # 防止t_low>=t_high
    t_low = min(t_low, t_high * 0.95)

    # 3) hysteresis grow + morphology cleanup
    grown = hysteresis_grow(s_s, t_low=t_low, t_high=t_high, roi_mask01=roi)
    grown = cleanup_mask(grown, open_iter=1, close_iter=1, dilate_iter=1, ksize=3)

    # 4) components -> boxes
    num, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    max_area = int(H * W * max_area_ratio_)
    boxes = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < int(min_area) or area > max_area:
            continue

        comp = (labels[y:y+h, x:x+w] == i)
        patch = s_s[y:y+h, x:x+w]
        vals = patch[comp]
        if vals.size == 0:
            continue

        mean_score = float(vals.mean())
        high_ratio = float((vals >= t_high).mean())

        if mean_score < float(min_mean_):
            continue
        if high_ratio < float(min_high_ratio_):
            continue

        x1, y1, x2, y2 = int(x), int(y), int(x + w - 1), int(y + h - 1)
        conf = mean_score * np.log1p(area)  # 简单可调的box置信度
        boxes.append(dict(x1=x1, y1=y1, x2=x2, y2=y2,
                          conf=float(conf), area=int(area),
                          mean=mean_score, high_ratio=high_ratio))

    # 5) NMS + topK
    boxes = sorted(boxes, key=lambda d: d["conf"], reverse=True)
    boxes = boxes_nms(boxes, iou_thr=float(nms_iou))
    boxes = boxes[:int(max_boxes_)]

    debug = None
    if return_debug:
        debug = dict(t_low=t_low, t_high=t_high,
                     roi=roi, grown=grown)
    return boxes, debug

def draw_boxes_on_image(rgb_srgb: np.ndarray, boxes: List[Dict]) -> np.ndarray:
    """在RGB图上画框（返回uint8 RGB）。"""
    img = (np.clip(rgb_srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).copy()
    for b in boxes:
        cv2.rectangle(img, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (255, 0, 0), 2)
        txt = f'{b["conf"]:.2f}'
        cv2.putText(img, txt, (b["x1"], max(0, b["y1"] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
    return img

def save_boxes_json(boxes: List[Dict], json_path: str) -> None:
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(boxes, f, ensure_ascii=False, indent=2)

# ---------------------------
# 后续清洗的“接口工具”（可先留着）
# ---------------------------

def box_to_mask(box: Dict, shape_hw: Tuple[int, int]) -> np.ndarray:
    """把box变成0/1 mask。"""
    H, W = shape_hw
    m = np.zeros((H, W), dtype=np.uint8)
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
    m[y1:y2+1, x1:x2+1] = 1
    return m

def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    """二值mask IoU。"""
    a = (m1 > 0); b = (m2 > 0)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / (union + 1e-6))

def occlude_box(rgb_srgb: np.ndarray, box: Dict, mode: str = "mean") -> np.ndarray:
    """
    遮挡一致性：把框内区域替换为局部均值/模糊/噪声之一。
    mode:
      - "mean": 用框边界附近的均值填充（较稳）
      - "blur": 仅对框内做强模糊
    """
    out = rgb_srgb.copy()
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
    patch = out[y1:y2+1, x1:x2+1, :]

    if mode == "blur":
        k = 31 if min(patch.shape[:2]) >= 31 else (max(3, (min(patch.shape[:2]) // 2) * 2 + 1))
        patch2 = cv2.GaussianBlur(patch, (k, k), 0)
        out[y1:y2+1, x1:x2+1, :] = patch2
        return out

    # mean：用“框外一圈”的均值更像“去掉线索”
    pad = 5
    xa = max(0, x1 - pad); xb = min(out.shape[1], x2 + 1 + pad)
    ya = max(0, y1 - pad); yb = min(out.shape[0], y2 + 1 + pad)
    ring = out[ya:yb, xa:xb, :].reshape(-1, 3)
    fill = ring.mean(axis=0).astype(np.float32)
    out[y1:y2+1, x1:x2+1, :] = fill[None, None, :]
    return out

def process_single_image(
    input_path,
    output_path,
    use_specular=False,
    use_brightness_residual=True,
    w5_brightness_weight=0.5,
    output_format="png16",
    raw_bright=1.0,
    raw_exp_shift=2.0,
    raw_exp_preserve_highlights=0.5,
    raw_no_auto_bright=True,
):
    print(f"处理: {input_path}")
    ext = Path(input_path).suffix.lower()

    if ext in [".raw", ".dng", ".cr2", ".nef", ".arw"]:
        rgb_srgb = read_raw_to_srgb(
            input_path,
            output_bps=16,
            bright=raw_bright,
            exp_shift=raw_exp_shift,
            exp_preserve_highlights=raw_exp_preserve_highlights,
            no_auto_bright=raw_no_auto_bright,
        )
    elif ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]:
        rgb_srgb = read_image_to_srgb(input_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

    score = compute_defect_score_from_rgb_srgb(
        rgb_srgb, mask=None, use_specular=use_specular,
        use_brightness_residual=use_brightness_residual,
        w5_brightness_weight=w5_brightness_weight,
    )
    save_score_map(score, output_path, output_format)
    print(f"保存到: {output_path}")


def batch_process(
    input_dir,
    output_dir,
    use_specular=False,
    use_brightness_residual=True,
    w5_brightness_weight=0.5,
    output_format="png16",
    raw_bright=1.0,
    raw_exp_shift=2.0,
    raw_exp_preserve_highlights=0.5,
    raw_no_auto_bright=True,
):
    supported_exts = [
        ".raw", ".dng", ".cr2", ".nef", ".arw",
        ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif",
    ]

    input_files = []
    for ext in supported_exts:
        input_files += glob.glob(os.path.join(input_dir, f"*{ext}"))
        input_files += glob.glob(os.path.join(input_dir, f"*{ext.upper()}"))

    input_files = sorted(set(os.path.normpath(p) for p in input_files))
    if not input_files:
        print(f"未在 {input_dir} 找到支持的图像文件")
        return

    print(f"找到 {len(input_files)} 个图像文件")
    os.makedirs(output_dir, exist_ok=True)

    for input_path in input_files:
        try:
            input_name = Path(input_path).stem
            # 输出扩展名
            if output_format in ["png8", "png16"]:
                ext_out = "png"
            else:
                ext_out = "tiff"
            output_file = os.path.join(output_dir, f"{input_name}_score.{ext_out}")

            process_single_image(
                input_path,
                output_file,
                use_specular=use_specular,
                use_brightness_residual=use_brightness_residual,
                w5_brightness_weight=w5_brightness_weight,
                output_format=output_format,
                raw_bright=raw_bright,
                raw_exp_shift=raw_exp_shift,
                raw_exp_preserve_highlights=raw_exp_preserve_highlights,
                raw_no_auto_bright=raw_no_auto_bright,
            )
        except Exception as e:
            print(f"处理 {input_path} 时出错: {e}")
            continue


def main():
    parser = argparse.ArgumentParser(description="纺织品缺陷检测 - sRGB批处理工具")
    parser.add_argument("input", help="输入目录或单个图像文件")
    parser.add_argument("-o", "--output", help="输出目录或文件（默认: input同级output）")

    parser.add_argument("--specular", action="store_true",
                        help="启用高光检测项（默认关闭，可能误检反光）")
    parser.add_argument("--no-brightness", action="store_true",
                        help="关闭局部亮度残差项（默认开启）")
    parser.add_argument("--brightness-weight", type=float, default=0.5,
                        help="亮度残差权重 w5（默认 0.5）")

    parser.add_argument("--format", choices=["png8", "png16", "tiff16"], default="png16",
                        help="输出格式（默认: png16）")

    # RAW exposure controls
    parser.add_argument("--raw-bright", type=float, default=1.0,
                        help="RAW渲染亮度缩放 bright（默认1.0）")
    parser.add_argument("--raw-exp-shift", type=float, default=2.0,
                        help="RAW曝光补偿 exp_shift（默认2.0；设为0则相当于不提亮）")
    parser.add_argument("--raw-exp-preserve-highlights", type=float, default=0.5,
                        help="曝光补偿时的高光保护 exp_preserve_highlights（0-1，默认0.5）")
    parser.add_argument("--raw-auto-bright", action="store_true",
                        help="启用rawpy自动亮度（默认关闭；开启后更像相机JPEG但可重复性差一些）")

    args = parser.parse_args()

    input_path = args.input

    if args.output:
        output_path = args.output
    else:
        if os.path.isdir(input_path):
            output_path = os.path.join(input_path, "..", "output")
        else:
            output_path = os.path.join(os.path.dirname(input_path), "output")

    raw_no_auto_bright = not args.raw_auto_bright
    use_brightness = not args.no_brightness

    if os.path.isdir(input_path):
        batch_process(
            input_path,
            output_path,
            use_specular=args.specular,
            use_brightness_residual=use_brightness,
            w5_brightness_weight=args.brightness_weight,
            output_format=args.format,
            raw_bright=args.raw_bright,
            raw_exp_shift=args.raw_exp_shift,
            raw_exp_preserve_highlights=args.raw_exp_preserve_highlights,
            raw_no_auto_bright=raw_no_auto_bright,
        )
    elif os.path.isfile(input_path):
        if os.path.isdir(output_path):
            os.makedirs(output_path, exist_ok=True)
            input_name = Path(input_path).stem
            ext_out = "png" if args.format in ["png8", "png16"] else "tiff"
            output_file = os.path.join(output_path, f"{input_name}_score.{ext_out}")
        else:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            output_file = output_path

        process_single_image(
            input_path,
            output_file,
            use_specular=args.specular,
            use_brightness_residual=use_brightness,
            w5_brightness_weight=args.brightness_weight,
            output_format=args.format,
            raw_bright=args.raw_bright,
            raw_exp_shift=args.raw_exp_shift,
            raw_exp_preserve_highlights=args.raw_exp_preserve_highlights,
            raw_no_auto_bright=raw_no_auto_bright,
        )
    else:
        print(f"错误: {input_path} 不是有效的文件或目录")


if __name__ == "__main__":
    main()
