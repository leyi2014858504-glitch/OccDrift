#!/usr/bin/env python3
"""
Evaluation & Ablation Framework

指标体系：
  1. Image AUROC  — 分类器图像级检测质量
  2. Pixel AUROC  — score map 定位质量（逐像素）
  3. Box-level Recall / Precision / F1 @IoU0.5 — 框级检测质量

消融实验三档：
  A. 仅 score map（无画框，纯像素级）
  B. score map + 伪框（scoremap_to_pseudoboxes，无分类器验证）
  C. score map + 伪框 + 遮挡验证（完整管线）

标注格式 (JSON)：
  {
    "image_name.jpg": {
      "label": "defect" | "normal",
      "boxes": [[x1, y1, x2, y2], ...]   // 可为空
    },
    ...
  }

Requirements: torch, opencv-python, numpy
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import cv2

from classifier import ClassifierInference, DEFECT_IDX
from textile_check import (
    read_image_to_srgb,
    compute_defect_score_from_rgb_srgb,
    scoremap_to_pseudoboxes,
)
from verify_pipeline import full_pipeline


# -----------------------
# IoU 工具
# -----------------------
def box_iou(b1: Tuple[int, int, int, int],
            b2: Tuple[int, int, int, int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    a1 = (b1[2] - b1[0] + 1) * (b1[3] - b1[1] + 1)
    a2 = (b2[2] - b2[0] + 1) * (b2[3] - b2[1] + 1)
    return float(inter / (a1 + a2 - inter + 1e-6))


def merge_gt_boxes(
    gt_boxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.3,
) -> List[Tuple[int, int, int, int]]:
    """合并高度重叠的 GT 框，每个缺陷保留一个框。用于构建干净的训练/评估数据。"""
    if len(gt_boxes) <= 1:
        return list(gt_boxes)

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
            if box_iou(gt_boxes[i], gt_boxes[j]) >= iou_threshold:
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    merged = []
    for indices in groups.values():
        x1 = min(gt_boxes[i][0] for i in indices)
        y1 = min(gt_boxes[i][1] for i in indices)
        x2 = max(gt_boxes[i][2] for i in indices)
        y2 = max(gt_boxes[i][3] for i in indices)
        merged.append((x1, y1, x2, y2))
    return merged


def match_boxes(pred_boxes: List[Dict],
                gt_boxes: List[Tuple[int, int, int, int]],
                iou_threshold: float = 0.5) -> Tuple[int, int, int]:
    """
    贪心匹配：每个 gt_box 最多匹配一个 pred_box。

    Returns:
        tp: 正确检测数
        fp: 误检数
        fn: 漏检数
    """
    if not gt_boxes and not pred_boxes:
        return 0, 0, 0
    if not gt_boxes:
        return 0, len(pred_boxes), 0
    if not pred_boxes:
        return 0, 0, len(gt_boxes)

    pred_tuples = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in pred_boxes]
    matched_gt = set()
    tp = 0

    pred_sorted = sorted(
        enumerate(pred_tuples),
        key=lambda x: pred_boxes[x[0]].get("conf", 0.0),
        reverse=True,
    )

    for pi, pb in pred_sorted:
        best_iou = 0.0
        best_gi = -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(pb, gb)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_threshold and best_gi >= 0:
            tp += 1
            matched_gt.add(best_gi)

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def match_boxes_defect_level(
    pred_boxes: List[Dict],
    gt_boxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.5,
    merge_iou: float = 0.3,
) -> Dict:
    """
    缺陷级匹配：将重叠 GT 框归为同一缺陷组。

    - Recall = 被检测到的缺陷数 / 总缺陷数  （缺陷级）
    - Precision = 正确预测数 / 总预测数        （框级，同一缺陷的重复预测算 FP）

    Returns:
        dict: precision, recall, f1, tp_box, fp_box, fn_defect, num_defects, num_gt_boxes
    """
    if not gt_boxes and not pred_boxes:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "tp_box": 0, "fp_box": 0, "fn_defect": 0,
                "num_defects": 0, "num_gt_boxes": 0}
    if not gt_boxes:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "tp_box": 0, "fp_box": len(pred_boxes), "fn_defect": 0,
                "num_defects": 0, "num_gt_boxes": 0}
    if not pred_boxes:
        n_defects = len(_group_gt_boxes(gt_boxes, merge_iou))
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                "tp_box": 0, "fp_box": 0, "fn_defect": n_defects,
                "num_defects": n_defects, "num_gt_boxes": len(gt_boxes)}

    box_to_defect = _group_gt_boxes(gt_boxes, merge_iou)
    detected_defects: set = set()
    matched_gt: set = set()
    tp_box = 0

    pred_tuples = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in pred_boxes]
    pred_sorted = sorted(
        enumerate(pred_tuples),
        key=lambda x: pred_boxes[x[0]].get("conf", 0.0),
        reverse=True,
    )

    for pi, pb in pred_sorted:
        best_iou = 0.0
        best_gi = -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(pb, gb)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_threshold and best_gi >= 0:
            defect_id = box_to_defect[best_gi]
            if defect_id not in detected_defects:
                detected_defects.add(defect_id)
                tp_box += 1
            matched_gt.add(best_gi)

    fp_box = len(pred_boxes) - tp_box
    num_defects = len(set(box_to_defect))
    fn_defect = num_defects - len(detected_defects)

    precision = tp_box / (tp_box + fp_box) if (tp_box + fp_box) > 0 else 0.0
    recall = len(detected_defects) / num_defects if num_defects > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp_box": tp_box,
        "fp_box": fp_box,
        "fn_defect": fn_defect,
        "num_defects": num_defects,
        "num_gt_boxes": len(gt_boxes),
    }


def _group_gt_boxes(
    gt_boxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.3,
) -> List[int]:
    """将重叠 GT 框归为同一缺陷组，返回每个框的缺陷组 ID。"""
    n = len(gt_boxes)
    if n <= 1:
        return list(range(n))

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
            if box_iou(gt_boxes[i], gt_boxes[j]) >= iou_threshold:
                union(i, j)

    roots = sorted(set(find(i) for i in range(n)))
    root_to_id = {r: idx for idx, r in enumerate(roots)}
    return [root_to_id[find(i)] for i in range(n)]


# -----------------------
# Pixel AUROC
# -----------------------
def compute_pixel_auroc(score_map: np.ndarray,
                        gt_mask: np.ndarray) -> float:
    """
    逐像素 AUROC：score_map 为预测分数，gt_mask 为二值标注。

    Args:
        score_map: HxW float32 [0,1]
        gt_mask:   HxW uint8/bool, 1=缺陷像素, 0=正常

    Returns:
        pixel AUROC (float)
    """
    H, W = score_map.shape[:2]
    gt = np.asarray(gt_mask, dtype=bool).reshape(-1)
    sc = np.clip(score_map.reshape(-1), 0.0, 1.0)

    total_pos = int(gt.sum())
    total_neg = len(gt) - total_pos

    if total_pos == 0 or total_neg == 0:
        return 0.0

    order = np.argsort(-sc)
    tp = 0
    fp = 0
    tpr_prev = 0.0
    fpr_prev = 0.0
    auroc = 0.0

    i = 0
    while i < len(order):
        thresh = sc[order[i]]
        while i < len(order) and sc[order[i]] == thresh:
            if gt[order[i]]:
                tp += 1
            else:
                fp += 1
            i += 1
        tpr = tp / total_pos
        fpr = fp / total_neg
        auroc += (fpr - fpr_prev) * (tpr + tpr_prev) / 2.0
        tpr_prev = tpr
        fpr_prev = fpr

    return float(auroc)


# -----------------------
# GT mask 生成
# -----------------------
def boxes_to_mask(boxes: List[Tuple[int, int, int, int]],
                  shape: Tuple[int, int]) -> np.ndarray:
    H, W = shape
    mask = np.zeros((H, W), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        x1c = max(0, min(x1, W - 1))
        y1c = max(0, min(y1, H - 1))
        x2c = max(0, min(x2, W - 1))
        y2c = max(0, min(y2, H - 1))
        mask[y1c:y2c + 1, x1c:x2c + 1] = 1
    return mask


# -----------------------
# 评估单张图
# -----------------------
def evaluate_single(
    image_path: str,
    gt_entry: Dict,
    classifier: Optional[ClassifierInference],
    iou_threshold: float = 0.5,
    box_mode: str = "recall",
    occlude_mode: str = "median",
    delta_prob_threshold: float = 0.15,
    delta_logit_threshold: float = 1.0,
    temperature: float = 2.0,
    threshold_mode: str = "normal_calibrated",
    global_box_threshold: Optional[float] = None,
    global_image_threshold: Optional[float] = None,
    reference_boxes_per_proposal: int = 1,
    reference_box_percentile: float = 95.0,
    reference_image_percentile: float = 100.0,
    reference_image_margin: float = 0.0,
    use_dclp_gate: bool = False,
    dclp_gate_threshold: float = 12.0,
    use_triple_gate: bool = False,
    otsu_var_ratio_threshold: float = 0.3,
    spatial_cluster_threshold: float = 0.2,
    triple_gate_require_flip: bool = True,
) -> Dict:
    """
    对单张图评估三档消融。

    Returns:
        dict with keys: pixel_auroc, box_A, box_B, box_C, image_pred
    """
    rgb = read_image_to_srgb(image_path)
    H, W = rgb.shape[:2]
    score = compute_defect_score_from_rgb_srgb(rgb, mask=None, use_specular=False)

    gt_label = gt_entry.get("label", "normal")
    gt_boxes_raw = gt_entry.get("boxes", [])
    gt_boxes = [tuple(b) for b in gt_boxes_raw]
    gt_mask = boxes_to_mask(gt_boxes, (H, W))

    result: Dict = {}

    # Pixel AUROC
    result["pixel_auroc"] = compute_pixel_auroc(score, gt_mask)

    # A: 仅 score map（无画框，无分类器）
    result["A"] = {"pixel_auroc": result["pixel_auroc"]}

    # B: score map + 伪框（无分类器验证）
    raw_boxes, _ = scoremap_to_pseudoboxes(
        score, rgb_srgb=rgb, mode=box_mode, max_boxes=10, return_debug=True,
    )
    m_b = match_boxes_defect_level(raw_boxes, gt_boxes, iou_threshold)
    result["B"] = {
        "tp": m_b["tp_box"], "fp": m_b["fp_box"], "fn": m_b["fn_defect"],
        "precision": m_b["precision"], "recall": m_b["recall"], "f1": m_b["f1"],
        "num_boxes": len(raw_boxes),
        "num_defects": m_b["num_defects"],
        "num_gt_boxes": m_b["num_gt_boxes"],
    }

    # C: score map + 伪框 + 遮挡验证
    if classifier is not None:
        kept, removed, _ = full_pipeline(
            rgb, score, classifier,
            box_mode=box_mode,
            occlude_mode=occlude_mode,
            delta_prob_threshold=delta_prob_threshold,
            delta_logit_threshold=delta_logit_threshold,
            temperature=temperature,
            max_boxes=10,
            threshold_mode=threshold_mode,
            global_box_threshold=global_box_threshold,
            global_image_threshold=global_image_threshold,
            reference_boxes_per_proposal=reference_boxes_per_proposal,
            reference_box_percentile=reference_box_percentile,
            reference_image_percentile=reference_image_percentile,
            reference_image_margin=reference_image_margin,
            use_dclp_gate=use_dclp_gate,
            dclp_gate_threshold=dclp_gate_threshold,
            use_triple_gate=use_triple_gate,
            otsu_var_ratio_threshold=otsu_var_ratio_threshold,
            spatial_cluster_threshold=spatial_cluster_threshold,
            triple_gate_require_flip=triple_gate_require_flip,
            verbose=False,
        )
        m_c = match_boxes_defect_level(kept, gt_boxes, iou_threshold)
        result["C"] = {
            "tp": m_c["tp_box"], "fp": m_c["fp_box"], "fn": m_c["fn_defect"],
            "precision": m_c["precision"], "recall": m_c["recall"], "f1": m_c["f1"],
            "num_boxes": len(kept),
            "num_removed": len(removed),
            "num_defects": m_c["num_defects"],
            "num_gt_boxes": m_c["num_gt_boxes"],
        }

        # Image-level prediction
        prob, pred, _ = classifier.predict_from_array(rgb)
        result["image_pred"] = {
            "prob_defect": prob,
            "pred_class": classifier.class_names[pred],
            "gt_class": gt_label,
            "correct": (classifier.class_names[pred] == gt_label),
        }
    else:
        result["C"] = None
        result["image_pred"] = None

    return result


# -----------------------
# 批量评估
# -----------------------
def evaluate_dataset(
    image_dir: str,
    annotation_path: str,
    classifier: Optional[ClassifierInference],
    iou_threshold: float = 0.5,
    box_mode: str = "recall",
    occlude_mode: str = "median",
    delta_prob_threshold: float = 0.15,
    delta_logit_threshold: float = 1.0,
    temperature: float = 2.0,
    threshold_mode: str = "normal_calibrated",
    global_box_threshold: Optional[float] = None,
    global_image_threshold: Optional[float] = None,
    reference_boxes_per_proposal: int = 1,
    reference_box_percentile: float = 95.0,
    reference_image_percentile: float = 100.0,
    reference_image_margin: float = 0.0,
    use_dclp_gate: bool = False,
    dclp_gate_threshold: float = 12.0,
    use_triple_gate: bool = False,
    otsu_var_ratio_threshold: float = 0.3,
    spatial_cluster_threshold: float = 0.2,
    triple_gate_require_flip: bool = True,
    output_json: Optional[str] = None,
) -> Dict:
    """
    对整个数据集做三档消融评估。

    Args:
        image_dir: 图像目录
        annotation_path: 标注 JSON 路径
        classifier: 已加载的分类器 (None 则跳过 C 档)
        其余: 传递给 evaluate_single

    Returns:
        汇总结果 dict
    """
    with open(annotation_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    all_pixel_auroc: List[float] = []
    sum_tp_b, sum_fp_b, sum_fn_b = 0, 0, 0
    sum_tp_c, sum_fp_c, sum_fn_c = 0, 0, 0
    sum_defects_b, sum_gt_boxes_b = 0, 0
    sum_defects_c, sum_gt_boxes_c = 0, 0
    image_correct = 0
    image_total = 0
    image_probs: List[float] = []
    image_labels: List[int] = []
    per_image: List[Dict] = []

    for img_name, gt_entry in annotations.items():
        img_path = os.path.join(image_dir, img_name)
        if not os.path.exists(img_path):
            print(f"[WARN] 图像不存在: {img_path}, 跳过")
            continue

        print(f"评估: {img_name}")
        r = evaluate_single(
            img_path, gt_entry, classifier,
            iou_threshold=iou_threshold,
            box_mode=box_mode,
            occlude_mode=occlude_mode,
            delta_prob_threshold=delta_prob_threshold,
            delta_logit_threshold=delta_logit_threshold,
            temperature=temperature,
            threshold_mode=threshold_mode,
            global_box_threshold=global_box_threshold,
            global_image_threshold=global_image_threshold,
            reference_boxes_per_proposal=reference_boxes_per_proposal,
            reference_box_percentile=reference_box_percentile,
            reference_image_percentile=reference_image_percentile,
            reference_image_margin=reference_image_margin,
            use_dclp_gate=use_dclp_gate,
            dclp_gate_threshold=dclp_gate_threshold,
            use_triple_gate=use_triple_gate,
            otsu_var_ratio_threshold=otsu_var_ratio_threshold,
            spatial_cluster_threshold=spatial_cluster_threshold,
            triple_gate_require_flip=triple_gate_require_flip,
        )

        all_pixel_auroc.append(r["pixel_auroc"])
        sum_tp_b += r["B"]["tp"]
        sum_fp_b += r["B"]["fp"]
        sum_fn_b += r["B"]["fn"]
        sum_defects_b += r["B"].get("num_defects", 0)
        sum_gt_boxes_b += r["B"].get("num_gt_boxes", 0)

        if r["C"] is not None:
            sum_tp_c += r["C"]["tp"]
            sum_fp_c += r["C"]["fp"]
            sum_fn_c += r["C"]["fn"]
            sum_defects_c += r["C"].get("num_defects", 0)
            sum_gt_boxes_c += r["C"].get("num_gt_boxes", 0)

        if r["image_pred"] is not None:
            image_total += 1
            if r["image_pred"]["correct"]:
                image_correct += 1
            image_probs.append(r["image_pred"]["prob_defect"])
            image_labels.append(1 if r["image_pred"]["gt_class"] == "defect" else 0)

        per_image.append({"image": img_name, **r})

    # 汇总
    mean_pixel_auroc = float(np.mean(all_pixel_auroc)) if all_pixel_auroc else 0.0

    prec_b = sum_tp_b / (sum_tp_b + sum_fp_b) if (sum_tp_b + sum_fp_b) > 0 else 0.0
    rec_b = sum_tp_b / (sum_tp_b + sum_fn_b) if (sum_tp_b + sum_fn_b) > 0 else 0.0
    f1_b = 2 * prec_b * rec_b / (prec_b + rec_b) if (prec_b + rec_b) > 0 else 0.0

    prec_c = sum_tp_c / (sum_tp_c + sum_fp_c) if (sum_tp_c + sum_fp_c) > 0 else 0.0
    rec_c = sum_tp_c / (sum_tp_c + sum_fn_c) if (sum_tp_c + sum_fn_c) > 0 else 0.0
    f1_c = 2 * prec_c * rec_c / (prec_c + rec_c) if (prec_c + rec_c) > 0 else 0.0

    image_auroc = 0.0
    if image_probs and len(set(image_labels)) == 2:
        from classifier import _compute_auroc
        image_auroc = _compute_auroc(image_probs, image_labels, DEFECT_IDX)

    image_acc = 100.0 * image_correct / image_total if image_total > 0 else 0.0

    summary = {
        "pixel_auroc_mean": mean_pixel_auroc,
        "image_auroc": image_auroc,
        "image_accuracy": image_acc,
        "A_score_map_only": {
            "pixel_auroc": mean_pixel_auroc,
        },
        "B_score_map_plus_boxes": {
            "precision": prec_b, "recall": rec_b, "f1": f1_b,
            "tp_defects": sum_tp_b, "fp_boxes": sum_fp_b, "fn_defects": sum_fn_b,
            "total_defects": sum_defects_b, "total_gt_boxes": sum_gt_boxes_b,
        },
        "C_full_pipeline_with_verification": {
            "precision": prec_c, "recall": rec_c, "f1": f1_c,
            "tp_defects": sum_tp_c, "fp_boxes": sum_fp_c, "fn_defects": sum_fn_c,
            "total_defects": sum_defects_c, "total_gt_boxes": sum_gt_boxes_c,
        },
        "ablation_delta_B_to_C": {
            "precision_delta": prec_c - prec_b,
            "recall_delta": rec_c - rec_b,
            "f1_delta": f1_c - f1_b,
            "fp_reduction": sum_fp_b - sum_fp_c,
        },
        "config": {
            "iou_threshold": iou_threshold,
            "box_mode": box_mode,
            "occlude_mode": occlude_mode,
            "delta_prob_threshold": delta_prob_threshold,
            "delta_logit_threshold": delta_logit_threshold,
            "temperature": temperature,
        },
    }

    print(f"\n{'='*60}")
    print(f"评估结果汇总 ({len(per_image)} 张图)")
    print(f"{'='*60}")
    print(f"Pixel AUROC:  {mean_pixel_auroc:.4f}")
    print(f"Image AUROC:  {image_auroc:.4f}")
    print(f"Image Acc:    {image_acc:.1f}%")
    print(f"")
    print(f"--- 消融实验 @IoU={iou_threshold} [缺陷级评估] ---")
    print(f"  A (score map only):     Pixel AUROC = {mean_pixel_auroc:.4f}")
    print(f"  B (score map + boxes):  P={prec_b:.4f}  R={rec_b:.4f}  F1={f1_b:.4f}  "
          f"(检测到={sum_tp_b} 误报={sum_fp_b} 漏检={sum_fn_b} "
          f"总缺陷={sum_defects_b} 总GT框={sum_gt_boxes_b})")
    print(f"  C (full + verify):      P={prec_c:.4f}  R={rec_c:.4f}  F1={f1_c:.4f}  "
          f"(检测到={sum_tp_c} 误报={sum_fp_c} 漏检={sum_fn_c} "
          f"总缺陷={sum_defects_c} 总GT框={sum_gt_boxes_c})")
    print(f"")
    print(f"  B→C 变化:  ΔP={prec_c-prec_b:+.4f}  ΔR={rec_c-rec_b:+.4f}  "
          f"ΔF1={f1_c-f1_b:+.4f}  误报减少={sum_fp_b-sum_fp_c}")
    print(f"{'='*60}")

    if output_json:
        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_image": per_image},
                      f, ensure_ascii=False, indent=2, default=str)
        print(f"详细结果已保存至: {output_json}")

    return summary


# -----------------------
# CLI
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="评估 & 消融实验")
    parser.add_argument("--image-dir", required=True, help="图像目录")
    parser.add_argument("--annotations", required=True, help="标注 JSON 路径")
    parser.add_argument("--checkpoint", default=None,
                        help="分类器权重 (不提供则跳过 C 档)")
    parser.add_argument("--iou-threshold", type=float, default=0.5,
                        help="框匹配 IoU 阈值 (默认 0.5)")
    parser.add_argument("--box-mode", choices=["precision", "recall"], default="recall")
    parser.add_argument("--occlude-mode", choices=["median", "blur"], default="median")
    parser.add_argument("--delta-prob", type=float, default=0.15)
    parser.add_argument("--delta-logit", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--threshold-mode", choices=["normal_calibrated", "in_image_reference"], default="normal_calibrated")
    parser.add_argument("--global-box-threshold", type=float, default=None)
    parser.add_argument("--global-image-threshold", type=float, default=None)
    parser.add_argument("--reference-boxes-per-proposal", type=int, default=1)
    parser.add_argument("--reference-box-percentile", type=float, default=95.0)
    parser.add_argument("--reference-image-percentile", type=float, default=100.0)
    parser.add_argument("--reference-image-margin", type=float, default=0.0)
    parser.add_argument("--use-dclp-gate", action="store_true", default=False,
                        help="启用 DCLP score map 图像级 gate")
    parser.add_argument("--dclp-gate-threshold", type=float, default=12.0,
                        help="DCLP gate 阈值 (max_over_mean)")
    parser.add_argument("--use-triple-gate", action="store_true", default=False,
                        help="启用三道正交关过滤（Otsu方差+空间聚集+iterative flip）")
    parser.add_argument("--otsu-var-ratio-threshold", type=float, default=0.3,
                        help="Triple-Gate Gate1: Otsu 类间/总方差比阈值")
    parser.add_argument("--spatial-cluster-threshold", type=float, default=0.2,
                        help="Triple-Gate Gate2: 框中心平均距离/对角线阈值")
    parser.add_argument("--no-triple-gate-flip", action="store_true", default=False,
                        help="Triple-Gate Gate3: 关闭 flip 强制要求")
    parser.add_argument("--output-json", default=None, help="结果输出 JSON")

    args = parser.parse_args()

    clf = None
    if args.checkpoint:
        clf = ClassifierInference(args.checkpoint)
    elif args.use_triple_gate:
        clf = ClassifierInference.from_pretrained()
        print("[INFO] 无 checkpoint，使用 ImageNet 预训练 ResNet18 做 embedding drift")
        print("[INFO] Triple-Gate Gate3 (iterative flip) 自动关闭（分类头未微调）")
        args.no_triple_gate_flip = True
    else:
        print("[INFO] 未提供分类器权重，将跳过 C 档 (遮挡验证) 和 Image AUROC")

    evaluate_dataset(
        image_dir=args.image_dir,
        annotation_path=args.annotations,
        classifier=clf,
        iou_threshold=args.iou_threshold,
        box_mode=args.box_mode,
        occlude_mode=args.occlude_mode,
        delta_prob_threshold=args.delta_prob,
        delta_logit_threshold=args.delta_logit,
        temperature=args.temperature,
        threshold_mode=args.threshold_mode,
        global_box_threshold=args.global_box_threshold,
        global_image_threshold=args.global_image_threshold,
        reference_boxes_per_proposal=args.reference_boxes_per_proposal,
        reference_box_percentile=args.reference_box_percentile,
        reference_image_percentile=args.reference_image_percentile,
        reference_image_margin=args.reference_image_margin,
        use_dclp_gate=args.use_dclp_gate,
        dclp_gate_threshold=args.dclp_gate_threshold,
        use_triple_gate=args.use_triple_gate,
        otsu_var_ratio_threshold=args.otsu_var_ratio_threshold,
        spatial_cluster_threshold=args.spatial_cluster_threshold,
        triple_gate_require_flip=not args.no_triple_gate_flip,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
