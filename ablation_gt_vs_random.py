#!/usr/bin/env python3
"""
GT-box vs Random-box Backbone Ablation on MSD.

核心问题：
  embedding drift 到底是在找「缺陷 ↔ 非缺陷」的信号，还是只是找「突出区域」的信号？

实验设计：
  对于每张缺陷图：
    - GT boxes: 从 GT mask 提取的真实缺陷框，计算遮挡后的 drift
    - Random boxes: 从非 GT 区域采样等尺寸的随机框，计算 drift
    比较两者 drift 的分布分离度 (AUROC, AP, Cohen's d)

  对于每张正常图：
    - Random boxes: 随机采样框，计算 drift
    作为「图像内非缺陷遮挡的 drift 基线」

跨 backbone 比较：
  resnet18:   layer1, layer2, layer3, layer4, avgpool
  dinov2:     avgpool
  vit_b16:    avgpool

输出：
  - score_out/ablation_gt_vs_random_{backbone}_{layer}.csv  逐框数据
  - score_out/ablation_gt_vs_random_report.txt               汇总报告
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from classifier import ClassifierInference
from screen_eval import DEFECT_TYPES, box_iou, gt_mask_to_boxes
from textile_check import read_image_to_srgb
from verify_pipeline import drift_score, occlude_median_fill

MAX_SIDE = 1200
DRIFT_MODES = ["cosine", "cosine_weighted", "cosine_log"]
RESNET_LAYERS = ["layer1", "layer2", "layer3", "layer4", "avgpool"]
OTHER_LAYERS = ["avgpool"]

RNG_SEED = 42
GT_EXCLUSION_PAD = 3
N_RANDOM_PER_IMAGE = 8
MIN_BOX_SIDE = 16


def resize_rgb(rgb: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    scale = 1.0
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return rgb, scale


def size_matched_random_boxes(
    gt_boxes: List[Tuple[int, int, int, int]],
    h: int,
    w: int,
    rng: np.random.RandomState,
    n_per_gt: int = 2,
    exclusion_pad: int = GT_EXCLUSION_PAD,
    max_attempts: int = 200,
) -> List[Tuple[int, int, int, int]]:
    forbidden = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in gt_boxes:
        xe1 = max(0, x1 - exclusion_pad)
        ye1 = max(0, y1 - exclusion_pad)
        xe2 = min(w - 1, x2 + exclusion_pad)
        ye2 = min(h - 1, y2 + exclusion_pad)
        forbidden[ye1:ye2 + 1, xe1:xe2 + 1] = 1

    rand_boxes: List[Tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in gt_boxes:
        bw = x2 - x1 + 1
        bh = y2 - y1 + 1
        if bw <= 0 or bh <= 0 or bw > w or bh > h:
            continue
        for _ in range(n_per_gt):
            found = False
            for _ in range(max_attempts):
                rx = rng.randint(0, max(1, w - bw))
                ry = rng.randint(0, max(1, h - bh))
                if forbidden[ry:ry + bh, rx:rx + bw].any():
                    continue
                rand_boxes.append((rx, ry, rx + bw - 1, ry + bh - 1))
                xep = max(0, rx - exclusion_pad)
                yep = max(0, ry - exclusion_pad)
                xep2 = min(w - 1, rx + bw - 1 + exclusion_pad)
                yep2 = min(h - 1, ry + bh - 1 + exclusion_pad)
                forbidden[yep:yep2 + 1, xep:xep2 + 1] = 1
                found = True
                break
            if not found:
                continue
    return rand_boxes


def unrestricted_random_boxes(
    h: int, w: int, n: int, rng: np.random.RandomState,
    min_size: int = 30, max_size: int = 140,
) -> List[Tuple[int, int, int, int]]:
    boxes = []
    for _ in range(n):
        bw = rng.randint(min_size, min(max_size, w // 2))
        bh = rng.randint(min_size, min(max_size, h // 2))
        x1 = rng.randint(0, max(1, w - bw))
        y1 = rng.randint(0, max(1, h - bh))
        boxes.append((x1, y1, x1 + bw - 1, y1 + bh - 1))
    return boxes


def compute_drift_single(
    rgb: np.ndarray,
    feat_base: np.ndarray,
    clf: ClassifierInference,
    x1: int, y1: int, x2: int, y2: int,
    layer: str = "avgpool",
) -> Dict[str, float]:
    h, w = rgb.shape[:2]
    x1c = max(0, min(x1, w - 1))
    y1c = max(0, min(y1, h - 1))
    x2c = max(0, min(x2, w - 1))
    y2c = max(0, min(y2, h - 1))
    area = (x2c - x1c + 1) * (y2c - y1c + 1)
    area_ratio = area / (h * w + 1e-8)

    if area <= 0 or (x2c - x1c) < MIN_BOX_SIDE or (y2c - y1c) < MIN_BOX_SIDE:
        return {}

    occluded = occlude_median_fill(rgb, x1c, y1c, x2c, y2c)
    feat_occ = clf.extract_feature(occluded, layer=layer)
    dr = drift_score(feat_base, feat_occ, mode="cosine")
    return {
        "cos_drift": dr["cos_drift"],
        "drift_score": dr["drift_score"],
        "l2_drift": dr["l2_drift"],
        "norm_ratio": dr["norm_ratio"],
        "norm_before": dr["norm_before"],
        "norm_after": dr["norm_after"],
        "area": area_ratio,
    }


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    pooled = np.sqrt((a.var() + b.var()) / 2.0 + 1e-12)
    return float((a.mean() - b.mean()) / pooled)


def safe_auroc(scores: List[float], labels: List[int]) -> Optional[float]:
    if len(set(labels)) < 2 or len(scores) == 0:
        return None
    return float(roc_auc_score(labels, scores))


def safe_ap(scores: List[float], labels: List[int]) -> Optional[float]:
    if len(set(labels)) < 2 or len(scores) == 0:
        return None
    return float(average_precision_score(labels, scores))


def run_backbone_layers(
    backbone: str,
    layers: List[str],
    defect_types: List[str],
    max_defect_per_type: int,
    rng: np.random.RandomState,
) -> Tuple[List[Dict], Dict[str, Dict]]:
    print(f"\n{'─'*70}")
    print(f"  Backbone: {backbone}  |  Layers: {layers}")
    print(f"{'─'*70}")

    clf = ClassifierInference.from_pretrained(num_classes=2, embedding_backbone=backbone)

    all_boxes: List[Dict] = []
    agg: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    normal_images = list_normal_images(rng)

    defect_rng = np.random.RandomState(RNG_SEED)

    # ── Normal images ──
    for img_path in normal_images:
        rgb_orig = read_image_to_srgb(str(img_path))
        rgb, scale = resize_rgb(rgb_orig)
        h, w = rgb.shape[:2]

        rand_boxes = unrestricted_random_boxes(h, w, N_RANDOM_PER_IMAGE, defect_rng)
        feat_base_map = {layer: clf.extract_feature(rgb, layer=layer) for layer in layers}

        for layer in layers:
            for x1, y1, x2, y2 in rand_boxes:
                dr = compute_drift_single(rgb, feat_base_map[layer], clf, x1, y1, x2, y2, layer=layer)
                if not dr:
                    continue
                all_boxes.append({
                    "image": img_path.name,
                    "backbone": backbone,
                    "layer": layer,
                    "box_set": "normal_random",
                    "defect_type": "",
                    "cos_drift": dr["cos_drift"],
                    "drift_score": dr["drift_score"],
                    "l2_drift": dr["l2_drift"],
                    "norm_ratio": dr["norm_ratio"],
                    "norm_before": dr["norm_before"],
                    "norm_after": dr["norm_after"],
                    "area_ratio": dr["area"],
                })
                agg[layer]["normal_random"].append(dr["cos_drift"])

        print(f"  [normal] {img_path.name}: {len(rand_boxes)} random boxes")

    # ── Defect images ──
    for defect_type in defect_types:
        info = DEFECT_TYPES[defect_type]
        gt_dir = ROOT / info["gt_dir"] if info["gt_dir"] else None
        img_dir = ROOT / info["img_dir"]
        images = sorted(img_dir.glob(f"{info['prefix']}*{info['ext']}"))
        if max_defect_per_type > 0:
            images = images[:max_defect_per_type]

        for idx, img_path in enumerate(images):
            rgb_orig = read_image_to_srgb(str(img_path))
            rgb, scale = resize_rgb(rgb_orig)
            h, w = rgb.shape[:2]

            gt_mask_path = gt_dir / img_path.name.replace(info["ext"], ".png") if gt_dir else None
            gt_mask = None
            if gt_mask_path is not None and gt_mask_path.exists():
                gt_mask = cv2.imread(str(gt_mask_path), 0)
                if gt_mask is not None and scale != 1.0:
                    gt_mask = cv2.resize(gt_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []

            rand_boxes = size_matched_random_boxes(gt_boxes, h, w, defect_rng, n_per_gt=2)
            per_img_rng = np.random.RandomState(RNG_SEED + idx)
            extra_random = unrestricted_random_boxes(h, w, max(0, N_RANDOM_PER_IMAGE - len(rand_boxes)), per_img_rng)
            rand_boxes.extend(extra_random)

            feat_base_map = {layer: clf.extract_feature(rgb, layer=layer) for layer in layers}

            for layer in layers:
                for gx1, gy1, gx2, gy2 in gt_boxes:
                    dr = compute_drift_single(rgb, feat_base_map[layer], clf, gx1, gy1, gx2, gy2, layer=layer)
                    if not dr:
                        continue
                    all_boxes.append({
                        "image": img_path.name,
                        "backbone": backbone,
                        "layer": layer,
                        "box_set": "defect_gt",
                        "defect_type": defect_type,
                        "cos_drift": dr["cos_drift"],
                        "drift_score": dr["drift_score"],
                        "l2_drift": dr["l2_drift"],
                        "norm_ratio": dr["norm_ratio"],
                        "norm_before": dr["norm_before"],
                        "norm_after": dr["norm_after"],
                        "area_ratio": dr["area"],
                    })
                    agg[layer]["defect_gt"].append(dr["cos_drift"])

                for rx1, ry1, rx2, ry2 in rand_boxes:
                    dr = compute_drift_single(rgb, feat_base_map[layer], clf, rx1, ry1, rx2, ry2, layer=layer)
                    if not dr:
                        continue
                    all_boxes.append({
                        "image": img_path.name,
                        "backbone": backbone,
                        "layer": layer,
                        "box_set": "defect_random",
                        "defect_type": defect_type,
                        "cos_drift": dr["cos_drift"],
                        "drift_score": dr["drift_score"],
                        "l2_drift": dr["l2_drift"],
                        "norm_ratio": dr["norm_ratio"],
                        "norm_before": dr["norm_before"],
                        "norm_after": dr["norm_after"],
                        "area_ratio": dr["area"],
                    })
                    agg[layer]["defect_random"].append(dr["cos_drift"])

            if (idx + 1) % 20 == 0:
                print(f"  [{defect_type}] {idx+1}/{len(images)} | "
                      f"GT={len(gt_boxes)} Rand={len(rand_boxes)}")

        print(f"  [{defect_type}] complete: {len(images)} images")

    print(f"  Total boxes collected: {len(all_boxes)}")
    return all_boxes, dict(agg)


def list_normal_images(rng: np.random.RandomState) -> List[Path]:
    return list(sorted((ROOT / "good").glob("*.png")))


def build_report(all_results: Dict[Tuple[str, str], Tuple[List[Dict], Dict[str, Dict]]],
                 out_path: Path) -> None:
    lines = [
        "=" * 90,
        "GT-box vs Random-box Backbone Ablation on MSD",
        "Core question: Does embedding drift find DEFECTS, or just SALIENT regions?",
        "=" * 90,
        "",
        "Experiment:",
        "  Defect images: GT mask boxes vs size-matched random boxes (non-GT region)",
        "  Normal images: unrestricted random boxes (baseline)",
        "  Metrics: AUROC, AP, Cohen's d between GT and Random",
        "",
    ]

    for (backbone, layer), (box_rows, agg) in sorted(all_results.items()):
        lines.append(f"{'─'*90}")
        lines.append(f"  Backbone={backbone}  Layer={layer}")
        lines.append(f"{'─'*90}")

        gt = np.array(agg.get("defect_gt", []), dtype=np.float64)
        dr = np.array(agg.get("defect_random", []), dtype=np.float64)
        nr = np.array(agg.get("normal_random", []), dtype=np.float64)

        if len(gt) == 0:
            lines.append("  NO GT BOXES — skip\n")
            continue

        lines.append(f"  Counts: GT={len(gt)}  Defect-Random={len(dr)}  Normal-Random={len(nr)}")

        sets = {
            "Defect GT": gt,
            "Defect Random": dr,
            "Normal Random": nr,
        }
        lines.append(f"\n  {'Set':<16}  {'mean':>8}  {'std':>8}  {'p5':>8}  {'p50':>8}  {'p95':>8}  {'max':>8}")
        lines.append(f"  {'─'*70}")
        for name, arr in sets.items():
            if len(arr) == 0:
                lines.append(f"  {name:<16}  {'—':>8}")
                continue
            lines.append(
                f"  {name:<16}  {arr.mean():>8.5f}  {arr.std():>8.5f}  "
                f"{np.percentile(arr, 5):>8.5f}  {np.percentile(arr, 50):>8.5f}  "
                f"{np.percentile(arr, 95):>8.5f}  {arr.max():>8.5f}"
            )

        lines.append(f"\n  {'Comparison':<22}  {'AUROC':>7}  {'AP':>7}  {'Cohen_d':>8}  {'Sep':>8}")
        lines.append(f"  {'─'*55}")

        comparisons = [
            ("GT  vs Defect-Random", gt, dr),
            ("GT  vs Normal-Random", gt, nr),
            ("Defect-Rand vs Normal-Rand", dr, nr),
        ]

        for label, a, b in comparisons:
            if len(a) == 0 or len(b) == 0:
                lines.append(f"  {label:<22}  {'—':>7}")
                continue
            y_true = [1] * len(a) + [0] * len(b)
            y_score = list(a) + list(b)
            auroc = safe_auroc(y_score, y_true)
            ap = safe_ap(y_score, y_true)
            cd = cohens_d(a, b)
            sep = float(a.mean() - b.mean())
            auroc_s = f"{auroc:.4f}" if auroc is not None else "N/A"
            ap_s = f"{ap:.4f}" if ap is not None else "N/A"
            lines.append(f"  {label:<22}  {auroc_s:>7}  {ap_s:>7}  {cd:>8.3f}  {sep:>8.5f}")

        # Overlap analysis
        if len(gt) > 0 and len(nr) > 0:
            p_gt_gt_nr_p50 = float(np.mean(gt > np.percentile(nr, 50)))
            p_nr_gt_gt_p50 = float(np.mean(nr > np.percentile(gt, 50)))
            lines.append(f"\n  [Overlap] P(GT > NormalP50) = {p_gt_gt_nr_p50:.1%}")
            lines.append(f"           P(Normal > GTP50) = {p_nr_gt_gt_p50:.1%}")

        lines.append("")

    lines.extend([
        "=" * 90,
        "Interpretation Guide",
        "=" * 90,
        "",
        "If 'GT vs Defect-Random' AUROC >> 0.5:",
        "  → Drift captures DEFECT-specific signal (not just saliency)",
        "  → The same occlusion strategy yields higher drift on real defects",
        "  → Within-defect-image, GT and random regions are separable",
        "",
        "If 'GT vs Normal-Random' AUROC >> 0.5:",
        "  → Cross-image GT-vs-background separation holds",
        "  → Supports image-level gating via absolute drift thresholds",
        "  → But ONLY if this is consistent across backbones",
        "",
        "If 'Defect-Random vs Normal-Random' distributions heavily overlap:",
        "  → Random occlusion drift is similar on defect and normal images",
        "  → Image-level gating by raw/max drift will fail",
        "  → Supports detection-as-acceptance (zero-box release) strategy",
        "",
        "If AUROC varies strongly by backbone/layer:",
        "  → The 'defect signal' is architecture-dependent, not inherent",
        "  → Self-supervised (DINO) vs supervised (ResNet) features encode differently",
        "",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="GT-box vs Random-box Backbone Ablation on MSD"
    )
    parser.add_argument("--backbones", nargs="+",
                        default=["resnet18", "dinov2_vits14", "vit_b16"])
    parser.add_argument("--defects", nargs="+", default=["oil", "scratch"])
    parser.add_argument("--max-defect-per-type", type=int, default=0,
                        help="0 = all defect images")
    parser.add_argument("--output-dir", default="score_out")
    args = parser.parse_args()

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_map = {
        "resnet18": RESNET_LAYERS,
        "dinov2_vits14": OTHER_LAYERS,
        "vit_b16": OTHER_LAYERS,
    }

    rng = np.random.RandomState(RNG_SEED)
    all_results: Dict[Tuple[str, str], Tuple[List[Dict], Dict[str, Dict]]] = {}

    for backbone in args.backbones:
        layers = layer_map.get(backbone, OTHER_LAYERS)
        box_rows_all, agg_all = run_backbone_layers(
            backbone, layers, args.defects, args.max_defect_per_type, rng,
        )

        for layer in layers:
            key = (backbone, layer)
            layer_boxes = [r for r in box_rows_all if r["layer"] == layer]
            layer_agg = agg_all.get(layer, {})
            all_results[key] = (layer_boxes, layer_agg)

            csv_path = out_dir / f"ablation_gt_vs_random_{backbone}_{layer}.csv"
            if layer_boxes:
                fieldnames = list(layer_boxes[0].keys())
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(layer_boxes)
                print(f"CSV: {csv_path} ({len(layer_boxes)} rows)")

    build_report(all_results, out_dir / "ablation_gt_vs_random_report.txt")


if __name__ == "__main__":
    main()
