#!/usr/bin/env python3
"""MVTec AD evaluation using DCLP v2 + Phase 2 (Occlusion Drift Verification).

Supports: bottle, cable
No screen mask needed (MVTec objects have no bezel).
Uses real normal images from train/good/ for PatchCore memory bank.
Runs 5 seeds for DCLP IsolationForest and reports mean +/- std.
"""

import sys, os, time, csv
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import cv2
from sklearn.metrics import roc_auc_score, average_precision_score

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

FROM = Path(__file__).parent
sys.path.insert(0, str(FROM))

from textile_check import read_image_to_srgb
from classifier import ClassifierInference
from dclp_proposer_v2 import dclp_proposer
from verify_pipeline import occlude_median_fill, drift_score, otsu_threshold, verify_boxes

MAX_SIDE = 1200
LAYERS = ["layer1", "layer2", "layer3", "layer4", "avgpool"]
DRIFT_MODES = ["cosine"]
MAX_BOXES = 15
SEEDS = [0, 1, 2, 3, 4]


def get_active_layers(clf: ClassifierInference) -> List[str]:
    return ["avgpool"] if getattr(clf, "embedding_backbone_name", "resnet18") != "resnet18" else LAYERS

MVTEC_ROOT = FROM / "MVTec"

CATEGORIES = {
    "bottle": ["broken_large", "broken_small", "contamination"],
    "cable": ["bent_wire", "cable_swap", "combined", "cut_inner_insulation",
              "cut_outer_insulation", "missing_cable", "missing_wire", "poke_insulation"],
}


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


def box_iou(b1, b2):
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-8)


def match_boxes(pred_boxes, gt_boxes, iou_thr=0.2):
    tp_set = set()
    matched_gt = set()
    for pi, pb in enumerate(pred_boxes):
        pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
        best_iou = 0.0
        best_gi = -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(pt, gb)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_thr:
            tp_set.add(pi)
            matched_gt.add(best_gi)
    fn_count = len(gt_boxes) - len(matched_gt)
    return tp_set, fn_count


def _evaluate_threshold_mode_seed(seed: int, all_images, clf, defect_types, *,
                                  threshold_mode: str,
                                  global_box_threshold: float = None,
                                  global_image_threshold: float = None,
                                  reference_boxes_per_proposal: int = 1,
                                  reference_box_percentile: float = 95.0,
                                  reference_image_percentile: float = 100.0,
                                  reference_image_margin: float = 0.0):
    overall = {"tp": 0, "fp": 0, "fn": 0}
    per_defect = {dtype: {"tp": 0, "fp": 0, "fn": 0, "n_imgs": 0} for dtype in defect_types}

    for img_path, gt_dir, dtype, rgb, gt_boxes in all_images:
        if rgb is None:
            continue
        _, raw_boxes = dclp_proposer(rgb, max_boxes=MAX_BOXES, use_screen_mask=False, random_state=seed)
        if not raw_boxes:
            overall["fn"] += len(gt_boxes)
            per_defect[dtype]["fn"] += len(gt_boxes)
            per_defect[dtype]["n_imgs"] += 1
            continue

        kept, _, _ = verify_boxes(
            rgb, raw_boxes, clf,
            iterative=True,
            use_embedding=True,
            threshold_mode=threshold_mode,
            global_box_threshold=global_box_threshold,
            global_image_threshold=global_image_threshold,
            drift_mode="cosine",
            extract_layer="avgpool",
            reference_boxes_per_proposal=reference_boxes_per_proposal,
            reference_box_percentile=reference_box_percentile,
            reference_image_percentile=reference_image_percentile,
            reference_image_margin=reference_image_margin,
            verbose=False,
        )
        tp_set, fn_count = match_boxes(kept, gt_boxes, iou_thr=0.2)
        tp = len(tp_set)
        fp = len(kept) - tp
        overall["tp"] += tp
        overall["fp"] += fp
        overall["fn"] += fn_count
        per_defect[dtype]["tp"] += tp
        per_defect[dtype]["fp"] += fp
        per_defect[dtype]["fn"] += fn_count
        per_defect[dtype]["n_imgs"] += 1

    def _finalize(d):
        p = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) > 0 else 0.0
        r = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) > 0 else 0.0
        f1 = 2 * p * r / (p + r + 1e-8)
        out = dict(d)
        out.update({"p": p, "r": r, "f1": f1})
        return out

    return _finalize(overall), {k: _finalize(v) for k, v in per_defect.items()}


def _run_one_seed(seed: int, all_images, clf, defect_types):
    all_results = []
    active_layers = get_active_layers(clf)
    n = len(all_images)
    t0 = time.time()
    for idx, (img_path, gt_dir, dtype, rgb_cache, gt_boxes_cache) in enumerate(all_images):
        try:
            if rgb_cache is not None:
                rgb = rgb_cache
                gt_boxes = gt_boxes_cache
            else:
                rgb = read_image_to_srgb(str(img_path))
                H_orig, W_orig = rgb.shape[:2]
                scale = 1.0
                if max(H_orig, W_orig) > MAX_SIDE:
                    scale = MAX_SIDE / max(H_orig, W_orig)
                    rgb = cv2.resize(rgb, (int(W_orig * scale), int(H_orig * scale)),
                                     interpolation=cv2.INTER_AREA)
                H, W = rgb.shape[:2]

                gt_name = img_path.stem + "_mask.png"
                gt_path = gt_dir / gt_name
                gt_mask = cv2.imread(str(gt_path), 0) if gt_path.exists() else None
                if gt_mask is not None and scale != 1.0:
                    gt_mask = cv2.resize(gt_mask, (W, H), interpolation=cv2.INTER_NEAREST)
                gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []

                all_images[idx] = (img_path, gt_dir, dtype, rgb, gt_boxes)

            H, W = rgb.shape[:2]

            _, raw_boxes = dclp_proposer(rgb, max_boxes=MAX_BOXES, use_screen_mask=False,
                                         random_state=seed)

            n_gt = len(gt_boxes)
            if not raw_boxes:
                for fn_idx in range(n_gt):
                    for layer in active_layers:
                        for mode in DRIFT_MODES:
                            all_results.append({
                                "seed": seed,
                                "image": img_path.name, "defect_type": dtype,
                                "box_idx": -(fn_idx + 1), "is_tp": 0, "is_fn": 1, "n_gt": n_gt,
                                "area_ratio": 0, "conf": 0,
                                "layer": layer, "drift_mode": mode,
                                "drift_score": 0, "cos_drift": 0, "norm_ratio": 0,
                            })
                continue

            tp_set, fn_count = match_boxes(raw_boxes, gt_boxes, iou_thr=0.2)

            feat_base = clf.extract_features_multi(rgb, active_layers)

            for pi, box in enumerate(raw_boxes):
                x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                occluded = occlude_median_fill(rgb, x1, y1, x2, y2)
                feat_occ = clf.extract_features_multi(occluded, active_layers)

                area = (x2 - x1) * (y2 - y1)
                area_ratio = area / (H * W + 1e-8)

                for layer in active_layers:
                    for mode in DRIFT_MODES:
                        dr = drift_score(feat_base[layer], feat_occ[layer], mode=mode)
                        all_results.append({
                            "seed": seed,
                            "image": img_path.name, "defect_type": dtype,
                            "box_idx": pi, "is_tp": 1 if pi in tp_set else 0, "is_fn": 0, "n_gt": n_gt,
                            "area_ratio": round(area_ratio, 6), "conf": box.get("conf", 1.0),
                            "layer": layer, "drift_mode": mode,
                            "drift_score": round(dr["drift_score"], 8),
                            "cos_drift": round(dr["cos_drift"], 8),
                            "norm_ratio": round(dr["norm_ratio"], 6),
                        })

            for fn_idx in range(fn_count):
                for layer in active_layers:
                    for mode in DRIFT_MODES:
                        all_results.append({
                            "seed": seed,
                            "image": img_path.name, "defect_type": dtype,
                            "box_idx": -(fn_idx + 1), "is_tp": 0, "is_fn": 1, "n_gt": n_gt,
                            "area_ratio": 0, "conf": 0,
                            "layer": layer, "drift_mode": mode,
                            "drift_score": 0, "cos_drift": 0, "norm_ratio": 0,
                        })

            if fn_count > 0:
                del occluded, feat_occ
        except Exception as e:
            print(f"  ERROR [{img_path.name}]: {e}")

        if (idx + 1) % 20 == 0 or (idx + 1) == n:
            elapsed = time.time() - t0
            print(f"    {idx+1}/{n} ({elapsed:.0f}s)", flush=True)

    return all_results


def _compute_metrics(all_results, defect_types):
    metrics = {}
    for layer in LAYERS:
        for mode in DRIFT_MODES:
            lm = [r for r in all_results if r["layer"] == layer and r["drift_mode"] == mode]
            if not lm:
                continue
            score_rows = [r for r in lm if not r.get("is_fn", 0)]
            tp_list = [r["cos_drift"] for r in score_rows if r["is_tp"] == 1]
            fp_list = [r["cos_drift"] for r in score_rows if r["is_tp"] == 0]
            if not tp_list or not fp_list:
                continue
            tp_arr = np.array(tp_list)
            fp_arr = np.array(fp_list)
            y_true = np.concatenate([np.ones(len(tp_arr)), np.zeros(len(fp_arr))])
            y_score = np.concatenate([tp_arr, fp_arr])
            auroc = roc_auc_score(y_true, y_score)
            ap = average_precision_score(y_true, y_score)
            tp_mean = tp_arr.mean()
            fp_mean = fp_arr.mean()
            pooled_std = np.sqrt((tp_arr.std()**2 + fp_arr.std()**2) / 2 + 1e-8)
            cohens_d = (tp_mean - fp_mean) / pooled_std if pooled_std > 0 else 0

            drifts = np.array([r["cos_drift"] for r in lm])
            labels = np.array([1 if r["is_tp"] else 0 for r in lm])
            images_in = sorted(set(r["image"] for r in lm))
            tp_o, fp_o, fn_o = 0, 0, 0
            for img_name in images_in:
                img_rows = [r for r in lm if r["image"] == img_name]
                candidate_rows = [r for r in img_rows if not r.get("is_fn", 0)]
                fn_phase1 = sum(r.get("is_fn", 0) for r in img_rows)
                d_img = np.array([r["cos_drift"] for r in candidate_rows])
                l_img = np.array([1 if r["is_tp"] else 0 for r in candidate_rows])
                n_gt = int(l_img.sum()) + fn_phase1
                if len(d_img) < 2:
                    pred_img = np.zeros(len(d_img), dtype=int)
                else:
                    otsu_thr = otsu_threshold(d_img, n_bins=min(128, len(d_img)))
                    pred_img = (d_img >= otsu_thr).astype(int)
                tp_o += ((pred_img == 1) & (l_img == 1)).sum()
                fp_o += ((pred_img == 1) & (l_img == 0)).sum()
                fn_o += n_gt - ((pred_img == 1) & (l_img == 1)).sum()
            prec_o = tp_o / (tp_o + fp_o) if (tp_o + fp_o) > 0 else 0
            rec_o = tp_o / (tp_o + fn_o) if (tp_o + fn_o) > 0 else 0
            f1_o = 2 * prec_o * rec_o / (prec_o + rec_o + 1e-8)
            tp_lost = len(tp_arr) - tp_o
            fp_removed = len(fp_arr) - fp_o
            cost_100 = (tp_lost / fp_removed * 100) if fp_removed > 0 else float('inf')

            metrics[(layer, mode)] = {
                "auroc": auroc, "ap": ap, "cohens_d": cohens_d,
                "n_tp": len(tp_arr), "n_fp": len(fp_arr),
                "otsu_p": prec_o, "otsu_r": rec_o, "otsu_f1": f1_o,
                "cost_100": cost_100,
            }

    per_defect = {}
    for dtype in defect_types:
        dm = [r for r in all_results if r["defect_type"] == dtype and r["layer"] == "avgpool" and r["drift_mode"] == "cosine"]
        if len(dm) < 2:
            continue
        images_in = sorted(set(r["image"] for r in dm))
        tp_o, fp_o, fn_o = 0, 0, 0
        img_recall = 0
        for img_name in images_in:
            img_rows = [r for r in dm if r["image"] == img_name]
            candidate_rows = [r for r in img_rows if not r.get("is_fn", 0)]
            fn_phase1 = sum(r.get("is_fn", 0) for r in img_rows)
            d_img = np.array([r["cos_drift"] for r in candidate_rows])
            l_img = np.array([1 if r["is_tp"] else 0 for r in candidate_rows])
            n_gt = int(l_img.sum()) + fn_phase1
            if len(d_img) < 2:
                pred_img = np.zeros(len(d_img), dtype=int)
            else:
                otsu_thr = otsu_threshold(d_img, n_bins=min(128, len(d_img)))
                pred_img = (d_img >= otsu_thr).astype(int)
            tp_i = ((pred_img == 1) & (l_img == 1)).sum()
            fp_i = ((pred_img == 1) & (l_img == 0)).sum()
            fn_i = n_gt - tp_i
            tp_o += tp_i; fp_o += fp_i; fn_o += fn_i
            if n_gt > 0 and tp_i > 0:
                img_recall += 1
        prec_o = tp_o / (tp_o + fp_o) if (tp_o + fp_o) > 0 else 0
        rec_o = tp_o / (tp_o + fn_o) if (tp_o + fn_o) > 0 else 0
        f1_o = 2 * prec_o * rec_o / (prec_o + rec_o + 1e-8)
        dm_tp = sum(1 for r in dm if r["is_tp"] == 1 and not r.get("is_fn", 0))
        dm_fp = sum(1 for r in dm if r["is_tp"] == 0 and not r.get("is_fn", 0))
        tp_lost = dm_tp - tp_o
        fp_removed = dm_fp - fp_o
        cost_100 = (tp_lost / fp_removed * 100) if fp_removed > 0 else float('inf')
        n_imgs = len(images_in)
        per_defect[dtype] = {
            "n_imgs": n_imgs,
            "otsu_p": prec_o, "otsu_r": rec_o, "otsu_f1": f1_o,
            "img_recall": img_recall,
            "cost_100": cost_100,
        }

    total_tp = sum(1 for r in all_results if r["is_tp"] == 1 and r["layer"] == "avgpool" and r["drift_mode"] == "cosine" and not r.get("is_fn", 0))
    total_fp = sum(1 for r in all_results if r["is_tp"] == 0 and r["layer"] == "avgpool" and r["drift_mode"] == "cosine" and not r.get("is_fn", 0))
    raw_p = total_tp / (total_tp + total_fp + 1e-8)

    return metrics, per_defect, total_tp, total_fp, raw_p


def _fmt(mean, std, d=4):
    return f"{mean:.{d}f}+/-{std:.{d}f}"


def evaluate_mvtec(category: str, defect_types: List[str] = None,
                   threshold_mode: str = "normal_calibrated",
                   global_box_threshold: float = None,
                   global_image_threshold: float = None,
                   embedding_backbone: str = "resnet18",
                   reference_boxes_per_proposal: int = 1,
                   reference_box_percentile: float = 95.0,
                   reference_image_percentile: float = 100.0,
                   reference_image_margin: float = 0.0):
    if defect_types is None:
        defect_types = CATEGORIES.get(category, [])

    cat_dir = MVTEC_ROOT / category
    clf = ClassifierInference.from_pretrained(num_classes=2, embedding_backbone=embedding_backbone)

    all_images = []
    for dtype in defect_types:
        test_dir = cat_dir / "test" / dtype
        gt_dir = cat_dir / "ground_truth" / dtype
        images = sorted(test_dir.glob("*.png")) + sorted(test_dir.glob("*.jpg"))
        print(f"  {category}/{dtype}: {len(images)} test images")
        for img_path in images:
            all_images.append((img_path, gt_dir, dtype, None, None))

    print(f"\n  Total: {len(all_images)} images across {len(defect_types)} defect types")
    print(f"  Seeds: {SEEDS}")

    seed_metrics = {}
    seed_per_defect = {}
    seed_raw = {}
    seed_threshold = {}
    seed_threshold_per_defect = {}
    all_seed_results = []

    for si, seed in enumerate(SEEDS):
        t0 = time.time()
        print(f"\n  === Seed {seed} ({si+1}/{len(SEEDS)}) ===", flush=True)
        results = _run_one_seed(seed, all_images, clf, defect_types)
        elapsed = time.time() - t0
        print(f"    Done: {len(results)} rows in {elapsed:.0f}s")
        all_seed_results.extend(results)

        metrics, per_defect, total_tp, total_fp, raw_p = _compute_metrics(results, defect_types)
        seed_metrics[seed] = metrics
        seed_per_defect[seed] = per_defect
        seed_raw[seed] = (total_tp, total_fp, raw_p)
        mode_overall, mode_per_defect = _evaluate_threshold_mode_seed(
            seed, all_images, clf, defect_types,
            threshold_mode=threshold_mode,
            global_box_threshold=global_box_threshold,
            global_image_threshold=global_image_threshold,
            reference_boxes_per_proposal=reference_boxes_per_proposal,
            reference_box_percentile=reference_box_percentile,
            reference_image_percentile=reference_image_percentile,
            reference_image_margin=reference_image_margin,
        )
        seed_threshold[seed] = mode_overall
        seed_threshold_per_defect[seed] = mode_per_defect

    os.makedirs("score_out", exist_ok=True)
    name_suffix = f"{embedding_backbone}_{threshold_mode}"
    csv_out = FROM / "score_out" / f"mvtec_{category}_{name_suffix}_drift.csv"
    keys = ["seed", "image", "defect_type", "box_idx", "is_tp", "is_fn", "n_gt", "area_ratio", "conf",
            "layer", "drift_mode", "drift_score", "cos_drift", "norm_ratio"]
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_seed_results)

    lines = []
    lines.append(f"\n{'='*80}")
    lines.append(f"MVTec {category.upper()} - DCLP v2 + Phase 2 ({len(SEEDS)}-seed)")
    lines.append(f"{'='*80}")
    lines.append(f"  Images: {len(all_images)}, Seeds: {SEEDS}")

    lines.append(f"\n  Phase 1 RAW (avgpool/cosine) per seed:")
    for seed in SEEDS:
        tp, fp, p = seed_raw[seed]
        lines.append(f"    seed={seed}: TP={tp}, FP={fp}, P={p:.3f}")

    raw_ps = [seed_raw[s][2] for s in SEEDS]
    lines.append(f"    Mean P@box: {_fmt(np.mean(raw_ps), np.std(raw_ps), 3)}")

    lines.append(f"\n  {'Layer':<10} {'Mode':<18} {'AUROC':>20} {'AP':>20} {'Cohen_d':>20}")
    lines.append(f"  {'-'*90}")

    for mode in DRIFT_MODES:
        for layer in LAYERS:
            vals = [seed_metrics[s][(layer, mode)] for s in SEEDS if (layer, mode) in seed_metrics[s]]
            if not vals:
                continue
            aurocs = [v["auroc"] for v in vals]
            aps = [v["ap"] for v in vals]
            cds = [v["cohens_d"] for v in vals]
            lines.append(f"  {layer:<10} {mode:<18} {_fmt(np.mean(aurocs), np.std(aurocs))} {'':>4} {_fmt(np.mean(aps), np.std(aps))} {'':>4} {_fmt(np.mean(cds), np.std(cds), 3)}")

    lines.append(f"\n  Per-image Otsu Threshold (mean +/- std across seeds):")
    for mode in DRIFT_MODES:
        for layer in LAYERS:
            vals = [seed_metrics[s][(layer, mode)] for s in SEEDS if (layer, mode) in seed_metrics[s]]
            if not vals:
                continue
            f1s = [v["otsu_f1"] for v in vals]
            ps = [v["otsu_p"] for v in vals]
            rs = [v["otsu_r"] for v in vals]
            c100s = [v["cost_100"] for v in vals]
            lines.append(f"    {layer}/{mode}: F1={_fmt(np.mean(f1s), np.std(f1s), 3)} P={_fmt(np.mean(ps), np.std(ps), 3)} R={_fmt(np.mean(rs), np.std(rs), 3)} Cost100={np.mean(c100s):.1f}")

    lines.append(f"\n  Per-defect breakdown (avgpool/cosine, per-image Otsu, mean +/- std):")
    for dtype in defect_types:
        dvals = [seed_per_defect[s][dtype] for s in SEEDS if dtype in seed_per_defect[s]]
        if not dvals:
            continue
        f1s = [v["otsu_f1"] for v in dvals]
        ps = [v["otsu_p"] for v in dvals]
        rs = [v["otsu_r"] for v in dvals]
        c100s = [v["cost_100"] for v in dvals]
        n_imgs = dvals[0]["n_imgs"]
        lines.append(f"    {dtype:<25} N={n_imgs:>3} F1={_fmt(np.mean(f1s), np.std(f1s), 3)} P={_fmt(np.mean(ps), np.std(ps), 3)} R={_fmt(np.mean(rs), np.std(rs), 3)} Cost100={np.mean(c100s):.1f}")

    mode_label = "Normal-Calibrated" if threshold_mode == "normal_calibrated" else "In-Image-Reference"
    lines.append(f"\n  {mode_label} Evaluation (avgpool/cosine, mean +/- std across seeds):")
    f1s = [seed_threshold[s]["f1"] for s in SEEDS]
    ps = [seed_threshold[s]["p"] for s in SEEDS]
    rs = [seed_threshold[s]["r"] for s in SEEDS]
    lines.append(f"    Overall: F1={_fmt(np.mean(f1s), np.std(f1s), 3)} P={_fmt(np.mean(ps), np.std(ps), 3)} R={_fmt(np.mean(rs), np.std(rs), 3)}")
    for dtype in defect_types:
        dvals = [seed_threshold_per_defect[s][dtype] for s in SEEDS if dtype in seed_threshold_per_defect[s]]
        if not dvals:
            continue
        f1s = [v["f1"] for v in dvals]
        ps = [v["p"] for v in dvals]
        rs = [v["r"] for v in dvals]
        n_imgs = dvals[0]["n_imgs"]
        lines.append(f"    {dtype:<25} N={n_imgs:>3} F1={_fmt(np.mean(f1s), np.std(f1s), 3)} P={_fmt(np.mean(ps), np.std(ps), 3)} R={_fmt(np.mean(rs), np.std(rs), 3)}")

    report = "\n".join(lines)
    print(report)

    report_path = FROM / "score_out" / f"mvtec_{category}_{name_suffix}_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report: {report_path}")

    avgpool_cosine_vals = [seed_metrics[s][("avgpool", "cosine")]
                           for s in SEEDS if ("avgpool", "cosine") in seed_metrics[s]]
    avgpool_cosine_otsu_f1 = (float(np.mean([v["otsu_f1"] for v in avgpool_cosine_vals]))
                              if avgpool_cosine_vals else 0.0)

    return {
        "report_path": str(report_path),
        "csv_path": str(csv_out),
        "avgpool_cosine_otsu_f1": avgpool_cosine_otsu_f1,
        "seed_metrics": seed_metrics,
        "threshold_mode_summary": seed_threshold,
        "threshold_mode_label": mode_label,
        "normal_calibrated_summary": seed_threshold if threshold_mode == "normal_calibrated" else None,
        "in_image_reference_summary": seed_threshold if threshold_mode == "in_image_reference" else None,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", required=True, choices=["bottle", "cable"])
    parser.add_argument("--threshold-mode", choices=["normal_calibrated", "in_image_reference"], default="normal_calibrated")
    parser.add_argument("--global-box-threshold", type=float, default=None)
    parser.add_argument("--global-image-threshold", type=float, default=None)
    parser.add_argument("--embedding-backbone", choices=["resnet18", "vit_b16", "dinov2_vits14"], default="resnet18")
    parser.add_argument("--reference-boxes-per-proposal", type=int, default=1)
    parser.add_argument("--reference-box-percentile", type=float, default=95.0)
    parser.add_argument("--reference-image-percentile", type=float, default=100.0)
    parser.add_argument("--reference-image-margin", type=float, default=0.0)
    args = parser.parse_args()
    evaluate_mvtec(
        args.category,
        threshold_mode=args.threshold_mode,
        global_box_threshold=args.global_box_threshold,
        global_image_threshold=args.global_image_threshold,
        embedding_backbone=args.embedding_backbone,
        reference_boxes_per_proposal=args.reference_boxes_per_proposal,
        reference_box_percentile=args.reference_box_percentile,
        reference_image_percentile=args.reference_image_percentile,
        reference_image_margin=args.reference_image_margin,
    )
