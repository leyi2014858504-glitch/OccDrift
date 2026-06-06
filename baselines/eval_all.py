#!/usr/bin/env python3
"""Unified Comparison — all 5 datasets, cosine drift only.

Phase1 (score map) + DCLP (cosine@layer1~avgpool) + PatchCore + GradCAM.
F1_best_thr = box-level global best-threshold;
F1_otsu = per-image Otsu (main table caliber).
"""
import os, sys, time, csv, argparse
from pathlib import Path
from typing import Dict, List
import numpy as np
import cv2

FROM = Path(__file__).parent.parent
sys.path.insert(0, str(FROM))
from textile_check import read_image_to_srgb
from screen_eval import DEFECT_TYPES, gt_mask_to_boxes, match_boxes
from dclp_proposer_v2 import dclp_proposer
from verify_pipeline import otsu_threshold

MAX_SIDE = 1200
MAX_BOXES = 15

DATASET_CONFIG = {
    "oil": {
        "phase1_key": "oil",
        "drift_csv": "screen_oil_drift.csv",
        "patchcore_csv": "screen_oil_patchcore.csv",
        "gradcam_csv": "screen_oil_gradcam_thr{thr}.csv",
        "test_start": 40,
    },
    "scratch": {
        "phase1_key": "scratch",
        "drift_csv": "screen_scratch_drift.csv",
        "patchcore_csv": "screen_scratch_patchcore.csv",
        "gradcam_csv": "screen_scratch_gradcam_thr{thr}.csv",
        "test_start": 40,
    },
    "bottle": {
        "phase1_key": None,
        "drift_csv": "mvtec_bottle_drift.csv",
        "patchcore_csv": "mvtec_bottle_patchcore.csv",
        "gradcam_csv": None,
        "test_start": 0,
    },
    "cable": {
        "phase1_key": None,
        "drift_csv": "mvtec_cable_drift.csv",
        "patchcore_csv": "mvtec_cable_patchcore.csv",
        "gradcam_csv": None,
        "test_start": 0,
    },
    "mt": {
        "phase1_key": None,
        "drift_csv": "mt_drift.csv",
        "patchcore_csv": "mt_patchcore.csv",
        "gradcam_csv": None,
        "test_start": 0,
    },
}


def resize_image(rgb: np.ndarray) -> np.ndarray:
    H, W = rgb.shape[:2]
    if max(H, W) > MAX_SIDE:
        scale = MAX_SIDE / max(H, W)
        rgb = cv2.resize(rgb, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    return rgb


def evaluate_phase1(defect_type: str, max_images: int = 0, test_start: int = 40) -> List[Dict]:
    info = DEFECT_TYPES[defect_type]
    images = sorted((FROM / info["img_dir"]).glob(info["prefix"] + "*" + info["ext"]))
    if max_images and max_images < len(images):
        images = images[:max_images]
    if test_start:
        images = images[test_start:]

    t0 = time.time()
    all_results = []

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

        _, raw_boxes = dclp_proposer(rgb, max_boxes=MAX_BOXES)

        H, W = rgb.shape[:2]
        tp_set, fp_set, fn_count = match_boxes(raw_boxes, gt_boxes, iou_thr=0.2)

        for pi, box in enumerate(raw_boxes):
            area = (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])
            all_results.append({
                "image": img_path.name,
                "box_idx": pi,
                "is_tp": 1 if pi in tp_set else 0,
                "is_fn": 0,
                "score": box.get("conf", 0),
                "area_ratio": round(area / (H * W + 1e-8), 6),
                "x1": box["x1"], "y1": box["y1"], "x2": box["x2"], "y2": box["y2"],
            })

        for fn_idx in range(fn_count):
            all_results.append({
                "image": img_path.name,
                "box_idx": -(fn_idx + 1),
                "is_tp": 0,
                "is_fn": 1,
                "score": 0,
                "area_ratio": 0,
                "x1": 0, "y1": 0, "x2": 0, "y2": 0,
            })

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"  Phase1 {defect_type} {i+1}/{len(images)} ({elapsed:.0f}s)")

    return all_results


def load_csv(path: str, test_start: int = 0) -> List[Dict]:
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            img_name = r["image"]
            if test_start:
                try:
                    stem = Path(img_name).stem
                    tail = stem.split("_")[-1]
                    num = int(tail) if tail.isdigit() else int("".join(c for c in tail if c.isdigit()))
                    if num <= test_start:
                        continue
                except (ValueError, IndexError):
                    pass
            r["is_tp"] = int(r.get("is_tp", "0") or "0")
            r["is_fn"] = int(r.get("is_fn", "0") or "0")
            r["score"] = float(r.get("score", r.get("drift_score", r.get("cam_score", 0))))
            r["area_ratio"] = float(r.get("area_ratio", 0))
            rows.append(r)
    return rows


def compute_metrics(results: List[Dict]) -> Dict:
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score
    active = [r for r in results if not int(r.get("is_fn", 0))]
    fn_count = sum(int(r.get("is_fn", 0)) for r in results if int(r.get("is_fn", 0)))
    tp = sum(int(r.get("is_tp", 0)) for r in active)
    fp = len(active) - tp

    metrics = {"tp_raw": tp, "fp_raw": fp, "total": len(active), "fn_raw": fn_count}

    if len(active) == 0:
        for k in ("auroc", "ap", "p", "r", "f1", "threshold", "tp", "fp"):
            metrics[k] = 0.0
        return metrics

    y_true = np.array([int(r.get("is_tp", 0)) for r in active])
    y_score = np.array([float(r.get("score", 0)) for r in active])

    if len(np.unique(y_true)) >= 2 and len(y_true) > 0:
        metrics["auroc"] = roc_auc_score(y_true, y_score)
        metrics["ap"] = average_precision_score(y_true, y_score)

        best_f1, best_thr, best_p, best_r = 0.0, 0.0, 0.0, 0.0
        for thr in np.linspace(np.percentile(y_score, 2), np.percentile(y_score, 98), 50):
            y_pred = (y_score >= thr).astype(int)
            if len(np.unique(y_pred)) < 2:
                continue
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
                best_p = precision_score(y_true, y_pred, zero_division=0)
                best_r = recall_score(y_true, y_pred, zero_division=0)

        y_pred_best = (y_score >= best_thr).astype(int)
        metrics["p"] = best_p
        metrics["r"] = best_r
        metrics["f1"] = best_f1
        metrics["threshold"] = best_thr
        metrics["tp"] = int(y_pred_best.sum())
        metrics["fp"] = int((1 - y_true[y_pred_best == 1]).sum()) if y_pred_best.sum() > 0 else 0
    else:
        metrics["auroc"] = metrics["ap"] = metrics["p"] = metrics["r"] = metrics["f1"] = 0.0
        metrics["threshold"] = 0.0
        metrics["tp"] = metrics["fp"] = 0

    return metrics


def compute_per_image_otsu_f1(results: List[Dict]) -> Dict:
    active = [r for r in results if not int(r.get("is_fn", 0))]

    images = sorted(set(r["image"] for r in active))
    tp_o, fp_o, fn_o = 0, 0, 0
    for img_name in images:
        img_rows = [r for r in active if r["image"] == img_name]
        img_fn = sum(int(r.get("is_fn", 0)) for r in results if r["image"] == img_name)
        d_img = np.array([float(r.get("score", 0)) for r in img_rows])
        l_img = np.array([int(r.get("is_tp", 0)) for r in img_rows])
        n_gt = int(l_img.sum()) + img_fn
        if len(d_img) < 2:
            pred_img = np.zeros(len(d_img), dtype=int)
        else:
            otsu_thr = otsu_threshold(d_img, n_bins=min(128, len(d_img)))
            pred_img = (d_img >= otsu_thr).astype(int)
        tp_o += int(((pred_img == 1) & (l_img == 1)).sum())
        fp_o += int(((pred_img == 1) & (l_img == 0)).sum())
        fn_o += n_gt - int(((pred_img == 1) & (l_img == 1)).sum())

    prec = tp_o / (tp_o + fp_o) if (tp_o + fp_o) > 0 else 0
    rec = tp_o / (tp_o + fn_o) if (tp_o + fn_o) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return {"f1": f1, "p": prec, "r": rec, "tp": tp_o, "fp": fp_o, "fn": fn_o}


CSV_COLUMNS = [
    "dataset", "method", "AUROC", "AP",
    "F1_best_thr", "P_best_thr", "R_best_thr", "threshold",
    "F1_otsu", "P_otsu", "R_otsu",
    "raw_TP", "raw_FP", "raw_FN",
]


def compare_dataset(dataset_key: str, max_images: int = 0) -> List[Dict]:
    from screen_eval import LAYERS, DRIFT_MODES

    cfg = DATASET_CONFIG[dataset_key]
    label = dataset_key.upper()

    print(f"\n{'='*90}")
    print(f"   Unified Comparison — {label}")
    print(f"   (F1_col1 = box-level best-thr | F1_col2 = per-image Otsu)")
    print(f"{'='*90}")
    print(f"  {'Method':<30} {'AUROC':>7} {'F1_bthr':>7} {'P':>6} {'R':>6} | {'F1_otsu':>7} {'P_o':>6} {'R_o':>6}")
    print(f"  {'-'*90}")

    methods: Dict[str, List[Dict]] = {}

    if cfg["phase1_key"]:
        print(f"\n  [Phase1] Running...", flush=True)
        phase1_rows = evaluate_phase1(cfg["phase1_key"], max_images, cfg["test_start"])
        methods["Phase1 (score map)"] = phase1_rows

    csv_ours = FROM / "score_out" / cfg["drift_csv"]
    if csv_ours.exists():
        all_rows = load_csv(str(csv_ours), cfg["test_start"])
        for layer in LAYERS:
            rows = [r for r in all_rows
                    if r.get("drift_mode", "") == "cosine"
                    and r.get("layer", "") == layer]
            if rows:
                methods[f"DCLP (cosine@{layer})"] = rows

    pc_csv = FROM / "score_out" / cfg["patchcore_csv"]
    if pc_csv.exists():
        pc_rows = load_csv(str(pc_csv), cfg["test_start"])
        if pc_rows:
            methods["PatchCore"] = pc_rows

    if cfg["gradcam_csv"]:
        for thr in [0.3, 0.5]:
            gc_path = FROM / "score_out" / cfg["gradcam_csv"].format(thr=thr)
            if gc_path.exists():
                gc_rows = load_csv(str(gc_path), cfg["test_start"])
                if gc_rows:
                    methods[f"GradCAM (thr={thr})"] = gc_rows

    csv_rows = []
    best_f1 = 0.0
    best_name = ""
    for name, results in methods.items():
        m = compute_metrics(results)
        o = compute_per_image_otsu_f1(results)
        auroc_str = f"{m['auroc']:.4f}" if m.get("auroc") else "N/A"
        print(f"  {name:<30} {auroc_str:>7} {m['f1']:>7.3f} {m['p']:>6.3f} {m['r']:>6.3f} | "
              f"{o['f1']:>7.3f} {o['p']:>6.3f} {o['r']:>6.3f}")
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_name = name

        csv_rows.append({
            "dataset": label,
            "method": name,
            "AUROC": f"{m.get('auroc', 0):.4f}" if m.get("auroc") else "",
            "AP": f"{m.get('ap', 0):.4f}" if m.get("ap") else "",
            "F1_best_thr": f"{m['f1']:.4f}",
            "P_best_thr": f"{m.get('p', 0):.4f}",
            "R_best_thr": f"{m.get('r', 0):.4f}",
            "threshold": f"{m.get('threshold', 0):.6f}",
            "F1_otsu": f"{o['f1']:.4f}",
            "P_otsu": f"{o['p']:.4f}",
            "R_otsu": f"{o['r']:.4f}",
            "raw_TP": m["tp_raw"],
            "raw_FP": m["fp_raw"],
            "raw_FN": m["fn_raw"],
        })

    print(f"\n  Best (box-level F1): {best_name} (F1={best_f1:.3f})")

    print(f"\n  {'Method':<30} {'raw_TP':>7} {'raw_FP':>7} {'raw_FN':>7} {'thr':>8} {'AUROC':>7}")
    for row in csv_rows:
        thr_str = row["threshold"]
        auroc_s = row["AUROC"] if row["AUROC"] else "N/A"
        print(f"  {row['method']:<30} {row['raw_TP']:>7} {row['raw_FP']:>7} {row['raw_FN']:>7} {thr_str:>8} {auroc_s:>7}")

    return csv_rows


def main():
    all_keys = list(DATASET_CONFIG.keys())
    parser = argparse.ArgumentParser(description="Unified comparison across all datasets")
    parser.add_argument("dataset", choices=all_keys + ["all"],
                        help="Dataset key or 'all'")
    parser.add_argument("--max-images", type=int, default=0,
                        help="Max test images per dataset (0=all)")
    args = parser.parse_args()

    keys = all_keys if args.dataset == "all" else [args.dataset]

    all_csv_rows = []
    for k in keys:
        rows = compare_dataset(k, args.max_images)
        all_csv_rows.extend(rows)

    out_dir = FROM / "score_out"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "unified_comparison.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(all_csv_rows)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
