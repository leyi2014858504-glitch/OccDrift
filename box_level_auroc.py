#!/usr/bin/env python3
"""
Per-image Box AUROC: PatchCore proposals + ClassifierInference drift.

Core idea:
  1. For each defect image, use PatchCore to generate proposal boxes.
  2. Match proposals to GT boxes (IoU >= 0.2) → TP / FP labels.
  3. Compute drift for each proposal via occlude_median_fill + ClassifierInference.
  4. Per-image AUROC: how well drift_score separates TP from FP proposals.
  5. Report mean ± std across all valid images.
"""
import sys, os, time, gc, argparse
from pathlib import Path
import numpy as np
import cv2
import faiss
import torch

FROM = Path(__file__).parent
sys.path.insert(0, str(FROM))

from classifier import ClassifierInference
from baselines.patchcore import (
    PatchCoreFeatureExtractor, build_faiss_index, build_memory_bank,
    anomaly_map_patchcore, anomaly_map_to_boxes,
)
from verify_pipeline import occlude_median_fill, drift_score

IOU_THR = 0.2
MAX_SIDE = 1200
MAX_IMAGES = 400
DRIFT_MODE = "l2"  # can be overridden via --drift-mode


# ---------------------------------------------------------------------------
# Image I/O helpers
# ---------------------------------------------------------------------------

def read_image(path):
    """Read an image file → RGB float32 [0,1] via textile_check."""
    from textile_check import read_image_to_srgb
    return read_image_to_srgb(str(path))


def resize_image(rgb):
    """Resize so max(H,W) ≤ MAX_SIDE, preserving aspect ratio."""
    H, W = rgb.shape[:2]
    if max(H, W) > MAX_SIDE:
        scale = MAX_SIDE / max(H, W)
        rgb = cv2.resize(rgb, (int(W * scale), int(H * scale)),
                         interpolation=cv2.INTER_AREA)
    return rgb


# ---------------------------------------------------------------------------
# Box utilities
# ---------------------------------------------------------------------------

def box_iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-8)


def match_proposals_to_gt(proposals, gt_boxes, iou_thr=0.2):
    """Greedy one-to-one match. Returns (tp_set, fp_set) of proposal indices."""
    tp_set = set()
    matched_gt = set()
    for pi, pb in enumerate(proposals):
        pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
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
    fp_set = set(range(len(proposals))) - tp_set
    return tp_set, fp_set


def gt_mask_to_boxes(mask, min_area=16):
    """Extract bounding boxes from a binary GT mask via connectedComponents."""
    if mask is None or mask.max() < 10:
        return []
    n, _, st, _ = cv2.connectedComponentsWithStats(
        (mask > 10).astype(np.uint8), connectivity=4)
    boxes = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            x1 = int(st[i, cv2.CC_STAT_LEFT])
            y1 = int(st[i, cv2.CC_STAT_TOP])
            boxes.append((
                x1, y1,
                x1 + int(st[i, cv2.CC_STAT_WIDTH]),
                y1 + int(st[i, cv2.CC_STAT_HEIGHT]),
            ))
    return boxes


# ---------------------------------------------------------------------------
# Per-image AUROC
# ---------------------------------------------------------------------------

def compute_auroc(y_true, y_scores):
    """Mann-Whitney U AUROC (no sklearn dependency)."""
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    pos = y_scores[y_true == 1]
    neg = y_scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    auc = 0.0
    for p in pos:
        auc += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return auc / (len(pos) * len(neg))


# ---------------------------------------------------------------------------
# Load / build PatchCore memory bank
# ---------------------------------------------------------------------------

def load_pc_bank(cache_path):
    """Load a cached PatchCore memory bank (memory_bank + norm_factor)."""
    cache = np.load(str(cache_path))
    memory_bank = cache["memory_bank"]
    norm_factor = float(cache["norm_factor"][0])
    extractor = PatchCoreFeatureExtractor()
    index = build_faiss_index(memory_bank)
    return memory_bank, extractor, norm_factor, index


def get_or_build_pc_bank(dataset_name, normal_dir, cache_path):
    """Load from cache if it exists; otherwise build from scratch and cache."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"  Loading cached PatchCore bank: {cache_path}")
        return load_pc_bank(str(cache_path))

    print(f"  Building PatchCore bank from: {normal_dir}")
    normal_dir = Path(normal_dir)
    memory_bank, extractor, norm_factor, index = build_memory_bank(str(normal_dir))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, memory_bank=memory_bank, norm_factor=np.array([norm_factor]))
    print(f"  Saved cache: {cache_path}")
    return memory_bank, extractor, norm_factor, index


# ---------------------------------------------------------------------------
# Main evaluation for one dataset
# ---------------------------------------------------------------------------

def run_one(name, cache_path, normal_dir, test_images, clf, max_images=200):
    print(f"\n{'='*60}", flush=True)
    print(f"  PER-IMAGE BOX AUROC: {name}", flush=True)
    print(f"  Test images: {len(test_images)}", flush=True)

    t0 = time.time()

    # --- Load/build PatchCore memory bank ---------------------------------
    memory_bank, pc_ext, norm_factor, pc_index = get_or_build_pc_bank(
        name, normal_dir, cache_path)
    print(f"  Memory bank: {memory_bank.shape}, norm_factor: {norm_factor:.4f}")

    per_image_aurocs = []
    total_tp = 0
    total_fp = 0

    for ii, (img_path, gt_path) in enumerate(test_images[:max_images]):
        try:
            # (a) Read and resize image
            rgb = read_image(str(img_path))
            if rgb is None:
                continue
            rgb_r = resize_image(rgb)
            H, W = rgb_r.shape[:2]

            # (b) PatchCore anomaly map
            amap = anomaly_map_patchcore(rgb_r, pc_index, pc_ext, norm_factor)

            # (c) Get proposal boxes
            proposals = anomaly_map_to_boxes(
                amap, (H, W), threshold=0.0, percentile=97.0, max_boxes=15)

            if len(proposals) < 2:
                continue

            # (d) Read GT mask and extract gt_boxes
            gt_mask = None
            if gt_path is not None and Path(gt_path).exists():
                gt_mask = cv2.imread(str(gt_path), 0)
                if gt_mask is not None and (gt_mask.shape[0] != H or gt_mask.shape[1] != W):
                    gt_mask = cv2.resize(gt_mask, (W, H), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask)
            if len(gt_boxes) == 0:
                continue

            # (e) Match proposals to GT
            tp_set, fp_set = match_proposals_to_gt(proposals, gt_boxes, iou_thr=IOU_THR)

            # Skip if all proposals are same label (no discrimination possible)
            if len(tp_set) == 0 or len(fp_set) == 0:
                continue

            # (f) Compute whole-image base feature (once per image)
            feat_base = clf.extract_feature(rgb_r, "avgpool")

            # (g) Compute drift for each TP / FP proposal
            labels = []
            scores = []

            for pi, box in enumerate(proposals):
                if pi not in tp_set and pi not in fp_set:
                    continue
                x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                occ = occlude_median_fill(rgb_r, x1, y1, x2, y2)
                feat_occ = clf.extract_feature(occ, "avgpool")
                d = drift_score(feat_base, feat_occ, mode=DRIFT_MODE)
                labels.append(1 if pi in tp_set else 0)
                scores.append(d["drift_score"])

            auroc = compute_auroc(labels, scores)
            per_image_aurocs.append(auroc)
            total_tp += len(tp_set)
            total_fp += len(fp_set)

        except Exception:
            pass

        if (ii + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"    [{ii+1}/{min(len(test_images), max_images)}] "
                  f"images_with_auroc:{len(per_image_aurocs)} "
                  f"total_TP:{total_tp} total_FP:{total_fp} "
                  f"{elapsed:.0f}s", flush=True)

    # --- Report ------------------------------------------------------------
    mean_auroc = float(np.mean(per_image_aurocs)) if per_image_aurocs else 0.0
    std_auroc = float(np.std(per_image_aurocs)) if per_image_aurocs else 0.0
    elapsed = time.time() - t0

    lines = [
        f"{'='*60}",
        f"  PER-IMAGE BOX AUROC: {name}",
        f"{'='*60}",
        f"  Images with valid AUROC: {len(per_image_aurocs)} / {min(len(test_images), max_images)}",
        f"  Total TP proposals: {total_tp}",
        f"  Total FP proposals: {total_fp}",
        f"  Mean AUROC = {mean_auroc:.4f} ± {std_auroc:.4f}",
        f"  Elapsed: {elapsed:.0f}s",
    ]
    report = "\n".join(lines)
    print(report, flush=True)

    out_dir = FROM / "score_out"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"per_image_box_auroc_{name}.txt"
    with open(out_path, "w") as f:
        f.write(report + "\n")
    print(f"  Saved: {out_path}")

    # Release GPU / system memory
    del pc_index
    del pc_ext
    del memory_bank
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return mean_auroc, std_auroc


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

def collect_mvtec_test_images(cat, defect_types):
    """Collect (img_path, gt_mask_path_or_None) for an MVTec AD category."""
    cat_dir = FROM / "MVTec" / cat
    test_images = []
    for dtype in defect_types:
        test_dir = cat_dir / "test" / dtype
        for p in sorted(test_dir.glob("*.png")):
            gt = cat_dir / "ground_truth" / dtype / (p.stem + "_mask.png")
            test_images.append((p, str(gt) if gt.exists() else None))
    return test_images


def collect_mt_test_images(dtypes):
    """Collect (img_path, gt_mask_path_or_None) for Magnetic Tile dataset."""
    mt_root = FROM / "Magentic Tile"
    test_images = []
    for dtype in dtypes:
        img_dir = mt_root / f"MT_{dtype}" / "Imgs"
        for p in sorted(img_dir.glob("*.jpg")):
            gt = p.with_suffix(".png")
            test_images.append((p, str(gt) if gt.exists() else None))
    return test_images


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drift-mode", default=DRIFT_MODE, choices=["cosine", "cosine_weighted", "cosine_log", "l2"])
    args = parser.parse_args()
    DRIFT_MODE = args.drift_mode

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Drift mode: {DRIFT_MODE}")

    # Load ClassifierInference once (ImageNet-pretrained ResNet18)
    print("Loading ClassifierInference (from_pretrained)...")
    clf = ClassifierInference.from_pretrained()

    datasets = []

    # MVTec bottle
    datasets.append((
        "mvtec_bottle",
        FROM / "score_out" / "_pcbank_mvtec_bottle.npz",
        FROM / "MVTec" / "bottle" / "train" / "good",
        collect_mvtec_test_images("bottle", ["broken_large", "broken_small", "contamination"]),
    ))

    # MVTec cable
    datasets.append((
        "mvtec_cable",
        FROM / "score_out" / "_pcbank_mvtec_cable.npz",
        FROM / "MVTec" / "cable" / "train" / "good",
        collect_mvtec_test_images("cable", [
            "bent_wire", "cable_swap", "combined", "cut_inner_insulation",
            "cut_outer_insulation", "missing_cable", "missing_wire", "poke_insulation",
        ]),
    ))

    # MT tile
    datasets.append((
        "mt_tile",
        FROM / "score_out" / "_pcbank_mt_tile.npz",
        FROM / "Magentic Tile" / "MT_Free" / "Imgs",
        collect_mt_test_images(["Break", "Crack", "Fray", "Uneven"]),
    ))

    # MSD screen defects — same PatchCore bank (shared "good" directory)
    def collect_msd_test_images(img_dir, gt_dir):
        img_dir = FROM / img_dir
        gt_dir = FROM / gt_dir
        images = []
        for p in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
            gt = gt_dir / (p.stem + ".png")
            images.append((p, str(gt) if gt.exists() else None))
        return images

    pc_bank = FROM / "score_out" / "_pcbank_msd.npz"
    normal_good = FROM / "good"

    datasets.append(("msd_oil",    pc_bank, normal_good, collect_msd_test_images("oil",     "ground_truth_2")))
    datasets.append(("msd_scratch", pc_bank, normal_good, collect_msd_test_images("scratch", "ground_truth_1")))
    datasets.append(("msd_stain",   pc_bank, normal_good, collect_msd_test_images("stain",   "test/ground_truth")))

    for name, cache_path, normal_dir, test_images in datasets:
        try:
            run_one(name, cache_path, normal_dir, test_images, clf, max_images=MAX_IMAGES)
        except Exception as e:
            print(f"  FAILED {name}: {e}", flush=True)
            import traceback
            traceback.print_exc()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n  ALL DONE", flush=True)
