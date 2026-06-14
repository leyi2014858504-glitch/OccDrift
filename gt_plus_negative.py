"""GT + Negative Boxes Ablation Study
===================================
Tests whether adding artificial negative (background) boxes restores Otsu
thresholding when only GT boxes are available as positive samples.

Hypothesis: Otsu needs a bimodal distribution (high-drift defects + low-drift
background) to find a meaningful threshold. Pure GT boxes are all high-drift
(单峰分布), causing Otsu to degenerate. Adding random negative boxes injects
a low-drift mode, restoring bimodality and enabling proper thresholding.

Experiment design:
  For each image, use ALL GT boxes as positives. Add N negative boxes per
  GT box, sampled randomly from background regions (IoU < 0.1 with any GT).
  Compute Otsu threshold on the combined drift distribution.

Parameters:
  NEG_RATIOS = [0, 1, 3, 5, 10]   # negatives per GT box
    0   → pure GT boxes (no negatives) → Otsu on single-mode distribution?
    ≥1  → GT + N× negatives → does F1 peak at some ratio?

Expected outcome:
  - ratio=0: Otsu fails (single peak → no valid split)
  - ratio=1: F1 peak (just enough negatives to form bimodal)
  - ratio→large: F1 decays (too many negatives dilute the positive signal)
"""

import sys, os, time
from pathlib import Path
import numpy as np, cv2

FROM = Path(__file__).parent
sys.path.insert(0, str(FROM))

from textile_check import read_image_to_srgb
from classifier import ClassifierInference
from verify_pipeline import occlude_median_fill, drift_score, otsu_threshold

# ── Constants ────────────────────────────────────────────────────────────────
IOU_THR = 0.5          # IoU threshold for TP matching
NEG_IOU_MAX = 0.1       # max IoU with GT for a negative box to be valid
MAX_SIDE = 1200         # max image side after resize
MIN_BOX_AREA = 16       # min connected-component area for GT mask → box
NEG_BOX_MIN = 40        # min negative box side length
NEG_BOX_MAX = 200       # max negative box side length

# ── Drift metric modes ──────────────────────────────────────────────────────
# "cosine": 1 - cos(feat_base, feat_occ)   — angular distance (current)
# "l2":     ||feat_base - feat_occ||_2     — raw Euclidean distance
DRIFT_MODES = ["cosine", "l2"]

# ── Utility functions ────────────────────────────────────────────────────────

def resize_image(rgb, ms=MAX_SIDE):
    h, w = rgb.shape[:2]
    if max(h, w) <= ms:
        return rgb
    s = ms / max(h, w)
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def gt_mask_to_boxes(mask, min_area=MIN_BOX_AREA):
    """Extract bounding boxes from a binary defect mask via connected components."""
    if mask is None or mask.sum() < 10:
        return []
    n, _, st, _ = cv2.connectedComponentsWithStats((mask > 10).astype(np.uint8), 4)
    return [(int(st[i, 0]), int(st[i, 1]),
             int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3]))
            for i in range(1, n) if st[i, 4] >= min_area]


def box_iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) +
                    (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-8)


def random_boxes(H, W, n, gt_boxes, rng):
    """Sample *n* random boxes that don't overlap with any GT box."""
    boxes = []
    for _ in range(n * 3):  # oversample to handle rejections
        w = rng.randint(NEG_BOX_MIN, min(NEG_BOX_MAX, W // 2))
        h = rng.randint(NEG_BOX_MIN, min(NEG_BOX_MAX, H // 2))
        x1 = rng.randint(0, max(1, W - w))
        y1 = rng.randint(0, max(1, H - h))
        b = (x1, y1, x1 + w, y1 + h)
        if all(box_iou(b, gb) < NEG_IOU_MAX for gb in gt_boxes):
            boxes.append(b)
        if len(boxes) >= n:
            break
    return boxes


def match_boxes(pred, gt, iou_thr=IOU_THR):
    """Greedy match: each GT box matched at most once. Returns (tp, fp, fn)."""
    matched = set()
    tp = 0
    for pb in pred:
        pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
        for gi, gb in enumerate(gt):
            if gi in matched:
                continue
            if box_iou(pt, gb) >= iou_thr:
                tp += 1
                matched.add(gi)
                break
    return tp, len(pred) - tp, len(gt) - len(matched)

# ── Core experiment ──────────────────────────────────────────────────────────

def run(name, img_dir, mask_dir, neg_ratios, drift_mode="cosine"):
    """Run GT+negative ablation on one defect category.

    Args:
        name:        defect name (e.g. "oil", "scratch")
        img_dir:     path to test images
        mask_dir:    path to GT binary masks
        neg_ratios:  list of ints, #negative boxes per GT box (0 = pure GT)
        drift_mode:  "cosine" or "l2"
    """
    print(f"\n{'='*60}", flush=True)
    print(f"  GT+NEGATIVE ABLATION: {name}  [drift={drift_mode}]", flush=True)
    print(f"{'='*60}", flush=True)

    t0 = time.time()
    clf = ClassifierInference.from_pretrained()
    rng = np.random.RandomState(42)

    imgs = sorted(Path(img_dir).glob("*.png")) + sorted(Path(img_dir).glob("*.jpg"))
    print(f"  Images: {len(imgs)}", flush=True)

    total = {r: {"tp": 0, "fp": 0, "fn": 0} for r in neg_ratios}
    skipped = {r: 0 for r in neg_ratios}     # images where Otsu is impossible
    total_gt = 0                              # total GT boxes across all images
    total_pure_otsu_imgs = 0                  # images where pure Otsu was attempted

    for ii, img_path in enumerate(imgs):
        try:
            rgb = read_image_to_srgb(str(img_path))
            rgb_r = resize_image(rgb)
            H, W = rgb_r.shape[:2]

            gt_mask = cv2.imread(str(Path(mask_dir) / (img_path.stem + ".png")), 0)
            if gt_mask is None or gt_mask.sum() < 10:
                continue
            if gt_mask.shape[0] != H or gt_mask.shape[1] != W:
                gt_mask = cv2.resize(gt_mask, (W, H), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask)
            if len(gt_boxes) == 0:
                continue

            n_gt = len(gt_boxes)
            total_gt += n_gt

            feat_base = clf.extract_feature(rgb_r, "avgpool")

            _dscore_key = "drift_score" if drift_mode == "cosine" else "l2_drift"

            # Pre-compute drift scores for all GT boxes
            gt_drifts = []
            for (x1, y1, x2, y2) in gt_boxes:
                occ = occlude_median_fill(rgb_r, x1, y1, x2, y2)
                d = drift_score(feat_base, clf.extract_feature(occ, "avgpool"), mode=drift_mode)
                gt_drifts.append(d[_dscore_key])

            for neg_per_gt in neg_ratios:
                n_neg = neg_per_gt * n_gt

                if n_neg == 0:
                    # Pure GT boxes only — no negatives added
                    if n_gt < 2:
                        # Otsu is mathematically undefined on a single point
                        skipped[neg_per_gt] += 1
                        continue
                    total_pure_otsu_imgs += 1
                    boxes = [{"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
                              "drift_score": gt_drifts[i]}
                             for i, b in enumerate(gt_boxes)]
                else:
                    neg_boxes = random_boxes(H, W, n_neg, gt_boxes, rng)
                    neg_drifts = []
                    for (x1, y1, x2, y2) in neg_boxes:
                        occ = occlude_median_fill(rgb_r, x1, y1, x2, y2)
                        d = drift_score(feat_base, clf.extract_feature(occ, "avgpool"), mode=drift_mode)
                        neg_drifts.append(d[_dscore_key])
                    boxes = (
                        [{"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
                          "drift_score": gt_drifts[i]}
                         for i, b in enumerate(gt_boxes)]
                        +
                        [{"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
                          "drift_score": neg_drifts[i]}
                         for i, b in enumerate(neg_boxes)]
                    )

                # Otsu thresholding
                drifts = np.array([b["drift_score"] for b in boxes])
                thr = otsu_threshold(drifts, n_bins=min(128, len(drifts)))
                kept = [b for b in boxes if b["drift_score"] >= thr]
                tp, fp, fn = match_boxes(kept, gt_boxes)
                total[neg_per_gt]["tp"] += tp
                total[neg_per_gt]["fp"] += fp
                total[neg_per_gt]["fn"] += fn

        except Exception:
            pass

        if (ii + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  [{ii+1}/{len(imgs)}] {elapsed:.0f}s", flush=True)

    # ── Report ───────────────────────────────────────────────────────────────
    lines = [
        f"\n{'='*60}",
        f"  GT+NEGATIVE ABLATION: {name}",
        f"{'='*60}",
        f"  Total GT boxes across all images: {total_gt}",
        f"  Images where pure Otsu was possible (≥2 GT boxes): {total_pure_otsu_imgs}",
        "",
        f"  {'Ratio':>12}  {'TP':>6}  {'FP':>6}  {'FN':>6}  {'Prec':>7}  {'Rec':>7}  {'F1':>7}  {'Skipped':>7}",
    ]
    for neg_per_gt in neg_ratios:
        r = total[neg_per_gt]
        prec = r["tp"] / (r["tp"] + r["fp"]) if (r["tp"] + r["fp"]) > 0 else 0
        rec = r["tp"] / (r["tp"] + r["fn"]) if (r["tp"] + r["fn"]) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        if neg_per_gt == 0:
            label = "pure GT"
        else:
            label = f"GT + {neg_per_gt}x neg"
        lines.append(
            f"  {label:>12}  {r['tp']:>6}  {r['fp']:>6}  {r['fn']:>6}  "
            f"{prec:>7.3f}  {rec:>7.3f}  {f1:>7.3f}  {skipped[neg_per_gt]:>7}"
        )
    lines.append(f"\n  Elapsed: {time.time() - t0:.0f}s")

    report = "\n".join(lines)
    print(report, flush=True)
    (FROM / "score_out" / f"gt_negative_{name}_{drift_mode}.txt").write_text(report)

# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Ratios: N negative boxes per GT box (0 = pure GT only, no negatives)
    NEG_RATIOS = [0, 1, 3, 5, 10]

    # (defect_name, image_directory, ground_truth_mask_directory)
    DEFECTS = [
        ("oil",     "oil",     "ground_truth_2"),      # Oil_*.jpg  ↔  ground_truth_2/*.png
        ("scratch", "scratch", "ground_truth_1"),      # Scr_*.jpg  ↔  ground_truth_1/*.png
        ("stain",   "stain",   "test/ground_truth"),   # Sta_*.jpg  ↔  test/ground_truth/*.png
    ]

    for name, img_dir, mask_dir in DEFECTS:
        for dm in DRIFT_MODES:
            try:
                run(name, img_dir, mask_dir, NEG_RATIOS, drift_mode=dm)
            except Exception as e:
                print(f"  FAILED {name} [{dm}]: {e}", flush=True)
                import traceback
                traceback.print_exc()

    print("\n  ALL DONE", flush=True)
