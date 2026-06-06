"""
Generalization Test — 仅 System C (PatchCore boxes + drift/Otsu)
在 MVTec (bottle, cable) 和 MT tile 上跑端到端评估。
"""
import sys, os, time
from pathlib import Path
import numpy as np, cv2

FROM = Path(__file__).parent
sys.path.insert(0, str(FROM))

from baselines.patchcore import (
    PatchCoreFeatureExtractor, build_memory_bank, build_faiss_index,
    anomaly_map_patchcore, anomaly_map_to_boxes,
)
from textile_check import read_image_to_srgb
from classifier import ClassifierInference
from verify_pipeline import occlude_median_fill, drift_score, otsu_threshold

IOU_THR = 0.2
MAX_SIDE = 1200


def resize_image(rgb, ms=MAX_SIDE):
    h, w = rgb.shape[:2]
    if max(h, w) <= ms: return rgb
    s = ms / max(h, w)
    return cv2.resize(rgb, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)


def gt_mask_to_boxes(mask, min_area=16):
    if mask is None or mask.sum() < 10: return []
    n, _, st, _ = cv2.connectedComponentsWithStats((mask > 10).astype(np.uint8), 4)
    return [(int(st[i,0]),int(st[i,1]),int(st[i,0]+st[i,2]),int(st[i,1]+st[i,3]))
            for i in range(1,n) if st[i,4] >= min_area]


def box_iou(a, b):
    ix1=max(a[0],b[0]); iy1=max(a[1],b[1]); ix2=min(a[2],b[2]); iy2=min(a[3],b[3])
    inter = max(0,ix2-ix1)*max(0,iy2-iy1)
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-8)


def match_boxes(pred, gt, iou_thr=IOU_THR):
    matched = set(); tp = 0
    for pb in pred:
        pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
        for gi, gb in enumerate(gt):
            if gi in matched: continue
            if box_iou(pt, gb) >= iou_thr: tp+=1; matched.add(gi); break
    return tp, len(pred)-tp, len(gt)-len(matched)


def evaluate_dataset(name, normal_dir, test_images):
    os.makedirs(FROM / "score_out", exist_ok=True)

    # ── Phase 1: Build/load PatchCore memory bank ──
    print(f"\n{'='*60}", flush=True)
    print(f"  {name}: PatchCore memory bank...", flush=True)
    t_bank = time.time()

    # Check for existing cache from run_fair_comparison
    existing_caches = sorted((FROM / "score_out").glob("patchcore_memory_bank_*.npz"))
    cache_path = FROM / "score_out" / f"_pcbank_{name.replace('/','_')}.npz"

    if cache_path.exists():
        cache = np.load(str(cache_path))
        memory_bank = cache["memory_bank"]
        norm_factor = float(cache["norm_factor"][0])
        extractor = PatchCoreFeatureExtractor()
        index = build_faiss_index(memory_bank)
        print(f"  Loaded cached: {memory_bank.shape[0]} patches ({time.time()-t_bank:.1f}s)", flush=True)
    else:
        memory_bank, extractor, norm_factor, index = build_memory_bank(str(normal_dir))
        np.savez(str(cache_path), memory_bank=memory_bank, norm_factor=np.array([norm_factor]))
        print(f"  Built: {memory_bank.shape[0]} patches ({time.time()-t_bank:.1f}s)", flush=True)

    # ── Phase 2: Load classifier ──
    t_clf = time.time()
    clf = ClassifierInference.from_pretrained()
    print(f"  Classifier loaded ({time.time()-t_clf:.1f}s)", flush=True)

    # ── Phase 3: Evaluate System C ──
    results = {"tp": 0, "fp": 0, "fn": 0}
    t_eval = time.time()

    for ii, (img_path, gt_path) in enumerate(test_images):
        try:
            rgb = read_image_to_srgb(str(img_path))
            rgb_r = resize_image(rgb)
            H_r, W_r = rgb_r.shape[:2]

            gt_mask = cv2.imread(str(gt_path), 0) if gt_path and Path(gt_path).exists() else None
            if gt_mask is not None:
                if gt_mask.shape[0] != H_r or gt_mask.shape[1] != W_r:
                    gt_mask = cv2.resize(gt_mask, (W_r, H_r), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []

            # PatchCore anomaly map
            amap = anomaly_map_patchcore(rgb_r, index, extractor, norm_factor)

            # PatchCore boxes
            boxes = anomaly_map_to_boxes(amap, (H_r, W_r), threshold=0.0, percentile=97.0, max_boxes=15)

            # Drift verification
            feat_base = clf.extract_feature(rgb_r, "avgpool")
            for box in boxes:
                x1,y1,x2,y2 = box["x1"],box["y1"],box["x2"],box["y2"]
                occ = occlude_median_fill(rgb_r, x1,y1,x2,y2)
                feat_occ = clf.extract_feature(occ, "avgpool")
                dr = drift_score(feat_base, feat_occ, mode="cosine")
                box["drift_score"] = dr["drift_score"]

            # Otsu filter
            if len(boxes) >= 2:
                drifts = np.array([b["drift_score"] for b in boxes])
                thr = otsu_threshold(drifts, n_bins=min(128, len(drifts)))
                kept = [b for b in boxes if b["drift_score"] >= thr]
            else:
                kept = boxes

            tp, fp, fn = match_boxes(kept, gt_boxes)
            results["tp"] += tp; results["fp"] += fp; results["fn"] += fn

        except Exception as e:
            print(f"    ERROR [{img_path.name}]: {e}", flush=True)

        if (ii+1) % 20 == 0 or (ii+1) == len(test_images):
            print(f"    [{ii+1}/{len(test_images)}] {time.time()-t_eval:.0f}s", flush=True)

    elapsed = time.time() - t_eval
    prec = results["tp"]/(results["tp"]+results["fp"]) if (results["tp"]+results["fp"])>0 else 0
    rec = results["tp"]/(results["tp"]+results["fn"]) if (results["tp"]+results["fn"])>0 else 0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0

    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"  GENERALIZATION: {name}")
    lines.append(f"{'='*60}")
    lines.append(f"  Test images: {len(test_images)}")
    lines.append(f"  Memory bank: {memory_bank.shape[0]} patches")
    lines.append(f"  Eval time: {elapsed:.0f}s")
    lines.append(f"")
    lines.append(f"  System C (PatchCore + drift/Otsu):")
    lines.append(f"    TP={results['tp']}  FP={results['fp']}  FN={results['fn']}")
    lines.append(f"    Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}")

    report = "\n".join(lines)
    print(report, flush=True)

    report_path = FROM / "score_out" / f"generalization_{name.replace('/','_')}.txt"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"  Saved: {report_path}", flush=True)


def run_mvtec(category):
    cat_dir = FROM / "MVTec" / category
    defect_types = {
        "bottle": ["broken_large", "broken_small", "contamination"],
        "cable": ["bent_wire", "cable_swap", "combined", "cut_inner_insulation",
                  "cut_outer_insulation", "missing_cable", "missing_wire", "poke_insulation"],
    }[category]
    normal_dir = cat_dir / "train" / "good"
    test_images = []
    for dtype in defect_types:
        test_dir = cat_dir / "test" / dtype
        gt_dir = cat_dir / "ground_truth" / dtype
        for img_path in sorted(test_dir.glob("*.png")) + sorted(test_dir.glob("*.jpg")):
            gt_path = gt_dir / (img_path.stem + "_mask.png")
            test_images.append((img_path, str(gt_path) if gt_path.exists() else None))
    print(f"  MVTec/{category}: {len(test_images)} test, {len(list(normal_dir.glob('*.png')))} normal", flush=True)
    evaluate_dataset(f"mvtec_{category}", normal_dir, test_images)


def run_mt():
    mt_root = FROM / "Magentic Tile"
    defect_types = ["Break", "Crack", "Fray", "Uneven"]
    normal_dir = mt_root / "MT_Free" / "Imgs"
    test_images = []
    for dtype in defect_types:
        imgs_dir = mt_root / f"MT_{dtype}" / "Imgs"
        for img_path in sorted(imgs_dir.glob("*.jpg")):
            gt_path = img_path.with_suffix(".png")
            test_images.append((img_path, str(gt_path) if gt_path.exists() else None))
    print(f"  MT tile: {len(test_images)} test, {len(list(normal_dir.glob('*.jpg')))} normal", flush=True)
    evaluate_dataset("mt_tile", normal_dir, test_images)


ALL_DATASETS = {
    "bottle": lambda: run_mvtec("bottle"),
    "cable":  lambda: run_mvtec("cable"),
    "mt":     run_mt,
}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(ALL_DATASETS.keys()) + ["all"], default="all",
                        help="Which dataset to run (default: all)")
    args = parser.parse_args()

    if args.dataset == "all":
        targets = list(ALL_DATASETS.items())
    else:
        targets = [(args.dataset, ALL_DATASETS[args.dataset])]

    t_all = time.time()
    for name, fn in targets:
        print(f"\n{'='*60}", flush=True)
        print(f"  STARTING: {name}", flush=True)
        print(f"{'='*60}", flush=True)
        t0 = time.time()
        try:
            fn()
        except Exception as e:
            print(f"  FAILED: {name}: {e}", flush=True)
            import traceback; traceback.print_exc()
        print(f"\n  {name} done in {time.time()-t0:.0f}s", flush=True)
    print(f"\n  ALL DONE in {time.time()-t_all:.0f}s", flush=True)
