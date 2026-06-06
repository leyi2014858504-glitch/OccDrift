"""Per-image percentile threshold sweep: replace Otsu with top-k% drift."""
import sys, os, time
from pathlib import Path
import numpy as np, cv2

FROM = Path(__file__).parent
sys.path.insert(0, str(FROM))

from baselines.patchcore import (
    PatchCoreFeatureExtractor, build_faiss_index,
    anomaly_map_patchcore, anomaly_map_to_boxes,
)
from textile_check import read_image_to_srgb
from classifier import ClassifierInference
from verify_pipeline import occlude_median_fill, drift_score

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
            for i in range(1,n) if st[i,4]>=min_area]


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


def load_bank(dataset, normal_dir):
    cache_path = FROM / "score_out" / f"_pcbank_{dataset}.npz"
    if cache_path.exists():
        cache = np.load(str(cache_path))
        bank = cache["memory_bank"]
        nf = float(cache["norm_factor"][0])
        ext = PatchCoreFeatureExtractor()
        idx = build_faiss_index(bank)
        print(f"  Loaded cache: {bank.shape[0]} patches", flush=True)
        return bank, ext, nf, idx
    from baselines.patchcore import build_memory_bank
    bank, ext, nf, idx = build_memory_bank(str(normal_dir))
    np.savez(str(cache_path), memory_bank=bank, norm_factor=np.array([nf]))
    print(f"  Built: {bank.shape[0]} patches", flush=True)
    return bank, ext, nf, idx


def run_one(name, normal_dir, test_images, percentiles):
    print(f"\n{'='*60}", flush=True)
    print(f"  PERCENTILE SWEEP: {name} ({len(test_images)} imgs)", flush=True)
    print(f"{'='*60}", flush=True)

    t0 = time.time()
    bank, ext, nf, idx = load_bank(name, normal_dir)
    clf = ClassifierInference.from_pretrained()

    # Accumulate per-image TP/FP/FN per percentile
    total = {p: {"tp":0,"fp":0,"fn":0} for p in percentiles}

    for ii, (img_path, gt_path) in enumerate(test_images):
        try:
            rgb = read_image_to_srgb(str(img_path))
            rgb_r = resize_image(rgb)
            H, W = rgb_r.shape[:2]

            gt_mask = cv2.imread(str(gt_path), 0) if gt_path and Path(gt_path).exists() else None
            if gt_mask is not None and (gt_mask.shape[0]!=H or gt_mask.shape[1]!=W):
                gt_mask = cv2.resize(gt_mask, (W,H), interpolation=cv2.INTER_NEAREST)
            gt_boxes = gt_mask_to_boxes(gt_mask) if gt_mask is not None else []
            if len(gt_boxes) == 0: continue

            amap = anomaly_map_patchcore(rgb_r, idx, ext, nf)
            boxes = anomaly_map_to_boxes(amap, (H,W), threshold=0.0, percentile=97.0, max_boxes=15)
            if len(boxes) < 2: continue

            feat_base = clf.extract_feature(rgb_r, "avgpool")
            for b in boxes:
                occ = occlude_median_fill(rgb_r, b["x1"], b["y1"], b["x2"], b["y2"])
                d = drift_score(feat_base, clf.extract_feature(occ, "avgpool"), mode="cosine")
                b["drift_score"] = d["drift_score"]

            # Sort by drift descending
            boxes.sort(key=lambda b: b["drift_score"], reverse=True)

            for pct in percentiles:
                k = max(1, int(np.ceil(len(boxes) * pct / 100)))
                kept = boxes[:k]
                tp, fp, fn = match_boxes(kept, gt_boxes)
                total[pct]["tp"] += tp
                total[pct]["fp"] += fp
                total[pct]["fn"] += fn

        except Exception as e:
            pass

        if (ii+1) % 50 == 0:
            print(f"  [{ii+1}/{len(test_images)}] {time.time()-t0:.0f}s", flush=True)

    # Report
    lines = [f"\n{'='*60}", f"  PERCENTILE SWEEP: {name}", f"{'='*60}"]
    lines.append(f"  {'Pct':>5}  {'TP':>6}  {'FP':>6}  {'FN':>6}  {'Prec':>7}  {'Rec':>7}  {'F1':>7}")
    best_pct, best_f1 = None, 0
    for pct in percentiles:
        t = total[pct]
        prec = t["tp"]/(t["tp"]+t["fp"]) if (t["tp"]+t["fp"])>0 else 0
        rec = t["tp"]/(t["tp"]+t["fn"]) if (t["tp"]+t["fn"])>0 else 0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
        lines.append(f"  {pct:>4}%  {t['tp']:>6}  {t['fp']:>6}  {t['fn']:>6}  {prec:>7.3f}  {rec:>7.3f}  {f1:>7.3f}")
        if f1 > best_f1:
            best_f1, best_pct = f1, pct
    lines.append(f"  Best: {best_pct}% → F1={best_f1:.3f}")
    lines.append(f"  Elapsed: {time.time()-t0:.0f}s")

    report = "\n".join(lines)
    print(report, flush=True)
    with open(FROM/"score_out"/f"percentile_sweep_{name}.txt", "w") as f:
        f.write(report)


if __name__ == "__main__":
    PERCENTILES = [10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]

    datasets = []

    # MVTec bottle
    cat_dir = FROM / "MVTec" / "bottle"
    test_imgs = []
    for dtype in ["broken_large","broken_small","contamination"]:
        for p in sorted((cat_dir/"test"/dtype).glob("*.png")):
            gt = cat_dir/"ground_truth"/dtype/(p.stem+"_mask.png")
            test_imgs.append((p, str(gt) if gt.exists() else None))
    datasets.append(("mvtec_bottle", cat_dir/"train"/"good", test_imgs))

    # MVTec cable
    cat_dir = FROM / "MVTec" / "cable"
    test_imgs = []
    for dtype in ["bent_wire","cable_swap","combined","cut_inner_insulation",
                  "cut_outer_insulation","missing_cable","missing_wire","poke_insulation"]:
        for p in sorted((cat_dir/"test"/dtype).glob("*.png")):
            gt = cat_dir/"ground_truth"/dtype/(p.stem+"_mask.png")
            test_imgs.append((p, str(gt) if gt.exists() else None))
    datasets.append(("mvtec_cable", cat_dir/"train"/"good", test_imgs))

    # MT tile
    mt_root = FROM / "Magentic Tile"
    test_imgs = []
    for dtype in ["Break","Crack","Fray","Uneven"]:
        for p in sorted((mt_root/f"MT_{dtype}"/"Imgs").glob("*.jpg")):
            gt = p.with_suffix(".png")
            test_imgs.append((p, str(gt) if gt.exists() else None))
    datasets.append(("mt_tile", mt_root/"MT_Free"/"Imgs", test_imgs))

    for name, normal_dir, test_imgs in datasets:
        try:
            run_one(name, normal_dir, test_imgs, PERCENTILES)
        except Exception as e:
            print(f"  FAILED {name}: {e}", flush=True)
            import traceback; traceback.print_exc()

    print("\n  ALL DONE", flush=True)
