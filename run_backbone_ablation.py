"""
Backbone Oracle Ablation — run all backbones and save results.

Usage:
  python run_backbone_ablation.py              # run all backbones
  python run_backbone_ablation.py --skip-done  # skip already completed ones

Results are saved incrementally to score_out/backbone_{name}_result.txt
Combined report saved to score_out/backbone_oracle_ablation.txt
"""
import sys, os, time, gc, traceback, json
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn.functional as F
from torchvision import models

FROM = Path(__file__).parent
sys.path.insert(0, str(FROM))

DEFECT_TYPES = {
    "oil":     {"img_dir": "oil",     "gt_dir": "ground_truth_2", "prefix": "Oil_", "ext": ".jpg"},
    "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_", "ext": ".jpg"},
    "stain":   {"img_dir": "stain",   "gt_dir": "test/ground_truth", "prefix": "Sta_", "ext": ".jpg"},
}
IOU_THR = 0.2
MAX_SIDE = 1200
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_srgb(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

def resize(img, ms=MAX_SIDE):
    h, w = img.shape[:2]
    if max(h, w) <= ms: return img
    s = ms / max(h, w)
    return cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_LINEAR)

def gt_boxes(mask, ma=16):
    n, _, st, _ = cv2.connectedComponentsWithStats((mask > 10).astype(np.uint8), 4)
    return [(int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP]),
             int(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH]),
             int(st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT]))
            for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= ma]

def iou(a, b):
    ix1=max(a[0],b[0]); iy1=max(a[1],b[1]); ix2=min(a[2],b[2]); iy2=min(a[3],b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-8)

def occlude(rgb, x1, y1, x2, y2):
    H, W = rgb.shape[:2]; out = rgb.copy()
    x1c, y1c, x2c, y2c = max(0,x1), max(0,y1), min(W,x2), min(H,y2)
    pad = 10
    rx1, ry1 = max(0, x1c-pad), max(0, y1c-pad)
    rx2, ry2 = min(W, x2c+pad), min(H, y2c+pad)
    ring = rgb[ry1:ry2, rx1:rx2].copy()
    mask = np.zeros(ring.shape[:2], dtype=bool)
    mask[max(0,y1c-ry1):max(0,y2c-ry1), max(0,x1c-rx1):max(0,x2c-rx1)] = True
    ring[mask] = 0
    if (~mask).sum() > 0:
        for c in range(3): out[y1c:y2c, x1c:x2c, c] = float(ring[:,:,c][~mask].mean())
    else:
        out[y1c:y2c, x1c:x2c] = 0.5
    return out

def otsu(values, n_bins=128):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2: return float(np.median(v)) if len(v) > 0 else 0.0
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-12: return lo
    hist, edges = np.histogram(v, bins=n_bins, range=(lo, hi))
    ctrs = (edges[:-1] + edges[1:]) / 2.0
    total = int(hist.sum())
    if total == 0: return float(np.median(v))
    st = np.sum(hist*ctrs); sb=0.0; wb=0; bv=0.0; best=float(np.median(v))
    for i in range(n_bins):
        wb += hist[i]
        if wb == 0: continue
        wf = total - wb
        if wf == 0: break
        sb += hist[i]*ctrs[i]
        vv = wb*wf*((sb/wb)-((st-sb)/wf))**2
        if vv > bv: bv=vv; best=ctrs[i]
    return best

def drift_cos(a, b):
    a = a.astype(np.float64).flatten()
    b = b.astype(np.float64).flatten()
    return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

def preprocess_imagenet(rgb_f32, size=224):
    rgb_resized = cv2.resize(rgb_f32, (size, size), interpolation=cv2.INTER_LINEAR)
    chw = rgb_resized.transpose(2, 0, 1).copy()
    for c in range(3):
        chw[c] = (chw[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
    return torch.from_numpy(chw).float().unsqueeze(0).to(DEVICE)


# ── Backbone wrappers ──

class ResNetExtractor:
    def __init__(self, name):
        if name == "resnet18":
            self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.dim = 512
        elif name == "resnet50":
            self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.dim = 2048
        self.model.to(DEVICE).eval()
        self.name = name

    @torch.no_grad()
    def extract(self, rgb_f32):
        t = preprocess_imagenet(rgb_f32)
        feat = {}
        def hook(m, inp, out):
            feat["v"] = F.adaptive_avg_pool2d(out, 1).flatten(1).detach().cpu()
        h = self.model.layer4.register_forward_hook(hook)
        self.model(t)
        h.remove()
        result = feat["v"][0].numpy().astype(np.float32)
        del feat, t
        return result


class ViTExtractor:
    def __init__(self):
        import timm
        self.model = timm.create_model('vit_base_patch16_224', pretrained=True)
        self.model.eval()
        self.model.to(DEVICE)
        self.dim = 768
        self.name = "vit_base_patch16_224"

    @torch.no_grad()
    def extract(self, rgb_f32):
        t = preprocess_imagenet(rgb_f32)
        feat = self.model.forward_features(t)
        result = feat[:, 0, :][0].cpu().numpy().astype(np.float32)
        del feat, t
        return result


class DINOv2Extractor:
    def __init__(self):
        import timm
        self.model = timm.create_model('vit_small_patch14_dinov2', pretrained=True, img_size=224)
        self.model.eval()
        self.model.to(DEVICE)
        self.dim = 384
        self.name = "dinov2_vits14"

    @torch.no_grad()
    def extract(self, rgb_f32):
        t = preprocess_imagenet(rgb_f32)
        feat = self.model.forward_features(t)
        result = feat[:, 0, :][0].cpu().numpy().astype(np.float32)
        del feat, t
        return result


BACKBONES = [
    ("ResNet-18",    "resnet18",  lambda: ResNetExtractor("resnet18")),
    ("ResNet-50",    "resnet50",  lambda: ResNetExtractor("resnet50")),
    ("ViT-B/16",     "vit",       lambda: ViTExtractor()),
    ("DINOv2-ViT-S", "dinov2",    lambda: DINOv2Extractor()),
]


def oracle_evaluate(images_dir, gt_dir, prefix, ext, extractor, defect_name):
    img_dir = FROM / images_dir
    gtd = FROM / gt_dir
    images = sorted(img_dir.glob(f"{prefix}*{ext}"))
    results = []; all_d = []; t0 = time.time()

    for ii, img_path in enumerate(images):
        try:
            rgb = resize(read_srgb(str(img_path)))
            H, W = rgb.shape[:2]
            gt_path = gtd / img_path.name.replace(ext, ".png")
            gmask = cv2.imread(str(gt_path), 0)
            if gmask is None:
                results.append({"n_gt": 0, "tp": 0, "fp": 0, "fn": 0}); continue
            if gmask.shape[0] != H or gmask.shape[1] != W:
                gmask = cv2.resize(gmask, (W, H), interpolation=cv2.INTER_NEAREST)
            gbs = gt_boxes(gmask)
            if not gbs:
                results.append({"n_gt": 0, "tp": 0, "fp": 0, "fn": 0}); continue

            fb = extractor.extract(rgb)
            scored = []
            for (x1, y1, x2, y2) in gbs:
                occ = occlude(rgb, x1, y1, x2, y2)
                fo = extractor.extract(occ)
                dr = drift_cos(fb, fo)
                scored.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "drift_score": dr})
                all_d.append(dr)

            da = np.array([b["drift_score"] for b in scored])
            if len(da) >= 2:
                thr = otsu(da)
                kept = [b for b in scored if b["drift_score"] >= thr]
            else:
                kept = scored

            matched = set(); tp = 0
            for pb in kept:
                pt = (pb["x1"], pb["y1"], pb["x2"], pb["y2"])
                for gi, gb in enumerate(gbs):
                    if gi in matched: continue
                    if iou(pt, gb) >= IOU_THR: tp += 1; matched.add(gi); break
            results.append({"n_gt": len(gbs), "tp": tp, "fp": len(kept)-tp, "fn": len(gbs)-len(matched)})
        except Exception as e:
            print(f"    IMG ERROR [{ii}] {img_path.name}: {e}", flush=True)
            results.append({"n_gt": 0, "tp": 0, "fp": 0, "fn": 0})

        if (ii + 1) % 100 == 0:
            print(f"    {defect_name} [{ii+1}/{len(images)}] {time.time()-t0:.0f}s", flush=True)

    elapsed = time.time() - t0
    tp_t = sum(r["tp"] for r in results)
    fp_t = sum(r["fp"] for r in results)
    fn_t = sum(r["fn"] for r in results)
    prec = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
    rec = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    return {"tp": tp_t, "fp": fp_t, "fn": fn_t, "prec": prec, "rec": rec, "f1": f1,
            "n_images": len(images), "elapsed": elapsed}


def run_single_backbone(bb_name, bb_id, bb_fn, skip_done=False):
    out_dir = FROM / "score_out"
    os.makedirs(out_dir, exist_ok=True)
    result_path = out_dir / f"backbone_{bb_id}_result.txt"

    if skip_done and result_path.exists():
        print(f"[SKIP] {bb_name} already done: {result_path}", flush=True)
        return True

    print(f"\n{'='*60}", flush=True)
    print(f"Loading {bb_name}...", flush=True)

    try:
        extractor = bb_fn()
    except Exception as e:
        print(f"  FAILED to load {bb_name}: {e}", flush=True)
        return False

    print(f"  Loaded. dim={extractor.dim}, device={DEVICE}", flush=True)

    out = []
    out.append(f"Backbone: {bb_name}  (dim={extractor.dim})")
    out.append(f"Device: {DEVICE}")
    out.append(f"{'Defect':<10} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>7} {'Recall':>7} {'F1':>7}  {'Time':>6}")
    out.append(f"{'-'*62}")

    for defect_type in ["oil", "scratch", "stain"]:
        info = DEFECT_TYPES[defect_type]
        print(f"  {defect_type}...", flush=True)
        try:
            r = oracle_evaluate(info["img_dir"], info["gt_dir"],
                                info["prefix"], info["ext"], extractor, defect_type)
        except Exception as e:
            print(f"    {defect_type} FAILED: {traceback.format_exc()}", flush=True)
            out.append(f"{defect_type:<10} {'ERROR':>5}")
            continue

        line = (f"{defect_type:<10} {r['tp']:>5} {r['fp']:>5} {r['fn']:>5} "
                f"{r['prec']:>7.3f} {r['rec']:>7.3f} {r['f1']:>7.3f}  ({r['elapsed']:.0f}s)")
        out.append(line)
        print(f"    {line}", flush=True)

    # Save individual result
    report = "\n".join(out)
    with open(result_path, "w") as f:
        f.write(report + "\n")
    print(f"\n  Saved: {result_path}", flush=True)

    del extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


def combine_results():
    """Read all individual result files and create a combined report."""
    out_dir = FROM / "score_out"
    lines = []
    lines.append("=" * 80)
    lines.append("BACKBONE ORACLE ABLATION: Combined Results")
    lines.append("Protocol: GT boxes -> drift -> Otsu -> defect-level eval")
    lines.append("Dataset: MSD oil/scratch/stain (400 images each)")
    lines.append("=" * 80)
    lines.append("")

    # Header
    lines.append(f"{'Backbone':<15} {'Defect':<10} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>7} {'Recall':>7} {'F1':>7}")
    lines.append(f"{'-'*72}")

    for bb_name, bb_id, _ in BACKBONES:
        result_path = out_dir / f"backbone_{bb_id}_result.txt"
        if not result_path.exists():
            lines.append(f"{bb_name:<15} {'(not run)':<10}")
            continue
        with open(result_path) as f:
            for line in f:
                line = line.rstrip()
                # Skip header lines
                if line.startswith("Backbone:") or line.startswith("Device:") or line.startswith("Defect") or line.startswith("-"):
                    continue
                if line.strip() and not line.startswith("Backbone") and not line.startswith("Device"):
                    parts = line.split()
                    if len(parts) >= 7:
                        defect = parts[0]
                        lines.append(f"{bb_name:<15} {line}")

    report = "\n".join(lines)
    combined_path = out_dir / "backbone_oracle_ablation.txt"
    with open(combined_path, "w") as f:
        f.write(report + "\n")
    print(f"\nCombined report: {combined_path}", flush=True)
    print(report, flush=True)


def main():
    skip_done = "--skip-done" in sys.argv

    print(f"Device: {DEVICE}", flush=True)
    print(f"Backbone Oracle Ablation", flush=True)
    print(f"Skip done: {skip_done}", flush=True)

    for bb_name, bb_id, bb_fn in BACKBONES:
        run_single_backbone(bb_name, bb_id, bb_fn, skip_done=skip_done)

    combine_results()
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
