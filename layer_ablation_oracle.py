import sys, os, time, traceback
from pathlib import Path
import numpy as np, cv2, torch

sys.path.insert(0, str(Path(__file__).parent))

DEFECT_TYPES = {
    "oil":     {"img_dir": "oil",     "gt_dir": "ground_truth_2", "prefix": "Oil_", "ext": ".jpg"},
    "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_", "ext": ".jpg"},
    "stain":   {"img_dir": "stain",   "gt_dir": "test/ground_truth", "prefix": "Sta_", "ext": ".jpg"},
}
IOU_THR = 0.2
FROM = Path(__file__).parent
LAYERS = {"avgpool": 512, "layer4": 512, "layer3": 256, "layer2": 128, "layer1": 64}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

dbg = open("score_out/_layer_debug.txt", "w")

try:
    from torchvision import models as tv_models

    def preprocess_imagenet(rgb_f32, size=224):
        """HWC float32 [0,1] -> 1xCxHxW normalized tensor."""
        rgb_resized = cv2.resize(rgb_f32, (size, size), interpolation=cv2.INTER_LINEAR)
        chw = rgb_resized.transpose(2, 0, 1).copy()
        for c in range(3):
            chw[c] = (chw[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        return torch.from_numpy(chw).float().unsqueeze(0)

    class MultiLayerExtractor:
        def __init__(self):
            self.model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
            self.model.eval()
            dbg.write(f"Model loaded. Layers: {[n for n,_ in self.model.named_children()]}\n")
            dbg.flush()

        def extract(self, img_chw, layer_name):
            # img_chw: CHW float32 [0,1] — apply ImageNet normalization
            if img_chw.ndim == 3:
                rgb_hwc = img_chw.transpose(1, 2, 0)  # CHW -> HWC
            else:
                rgb_hwc = img_chw
            x = preprocess_imagenet(rgb_hwc)
            feat = {}
            def hook_fn(m, inp, out):
                feat["v"] = out.detach()
            target = getattr(self.model, layer_name)
            h = target.register_forward_hook(hook_fn)
            with torch.no_grad():
                self.model(x)
            h.remove()
            t = feat["v"]
            if t.ndim == 4:
                t = t.mean(dim=(2, 3))
            return t.flatten().numpy()

    def drift_cos(a, b):
        a = a.astype(np.float64).flatten()
        b = b.astype(np.float64).flatten()
        return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-8))

    def otsu(values, n_bins=128):
        v = np.asarray(values, dtype=np.float64)
        v = v[np.isfinite(v)]
        if len(v) < 2:
            return float(np.median(v)) if len(v) > 0 else 0.0
        lo, hi = float(v.min()), float(v.max())
        if hi - lo < 1e-12: return lo
        hist, edges = np.histogram(v, bins=n_bins, range=(lo, hi))
        ctrs = (edges[:-1]+edges[1:])/2.0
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

    def occlude(rgb, x1, y1, x2, y2):
        H,W = rgb.shape[:2]; out = rgb.copy()
        x1c,y1c,x2c,y2c = max(0,x1),max(0,y1),min(W,x2),min(H,y2)
        pad=10; rx1,ry1=max(0,x1c-pad),max(0,y1c-pad); rx2,ry2=min(W,x2c+pad),min(H,y2c+pad)
        ring = rgb[ry1:ry2,rx1:rx2].copy()
        mask = np.zeros(ring.shape[:2], dtype=bool)
        mask[max(0,y1c-ry1):max(0,y2c-ry1), max(0,x1c-rx1):max(0,x2c-rx1)] = True
        ring[mask]=0
        if (~mask).sum()>0:
            for c in range(3): out[y1c:y2c,x1c:x2c,c] = float(ring[:,:,c][~mask].mean())
        else: out[y1c:y2c,x1c:x2c]=0.5
        return out

    def resize(img, ms=1200):
        h,w=img.shape[:2]
        if max(h,w)<=ms: return img
        s=ms/max(h,w)
        return cv2.resize(img,(int(w*s),int(h*s)),interpolation=cv2.INTER_LINEAR)

    def read_srgb(p):
        return cv2.cvtColor(cv2.imread(p),cv2.COLOR_BGR2RGB).astype(np.float32)/255.0

    def gt_boxes(mask, ma=16):
        n,_,st,_ = cv2.connectedComponentsWithStats((mask>10).astype(np.uint8),4)
        return [(int(st[i,cv2.CC_STAT_LEFT]),int(st[i,cv2.CC_STAT_TOP]),
                 int(st[i,cv2.CC_STAT_LEFT]+st[i,cv2.CC_STAT_WIDTH]),
                 int(st[i,cv2.CC_STAT_TOP]+st[i,cv2.CC_STAT_HEIGHT])) for i in range(1,n) if st[i,cv2.CC_STAT_AREA]>=ma]

    def iou(a,b):
        ix1=max(a[0],b[0]);iy1=max(a[1],b[1]);ix2=min(a[2],b[2]);iy2=min(a[3],b[3])
        inter=max(0,ix2-ix1)*max(0,iy2-iy1)
        return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter+1e-8)

    dbg.write("Functions defined OK\n"); dbg.flush()

    out = []
    extractor = MultiLayerExtractor()

    for defect_type in ["oil", "scratch", "stain"]:
        info = DEFECT_TYPES[defect_type]
        img_dir = FROM / info["img_dir"]
        gt_dir = FROM / info["gt_dir"]
        images = sorted(img_dir.glob(f"{info['prefix']}*{info['ext']}"))

        out.append(f"\n{'='*75}")
        out.append(f"LAYER ABLATION: {defect_type}  ({len(images)} images)")
        out.append(f"{'='*75}")
        out.append(f"{'Layer':<12} {'Dim':>5} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>7} {'Recall':>7} {'F1':>7}")
        out.append(f"{'-'*62}")

        for layer_name, dim in LAYERS.items():
            dbg.write(f"\n  {defect_type}/{layer_name}: starting\n"); dbg.flush()
            results = []; all_d = []; t0 = time.time()

            for ii, img_path in enumerate(images):
                rgb = read_srgb(str(img_path))
                rgb_r = resize(rgb)
                H_r, W_r = rgb_r.shape[:2]
                gt_path = gt_dir / img_path.name.replace(info["ext"], ".png")
                gmask = cv2.imread(str(gt_path), 0)
                if gmask is None:
                    results.append({"n_gt":0,"tp":0,"fp":0,"fn":0}); continue
                if gmask.shape[0]!=H_r or gmask.shape[1]!=W_r:
                    gmask = cv2.resize(gmask,(W_r,H_r),interpolation=cv2.INTER_NEAREST)
                gbs = gt_boxes(gmask)
                if not gbs:
                    results.append({"n_gt":0,"tp":0,"fp":0,"fn":0}); continue

                fb = extractor.extract(rgb_r.transpose(2,0,1), layer_name)
                scored = []
                for (x1,y1,x2,y2) in gbs:
                    occ = occlude(rgb_r,x1,y1,x2,y2)
                    fo = extractor.extract(occ.transpose(2,0,1), layer_name)
                    dr = drift_cos(fb, fo)
                    scored.append({"x1":x1,"y1":y1,"x2":x2,"y2":y2,"drift_score":dr})
                    all_d.append(dr)

                da = np.array([b["drift_score"] for b in scored])
                if len(da)>=2:
                    thr = otsu(da)
                    kept = [b for b in scored if b["drift_score"]>=thr]
                else:
                    kept = scored

                matched=set(); tp=0
                for pb in kept:
                    pt=(pb["x1"],pb["y1"],pb["x2"],pb["y2"])
                    for gi,gb in enumerate(gbs):
                        if gi in matched: continue
                        if iou(pt,gb)>=IOU_THR: tp+=1; matched.add(gi); break
                results.append({"n_gt":len(gbs),"tp":tp,"fp":len(kept)-tp,"fn":len(gbs)-len(matched)})

                if (ii+1)%100==0:
                    dbg.write(f"    [{ii+1}/{len(images)}] {time.time()-t0:.0f}s\n"); dbg.flush()

            elapsed = time.time()-t0
            tp_t=sum(r["tp"] for r in results); fp_t=sum(r["fp"] for r in results); fn_t=sum(r["fn"] for r in results)
            prec=tp_t/(tp_t+fp_t) if (tp_t+fp_t)>0 else 0
            rec=tp_t/(tp_t+fn_t) if (tp_t+fn_t)>0 else 0
            f1=2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
            all_d=np.array(all_d)

            line = f"{layer_name:<12} {dim:>5} {tp_t:>5} {fp_t:>5} {fn_t:>5} {prec:>7.3f} {rec:>7.3f} {f1:>7.3f}  ({elapsed:.0f}s)"
            out.append(line)
            dbg.write(f"  {defect_type}/{layer_name}: {line}\n"); dbg.flush()

        out.append(f"{'='*75}")

    report = "\n".join(out)
    os.makedirs(FROM/"score_out", exist_ok=True)
    with open(FROM/"score_out"/"layer_ablation_oracle.txt","w") as f:
        f.write(report)
    print(report, flush=True)
    dbg.write("DONE\n"); dbg.flush()

except Exception as e:
    err = traceback.format_exc()
    dbg.write(f"ERROR:\n{err}\n"); dbg.flush()
    print(f"ERROR: {e}", flush=True)
    with open("score_out/_layer_error.txt","w") as f:
        f.write(err)

dbg.close()