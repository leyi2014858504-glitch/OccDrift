"""
Collect all GT drift values (GPU) + compute global vs per-image Otsu (CPU).

Single script, self-contained, saves intermediate results so analysis is instantaneous on re-run.
"""
import sys, os, time
from pathlib import Path
import numpy as np, cv2, torch

FROM = Path(__file__).parent
sys.path.insert(0, str(FROM))

DEFECT_TYPES = {
    "oil":     {"img_dir": "oil",     "gt_dir": "ground_truth_2", "prefix": "Oil_", "ext": ".jpg"},
    "scratch": {"img_dir": "scratch", "gt_dir": "ground_truth_1", "prefix": "Scr_", "ext": ".jpg"},
    "stain":   {"img_dir": "stain",   "gt_dir": "test/ground_truth", "prefix": "Sta_", "ext": ".jpg"},
}
IOU_THR = 0.2; MAX_SIDE = 1200
IM = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IS = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def preprocess(rgb, size=224):
    r = cv2.resize(rgb, (size,size), interpolation=cv2.INTER_LINEAR)
    c = r.transpose(2,0,1).copy()
    for i in range(3): c[i] = (c[i]-IM[i])/IS[i]
    return torch.from_numpy(c).float().unsqueeze(0).to(DEVICE)

def read_srgb(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32)/255.0

def resize(img, ms=MAX_SIDE):
    h,w=img.shape[:2]
    if max(h,w)<=ms: return img
    s=ms/max(h,w); return cv2.resize(img,(int(w*s),int(h*s)),interpolation=cv2.INTER_LINEAR)

def gt_boxes(mask, ma=16):
    n,_,st,_ = cv2.connectedComponentsWithStats((mask>10).astype(np.uint8),4)
    return [(int(st[i,0]),int(st[i,1]),int(st[i,0]+st[i,2]),int(st[i,1]+st[i,3]))
            for i in range(1,n) if st[i,4]>=ma]

def occlude(rgb, x1, y1, x2, y2):
    H,W=rgb.shape[:2]; out=rgb.copy()
    x1c,y1c,x2c,y2c=max(0,x1),max(0,y1),min(W,x2),min(H,y2)
    pad=10; rx1,ry1=max(0,x1c-pad),max(0,y1c-pad); rx2,ry2=min(W,x2c+pad),min(H,y2c+pad)
    ring=rgb[ry1:ry2,rx1:rx2].copy()
    m=np.zeros(ring.shape[:2],dtype=bool)
    m[max(0,y1c-ry1):max(0,y2c-ry1),max(0,x1c-rx1):max(0,x2c-rx1)]=True
    ring[m]=0
    if (~m).sum()>0:
        for c in range(3): out[y1c:y2c,x1c:x2c,c]=float(ring[:,:,c][~m].mean())
    else: out[y1c:y2c,x1c:x2c]=0.5
    return out

def drift_cos(a,b):
    a=a.astype(np.float64).flatten(); b=b.astype(np.float64).flatten()
    return 1.0-float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8))

def otsu(values, n_bins=128):
    v=np.asarray(values,dtype=np.float64); v=v[np.isfinite(v)]
    if len(v)<2: return float(np.median(v)) if len(v)>0 else 0.0
    lo,hi=float(v.min()),float(v.max())
    if hi-lo<1e-12: return lo
    hist,edges=np.histogram(v,bins=n_bins,range=(lo,hi))
    ctrs=(edges[:-1]+edges[1:])/2.0; total=int(hist.sum())
    if total==0: return float(np.median(v))
    st=np.sum(hist*ctrs); sb=0.0; wb=0; bv=0.0; best=float(np.median(v))
    for i in range(n_bins):
        wb+=hist[i]
        if wb==0: continue
        wf=total-wb
        if wf==0: break
        sb+=hist[i]*ctrs[i]
        vv=wb*wf*((sb/wb)-((st-sb)/wf))**2
        if vv>bv: bv=vv; best=ctrs[i]
    return best

from torchvision import models as tv_models
_model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
_model.to(DEVICE).eval()

@torch.no_grad()
def extract(rgb):
    t = preprocess(rgb)
    f = {}
    def hook(m,i,o): f["v"] = torch.nn.functional.adaptive_avg_pool2d(o,1).flatten(1).detach().cpu()
    h = _model.layer4.register_forward_hook(hook)
    _model(t); h.remove()
    return f["v"][0].numpy().astype(np.float32)

# ── Main ──
os.makedirs(FROM / "score_out", exist_ok=True)
print(f"=" * 65)
print(f"GLOBAL vs PER-IMAGE OTSU (Oracle Protocol, ResNet-18 avgpool)")
print(f"Device: {DEVICE}")
print(f"=" * 65)
print()

for defect_type in ["oil", "scratch", "stain"]:
    info = DEFECT_TYPES[defect_type]
    img_dir = FROM / info["img_dir"]; gtd = FROM / info["gt_dir"]
    images = sorted(img_dir.glob(f"{info['prefix']}*{info['ext']}"))
    
    # Check cache
    cache_path = FROM / "score_out" / f"_drifts_{defect_type}.npy"
    if cache_path.exists():
        print(f"  [{defect_type}] Loading cached drifts...")
        per_img_drifts = np.load(cache_path, allow_pickle=True)
    else:
        t0 = time.time()
        per_img_drifts = []
        for ii, img_path in enumerate(images):
            rgb = resize(read_srgb(str(img_path)))
            H, W = rgb.shape[:2]
            gt_path = gtd / img_path.name.replace(info["ext"], ".png")
            gmask = cv2.imread(str(gt_path), 0)
            if gmask is None: per_img_drifts.append(np.array([])); continue
            if gmask.shape[0]!=H or gmask.shape[1]!=W:
                gmask = cv2.resize(gmask,(W,H),interpolation=cv2.INTER_NEAREST)
            gbs = gt_boxes(gmask)
            if not gbs: per_img_drifts.append(np.array([])); continue
            
            fb = extract(rgb)
            drifts = np.array([drift_cos(fb, extract(occlude(rgb,x1,y1,x2,y2))) for (x1,y1,x2,y2) in gbs])
            per_img_drifts.append(drifts)
            
            if (ii+1)%100==0:
                print(f"  [{defect_type}] {ii+1}/{len(images)} ({time.time()-t0:.0f}s)", flush=True)
        np.save(cache_path, np.array(per_img_drifts, dtype=object))
        print(f"  [{defect_type}] Drifts saved to {cache_path}", flush=True)
    
    # ── Analysis ──
    all_drifts = np.concatenate([d for d in per_img_drifts if len(d)>0])
    total = len(all_drifts)
    
    # 逐图 Otsu
    per_img_tp = 0
    for drifts in per_img_drifts:
        if len(drifts)==0: continue
        if len(drifts)>=2:
            thr = otsu(drifts)
            per_img_tp += int(np.sum(drifts >= thr))
        else:
            per_img_tp += len(drifts)
    per_img_rec = per_img_tp/total
    
    # 全局 Otsu
    global_thr = otsu(all_drifts)
    global_tp = int(np.sum(all_drifts >= global_thr))
    global_rec = global_tp/total
    
    # 理论上界: threshold = min(drift), Recall=1.0 (Oracle中Prec恒=1.0)
    min_drift = float(all_drifts.min())
    max_rec_thr = min_drift  # threshold=min→all boxes kept
    
    print(f"\n  {'='*55}")
    print(f"  {defect_type.upper()}  ({len(images)} images, {total} GT boxes)")
    print(f"  {'='*55}")
    print(f"  Drift: min={all_drifts.min():.6f} p25={np.percentile(all_drifts,25):.6f} "
          f"p50={np.percentile(all_drifts,50):.6f} p75={np.percentile(all_drifts,75):.6f} "
          f"max={all_drifts.max():.6f}")
    print(f"  Drift: mean={all_drifts.mean():.6f} std={all_drifts.std():.6f}")
    print()
    print(f"  逐图 Otsu:             TP={per_img_tp}/{total}  Recall={per_img_rec:.3f}")
    print(f"  全局 Otsu:             TP={global_tp}/{total}  Recall={global_rec:.3f}  thr={global_thr:.6f}")
    print(f"  全局最优 (thr→0):      TP={total}/{total}  Recall=1.000  thr={min_drift:.6f}")
    print()
    
    gap = global_rec - per_img_rec
    print(f"  全局Otsu vs 逐图Otsu 差距: {gap:+.3f} ({gap/per_img_rec*100:+.1f}%)")
    print(f"  逐图Otsu vs 理论上界(1.0) 差距: {1.0-per_img_rec:.3f} ({(1.0-per_img_rec)/per_img_rec*100:.1f}%)")
    print(f"  全局Otsu vs 理论上界(1.0) 差距: {1.0-global_rec:.3f} ({(1.0-global_rec)/global_rec*100:.1f}%)")
    print()

print("=" * 65)
print("CONCLUSION: Otsu (per-image) vs Otsu (global) vs theoretical upper bound")
print("=" * 65)
print()
print("Since Oracle has FP=0 (all proposals are GT boxes),")
print("the theoretical upper bound is trivially Recall=1.0 (threshold -> min_drift).")
print("The meaningful comparison is: per-image Otsu vs global Otsu.")
print()
print("If the gap is small (<2%), Otsu is near-optimal for threshold selection.")
print("If the gap is large, a global threshold could significantly improve Recall.")
print()
print("NOTE: In the REAL system (System C with DCLP proposals),")
print("FP != 0 and the threshold affects both Precision and Recall.")
print("The upper bound there is the max-F1 point in the Precision-Recall curve.")
print()
print("DONE")