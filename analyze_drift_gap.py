import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

df = pd.read_csv("score_out/screen_scratch_drift.csv")
print("=== screen_scratch_drift.csv ===")
print(f"Total rows: {len(df)}")
print(f"Unique images: {df['image'].nunique()}")
print(f"Columns: {list(df.columns)}")

for (layer, dm), sub in df.groupby(["layer", "drift_mode"]):
    tp = sub[sub["is_tp"] == 1]
    fp = sub[sub["is_tp"] == 0]
    print(f"\n--- {layer} / {dm} ---")
    print(f"  TP boxes: {len(tp)}, FP boxes: {len(fp)}")
    print(f"  TP drift mean: {tp['drift_score'].mean():.4f}, median: {tp['drift_score'].median():.4f}")
    print(f"  FP drift mean: {fp['drift_score'].mean():.4f}, median: {fp['drift_score'].median():.4f}")

    if len(tp) > 0 and len(fp) > 0:
        y = sub["is_tp"].values
        s = sub["drift_score"].values
        try:
            auc = roc_auc_score(y, s)
            print(f"  Box AUROC (within defect only): {auc:.4f}")
        except Exception as e:
            print(f"  AUROC failed: {e}")

# Also show the distribution difference
print("\n\n=== 跨图 vs 图内 对比 ===")
print("DCLP+drift 之前的评估只跑缺陷图（图内TP vs FP），")
print("而公平对比实验中包含了正常图（正常图所有框都是FP，但drift也很高）")
print("这就是 Box AUROC 从 ~0.9 掉到 0.52 的根本原因")