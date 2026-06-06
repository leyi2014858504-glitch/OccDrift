#!/usr/bin/env python3
"""Minimum Detectable Defect (MDD) estimation via area_ratio vs cos_drift power-law fit."""

import csv
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.stats import linregress

FROM = Path(__file__).parent
THR = 0.005
IMG_RESOLUTIONS = {
    "1080×1920 (phone)": (1080, 1920),
    "800×600 (typical)": (800, 600),
    "480×480 (MVTec)":   (480, 480),
}


def load_tp_data(csv_path, drift_mode="cosine"):
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["drift_mode"] == drift_mode and r["is_tp"] == "1":
                rows.append((float(r["area_ratio"]), float(r["cos_drift"])))
    return np.array(rows)


def power_law(x, a, b):
    return a * np.power(x, b)


def fit_and_report(label, data):
    x = data[:, 0]
    y = data[:, 1]

    # remove extreme outliers (cos_drift > 10*median)
    med = np.median(y)
    mask = y < med * 10
    x, y = x[mask], y[mask]

    # fit: y = a * x^b  →  log(y) = log(a) + b * log(x)
    log_x = np.log(x + 1e-12)
    log_y = np.log(y + 1e-12)
    slope, intercept, r_value, _, _ = linregress(log_x, log_y)
    a = np.exp(intercept)
    b = slope
    r2 = r_value ** 2

    # critical area_ratio where y = THR
    x_crit = np.power(THR / a, 1.0 / b) if a > 0 and b > 0 else float("nan")

    lines = []
    lines.append(f"\n{'='*70}")
    lines.append(f"MDD Analysis — {label}")
    lines.append(f"{'='*70}")
    lines.append(f"  N (TP boxes):          {len(x)}")
    lines.append(f"  area_ratio range:      [{x.min():.6f}, {x.max():.6f}]")
    lines.append(f"  cos_drift range:       [{y.min():.6f}, {y.max():.6f}]")
    lines.append(f"  Power-law fit:         cos_drift = {a:.4f} * area_ratio^{b:.3f}")
    lines.append(f"  R² (log-log):           {r2:.4f}")
    lines.append(f"  Critical area_ratio     @ cos_drift={THR:.3f}:  {x_crit:.6f}")
    lines.append(f"")

    for name, (H, W) in IMG_RESOLUTIONS.items():
        px = int(x_crit * H * W)
        side = int(np.sqrt(px))
        lines.append(f"  {name}:  {px} px  (~{side}×{side} square equivalent)")

    # percentile stats
    for pct in [10, 25, 50]:
        ap = np.percentile(x, pct)
        lines.append(f"  P{pct} area_ratio = {ap:.6f}")

    return "\n".join(lines), (x_crit, a, b, r2)


def main():
    all_lines = []

    # ── Layer 1: Score Map resolution limit ──
    all_lines.append("=" * 70)
    all_lines.append("Layer 1 — Score Map Resolution Limit (Gaussian smoothing σ)")
    all_lines.append("=" * 70)
    all_lines.append("  Score map uses local_mean(sigma=9) for chroma, sigma=7 for brightness,")
    all_lines.append("  sigma=1 for Laplacian. The effective smoothing diameter is ~6σ:")
    all_lines.append("    chroma_norm:    σ=9  →  ~54 px diameter")
    all_lines.append("    delta_ab:       σ=9  →  ~54 px diameter")
    all_lines.append("    residual_L:     σ=7  →  ~42 px diameter")
    all_lines.append("    lap_s:          σ=1  →  ~6  px diameter (sharpest term)")
    all_lines.append("  Score map is a weighted sum → residual_L and lap_s carry fine detail.")
    all_lines.append("  Soft limit: defects < ~6-10 px are heavily attenuated by smoothing.")
    all_lines.append("  Hard limit: single-pixel defects are invisible in the score map.")

    # ── Layer 2: Embedding Drift limit ──
    for defect_type in ["oil", "scratch"]:
        csv_path = FROM / "score_out" / f"screen_{defect_type}_drift.csv"
        if not csv_path.exists():
            all_lines.append(f"\n[SKIP] {csv_path} not found")
            continue
        data = load_tp_data(str(csv_path))
        if len(data) < 5:
            all_lines.append(f"\n[SKIP] {defect_type}: only {len(data)} TP samples")
            continue

        report, _ = fit_and_report(defect_type, data)
        all_lines.append(report)

    # ── Combined (oil + scratch) ──
    all_data = []
    for defect_type in ["oil", "scratch"]:
        csv_path = FROM / "score_out" / f"screen_{defect_type}_drift.csv"
        if csv_path.exists():
            all_data.append(load_tp_data(str(csv_path)))
    if all_data:
        combined = np.vstack(all_data)
        report, (x_crit, a, b, r2) = fit_and_report("oil + scratch (combined)", combined)
        all_lines.append(report)

        all_lines.append(f"\n{'='*70}")
        all_lines.append("Final MDD Summary")
        all_lines.append(f"{'='*70}")
        all_lines.append(f"  Embedding drift threshold:            cos_drift >= {THR:.3f}")
        all_lines.append(f"  Critical area_ratio:                  {x_crit:.6f}")
        phone_h, phone_w = 1080, 1920
        phone_px = int(x_crit * phone_h * phone_w)
        all_lines.append(f"  Phone screen (1080×1920):             {phone_px} px")
        all_lines.append(f"    → equivalent square:                {int(np.sqrt(phone_px))}×{int(np.sqrt(phone_px))} px")
        all_lines.append(f"    → or scratch:                       ~3×{phone_px//3} px (3px wide)")
        all_lines.append(f"  Typical industrial (800×600):         {int(x_crit*800*600)} px")

    report = "\n".join(all_lines)
    print(report)

    report_path = FROM / "score_out" / "mdd_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved: {report_path}")


if __name__ == "__main__":
    main()