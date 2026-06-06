import numpy as np
import cv2
from sklearn.ensemble import IsolationForest
from typing import List, Dict, Tuple


def detect_screen_mask(bgr_uint8: np.ndarray) -> np.ndarray:
    """
    检测手机屏幕区域（黑色大矩形），返回二值 mask。
    用于把手机边框、Home 键等固定结构从 DCLP 特征空间中排除。
    """
    gray = cv2.cvtColor(bgr_uint8, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 30))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    if num_labels <= 1:
        return np.ones(gray.shape, dtype=np.uint8) * 255
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = (labels == largest).astype(np.uint8) * 255
    erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    return cv2.erode(mask, erode_k)


def dclp_proposer(
    rgb_srgb: np.ndarray,
    patch_size: int = 16,
    step: int = 8,
    contamination: float = 0.05,
    score_percentile: float = 97.0,
    close_ksize: int = 25,
    min_area: int = 64,
    max_boxes: int = 15,
    use_screen_mask: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Directional-Chromatic Local Proposer (DCLP) v2

    修复点（相较原版）：
    1. 用 detect_screen_mask() 把手机边框排除，只在屏幕内做聚类
    2. IsolationForest 只用屏幕内 patch 训练，避免被边框的强梯度主导
    3. 屏幕外 patch 的异常分数强制置最低，不参与后续阈值
    4. 用自适应百分位阈值替代固定 score_thresh=200
       （百分位相对于 score_map 分布，比固定值稳健得多）
    5. 生成 bbox 时同样限定在屏幕 mask 内

    Args:
        rgb_srgb:         float32 RGB 图像，像素值范围 [0, 1]
        patch_size:       Patch 边长（像素），默认 16
        step:             Patch 步长，默认 8（50% 重叠）
        contamination:    预估的异常比例，建议 0.03~0.08
        score_percentile: 从 score map 的第 p% 分位取阈值，建议 95~98
        close_ksize:      形态学闭运算核大小，越大越能把细线连成块
        min_area:         最小连通域面积（像素），过滤噪点
        max_boxes:        最多输出框数
        use_screen_mask:  是否启用屏幕 mask（对非全面屏手机务必开启）

    Returns:
        score_map_full:   uint8 anomaly score map，与原图同尺寸
        boxes:            List[Dict]，每个 dict 含 x1/y1/x2/y2/conf/area/mean
    """
    H, W = rgb_srgb.shape[:2]
    bgr_uint8 = cv2.cvtColor(
        (np.clip(rgb_srgb, 0, 1) * 255).astype(np.uint8),
        cv2.COLOR_RGB2BGR,
    )

    # ── Step 1: 屏幕区域 mask ──
    screen_mask = detect_screen_mask(bgr_uint8) if use_screen_mask else (
        np.ones((H, W), dtype=np.uint8) * 255)

    # ── Step 2: 特征图计算 ──
    lab = cv2.cvtColor(bgr_uint8, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(bgr_uint8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    # ── Step 3: Patch 级特征提取 ──
    y_steps = list(range(0, H - patch_size + 1, step))
    x_steps = list(range(0, W - patch_size + 1, step))
    features, coords, screen_flags = [], [], []

    for y in y_steps:
        for x in x_steps:
            cy, cx = y + patch_size // 2, x + patch_size // 2
            in_screen = bool(screen_mask[cy, cx] > 0)

            p_lab = lab[y:y + patch_size, x:x + patch_size]
            p_mag = mag[y:y + patch_size, x:x + patch_size]
            p_ang = ang[y:y + patch_size, x:x + patch_size]

            mean_L, mean_a, mean_b = np.mean(p_lab, axis=(0, 1))
            p_ang_180 = p_ang % 180
            hist, _ = np.histogram(p_ang_180, bins=8, range=(0, 180), weights=p_mag)
            total_mag = float(np.sum(hist))
            eps = 1e-8
            h_norm = hist / (total_mag + eps)
            entropy = -float(np.sum(h_norm * np.log(h_norm + eps)))
            max_entropy = np.log(len(hist))
            directional_concentration = max_entropy - entropy
            grad_energy = float(np.mean(p_mag))

            features.append([mean_L, mean_a, mean_b, directional_concentration * 50, np.log1p(grad_energy)])
            coords.append((x, y))
            screen_flags.append(in_screen)

    features = np.array(features, dtype=np.float32)
    screen_flags = np.array(screen_flags, dtype=bool)

    # ── Step 4: Isolation Forest（只在屏幕内训练）──
    screen_feat = features[screen_flags]
    if len(screen_feat) < 20:
        return np.zeros((H, W), dtype=np.uint8), []

    iso = IsolationForest(n_estimators=100, contamination=contamination, random_state=random_state)
    iso.fit(screen_feat)
    all_scores = iso.decision_function(features)
    anomaly_scores = -all_scores

    # 屏幕外 patch 强制置最低，不会触发阈值
    anomaly_scores[~screen_flags] = anomaly_scores[screen_flags].min()

    anomaly_norm = (
        (anomaly_scores - anomaly_scores.min())
        / (anomaly_scores.max() - anomaly_scores.min() + 1e-5)
        * 255
    )
    score_map_small = anomaly_norm.reshape(len(y_steps), len(x_steps)).astype(np.uint8)
    score_map_full = cv2.resize(score_map_small, (W, H), interpolation=cv2.INTER_CUBIC)

    # ── Step 5: 自适应阈值 + 形态学 + 连通域 ──
    screen_vals = score_map_full[screen_mask > 0]
    thresh_val = int(np.percentile(screen_vals, score_percentile))
    _, thresh_img = cv2.threshold(score_map_full, thresh_val, 255, cv2.THRESH_BINARY)
    thresh_img = cv2.bitwise_and(thresh_img, screen_mask)  # 只保留屏幕内

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(thresh_img, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    boxes = []
    for i in range(1, num_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp_mask = labels[y:y + h, x:x + w] == i
        vals = score_map_full[y:y + h, x:x + w][comp_mask]
        mean_score = float(vals.mean()) / 255.0 if vals.size > 0 else 0.0
        conf = mean_score * float(np.log1p(area))
        boxes.append({
            "x1": x, "y1": y, "x2": x + w, "y2": y + h,
            "conf": conf, "area": area, "mean": mean_score,
        })

    boxes = sorted(boxes, key=lambda b: b["conf"], reverse=True)[:max_boxes]
    return score_map_full, boxes
