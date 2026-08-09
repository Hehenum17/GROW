import math
import cv2
import numpy as np


PHY_FEATURE_NAMES = [
    "aspect_ratio",
    "extent",
    "circularity",
    "solidity",
    "rel_area",
    "rel_perimeter",
]


def _cleanup_binary_mask(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8) * 255

    h, w = mask.shape[:2]
    k = 3
    if min(h, w) >= 80:
        k = 5

    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def _candidate_mask_by_gray_otsu(crop_bgr: np.ndarray):
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # 白底：籽粒通常比背景暗
    _, mask_dark_fg = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 黑底：籽粒通常比背景亮
    _, mask_bright_fg = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return [
        ("gray_dark_fg", _cleanup_binary_mask(mask_dark_fg)),
        ("gray_bright_fg", _cleanup_binary_mask(mask_bright_fg)),
    ]


def _candidate_mask_by_background_distance(crop_bgr: np.ndarray):
    """
    根据图像边缘估计背景颜色，再找出与背景颜色差异较大的区域。
    该方法不假设背景是黑色还是白色。
    """
    h, w = crop_bgr.shape[:2]
    border = max(2, min(h, w) // 20)

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    top = lab[:border, :, :]
    bottom = lab[h - border:, :, :]
    left = lab[:, :border, :]
    right = lab[:, w - border:, :]

    bg_pixels = np.concatenate([
        top.reshape(-1, 3),
        bottom.reshape(-1, 3),
        left.reshape(-1, 3),
        right.reshape(-1, 3),
    ], axis=0)

    bg_med = np.median(bg_pixels, axis=0)

    dist = np.sqrt(np.sum((lab - bg_med.reshape(1, 1, 3)) ** 2, axis=2))
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, mask = cv2.threshold(
        dist_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return [("lab_bg_distance", _cleanup_binary_mask(mask))]


def _contour_to_phy_features(cnt, h: int, w: int):
    area = float(cv2.contourArea(cnt))
    perimeter = float(cv2.arcLength(cnt, True))

    if area < 5 or perimeter < 1:
        return None

    x, y, bw, bh = cv2.boundingRect(cnt)
    bbox_area = float(max(bw * bh, 1.0))

    hull = cv2.convexHull(cnt)
    hull_area = float(max(cv2.contourArea(hull), 1.0))

    aspect_ratio = float(bw / max(bh, 1.0))
    extent = float(area / bbox_area)
    circularity = float(4.0 * math.pi * area / max(perimeter * perimeter, 1e-12))
    solidity = float(area / hull_area)
    rel_area = float(area / max(h * w, 1.0))
    rel_perimeter = float(perimeter / max(math.sqrt(h * w), 1.0))

    phy_feats = np.array([
        aspect_ratio,
        extent,
        circularity,
        solidity,
        rel_area,
        rel_perimeter,
    ], dtype=np.float32)

    return phy_feats, {
        "area": area,
        "perimeter": perimeter,
        "bbox": (x, y, bw, bh),
        "extent": extent,
        "circularity": circularity,
        "solidity": solidity,
        "rel_area": rel_area,
        "rel_perimeter": rel_perimeter,
    }


def _score_contour_candidate(cnt, mask: np.ndarray, h: int, w: int):
    result = _contour_to_phy_features(cnt, h, w)
    if result is None:
        return -1e9, None

    phy_feats, info = result

    area = info["area"]
    rel_area = info["rel_area"]
    extent = info["extent"]
    solidity = info["solidity"]
    circularity = info["circularity"]
    x, y, bw, bh = info["bbox"]

    # 过滤明显异常：过小或几乎整图都是前景
    if rel_area < 0.005:
        return -1e9, None
    if rel_area > 0.95:
        return -1e9, None

    # 前景贴边比例：黑底被误当成前景时，通常边缘大量为前景
    border_pixels = np.concatenate([
        mask[0, :],
        mask[-1, :],
        mask[:, 0],
        mask[:, -1],
    ])
    border_fg_ratio = float(np.mean(border_pixels > 0))

    # 目标中心性：检测 crop 一般以籽粒为中心
    m = cv2.moments(cnt)
    if abs(m["m00"]) > 1e-12:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
    else:
        cx = x + bw / 2.0
        cy = y + bh / 2.0

    center_dist = math.sqrt(
        ((cx - w / 2.0) / max(w, 1.0)) ** 2 +
        ((cy - h / 2.0) / max(h, 1.0)) ** 2
    )

    # 合理面积：crop 已经是检测框，籽粒不应太小，也不应占满整图
    area_score = math.exp(-((rel_area - 0.45) ** 2) / (2 * 0.28 ** 2))

    # 轮廓质量：solidity/extent 过低通常是噪声或背景碎片
    shape_score = (
        0.40 * np.clip(solidity, 0.0, 1.0) +
        0.35 * np.clip(extent, 0.0, 1.0) +
        0.25 * np.clip(circularity, 0.0, 1.0)
    )

    border_penalty = 1.0 - np.clip(border_fg_ratio, 0.0, 1.0)
    center_score = math.exp(-(center_dist ** 2) / (2 * 0.35 ** 2))

    score = (
        2.0 * area_score +
        2.0 * shape_score +
        1.5 * border_penalty +
        1.0 * center_score
    )

    # 如果边缘几乎全是前景，强惩罚，避免黑底整体被当作目标
    if border_fg_ratio > 0.75 and rel_area > 0.50:
        score -= 5.0

    return float(score), phy_feats


def extract_mask_and_phy_features_from_crop(crop_bgr: np.ndarray):
    """
    黑底/白底通用的 6 维形态特征提取。
    返回:
        phy_feats: np.ndarray shape (6,)
        ok: bool
    """
    if crop_bgr is None:
        return np.zeros(6, dtype=np.float32), False

    h, w = crop_bgr.shape[:2]
    if h < 2 or w < 2:
        return np.zeros(6, dtype=np.float32), False

    candidate_masks = []
    candidate_masks.extend(_candidate_mask_by_gray_otsu(crop_bgr))
    candidate_masks.extend(_candidate_mask_by_background_distance(crop_bgr))

    best_score = -1e9
    best_feats = None

    for _, mask in candidate_masks:
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            continue

        # 不只看最大轮廓，而是在若干较大轮廓中按质量打分
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        for cnt in contours:
            score, feats = _score_contour_candidate(cnt, mask, h, w)
            if feats is not None and score > best_score:
                best_score = score
                best_feats = feats

    if best_feats is None:
        return np.zeros(6, dtype=np.float32), False

    return best_feats.astype(np.float32), True


def extract_crop_pixel_area(crop_bgr: np.ndarray):
    if crop_bgr is None:
        return 0.0
    h, w = crop_bgr.shape[:2]
    if h < 1 or w < 1:
        return 0.0
    return float(h * w)


def fuse_visual_and_physical_features(
    vis_feats,
    phy_feats,
    phy_mean,
    phy_std,
    alpha=1.0,
    beta=0.2,
):
    """
    视觉特征 + 物理特征融合。
    vis_feats: torch.Tensor 或 np.ndarray, shape (B, D)
    phy_feats: np.ndarray, shape (B, 6)
    """
    try:
        import torch
        if isinstance(vis_feats, torch.Tensor):
            vis_feats = vis_feats.detach().cpu().numpy()
    except Exception:
        pass

    vis_feats = vis_feats.astype(np.float32)
    phy_feats = phy_feats.astype(np.float32)
    phy_mean = phy_mean.astype(np.float32)
    phy_std = phy_std.astype(np.float32)

    phy_feats = (phy_feats - phy_mean) / (phy_std + 1e-12)

    vis_norm = np.linalg.norm(vis_feats, axis=1, keepdims=True) + 1e-12
    vis_feats = vis_feats / vis_norm

    phy_norm = np.linalg.norm(phy_feats, axis=1, keepdims=True) + 1e-12
    phy_feats = phy_feats / phy_norm

    fused = np.concatenate(
        [alpha * vis_feats, beta * phy_feats],
        axis=1
    ).astype(np.float32)

    return fused