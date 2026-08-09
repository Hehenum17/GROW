import os
import sys
import json
import csv
import math
from pathlib import Path
from typing import Dict, Tuple, List
import colorsys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import phy_utils as PU
from PIL import Image, ImageOps
from torchvision import transforms
from mmengine.logging.history_buffer import HistoryBuffer

# -------------------- torch / mmdet compatibility --------------------
torch.serialization.add_safe_globals([
    HistoryBuffer,
    np.core.multiarray._reconstruct,
])

_old_torch_load = torch.load


def torch_load_unsafe(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _old_torch_load(*args, **kwargs)


torch.load = torch_load_unsafe
from mmdet.apis import init_detector, inference_detector

# -------------------- thread settings --------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

torch.set_num_threads(1)
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

# ================== config ==================
INPUT_DIR = r"E:\Keyan\mmde\fenleiceshi\test\crops\17Mix\image"
LABEL_DIR = r"E:\Keyan\mmde\fenleiceshi\test\crops\17Mix\label"
OUTPUT_DIR = r"E:\Keyan\mmde\fenleiceshi\test\crops\17Mix"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "sim_weighted_eval_metrics_all_in_one.csv")

# 检测器（mmdet）
DET_CONFIG = r"E:\Keyan\mmde\work_dirs\my_cascade_rcnn_r50_fpn_1x_custom\my_cascade_rcnn_r50_fpn_1x_custom.py"
DET_CKPT = r"E:\Keyan\mmde\work_dirs\my_cascade_rcnn_r50_fpn_1x_custom\epoch_12.pth"
DET_SCORE_THR = 0.80
DET_MAX_PER_IMG = 500
DET_PAD_RATIO = 0.05
DET_MIN_BOX = 10

# 匹配阈值
IOU_THR = 0.50

# ConvNeXt encoder
CONVNEXT_REPO_DIR = r"E:\Keyan\mmde\fenleiceshi\ConvNeXt-main\ConvNeXt-main"
CONVNEXT_CKPT = r"E:\Keyan\mmde\fenleiceshi\runs\convnext_tiny_224_run4\checkpoint-best.pth"

# gallery
GALLERY_FEATS = r"E:\Keyan\mmde\fenleiceshi\gallery_v2\v2_17Mix\gallery_feats_v2.npy"
GALLERY_LABELS = r"E:\Keyan\mmde\fenleiceshi\gallery_v2\v2_17Mix\gallery_labels_v2.npy"
ID_TO_NAME_JSON = r"E:\Keyan\mmde\fenleiceshi\gallery_v2\v2_17Mix\id_to_name.json"
# ===== retrieval voting ablation =====
# 可选: "top1", "majority", "sim_weighted", "rank_sim_weighted"
VOTE_MODE = "sim_weighted"

TOPK = 5
RANK_DECAY = 0.75
SIM_POWER = 1.0
USE_CLS_SCORE_FOR_AP = False  # 先不开，后面可再试
# ===== physical priors switch =====
USE_PHY_PRIOR = True

# 使用 build_gallery_phy.py 输出的融合库h
# 如果 USE_PHY_PRIOR=False，这三个路径仍然可以保留，但不会用到 phy_mean/std
PHY_MEAN = r"E:\Keyan\mmde\fenleiceshi\gallery_v2\v2_17Mix\phy_mean.npy"
PHY_STD = r"E:\Keyan\mmde\fenleiceshi\gallery_v2\v2_17Mix\phy_std.npy"

# 融合权重：必须与 build_gallery_phy.py 保持一致
ALPHA_VIS = 1.0
BETA_PHY = 0.2
# 是否保存可视化结果
SAVE_VIS = True
# 图片保存路径与 csv 一样，直接保存在 OUTPUT_DIR 下
VIS_DIR = OUTPUT_DIR

# ===== area pre-filter =====
USE_AREA_PREFILTER = False

# # 先按 bbox 面积筛前几个类别，再在这些类别里做检索
# AREA_TOPM_CLASSES = 10
#
# AREA_PRIOR_MEAN = r"F:\mmde\fenleiceshi\gallery_v23\size_prior_log_mean.npy"
# AREA_PRIOR_STD  = r"F:\mmde\fenleiceshi\gallery_v23\size_prior_log_std.npy"
#
# # 防止某些类 std 太小
# AREA_MIN_STD = 0.30

# # 更美观、区分度更高的颜色（BGR）
# COLORS_BGR = [
#     (57,  73, 171),   # 深蓝
#     (0,  150, 136),   # 青绿
#     (255, 152, 0),    # 橙
#     (233, 30,  99),   # 洋红
#     (76,  175, 80),   # 绿
#     (121, 85,  72),   # 棕
#     (156, 39,  176),  # 紫
#     (3,   169, 244),  # 天蓝
#     (255, 87,  34),   # 橘红
#     (96,  125, 139),  # 蓝灰
# ]
# # ============================================


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def safe_div(a, b):
    return float(a) / float(b) if b != 0 else 0.0


def load_id_to_name(path: str) -> Dict[int, str]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): str(v) for k, v in raw.items()}


def iter_images(img_dir: str):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for p in Path(img_dir).rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield str(p)


def clip_bbox_xyxy(x1, y1, x2, y2, w, h) -> Tuple[int, int, int, int]:
    x1 = max(0, min(int(round(x1)), w - 1))
    y1 = max(0, min(int(round(y1)), h - 1))
    x2 = max(0, min(int(round(x2)), w - 1))
    y2 = max(0, min(int(round(y2)), h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def pad_bbox_xyxy(x1, y1, x2, y2, pad_ratio: float):
    bw = x2 - x1
    bh = y2 - y1
    px = bw * pad_ratio
    py = bh * pad_ratio
    return x1 - px, y1 - py, x2 + px, y2 + py

def json_xywh_to_xyxy(cx, cy, bw, bh, img_w, img_h):
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0
    x1, y1, x2, y2 = clip_bbox_xyxy(x1, y1, x2, y2, img_w, img_h)
    return [x1, y1, x2, y2]


def load_json_labels(label_path: str, img_w: int, img_h: int, name_to_id: dict):
    gts = []
    if not os.path.exists(label_path):
        print("[WARN] label not found:", label_path)
        return gts

    with open(label_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    annotations = []

    # 情况1：标准 dict
    # {"image": "...", "annotations": [...]}
    if isinstance(data, dict):
        annotations = data.get("annotations", [])

    # 情况2：外层是 list，且里面每个元素是一个样本字典
    # [
    #   {"image": "...", "annotations": [...]}
    # ]
    elif isinstance(data, list):
        if len(data) > 0 and isinstance(data[0], dict):
            # 你的格式就是这种
            if "annotations" in data[0]:
                annotations = data[0].get("annotations", [])
            else:
                # 兜底：如果 list 里本身就是 annotation 列表
                annotations = data
        else:
            annotations = []

    else:
        annotations = []

    for ann in annotations:
        if not isinstance(ann, dict):
            continue

        label_name = ann.get("label", None)
        coords = ann.get("coordinates", {})

        if label_name is None:
            continue

        label_key = str(label_name).strip().lower()
        if label_key not in name_to_id:
            print("[SKIP] unknown label:", label_name)
            continue

        if not isinstance(coords, dict):
            continue

        cx = coords.get("x", None)
        cy = coords.get("y", None)
        bw = coords.get("width", None)
        bh = coords.get("height", None)

        if cx is None or cy is None or bw is None or bh is None:
            continue

        box = json_xywh_to_xyxy(float(cx), float(cy), float(bw), float(bh), img_w, img_h)
        cls_id = int(name_to_id[label_key])

        gts.append({
            "class_id": cls_id,
            "bbox": box
        })

    return gts

def bbox_iou(box1, box2) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    a1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    a2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = a1 + a2 - inter
    if union <= 0:
        return 0.0
    return inter / union

def compute_ap_from_pr(recalls, precisions):
    """
    VOC风格积分：先做precision envelope，再对recall变化积分
    recalls, precisions: 1D numpy array
    """
    if len(recalls) == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    # precision envelope
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def compute_class_ap(pred_list, gt_dict, iou_thr=0.5):
    """
    计算单类别 AP@iou_thr
    pred_list: list of dict, each:
        {
            "image_name": str,
            "score": float,
            "bbox": [x1,y1,x2,y2]
        }
    gt_dict: dict[image_name] = list of gt boxes
    """
    npos = sum(len(v) for v in gt_dict.values())
    if npos == 0:
        return 0.0, np.array([]), np.array([])

    # 按score降序
    pred_list = sorted(pred_list, key=lambda x: x["score"], reverse=True)

    # 每张图GT是否已被匹配
    gt_used = {}
    for img_name, boxes in gt_dict.items():
        gt_used[img_name] = [False] * len(boxes)

    tp = np.zeros(len(pred_list), dtype=np.float32)
    fp = np.zeros(len(pred_list), dtype=np.float32)

    for i, pred in enumerate(pred_list):
        img_name = pred["image_name"]
        pbox = pred["bbox"]

        gt_boxes = gt_dict.get(img_name, [])
        if len(gt_boxes) == 0:
            fp[i] = 1.0
            continue

        best_iou = 0.0
        best_j = -1
        for j, gt_box in enumerate(gt_boxes):
            iou = bbox_iou(pbox, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_iou >= iou_thr and best_j >= 0 and not gt_used[img_name][best_j]:
            tp[i] = 1.0
            gt_used[img_name][best_j] = True
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls = tp_cum / max(npos, 1e-12)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    ap = compute_ap_from_pr(recalls, precisions)
    return ap, recalls, precisions


def compute_map(all_pred_by_class, all_gt_by_class, class_ids, iou_thr=0.5):
    """
    计算所有类别的 AP 和 mAP
    all_pred_by_class:
        dict[class_id] = [{"image_name":..., "score":..., "bbox":[...]}]
    all_gt_by_class:
        dict[class_id] = dict[image_name] = [[x1,y1,x2,y2], ...]
    """
    ap_dict = {}
    valid_aps = []

    for cid in class_ids:
        pred_list = all_pred_by_class.get(cid, [])
        gt_dict = all_gt_by_class.get(cid, {})

        gt_count = sum(len(v) for v in gt_dict.values())
        if gt_count == 0:
            # 没有GT的类不参与mAP平均
            ap_dict[cid] = None
            continue

        ap, _, _ = compute_class_ap(pred_list, gt_dict, iou_thr=iou_thr)
        ap_dict[cid] = ap
        valid_aps.append(ap)

    mAP = float(np.mean(valid_aps)) if len(valid_aps) > 0 else 0.0
    return ap_dict, mAP

def parse_mmdet_result(result):
    # mmdet v3
    if hasattr(result, "pred_instances"):
        pred = result.pred_instances
        if pred is None or len(pred) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        bboxes = pred.bboxes.detach().cpu().numpy()
        scores = pred.scores.detach().cpu().numpy()
        return bboxes, scores

    # mmdet v2
    if isinstance(result, (list, tuple)) and len(result) > 0:
        arr = result[0]
        if arr is None or len(arr) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        arr = np.asarray(arr)
        return arr[:, :4], arr[:, 4]

    return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)


# ---------------- ConvNeXt transform ----------------
def pad_to_square(im, fill=(255, 255, 255)):
    w, h = im.size
    m = max(w, h)
    pad_left = (m - w) // 2
    pad_top = (m - h) // 2
    pad_right = m - w - pad_left
    pad_bottom = m - h - pad_top
    return ImageOps.expand(im, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill)


class PadToSquare:
    def __init__(self, fill=(255, 255, 255)):
        self.fill = fill

    def __call__(self, im):
        return pad_to_square(im, fill=self.fill)


def safe_load_ckpt(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def strip_module_prefix(sd: dict) -> dict:
    if any(k.startswith("module.") for k in sd.keys()):
        return {k.replace("module.", "", 1): v for k, v in sd.items()}
    return sd


def build_convnext_eval_transform(input_size: int, imagenet_default_mean_and_std: bool = True):
    if imagenet_default_mean_and_std:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    else:
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
    return transforms.Compose([
        PadToSquare(fill=(255, 255, 255)),
        transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class ConvNeXtEncoder(torch.nn.Module):
    def __init__(self, repo_dir: str, ckpt_path: str, device: torch.device):
        super().__init__()
        self.device = device
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        import models.convnext  # noqa: F401
        import timm

        ckpt = safe_load_ckpt(ckpt_path, map_location="cpu")
        args = ckpt.get("args", None)
        model_name = getattr(args, "model", None) if args is not None else "convnext_tiny"
        input_size = getattr(args, "input_size", None) if args is not None else 224
        imagenet_default = getattr(args, "imagenet_default_mean_and_std", True) if args is not None else True

        self.model = timm.create_model(model_name, pretrained=False, num_classes=0)
        state_dict = ckpt.get("model", ckpt.get("model_state_dict", None))
        if state_dict is None:
            raise KeyError("checkpoint 中找不到 'model' 或 'model_state_dict'。")
        state_dict = strip_module_prefix(state_dict)
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("head.")}
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval().to(self.device)
        self.transform_eval = build_convnext_eval_transform(input_size, imagenet_default)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, non_blocking=True)
        feats = self.model.forward_features(x)
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]
        if feats.dim() == 4:
            feats = feats.mean(dim=(2, 3))
        emb = F.normalize(feats, dim=1)
        return emb.float().contiguous()

def extract_mask_and_phy_features_from_crop(crop_bgr):
    """
    从单粒 crop 中提取 6 维形态物理特征
    返回:
        phy_feats: np.ndarray shape (6,)
        ok: 是否成功
    """
    h, w = crop_bgr.shape[:2]
    if h < 2 or w < 2:
        return np.zeros(6, dtype=np.float32), False

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # 白底场景：背景亮，前景较暗
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 简单去噪
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return np.zeros(6, dtype=np.float32), False

    cnt = max(contours, key=cv2.contourArea)

    area = float(cv2.contourArea(cnt))
    perimeter = float(cv2.arcLength(cnt, True))
    if area < 5 or perimeter < 1:
        return np.zeros(6, dtype=np.float32), False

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

    return phy_feats, True

def bbox_log_area_xyxy(x1, y1, x2, y2):
    bw = max(float(x2) - float(x1), 1.0)
    bh = max(float(y2) - float(y1), 1.0)
    area = bw * bh
    return float(math.log(max(area, 1.0)))

def rank_classes_by_area(query_log_area, area_prior_mean, area_prior_std, min_std=0.10):
    """
    根据 query 的 log bbox area，对所有类别做面积匹配排序
    返回: [(class_id, score), ...]，按 score 从高到低
    """
    ranked = []
    num_classes = len(area_prior_mean)

    for cid in range(num_classes):
        mu = float(area_prior_mean[cid])
        sigma = float(area_prior_std[cid])
        sigma = max(sigma, float(min_std))

        z = (float(query_log_area) - mu) / sigma
        score = math.exp(-0.5 * z * z)
        ranked.append((cid, score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def build_class_to_gallery_indices(gallery_labels):
    """
    建立 class_id -> gallery prototype indices 的映射
    """
    class_to_idx = {}
    unique_ids = sorted(np.unique(gallery_labels).tolist())
    for cid in unique_ids:
        class_to_idx[int(cid)] = np.where(gallery_labels == cid)[0].astype(np.int64)
    return class_to_idx

def fuse_visual_and_physical_features(vis_feats, phy_feats, phy_mean, phy_std,
                                      alpha=1.0, beta=0.2):
    """
    vis_feats: torch.Tensor 或 np.ndarray, shape (B, D)
    phy_feats: np.ndarray, shape (B, 6)
    返回:
        fused_feats: np.ndarray, shape (B, D+6)
    """
    if isinstance(vis_feats, torch.Tensor):
        vis_feats = vis_feats.detach().cpu().numpy()

    vis_feats = vis_feats.astype(np.float32)
    phy_feats = phy_feats.astype(np.float32)

    # 标准化物理特征
    phy_feats = (phy_feats - phy_mean) / (phy_std + 1e-12)

    # 再分别做 L2 normalize
    vis_norm = np.linalg.norm(vis_feats, axis=1, keepdims=True) + 1e-12
    vis_feats = vis_feats / vis_norm

    phy_norm = np.linalg.norm(phy_feats, axis=1, keepdims=True) + 1e-12
    phy_feats = phy_feats / phy_norm

    fused_feats = np.concatenate([alpha * vis_feats, beta * phy_feats], axis=1).astype(np.float32)
    return fused_feats

def predict_class_topk_ablation(
    topk_indices,
    topk_scores,
    gallery_labels,
    mode="rank_sim_weighted",
    rank_decay=0.8,
    sim_power=1.0
):
    topk_indices = list(topk_indices)
    topk_scores = list(topk_scores)

    if len(topk_indices) == 0:
        raise RuntimeError("Empty top-k result.")

    # 1. Top-1 nearest neighbor
    if mode == "top1":
        cid = int(gallery_labels[int(topk_indices[0])])
        sim = float(topk_scores[0])
        class_stats = {
            cid: {
                "weighted_sum": sim,
                "sum": sim,
                "count": 1,
                "max": sim,
                "mean": sim,
            }
        }
        return cid, class_stats[cid], class_stats

    # 2. Top-k voting variants
    class_stats = {}

    for rank, (feat_idx, sim) in enumerate(zip(topk_indices, topk_scores)):
        cid = int(gallery_labels[int(feat_idx)])
        sim = float(sim)

        if mode == "majority":
            vote = 1.0

        elif mode == "sim_weighted":
            vote = max(sim, 0.0) ** sim_power

        elif mode == "rank_sim_weighted":
            vote = (rank_decay ** rank) * (max(sim, 0.0) ** sim_power)

        else:
            raise ValueError(f"Unknown VOTE_MODE: {mode}")

        if cid not in class_stats:
            class_stats[cid] = {
                "weighted_sum": 0.0,
                "sum": 0.0,
                "count": 0,
                "max": -1e9,
            }

        class_stats[cid]["weighted_sum"] += vote
        class_stats[cid]["sum"] += sim
        class_stats[cid]["count"] += 1
        class_stats[cid]["max"] = max(class_stats[cid]["max"], sim)

    for cid, st in class_stats.items():
        st["mean"] = st["sum"] / max(st["count"], 1)

    pred_id = max(
        class_stats.items(),
        key=lambda kv: (
            kv[1]["weighted_sum"],
            kv[1]["max"],
            kv[1]["count"]
        )
    )[0]

    pred_stat = class_stats[pred_id]
    return pred_id, pred_stat, class_stats

def greedy_match(preds: List[dict], gts: List[dict], iou_thr: float):
    """
    类无关匹配：按预测分数从高到低，给每个预测找一个 IoU 最高且未被占用的 GT。
    返回：
        matches: [(pred_idx, gt_idx, iou), ...]
        unmatched_pred_idx: [...]
        unmatched_gt_idx: [...]
    """
    gt_used = [False] * len(gts)
    matches = []
    unmatched_pred_idx = []

    order = list(range(len(preds)))
    order.sort(key=lambda i: preds[i]["score"], reverse=True)

    for pi in order:
        pbox = preds[pi]["bbox"]
        best_j = -1
        best_iou = 0.0
        for gj, gt in enumerate(gts):
            if gt_used[gj]:
                continue
            iou = bbox_iou(pbox, gt["bbox"])
            if iou >= iou_thr and iou > best_iou:
                best_iou = iou
                best_j = gj
        if best_j >= 0:
            gt_used[best_j] = True
            matches.append((pi, best_j, best_iou))
        else:
            unmatched_pred_idx.append(pi)

    unmatched_gt_idx = [i for i, used in enumerate(gt_used) if not used]
    return matches, unmatched_pred_idx, unmatched_gt_idx


def get_class_color(cid: int):
    """
    支持较多类别的自动配色
    对 hue、饱和度、亮度都做一点变化，20+ 类更容易区分
    """
    hue = (cid * 0.618033988749895) % 1.0

    sat_choices = [0.60, 0.72, 0.85]
    val_choices = [0.95, 0.82, 0.70]

    sat = sat_choices[cid % len(sat_choices)]
    val = val_choices[(cid // len(sat_choices)) % len(val_choices)]

    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (int(b * 255), int(g * 255), int(r * 255))


def get_vis_style(img_h: int, img_w: int):
    """
    根据图像尺寸自适应设置线宽和字体大小
    """
    base = max(img_h, img_w)

    # 框线宽
    box_thickness = max(2, int(round(base / 900)))

    # 字体大小
    font_scale = max(0.15, base / 4000)

    # 字体粗细
    text_thickness = max(1, int(round(base / 2200)))

    # 标签框内边距
    padding = max(1, int(round(base / 800)))

    return box_thickness, font_scale, text_thickness, padding


def draw_label(img_bgr, x1, y1, text, color_bgr, font_scale, text_thickness, padding):
    """
    绘制更清晰的实底标签
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)

    label_x1 = x1
    label_y2 = max(0, y1 - 2)
    label_y1 = max(0, label_y2 - th - baseline - padding * 2)
    label_x2 = label_x1 + tw + padding * 2

    # 如果上方放不下，就放到框内顶部
    if label_y2 - label_y1 < th + baseline + padding * 2 or label_y1 <= 0:
        label_y1 = y1 + 2
        label_y2 = label_y1 + th + baseline + padding * 2

    cv2.rectangle(
        img_bgr,
        (label_x1, label_y1),
        (label_x2, label_y2),
        color_bgr,
        thickness=-1
    )

    text_x = label_x1 + padding
    text_y = label_y2 - baseline - padding
    cv2.putText(
        img_bgr,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA
    )

def draw_prediction_box(img_bgr, bbox, label_text, color_bgr):
    """
    绘制目标框 + 标签
    """
    h, w = img_bgr.shape[:2]
    box_thickness, font_scale, text_thickness, padding = get_vis_style(h, w)

    x1, y1, x2, y2 = map(int, bbox)

    cv2.rectangle(
        img_bgr,
        (x1, y1),
        (x2, y2),
        color_bgr,
        box_thickness,
        cv2.LINE_AA
    )

    cv2.rectangle(
        img_bgr,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        max(1, box_thickness // 2),
        cv2.LINE_AA
    )

    draw_label(
        img_bgr=img_bgr,
        x1=x1,
        y1=y1,
        text=label_text,
        color_bgr=color_bgr,
        font_scale=font_scale,
        text_thickness=text_thickness,
        padding=padding
    )


def main():
    ensure_dir(OUTPUT_DIR)
    if SAVE_VIS:
        ensure_dir(VIS_DIR)

    id_to_name = load_id_to_name(ID_TO_NAME_JSON)
    name_to_id = {str(v).strip().lower(): k for k, v in id_to_name.items()}
    known_class_ids = sorted(id_to_name.keys())
    if len(known_class_ids) == 0:
        raise RuntimeError("id_to_name.json 为空，无法评估。")

    # 检测器
    det_device = "cpu"
    det_model = init_detector(DET_CONFIG, DET_CKPT, device=det_device)

    # encoder
    enc_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = ConvNeXtEncoder(CONVNEXT_REPO_DIR, CONVNEXT_CKPT, device=enc_device)
    TF = encoder.transform_eval

    # gallery物理先验
    gallery_feats = np.load(GALLERY_FEATS).astype(np.float32)
    gallery_labels = np.load(GALLERY_LABELS).astype(np.int64)

    # 如果关闭物理先验，但当前 gallery 是融合特征，则只保留前 768 维视觉特征
    if not USE_PHY_PRIOR:
        VIS_DIM = 768  # ConvNeXt-tiny 输出维度
        if gallery_feats.shape[1] > VIS_DIM:
            print(f"[INFO] USE_PHY_PRIOR=False, slice fused gallery: {gallery_feats.shape[1]} -> {VIS_DIM}")
            gallery_feats = gallery_feats[:, :VIS_DIM].astype(np.float32)

        # 稳妥起见，对视觉特征重新 L2 normalize
        gallery_feats = gallery_feats / (np.linalg.norm(gallery_feats, axis=1, keepdims=True) + 1e-12)

    gallery_feats_t = torch.from_numpy(gallery_feats).to(enc_device)


    # 只有开启物理先验时才加载
    if USE_PHY_PRIOR:
        phy_mean = np.load(PHY_MEAN).astype(np.float32)
        phy_std = np.load(PHY_STD).astype(np.float32)
    else:
        phy_mean = None
        phy_std = None

    if USE_AREA_PREFILTER:
        area_prior_mean = np.load(AREA_PRIOR_MEAN).astype(np.float32)
        area_prior_std = np.load(AREA_PRIOR_STD).astype(np.float32)
        print(f"[OK] area prior mean={area_prior_mean.shape}, std={area_prior_std.shape}")
    else:
        area_prior_mean = None
        area_prior_std = None

    class_to_gallery_indices = build_class_to_gallery_indices(gallery_labels)

    print(f"[OK] det device={det_device}, encoder device={enc_device}")
    print(f"[OK] gallery feats={gallery_feats.shape}, TOPK={TOPK}")
    print(f"[OK] start eval on: {INPUT_DIR}")


    # ---------------- accumulators ----------------
    total_images = 0
    total_gt = 0
    total_pred = 0

    # detection metrics (class-agnostic)
    det_tp = 0
    det_fp = 0
    det_fn = 0

    # classification metrics
    cls_tp = {cid: 0 for cid in known_class_ids}
    cls_fp = {cid: 0 for cid in known_class_ids}
    cls_fn = {cid: 0 for cid in known_class_ids}

    # counts
    gt_count_per_class = {cid: 0 for cid in known_class_ids}
    pred_count_per_class = {cid: 0 for cid in known_class_ids}
    abs_err_per_class_sum = {cid: 0.0 for cid in known_class_ids}
    sq_err_per_class_sum = {cid: 0.0 for cid in known_class_ids}

    total_abs_err = 0.0
    total_sq_err = 0.0

    # confusion
    # 行 = GT, 列 = Pred
    confusion = {}
    for gt_c in known_class_ids:
        confusion[gt_c] = {pred_c: 0 for pred_c in known_class_ids}
    # ---------------- mAP accumulators ----------------
    # 1) 最终分类后的 class-aware AP/mAP
    #    只有 pred_class == gt_class 且 IoU达标才算TP
    all_pred_by_class = {cid: [] for cid in known_class_ids}
    all_gt_by_class = {cid: {} for cid in known_class_ids}

    # 2) 类无关 detection AP/mAP（其实这里是单类AP）
    #    把所有GT都当作grain，把所有预测都当作grain
    all_pred_det = []
    all_gt_det = {}
    # 保存到一个 csv 的所有行
    rows = []

    # ---------------- main loop ----------------
    img_list = sorted(list(iter_images(INPUT_DIR)))
    for img_path in img_list:
        total_images += 1
        print(f"[{total_images}/{len(img_list)}] {img_path}", flush=True)

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print("[WARN] read failed:", img_path)
            continue

        h, w = img_bgr.shape[:2]

        # 对应 label 路径
        img_stem = Path(img_path).stem
        label_path = os.path.join(LABEL_DIR, img_stem + ".json")
        gts = load_json_labels(label_path, w, h, name_to_id)

        # 统计 GT 数
        for gt in gts:
            cid = gt["class_id"]
            if cid in gt_count_per_class:
                gt_count_per_class[cid] += 1
        total_gt += len(gts)
        image_name = Path(img_path).name

        # 存 class-aware GT
        for cid in known_class_ids:
            all_gt_by_class[cid].setdefault(image_name, [])

        for gt in gts:
            cid = gt["class_id"]
            if cid in all_gt_by_class:
                all_gt_by_class[cid][image_name].append(gt["bbox"])

        # 存 class-agnostic detection GT
        all_gt_det.setdefault(image_name, [])
        for gt in gts:
            all_gt_det[image_name].append(gt["bbox"])
        # detection
        result = inference_detector(det_model, img_path)
        bboxes, scores = parse_mmdet_result(result)

        keep = scores >= DET_SCORE_THR
        bboxes = bboxes[keep]
        scores = scores[keep]

        if len(bboxes) > DET_MAX_PER_IMG:
            order = np.argsort(-scores)[:DET_MAX_PER_IMG]
            bboxes = bboxes[order]
            scores = scores[order]

        preds = []
        crops_t = []
        phy_feats_list = []  # 新增：保存每个 crop 的物理特征
        valid_bbox_meta = []

        for i, (bb, sc) in enumerate(zip(bboxes, scores)):
            x1, y1, x2, y2 = bb.tolist()

            # 先保存未 pad 的检测框，用于 size prior
            raw_x1, raw_y1, raw_x2, raw_y2 = clip_bbox_xyxy(x1, y1, x2, y2, w, h)
            query_log_area = bbox_log_area_xyxy(raw_x1, raw_y1, raw_x2, raw_y2)

            # 再做 pad，供视觉/形态特征提取使用
            x1, y1, x2, y2 = raw_x1, raw_y1, raw_x2, raw_y2
            if DET_PAD_RATIO > 0:
                x1, y1, x2, y2 = pad_bbox_xyxy(x1, y1, x2, y2, DET_PAD_RATIO)
            x1, y1, x2, y2 = clip_bbox_xyxy(x1, y1, x2, y2, w, h)

            if (x2 - x1) < DET_MIN_BOX or (y2 - y1) < DET_MIN_BOX:
                continue

            crop = img_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(crop_rgb)
            crops_t.append(TF(pil))

            # 新增：提取物理特征
            if USE_PHY_PRIOR:
                phy_feats, ok_phy = extract_mask_and_phy_features_from_crop(crop)
                # phy_feats, ok_phy = PU.extract_mask_and_phy_features_from_crop(crop) #非物理先验
            else:
                phy_feats = np.zeros(6, dtype=np.float32)
            phy_feats_list.append(phy_feats)

            valid_bbox_meta.append((x1, y1, x2, y2, float(sc), float(query_log_area)))

        # 检索分类
        if len(crops_t) > 0:
            chunk = 128
            for s in range(0, len(crops_t), chunk):
                batch_t = crops_t[s:s + chunk]
                batch = torch.stack(batch_t, dim=0)

                with torch.no_grad():
                    vis_q = encoder.encode(batch)

                if USE_PHY_PRIOR:
                    phy_batch = np.stack(phy_feats_list[s:s + chunk], axis=0).astype(np.float32)

                    # fused_q = PU.fuse_visual_and_physical_features(
                    #     vis_feats=vis_q,
                    #     phy_feats=phy_batch,
                    #     phy_mean=phy_mean,
                    #     phy_std=phy_std,
                    #     alpha=ALPHA_VIS,
                    #     beta=BETA_PHY
                    # )
                    #非物理先验

                    fused_q = fuse_visual_and_physical_features(
                        vis_feats=vis_q,
                        phy_feats=phy_batch,
                        phy_mean=phy_mean,
                        phy_std=phy_std,
                        alpha=ALPHA_VIS,
                        beta=BETA_PHY
                    )

                    q = torch.from_numpy(fused_q).to(enc_device)
                else:
                    q = vis_q

                sim = q @ gallery_feats_t.T
                vals, idx = torch.topk(sim, k=TOPK, dim=1)

                vals = vals.detach().cpu().numpy()
                idx = idx.detach().cpu().numpy()

                for j in range(q.shape[0]):
                    x1, y1, x2, y2, det_sc, query_log_area = valid_bbox_meta[s + j]

                    # ===== 第一步：按面积筛前 M 个类别 =====
                    if USE_AREA_PREFILTER:
                        ranked_classes = rank_classes_by_area(
                            query_log_area=query_log_area,
                            area_prior_mean=area_prior_mean,
                            area_prior_std=area_prior_std,
                            min_std=AREA_MIN_STD
                        )

                        candidate_class_ids = [cid for cid, _ in ranked_classes[:AREA_TOPM_CLASSES]]

                        candidate_indices_list = []
                        for cid in candidate_class_ids:
                            if cid in class_to_gallery_indices:
                                candidate_indices_list.append(class_to_gallery_indices[cid])

                        if len(candidate_indices_list) == 0:
                            candidate_indices = np.arange(len(gallery_labels), dtype=np.int64)
                        else:
                            candidate_indices = np.concatenate(candidate_indices_list, axis=0).astype(np.int64)
                    else:
                        candidate_class_ids = []
                        candidate_indices = np.arange(len(gallery_labels), dtype=np.int64)

                    # ===== 第二步：只在候选类子库里做检索 =====
                    qj = q[j:j + 1]   # (1, D)
                    candidate_feats_t = gallery_feats_t[candidate_indices]   # (Nc, D)

                    sim_sub = qj @ candidate_feats_t.T   # (1, Nc)
                    k_eff = min(TOPK, sim_sub.shape[1])

                    vals_sub, idx_sub = torch.topk(sim_sub, k=k_eff, dim=1)

                    vals_sub = vals_sub.detach().cpu().numpy()[0]
                    idx_sub = idx_sub.detach().cpu().numpy()[0]

                    # 子库索引 -> 全局 gallery 索引
                    topk_idx = candidate_indices[idx_sub]
                    topk_scores = vals_sub

                    pred_id, pred_stat, all_class_stats = predict_class_topk_ablation(
                        topk_indices=topk_idx,
                        topk_scores=topk_scores,
                        gallery_labels=gallery_labels,
                        mode=VOTE_MODE,
                        rank_decay=RANK_DECAY,
                        sim_power=SIM_POWER
                    )

                    pred_name = id_to_name.get(pred_id, f"ID_{pred_id}")

                    preds.append({
                        "bbox": [x1, y1, x2, y2],
                        "score": float(det_sc),
                        "pred_id": pred_id,
                        "pred_name": pred_name,
                        "sim": float(pred_stat["max"]),
                        "cls_weighted_score": float(pred_stat["weighted_sum"]),
                        "cls_sum_score": float(pred_stat["sum"]),
                        "cls_mean_score": float(pred_stat["mean"]),
                        "query_log_area": float(query_log_area),
                        "vote_count": int(pred_stat["count"]),
                        "area_candidate_classes": candidate_class_ids
                    })

        total_pred += len(preds)
        # 存 class-aware prediction
        for p in preds:
            cid = p["pred_id"]
            if cid in all_pred_by_class:
                if USE_CLS_SCORE_FOR_AP:
                    score_for_ap = float(p["score"]) * max(float(p["cls_weighted_score"]), 0.0)
                else:
                    score_for_ap = float(p["score"])

                all_pred_by_class[cid].append({
                    "image_name": image_name,
                    "score": score_for_ap,
                    "bbox": p["bbox"]
                })

        # 存 class-agnostic detection prediction
        for p in preds:
            all_pred_det.append({
                "image_name": image_name,
                "score": float(p["score"]),
                "bbox": p["bbox"]
            })
        # 每类预测计数
        pred_count_img = {cid: 0 for cid in known_class_ids}
        gt_count_img = {cid: 0 for cid in known_class_ids}

        for gt in gts:
            cid = gt["class_id"]
            if cid in gt_count_img:
                gt_count_img[cid] += 1

        for p in preds:
            cid = p["pred_id"]
            if cid in pred_count_img:
                pred_count_img[cid] += 1
                pred_count_per_class[cid] += 1

        # detection matching
        matches, unmatched_pred_idx, unmatched_gt_idx = greedy_match(preds, gts, IOU_THR)

        # detection metrics
        det_tp += len(matches)
        det_fp += len(unmatched_pred_idx)
        det_fn += len(unmatched_gt_idx)

        # classification metrics
        for pi, gi, iou in matches:
            pred_cls = preds[pi]["pred_id"]
            gt_cls = gts[gi]["class_id"]

            if gt_cls not in confusion:
                continue
            if pred_cls not in confusion[gt_cls]:
                continue

            confusion[gt_cls][pred_cls] += 1

            if pred_cls == gt_cls:
                cls_tp[gt_cls] += 1
            else:
                cls_fp[pred_cls] += 1
                cls_fn[gt_cls] += 1

        for pi in unmatched_pred_idx:
            pred_cls = preds[pi]["pred_id"]
            if pred_cls in cls_fp:
                cls_fp[pred_cls] += 1

        for gi in unmatched_gt_idx:
            gt_cls = gts[gi]["class_id"]
            if gt_cls in cls_fn:
                cls_fn[gt_cls] += 1

        # counting metrics
        total_gt_img = len(gts)
        total_pred_img = len(preds)
        total_abs_err += abs(total_pred_img - total_gt_img)
        total_sq_err += (total_pred_img - total_gt_img) ** 2

        for cid in known_class_ids:
            err = pred_count_img[cid] - gt_count_img[cid]
            abs_err_per_class_sum[cid] += abs(err)
            sq_err_per_class_sum[cid] += err ** 2

        # per-image rows
        row_img = {
            "section": "per_image",
            "image_name": Path(img_path).name,
            "num_gt": len(gts),
            "num_pred": len(preds),
            "det_tp": len(matches),
            "det_fp": len(unmatched_pred_idx),
            "det_fn": len(unmatched_gt_idx),
        }
        for cid in known_class_ids:
            cname = id_to_name.get(cid, f"ID_{cid}")
            row_img[f"gt_count_{cname}"] = gt_count_img[cid]
            row_img[f"pred_count_{cname}"] = pred_count_img[cid]
        rows.append(row_img)

        # 可视化
        if SAVE_VIS:
            vis = img_bgr.copy()

            for p in preds:
                cid = p["pred_id"]
                color = get_class_color(cid)
                x1, y1, x2, y2 = p["bbox"]

                text = f"{id_to_name.get(cid, f'ID_{cid}')} {p['cls_weighted_score']:.2f}"

                draw_prediction_box(
                    img_bgr=vis,
                    bbox=[x1, y1, x2, y2],
                    label_text=text,
                    color_bgr=color
                )

            # 输出到与 csv 相同目录，并避免覆盖原图
            out_name = f"{Path(img_path).stem}_vis.jpg"
            out_path = os.path.join(VIS_DIR, out_name)
            cv2.imwrite(out_path, vis)

    # ---------------- summarize ----------------
    det_precision = safe_div(det_tp, det_tp + det_fp)
    det_recall = safe_div(det_tp, det_tp + det_fn)
    det_f1 = safe_div(2 * det_precision * det_recall, det_precision + det_recall)

    # micro
    micro_tp = sum(cls_tp.values())
    micro_fp = sum(cls_fp.values())
    micro_fn = sum(cls_fn.values())
    micro_precision = safe_div(micro_tp, micro_tp + micro_fp)
    micro_recall = safe_div(micro_tp, micro_tp + micro_fn)
    micro_f1 = safe_div(2 * micro_precision * micro_recall, micro_precision + micro_recall)

    # per-class & macro
    # per-class & macro
    per_class_metrics = []

    # 1) all known classes
    macro_p_all = []
    macro_r_all = []
    macro_f1_all = []

    # 2) classes present in GT only
    macro_p_present = []
    macro_r_present = []
    macro_f1_present = []

    # 3) classes active in GT or prediction
    macro_p_active = []
    macro_r_active = []
    macro_f1_active = []

    for cid in known_class_ids:
        tp = cls_tp[cid]
        fp = cls_fp[cid]
        fn = cls_fn[cid]

        p = safe_div(tp, tp + fp)
        r = safe_div(tp, tp + fn)
        f1 = safe_div(2 * p * r, p + r)

        gt_support = gt_count_per_class[cid]
        pred_support = pred_count_per_class[cid]

        # ---- all known classes ----
        macro_p_all.append(p)
        macro_r_all.append(r)
        macro_f1_all.append(f1)

        # ---- classes present in GT ----
        if gt_support > 0:
            macro_p_present.append(p)
            macro_r_present.append(r)
            macro_f1_present.append(f1)

        # ---- classes active in GT or prediction ----
        if gt_support > 0 or pred_support > 0:
            macro_p_active.append(p)
            macro_r_active.append(r)
            macro_f1_active.append(f1)

        count_mae = safe_div(abs_err_per_class_sum[cid], total_images)
        count_rmse = math.sqrt(safe_div(sq_err_per_class_sum[cid], total_images))

        per_class_metrics.append({
            "class_id": cid,
            "class_name": id_to_name.get(cid, f"ID_{cid}"),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": p,
            "recall": r,
            "f1": f1,
            "gt_count_total": gt_support,
            "pred_count_total": pred_support,
            "count_mae": count_mae,
            "count_rmse": count_rmse,
        })

    macro_precision_all = float(np.mean(macro_p_all)) if len(macro_p_all) > 0 else 0.0
    macro_recall_all = float(np.mean(macro_r_all)) if len(macro_r_all) > 0 else 0.0
    macro_f1_all = float(np.mean(macro_f1_all)) if len(macro_f1_all) > 0 else 0.0

    macro_precision_present = float(np.mean(macro_p_present)) if len(macro_p_present) > 0 else 0.0
    macro_recall_present = float(np.mean(macro_r_present)) if len(macro_r_present) > 0 else 0.0
    macro_f1_present = float(np.mean(macro_f1_present)) if len(macro_f1_present) > 0 else 0.0

    macro_precision_active = float(np.mean(macro_p_active)) if len(macro_p_active) > 0 else 0.0
    macro_recall_active = float(np.mean(macro_r_active)) if len(macro_r_active) > 0 else 0.0
    macro_f1_active = float(np.mean(macro_f1_active)) if len(macro_f1_active) > 0 else 0.0

    count_mae_total = safe_div(total_abs_err, total_images)
    count_rmse_total = math.sqrt(safe_div(total_sq_err, total_images))
    # ---------------- mAP computation ----------------
    # A. 最终分类结果的 class-aware AP/mAP@0.5
    ap_dict, map50 = compute_map(
        all_pred_by_class=all_pred_by_class,
        all_gt_by_class=all_gt_by_class,
        class_ids=known_class_ids,
        iou_thr=IOU_THR
    )
    for item in per_class_metrics:
        cid = item["class_id"]
        item["ap50"] = ap_dict.get(cid, None)
    # B. 类无关 detection AP@0.5
    # detection只有一个“grain”类，所以它的AP就是det_map50
    det_pred_by_class = {0: all_pred_det}
    det_gt_by_class = {0: all_gt_det}
    det_ap_dict, det_map50 = compute_map(
        all_pred_by_class=det_pred_by_class,
        all_gt_by_class=det_gt_by_class,
        class_ids=[0],
        iou_thr=IOU_THR
    )
    det_ap50 = det_ap_dict[0] if det_ap_dict[0] is not None else 0.0
    # summary row
    rows.append({
        "section": "summary",
        "total_images": total_images,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "iou_thr": IOU_THR,
        "det_tp": det_tp,
        "det_fp": det_fp,
        "det_fn": det_fn,
        "det_precision": det_precision,
        "det_recall": det_recall,
        "det_f1": det_f1,
        "det_ap50": det_ap50,     # 新增
        "det_map50": det_map50,   # 新增
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_precision_all": macro_precision_all,
        "macro_recall_all": macro_recall_all,
        "macro_f1_all": macro_f1_all,
        "macro_precision_present": macro_precision_present,
        "macro_recall_present": macro_recall_present,
        "macro_f1_present": macro_f1_present,
        "macro_precision_active": macro_precision_active,
        "macro_recall_active": macro_recall_active,
        "macro_f1_active": macro_f1_active,
        "map50": map50,           # 新增：最终分类后的mAP@0.5
        "count_mae_total": count_mae_total,
        "count_rmse_total": count_rmse_total,
    })

    # per_class rows
    for item in per_class_metrics:
        rows.append({
            "section": "per_class",
            **item
        })

    # confusion rows
    for gt_c in known_class_ids:
        row = {
            "section": "confusion",
            "gt_class_id": gt_c,
            "gt_class_name": id_to_name.get(gt_c, f"ID_{gt_c}")
        }
        for pred_c in known_class_ids:
            pred_name = id_to_name.get(pred_c, f"ID_{pred_c}")
            row[f"pred_{pred_name}"] = confusion[gt_c][pred_c]
        rows.append(row)

    # ---------------- write one csv ----------------
    ensure_dir(OUTPUT_DIR)

    # 收集所有列名
    fieldnames = []
    field_set = set()
    for row in rows:
        for k in row.keys():
            if k not in field_set:
                field_set.add(k)
                fieldnames.append(k)

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print("[DONE] CSV saved to:", OUTPUT_CSV)
    print(
        f"[SUMMARY] det_precision={det_precision:.4f}, det_recall={det_recall:.4f}, det_f1={det_f1:.4f}, det_ap50={det_ap50:.4f}")
    print(
        f"[SUMMARY] micro_f1={micro_f1:.4f}, "
        f"macro_f1_all={macro_f1_all:.4f}, "
        f"macro_f1_present={macro_f1_present:.4f}, "
        f"macro_f1_active={macro_f1_active:.4f}, "
        f"map50={map50:.4f}"
    )
    print(f"[SUMMARY] count_mae_total={count_mae_total:.4f}, count_rmse_total={count_rmse_total:.4f}")


if __name__ == "__main__":
    main()