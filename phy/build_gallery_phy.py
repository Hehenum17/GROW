import os
import sys
import json
import math
from pathlib import Path
import phy_utils as PU
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


# ================== 你需要修改的配置 ==================
# ConvNeXt 仓库根目录（包含 models/ 的那一层）
CONVNEXT_REPO_DIR = r"E:\Keyan\mmde\fenleiceshi\ConvNeXt-main\ConvNeXt-main"

# 你训练好的 ConvNeXt 分类器 checkpoint
CONVNEXT_CKPT = r"E:\Keyan\mmde\fenleiceshi\runs\convnext_tiny_224_run4\checkpoint-best.pth"

# 干净旧类样本目录（只放清理后的 4 类旧类）
BASE_CROP_ROOT = r"E:\Keyan\mmde\fenleiceshi\dataset\dataset_clean_old\grain_cut"

# 输出目录：新的“视觉+物理先验”旧类 base gallery
OUT_DIR = r"E:\Keyan\mmde\fenleiceshi\gallery_v3"

OUT_FEATS = os.path.join(OUT_DIR, "gallery_feats_v3originalwood.npy")
OUT_LABELS = os.path.join(OUT_DIR, "gallery_labels_v3originalwood.npy")
# 与 gallery_feats / gallery_labels 一一对应的原型库图片路径
OUT_PATHS = os.path.join(OUT_DIR, "gallery_paths_v3originalwood.npy")
OUT_ID2NAME = os.path.join(OUT_DIR, "id_to_name.json")
OUT_PHY_MEAN = os.path.join(OUT_DIR, "phy_mean.npy")
OUT_PHY_STD = os.path.join(OUT_DIR, "phy_std.npy")
OUT_META = os.path.join(OUT_DIR, "gallery_meta.json")
OUT_SIZE_PRIOR_JSON = os.path.join(OUT_DIR, "size_prior_stats.json")
OUT_SIZE_PRIOR_MEAN = os.path.join(OUT_DIR, "size_prior_log_mean.npy")
OUT_SIZE_PRIOR_STD  = os.path.join(OUT_DIR, "size_prior_log_std.npy")
BATCH_SIZE = 64
NUM_WORKERS = 0  # Windows 建议 0

# 融合权重：先固定这一组，不要一开始就乱调
ALPHA_VIS = 1.0
BETA_PHY = 0.2
# ====================================================


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def safe_load_ckpt(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def strip_module_prefix(sd: dict) -> dict:
    if any(k.startswith("module.") for k in sd.keys()):
        return {k.replace("module.", "", 1): v for k, v in sd.items()}
    return sd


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
    """
    用训练好的 ConvNeXt 分类器 checkpoint 当 encoder，输出 embedding（去掉分类头）。
    """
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


class ImageFolderWithPath(Dataset):
    """
    类似 ImageFolder，但额外返回原图路径，便于读取原始 crop 提物理特征。
    """
    def __init__(self, root_dir: str, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        # 保持类别名排序稳定
        self.classes = sorted([p.name for p in self.root_dir.iterdir() if p.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        self.samples = []
        for cls_name in self.classes:
            cls_dir = self.root_dir / cls_name
            for p in sorted(cls_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts:
                    self.samples.append((str(p), self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = self.transform(img_pil) if self.transform is not None else img_pil
        return img_tensor, label, img_path


def extract_mask_and_phy_features_from_crop(crop_bgr):
    """
    从单粒 crop 中提取 6 维形态物理特征。
    返回:
        phy_feats: np.ndarray shape (6,)
        ok: 是否成功提取
    """
    h, w = crop_bgr.shape[:2]
    if h < 2 or w < 2:
        return np.zeros(6, dtype=np.float32), False

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # 白底场景：背景亮，籽粒相对暗
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 去噪
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return np.zeros(6, dtype=np.float32), False

    # 取最大轮廓，默认主籽粒是最大前景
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

def extract_crop_pixel_area(crop_bgr):
    """
    计算 crop 图像本身的像素面积（bbox面积）
    返回:
        area: float
    """
    h, w = crop_bgr.shape[:2]
    if h < 1 or w < 1:
        return 0.0
    return float(h * w)

def fuse_visual_and_physical_features(vis_feats, phy_feats, phy_mean, phy_std,
                                      alpha=1.0, beta=0.2):
    """
    视觉特征 + 物理先验特征 融合
    """
    if isinstance(vis_feats, torch.Tensor):
        vis_feats = vis_feats.detach().cpu().numpy()

    vis_feats = vis_feats.astype(np.float32)
    phy_feats = phy_feats.astype(np.float32)

    # 物理特征标准化
    phy_feats = (phy_feats - phy_mean) / (phy_std + 1e-12)

    # 分别归一化
    vis_norm = np.linalg.norm(vis_feats, axis=1, keepdims=True) + 1e-12
    vis_feats = vis_feats / vis_norm

    phy_norm = np.linalg.norm(phy_feats, axis=1, keepdims=True) + 1e-12
    phy_feats = phy_feats / phy_norm

    fused = np.concatenate([alpha * vis_feats, beta * phy_feats], axis=1).astype(np.float32)
    return fused


def main():
    ensure_dir(OUT_DIR)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = ConvNeXtEncoder(CONVNEXT_REPO_DIR, CONVNEXT_CKPT, device=device)

    ds = ImageFolderWithPath(BASE_CROP_ROOT, transform=encoder.transform_eval)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=False)

    print("dataset class_to_idx:", ds.class_to_idx)
    print("total samples:", len(ds))

    # 保存类别映射
    id_to_name = {int(v): str(k) for k, v in ds.class_to_idx.items()}
    with open(OUT_ID2NAME, "w", encoding="utf-8") as f:
        json.dump(id_to_name, f, ensure_ascii=False, indent=2)
    print("[OK] saved id_to_name:", OUT_ID2NAME)

    vis_feats_list = []
    phy_feats_list = []
    labels_list = []
    area_list = []
    # 保存每个 gallery feature 对应的原始 crop 图片路径，顺序必须与 feats / labels 完全一致
    paths_list = []

    ok_count = 0
    fail_count = 0

    with torch.no_grad():
        for x, y, paths in dl:
            # 视觉特征
            emb = encoder.encode(x)
            emb_np = emb.cpu().numpy().astype(np.float32)
            vis_feats_list.append(emb_np)

            # 物理特征：从原始 crop 图像读取
            batch_phy = []
            batch_area = []

            for p in paths:
                crop_bgr = cv2.imread(p)

                # 6维物理先验
                # phy_feats, ok = extract_mask_and_phy_features_from_crop(crop_bgr)原先版本，仅适用于白底
                phy_feats, ok = PU.extract_mask_and_phy_features_from_crop(crop_bgr)
                batch_phy.append(phy_feats)

                # 新增：crop像素面积
                # crop_area = extract_crop_pixel_area(crop_bgr)原先版本，仅适用于白底
                crop_area = PU.extract_crop_pixel_area(crop_bgr)
                batch_area.append(crop_area)

                if ok:
                    ok_count += 1
                else:
                    fail_count += 1

            batch_phy = np.stack(batch_phy, axis=0).astype(np.float32)
            batch_area = np.array(batch_area, dtype=np.float32)

            phy_feats_list.append(batch_phy)
            area_list.append(batch_area)
            labels_list.append(y.numpy().astype(np.int64))
            paths_list.extend([str(p) for p in paths])

    vis_feats_all = np.ascontiguousarray(np.vstack(vis_feats_list).astype(np.float32))
    phy_feats_all = np.ascontiguousarray(np.vstack(phy_feats_list).astype(np.float32))
    labels_all = np.concatenate(labels_list).astype(np.int64)
    crop_area_all = np.concatenate(area_list).astype(np.float32)
    gallery_paths_all = np.array(paths_list, dtype=object)

    assert len(gallery_paths_all) == len(labels_all) == len(vis_feats_all), \
        f"路径/标签/特征数量不一致: paths={len(gallery_paths_all)}, labels={len(labels_all)}, feats={len(vis_feats_all)}"

    # 用 log 面积做类别先验更稳
    log_area_all = np.log(np.maximum(crop_area_all, 1.0)).astype(np.float32)

    print("[OK] visual feats:", vis_feats_all.shape)
    print("[OK] physical feats:", phy_feats_all.shape)
    print(f"[OK] phy extract success={ok_count}, fail={fail_count}")
    print("[OK] crop_area_all:", crop_area_all.shape)
    print("[OK] log_area_all :", log_area_all.shape)
    print("[OK] gallery paths:", gallery_paths_all.shape)
    # 统计旧类物理特征标准化参数
    phy_mean = phy_feats_all.mean(axis=0).astype(np.float32)
    phy_std = phy_feats_all.std(axis=0).astype(np.float32)

    np.save(OUT_PHY_MEAN, phy_mean)
    np.save(OUT_PHY_STD, phy_std)
    print("[OK] saved phy_mean:", OUT_PHY_MEAN)
    print("[OK] saved phy_std :", OUT_PHY_STD)

    # 融合特征
    fused_feats = PU.fuse_visual_and_physical_features(
        vis_feats=vis_feats_all,
        phy_feats=phy_feats_all,
        phy_mean=phy_mean,
        phy_std=phy_std,
        alpha=ALPHA_VIS,
        beta=BETA_PHY
    )

    np.save(OUT_FEATS, fused_feats)
    np.save(OUT_LABELS, labels_all)
    np.save(OUT_PATHS, gallery_paths_all)

    print("[DONE] build gallery with physical priors OK")
    print(" feats :", OUT_FEATS)
    print(" labels:", OUT_LABELS)
    print(" paths :", OUT_PATHS)

    # =========================
    # 统计每个类别的面积先验
    # =========================
    num_classes = len(ds.classes)
    size_prior_mean = np.zeros(num_classes, dtype=np.float32)
    size_prior_std = np.ones(num_classes, dtype=np.float32)

    size_prior_stats = {}

    for cid in range(num_classes):
        cls_mask = (labels_all == cid)
        cls_log_area = log_area_all[cls_mask]

        if len(cls_log_area) == 0:
            mu = 0.0
            sigma = 1.0
            area_mean = 0.0
            area_std = 0.0
            count = 0
        else:
            mu = float(cls_log_area.mean())
            sigma = float(cls_log_area.std())
            if sigma < 1e-6:
                sigma = 1.0  # 防止后面除0
            area_vals = crop_area_all[cls_mask]
            area_mean = float(area_vals.mean())
            area_std = float(area_vals.std())
            count = int(len(area_vals))

        size_prior_mean[cid] = mu
        size_prior_std[cid] = sigma

        size_prior_stats[str(cid)] = {
            "class_name": ds.classes[cid],
            "count": count,
            "crop_area_mean": area_mean,
            "crop_area_std": area_std,
            "log_area_mean": mu,
            "log_area_std": sigma
        }

    np.save(OUT_SIZE_PRIOR_MEAN, size_prior_mean)
    np.save(OUT_SIZE_PRIOR_STD, size_prior_std)

    with open(OUT_SIZE_PRIOR_JSON, "w", encoding="utf-8") as f:
        json.dump(size_prior_stats, f, ensure_ascii=False, indent=2)

    print("[OK] saved size prior mean:", OUT_SIZE_PRIOR_MEAN)
    print("[OK] saved size prior std :", OUT_SIZE_PRIOR_STD)
    print("[OK] saved size prior json:", OUT_SIZE_PRIOR_JSON)

    # 保存 meta 信息，方便后续 pipeline / update_gallery 统一读取
    meta = {
        "convnext_ckpt": CONVNEXT_CKPT,
        "base_crop_root": BASE_CROP_ROOT,
        "gallery_path_file": OUT_PATHS,
        "alpha_vis": ALPHA_VIS,
        "beta_phy": BETA_PHY,
        "phy_feature_names": [
            "aspect_ratio",
            "extent",
            "circularity",
            "solidity",
            "rel_area",
            "rel_perimeter"
        ],
        "size_prior_type": "log_crop_area",
        "size_prior_files": {
            "mean": OUT_SIZE_PRIOR_MEAN,
            "std": OUT_SIZE_PRIOR_STD,
            "json": OUT_SIZE_PRIOR_JSON
        },
        "num_classes": len(ds.classes),
        "num_samples": len(ds),
        "feature_dim_visual": int(vis_feats_all.shape[1]),
        "feature_dim_physical": int(phy_feats_all.shape[1]),
        "feature_dim_fused": int(fused_feats.shape[1]),
    }

    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[OK] saved meta:", OUT_META)

    vals, cnts = np.unique(labels_all, return_counts=True)
    print(" label counts:", dict(zip(vals.tolist(), cnts.tolist())))


if __name__ == "__main__":
    main()