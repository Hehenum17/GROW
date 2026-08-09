import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import sys
import json
import numpy as np
import torch
torch.set_num_threads(1)
import torch.nn.functional as F
import cv2
import math
from PIL import ImageOps,Image
from sklearn.cluster import MiniBatchKMeans
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
import phy_utils as PU

# ================== 你需要改的配置 ==================
# ConvNeXt 仓库根目录（包含 models/ 的那一层）
CONVNEXT_REPO_DIR = r"E:\Keyan\mmde\fenleiceshi\ConvNeXt-main\ConvNeXt-main"
# 你训练好的 ConvNeXt 分类器 ckpt（必须与建 v1 库一致）
CONVNEXT_CKPT = r"E:\Keyan\mmde\fenleiceshi\runs\convnext_tiny_224_run4\checkpoint-best.pth"

# v1 gallery（旧类全量库）
OLD_DIR = r"E:\Keyan\mmde\fenleiceshi\gallery_v3\v3originalwood"
OLD_FEATS = os.path.join(OLD_DIR, "gallery_feats_v3originalwood.npy")
OLD_LABELS = os.path.join(OLD_DIR, "gallery_labels_v3originalwood.npy")
# 旧类 gallery 中每个 feature 对应的原始 crop 图片路径，需由 build_gallery_phy_with_paths.py 生成
OLD_PATHS = os.path.join(OLD_DIR, "gallery_paths_v3originalwood.npy")
OLD_ID2NAME = os.path.join(OLD_DIR, "id_to_name.json")
OLD_PHY_MEAN = os.path.join(OLD_DIR, "phy_mean.npy")
OLD_PHY_STD = os.path.join(OLD_DIR, "phy_std.npy")
OLD_SIZE_PRIOR_MEAN = os.path.join(OLD_DIR, "size_prior_log_mean.npy")
OLD_SIZE_PRIOR_STD  = os.path.join(OLD_DIR, "size_prior_log_std.npy")
OLD_SIZE_PRIOR_JSON = os.path.join(OLD_DIR, "size_prior_stats.json")

# 融合权重：必须和 build_gallery_phy.py 保持一致
ALPHA_VIS = 1.0
BETA_PHY = 0.2
# 新类 prototype 根目录
NOVEL_ROOT = r"E:\Keyan\mmde\fenleiceshi\novel_prototypes"

# 输出平衡库
NEW_DIR = r"E:\Keyan\mmde\fenleiceshi\gallery_v4\v4_Bamboo_Bean_wood1"
NEW_FEATS = os.path.join(NEW_DIR, "gallery_feats_v4_Bamboo_Bean_wood1.npy")
NEW_LABELS = os.path.join(NEW_DIR, "gallery_labels_v4_Bamboo_Bean_wood1.npy")
# 最终平衡库中每个 prototype 对应的原始 crop 图片路径
NEW_PATHS = os.path.join(NEW_DIR, "gallery_paths_v4_Bamboo_Bean_wood1.npy")
NEW_ID2NAME = os.path.join(NEW_DIR, "id_to_name.json")

NEW_SIZE_PRIOR_MEAN = os.path.join(NEW_DIR, "size_prior_log_mean.npy")
NEW_SIZE_PRIOR_STD  = os.path.join(NEW_DIR, "size_prior_log_std.npy")
NEW_SIZE_PRIOR_JSON = os.path.join(NEW_DIR, "size_prior_stats.json")
NEW_META = os.path.join(NEW_DIR, "gallery_meta.json")

# 每类最多保留的 prototype 数量
MAX_PROTO_PER_CLASS = 150


BATCH_SIZE = 128
NUM_WORKERS = 0  # Windows 推荐 0
# ==================================================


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
    用训练好的 ConvNeXt 分类器 ckpt 做 encoder 输出 embedding（去掉 head）。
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
    返回: img_tensor, label, img_path
    用于既提视觉特征，又读取原图提物理特征
    """
    def __init__(self, root_dir: str, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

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
    提取 6 维形态特征
    """
    h, w = crop_bgr.shape[:2]
    if h < 2 or w < 2:
        return np.zeros(6, dtype=np.float32), False

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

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

def extract_crop_pixel_area(crop_bgr):
    h, w = crop_bgr.shape[:2]
    if h < 1 or w < 1:
        return 0.0
    return float(h * w)

def fuse_visual_and_physical_features(vis_feats, phy_feats, phy_mean, phy_std,
                                      alpha=1.0, beta=0.2):
    """
    vis_feats: (B, D)
    phy_feats: (B, 6)
    """
    if isinstance(vis_feats, torch.Tensor):
        vis_feats = vis_feats.detach().cpu().numpy()

    vis_feats = vis_feats.astype(np.float32)
    phy_feats = phy_feats.astype(np.float32)

    # 标准化物理特征
    phy_feats = (phy_feats - phy_mean) / (phy_std + 1e-12)

    # 分别归一化
    vis_norm = np.linalg.norm(vis_feats, axis=1, keepdims=True) + 1e-12
    vis_feats = vis_feats / vis_norm

    phy_norm = np.linalg.norm(phy_feats, axis=1, keepdims=True) + 1e-12
    phy_feats = phy_feats / phy_norm

    fused = np.concatenate([alpha * vis_feats, beta * phy_feats], axis=1).astype(np.float32)
    return fused

def select_kmeans_prototypes_per_class(feats: np.ndarray,
                                       labels: np.ndarray,
                                       max_proto: int,
                                       seed: int = 42,
                                       max_iter: int = 25):
    """
    torch 版本的 k-means prototype 选择。
    对每个类别：
    1) 做 spherical k-means（基于归一化特征和余弦相似度）
    2) 每个簇选一个最接近簇中心的真实样本作为 prototype

    输入:
        feats:  (N, D) numpy float32
        labels: (N,)   numpy int64
    输出:
        out_feats, out_labels, out_indices, before_counts, after_counts
    """
    selected_feats = []
    selected_labels = []
    # 保存被选中 prototype 在输入 feats/labels 中的原始索引，用于同步筛选图片路径
    selected_indices = []

    unique_labels = sorted(np.unique(labels).tolist())
    before_counts = {}
    after_counts = {}

    # 用 CPU 更稳；如果你想提速，也可以改成 cuda
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    for lab in unique_labels:
        idx = np.where(labels == lab)[0]
        before_counts[int(lab)] = len(idx)

        class_feats = feats[idx]   # numpy, shape: (Nc, D)
        n_samples = len(idx)

        # 如果该类样本本来就不超过 max_proto，直接全保留
        if n_samples <= max_proto:
            selected_feats.append(class_feats)
            selected_labels.append(labels[idx])
            selected_indices.append(idx.astype(np.int64))
            after_counts[int(lab)] = n_samples
            continue

        # 转 torch
        x = torch.from_numpy(class_feats).to(device=device, dtype=torch.float32)   # (Nc, D)

        # 安全归一化（你的 embedding 本来就是归一化的，这里再做一次更稳）
        x = F.normalize(x, dim=1)

        k = max_proto

        # ===== 初始化中心：从该类样本中随机抽 k 个 =====
        g = torch.Generator(device=device)
        g.manual_seed(seed + int(lab))
        init_idx = torch.randperm(n_samples, generator=g, device=device)[:k]
        centers = x[init_idx].clone()   # (k, D)
        centers = F.normalize(centers, dim=1)

        # ===== spherical k-means 迭代 =====
        for _ in range(max_iter):
            # 余弦相似度分配
            sims = x @ centers.T                # (Nc, k)
            assign = torch.argmax(sims, dim=1)  # (Nc,)

            new_centers = []
            for c in range(k):
                mask = (assign == c)
                if mask.any():
                    center_c = x[mask].mean(dim=0, keepdim=True)
                    center_c = F.normalize(center_c, dim=1)
                else:
                    # 空簇：随机找一个样本重新初始化
                    rand_idx = torch.randint(0, n_samples, (1,), generator=g, device=device)
                    center_c = x[rand_idx]
                    center_c = F.normalize(center_c, dim=1)
                new_centers.append(center_c)

            new_centers = torch.cat(new_centers, dim=0)  # (k, D)

            # 收敛判定（可选）
            if torch.allclose(new_centers, centers, atol=1e-4):
                centers = new_centers
                break

            centers = new_centers

        # ===== 最终再分配一次 =====
        sims = x @ centers.T
        assign = torch.argmax(sims, dim=1)

        # ===== 每个簇选一个最接近中心的真实样本 =====
        chosen_global_indices = []

        for c in range(k):
            member_local_idx = torch.where(assign == c)[0]

            if len(member_local_idx) == 0:
                continue

            member_feats = x[member_local_idx]              # (m, D)
            center = centers[c:c+1]                        # (1, D)

            # 与簇中心余弦相似度最高的样本
            member_sims = (member_feats @ center.T).squeeze(1)   # (m,)
            best_pos = torch.argmax(member_sims).item()
            best_local_idx = member_local_idx[best_pos].item()

            # 转回原始 feats 的全局索引
            chosen_global_indices.append(idx[best_local_idx])

        # 如果因为空簇等原因少于 k，就从剩余样本里补齐
        if len(chosen_global_indices) < k:
            remain = [i for i in idx.tolist() if i not in chosen_global_indices]
            need = k - len(chosen_global_indices)
            if len(remain) > 0:
                chosen_global_indices.extend(remain[:need])

        chosen_global_indices = np.array(chosen_global_indices[:k], dtype=np.int64)

        selected_feats.append(feats[chosen_global_indices])
        selected_labels.append(labels[chosen_global_indices])
        selected_indices.append(chosen_global_indices.astype(np.int64))
        after_counts[int(lab)] = len(chosen_global_indices)

    out_feats = np.ascontiguousarray(np.vstack(selected_feats).astype(np.float32))
    out_labels = np.concatenate(selected_labels).astype(np.int64)
    out_indices = np.concatenate(selected_indices).astype(np.int64)

    return out_feats, out_labels, out_indices, before_counts, after_counts


def main():
    ensure_dir(NEW_DIR)

    # 1) 读取旧类 v1
    old_feats = np.load(OLD_FEATS).astype(np.float32)
    old_labels = np.load(OLD_LABELS).astype(np.int64)
    old_paths = np.load(OLD_PATHS, allow_pickle=True).astype(str)

    with open(OLD_ID2NAME, "r", encoding="utf-8") as f:
        id2name = {int(k): str(v) for k, v in json.load(f).items()}

    phy_mean = np.load(OLD_PHY_MEAN).astype(np.float32)
    phy_std = np.load(OLD_PHY_STD).astype(np.float32)

    old_size_prior_mean = np.load(OLD_SIZE_PRIOR_MEAN).astype(np.float32)
    old_size_prior_std = np.load(OLD_SIZE_PRIOR_STD).astype(np.float32)

    with open(OLD_SIZE_PRIOR_JSON, "r", encoding="utf-8") as f:
        old_size_prior_stats = json.load(f)
    print("[OK] old size prior mean:", old_size_prior_mean.shape)
    print("[OK] old size prior std :", old_size_prior_std.shape)

    assert len(old_feats) == len(old_labels), "v1 feats/labels 数量不一致"
    assert len(old_paths) == len(old_labels), \
        f"v1 paths/labels 数量不一致: paths={len(old_paths)}, labels={len(old_labels)}"
    base_dim = old_feats.shape[1]
    print("[OK] v1 loaded:", old_feats.shape, old_labels.shape)
    print("[OK] v1 classes:", id2name)

    # 2) 旧类先压缩成每类最多 50 个 prototype
    old_proto_feats, old_proto_labels, old_selected_indices, old_before, old_after = select_kmeans_prototypes_per_class(
        old_feats, old_labels, max_proto=MAX_PROTO_PER_CLASS, seed=42
    )
    old_proto_paths = old_paths[old_selected_indices]

    print("[OK] old gallery kmeans prototypes selected")
    print(" old before:", old_before)
    print(" old after :", old_after)

    # 3) 初始化 encoder
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    encoder = ConvNeXtEncoder(CONVNEXT_REPO_DIR, CONVNEXT_CKPT, device=device)

    # 4) 读取新类图片
    ds = ImageFolderWithPath(root_dir=NOVEL_ROOT, transform=encoder.transform_eval)
    if len(ds) == 0:
        raise RuntimeError(f"NOVEL_ROOT 里没有图片：{NOVEL_ROOT}")

    old_names = set(id2name.values())
    for cname in ds.classes:
        if cname in old_names:
            raise ValueError(f"新类名与旧类重复：{cname}，请改文件夹名。")

    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=NUM_WORKERS, pin_memory=False)

    # 5) 给新类分配新 id
    next_id = max(id2name.keys()) + 1 if len(id2name) else 0
    name_to_newid = {}
    for cname in sorted(ds.classes):
        name_to_newid[cname] = next_id
        id2name[next_id] = cname
        next_id += 1

    print("[OK] new class ids:", name_to_newid)

    # 6) 提取新类 embedding
    feats_list, labels_list = [], []
    area_list = []
    # 保存新类原始图片路径，顺序与 new_feats / new_labels 一致
    paths_list = []
    with torch.no_grad():
        for x, y_local, paths in dl:
            # 1) 视觉特征
            emb = encoder.encode(x)

            # 2) 物理特征（从原始 crop 图读取）
            phy_batch = []
            area_batch = []

            for p in paths:
                crop_bgr = cv2.imread(p)

                # phy_feats, ok = extract_mask_and_phy_features_from_crop(crop_bgr)白底
                phy_feats, ok = PU.extract_mask_and_phy_features_from_crop(crop_bgr)
                phy_batch.append(phy_feats)

                # crop_area = extract_crop_pixel_area(crop_bgr)白底
                crop_area = PU.extract_crop_pixel_area(crop_bgr)
                area_batch.append(crop_area)

            phy_batch = np.stack(phy_batch, axis=0).astype(np.float32)
            area_batch = np.array(area_batch, dtype=np.float32)

            # 3) 融合特征
            fused_np = PU.fuse_visual_and_physical_features(
                vis_feats=emb,
                phy_feats=phy_batch,
                phy_mean=phy_mean,
                phy_std=phy_std,
                alpha=ALPHA_VIS,
                beta=BETA_PHY
            )

            if fused_np.shape[1] != base_dim:
                raise RuntimeError(
                    f"feature dim 不一致：old={base_dim}, new={fused_np.shape[1]}。\n"
                    f"请确认 OLD_DIR 指向的就是 build_gallery_phy.py 生成的融合版旧类 gallery。"
                )

            feats_list.append(fused_np)
            area_list.append(area_batch)
            paths_list.extend([str(p) for p in paths])

            y_local = y_local.numpy().tolist()
            for t in y_local:
                cname = ds.classes[int(t)]
                labels_list.append(name_to_newid[cname])

    new_feats = np.ascontiguousarray(np.vstack(feats_list))
    new_labels = np.array(labels_list, dtype=np.int64)
    new_paths_all = np.array(paths_list, dtype=object)
    assert len(new_paths_all) == len(new_labels) == len(new_feats), \
        f"新类 paths/labels/feats 数量不一致: paths={len(new_paths_all)}, labels={len(new_labels)}, feats={len(new_feats)}"
    print("[OK] raw novel feats/labels:", new_feats.shape, new_labels.shape)
    print("[OK] raw novel paths:", new_paths_all.shape)
    new_area_all = np.concatenate(area_list).astype(np.float32)
    new_log_area_all = np.log(np.maximum(new_area_all, 1.0)).astype(np.float32)

    print("[OK] raw novel crop_area:", new_area_all.shape)
    print("[OK] raw novel log_area :", new_log_area_all.shape)
    # 新类也压缩为 k-means prototype
    new_proto_feats, new_proto_labels, new_selected_indices, new_before, new_after = select_kmeans_prototypes_per_class(
        new_feats, new_labels, max_proto=MAX_PROTO_PER_CLASS, seed=42
    )
    new_proto_paths = new_paths_all[new_selected_indices]
    print("[OK] novel gallery balanced")
    print(" novel before:", new_before)
    print(" novel after :", new_after)

    # =========================
    # 合并旧类 + 新类 size prior
    # =========================
    num_total_classes = max(id2name.keys()) + 1

    combined_size_prior_mean = np.zeros(num_total_classes, dtype=np.float32)
    combined_size_prior_std = np.ones(num_total_classes, dtype=np.float32)

    # 先拷贝旧类
    n_old = len(old_size_prior_mean)
    combined_size_prior_mean[:n_old] = old_size_prior_mean
    combined_size_prior_std[:n_old] = old_size_prior_std

    # 先继承旧的 json
    combined_size_prior_stats = {}
    for k, v in old_size_prior_stats.items():
        combined_size_prior_stats[str(k)] = v

    # 再统计新类
    for cid in sorted(name_to_newid.values()):
        cls_mask = (new_labels == cid)
        cls_log_area = new_log_area_all[cls_mask]
        cls_area = new_area_all[cls_mask]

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
                sigma = 1.0
            area_mean = float(cls_area.mean())
            area_std = float(cls_area.std())
            count = int(len(cls_area))

        combined_size_prior_mean[cid] = mu
        combined_size_prior_std[cid] = sigma

        combined_size_prior_stats[str(cid)] = {
            "class_name": id2name[cid],
            "count": count,
            "crop_area_mean": area_mean,
            "crop_area_std": area_std,
            "log_area_mean": mu,
            "log_area_std": sigma
        }

    # 8) 合并旧类 prototype + 新类 prototype
    all_feats = np.ascontiguousarray(np.vstack([old_proto_feats, new_proto_feats]).astype(np.float32))
    all_labels = np.concatenate([old_proto_labels, new_proto_labels]).astype(np.int64)
    all_paths = np.concatenate([old_proto_paths, new_proto_paths]).astype(object)

    assert len(all_paths) == len(all_labels) == len(all_feats), \
        f"最终 paths/labels/feats 数量不一致: paths={len(all_paths)}, labels={len(all_labels)}, feats={len(all_feats)}"

    np.save(NEW_FEATS, all_feats)
    np.save(NEW_LABELS, all_labels)
    np.save(NEW_PATHS, all_paths)
    with open(NEW_ID2NAME, "w", encoding="utf-8") as f:
        json.dump({int(k): str(v) for k, v in id2name.items()}, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(NEW_DIR, "phy_mean.npy"), phy_mean)
    np.save(os.path.join(NEW_DIR, "phy_std.npy"), phy_std)
    print("[DONE] balanced prototype gallery saved")
    print(" feats:", NEW_FEATS)
    print(" labels:", NEW_LABELS)
    print(" paths:", NEW_PATHS)
    print(" id2name:", NEW_ID2NAME)

    np.save(NEW_SIZE_PRIOR_MEAN, combined_size_prior_mean)
    np.save(NEW_SIZE_PRIOR_STD, combined_size_prior_std)

    with open(NEW_SIZE_PRIOR_JSON, "w", encoding="utf-8") as f:
        json.dump(combined_size_prior_stats, f, ensure_ascii=False, indent=2)

    print("[OK] saved size prior mean:", NEW_SIZE_PRIOR_MEAN)
    print("[OK] saved size prior std :", NEW_SIZE_PRIOR_STD)
    print("[OK] saved size prior json:", NEW_SIZE_PRIOR_JSON)
    meta = {
        "old_dir": OLD_DIR,
        "novel_root": NOVEL_ROOT,
        "old_gallery_path_file": OLD_PATHS,
        "gallery_path_file": NEW_PATHS,
        "convnext_ckpt": CONVNEXT_CKPT,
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
            "mean": NEW_SIZE_PRIOR_MEAN,
            "std": NEW_SIZE_PRIOR_STD,
            "json": NEW_SIZE_PRIOR_JSON
        },
        "num_classes": len(id2name),
        "num_samples": int(len(all_paths)),
        "feature_dim_fused": int(all_feats.shape[1]),
    }
    with open(NEW_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("[OK] saved meta:", NEW_META)


    vals, cnts = np.unique(all_labels, return_counts=True)
    print(" final label counts:", dict(zip(vals.tolist(), cnts.tolist())))


if __name__ == "__main__":
    main()