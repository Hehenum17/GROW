# -*- coding: utf-8 -*-
"""
闭集端到端检测、分类、可视化与测试集评估：单次推理整合版

一次运行、一次模型加载、一次测试集遍历，同时完成：
1. MMDetection 类无关籽粒检测；
2. 检测框裁剪、白底方形填充、ConvNeXt 闭集分类；
3. 保存可视化图片、逐实例 CSV、逐图片计数 CSV；
4. 读取 Create ML 风格 JSON GT；
5. 输出端到端 mAP@50、检测 AP@50、P/R/F1、分类准确率、
   Initial/Novel accuracy、H-score、计数 MAE/RMSE、FPS。

为了与增量检索代码保持同一评估协议，默认设置为：
- DET_SCORE_THR = 0.80
- DET_MAX_PER_IMG = 500
- DET_PAD_RATIO = 0.05
- DET_MIN_BOX = 10
- IOU_THR = 0.50
- USE_CLS_SCORE_FOR_AP = False
- 检测器使用 CPU
- 分类器设备自动选择 CUDA/CPU
- ConvNeXt 输入：PadToSquare -> Resize(224,224) -> ImageNet Normalize
- 分类 batch size = 128
- CPU/OpenCV 线程设置与增量代码一致
- 类别仅由 initial_class_names 和 novel_class_names 定义，不依赖 cls_train_dir

注意：
当前 AP 是在 DET_SCORE_THR=0.80 后保留的预测上计算，
这是为了与上传的增量代码保持一致，而不是完整低阈值 PR 曲线协议。
"""

import csv
import colorsys
import importlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

try:
    from mmengine.logging.history_buffer import HistoryBuffer
except Exception:
    HistoryBuffer = None


# =============================================================================
# PyTorch / MMDetection 兼容
# =============================================================================

if HistoryBuffer is not None:
    try:
        torch.serialization.add_safe_globals([
            HistoryBuffer,
            np.core.multiarray._reconstruct,
        ])
    except Exception:
        pass

_ORIGINAL_TORCH_LOAD = torch.load


def torch_load_unsafe(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_TORCH_LOAD(*args, **kwargs)


torch.load = torch_load_unsafe

try:
    from mmdet.apis import init_detector, inference_detector
except ImportError as exc:
    raise ImportError(
        "无法导入 MMDetection。请在安装了 mmdet/mmcv/mmengine 的环境中运行。"
    ) from exc


# =============================================================================
# 线程设置：与增量代码一致
# =============================================================================

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

torch.set_num_threads(1)
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)


# =============================================================================
# 配置：主要修改这里
# =============================================================================

CFG = {
    # ---------- 测试集 ----------
    # 为便于与增量方法直接比较，这里默认使用增量代码中的同一测试集。
    "input_dir": (
        r"E:\Keyan\mmde\fenleiceshi\test\crops\alone2\Red_sorghum\high\image"
    ),

    # 可填写：
    # 1. 每张图片一个同名 JSON 的文件夹；
    # 2. 一个包含多张图片记录的总 JSON 文件；
    # 3. 含多个 JSON 文件的目录。
    "label_path": (
        r"E:\Keyan\mmde\fenleiceshi\test\crops\alone2\Red_sorghum\high\label"
    ),

    # 建议不要与增量方法的输出目录相同，防止文件覆盖。
    "output_dir": (
        r"E:\Keyan\mmde\fenleiceshi\test\crops\alone2\Red_sorghum\high\closedset"
    ),

    # ---------- MMDetection 检测器 ----------
    "det_config": (
        r"E:\Keyan\mmde\work_dirs"
        r"\my_cascade_rcnn_r50_fpn_1x_custom"
        r"\my_cascade_rcnn_r50_fpn_1x_custom.py"
    ),
    "det_ckpt": (
        r"E:\Keyan\mmde\work_dirs"
        r"\my_cascade_rcnn_r50_fpn_1x_custom"
        r"\epoch_12.pth"
    ),

    # 与增量代码一致
    "det_score_thr": 0.80,
    "det_max_per_img": 500,
    "det_pad_ratio": 0.05,
    "det_min_box": 10,
    "iou_thr": 0.50,

    # 增量代码中 AP 默认只使用 det_score
    "use_cls_score_for_ap": False,

    # ---------- ConvNeXt 闭集分类器 ----------
    "convnext_repo": (
        r"E:\Keyan\mmde\fenleiceshi"
        r"\ConvNeXt-main\ConvNeXt-main"
    ),
    "cls_ckpt": (
        r"E:\Keyan\mmde\fenleiceshi\runs\convnext_tiny_224_run_Red_sorghum\checkpoint-best.pth"
    ),
    "cls_model_name": "convnext_tiny",
    "cls_input_size": 224,

    # 与增量代码 chunk=128 一致
    "cls_batch_size": 128,

    # 增量代码读取 checkpoint["model"]，因此默认不优先 EMA
    "prefer_ema": False,

    # ---------- 设备 ----------
    # 增量代码：detector=cpu；encoder=cuda if available else cpu
    "det_device": "cpu",

    # "auto" / "cpu" / "cuda:0"
    "cls_device": "auto",

    # 增量代码未使用 AMP
    "use_amp": False,

    # ---------- 裁剪 ----------
    "crop_background_rgb": (255, 255, 255),
    "save_crops": False,

    # ---------- 最终显示置信度 ----------
    # True：final_conf = det_score * cls_conf
    # False：final_conf = cls_conf
    # 仅影响可视化与 CSV 中 final_conf，不改变默认 AP 排序分数。
    "use_joint_conf": True,

    # 闭集分类一般设为 0.0，不输出 Unknown
    "cls_conf_thr": 0.0,

    # ---------- GT ----------
    # 你的 Create ML JSON 中 coordinates.x/y 表示中心坐标
    "json_xy_mode": "center",

    # 默认直接读取 JSON 中的真实 label，不再单独维护类别覆盖名称。
    # 因此更换类别时，只需修改下面两个列表，并保证 JSON label 与列表名称一致。
    "gt_class_override": None,

    # 分类器类别只由这两个列表确定，不再读取 cls_train_dir。
    # 最终 class_id 会按字母顺序自动排序，以匹配 torchvision ImageFolder
    # 在训练阶段默认采用的类别索引顺序。
    "initial_class_names": [
        "Corn",
        "Rice",
        "Soybean",
        "Wheat",
    ],
    "novel_class_names": [
        # "Barley",
        # "Job's_tears",
        # "Lentils",
        # "Oat",
        # "Panda_Bean",
        # "Red_Kidney_Bean",
        # "Peacock_Beans",
        # "Tiger_Bean",
        "Red_sorghum",
        # "Buckwheat",
        # "Bamboo_Bean",
        # "Mushrooms",
        # "Green_soybeans",
    ],

    # ---------- 可视化 ----------
    "save_vis": True,
    "show_instance_conf": True,
    "show_summary_panel": True,

    # ---------- 文件 ----------
    "image_extensions": [
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff",
    ],
}


# =============================================================================
# 路径、图像与类别工具
# =============================================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def check_path(
    path_value: str,
    name: str,
    must_be_dir: Optional[bool] = None,
) -> Path:
    path = Path(path_value)

    if not path.exists():
        raise FileNotFoundError(f"{name} 不存在：{path}")

    if must_be_dir is True and not path.is_dir():
        raise NotADirectoryError(f"{name} 不是文件夹：{path}")

    if must_be_dir is False and not path.is_file():
        raise FileNotFoundError(f"{name} 不是文件：{path}")

    return path


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"无法读取图像：{path}")

    return image


def imwrite_unicode(path: Path, image: np.ndarray) -> None:
    ensure_dir(path.parent)

    suffix = path.suffix.lower()
    if suffix not in {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff",
    }:
        suffix = ".jpg"
        path = path.with_suffix(suffix)

    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"图像编码失败：{path}")

    encoded.tofile(str(path))


def iter_images(
    image_dir: Path,
    extensions: Sequence[str],
) -> List[Path]:
    valid_extensions = {
        str(ext).lower()
        for ext in extensions
    }

    return sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in valid_extensions
    )


def normalize_image_key(value: str) -> str:
    return str(value).replace("\\", "/").lstrip("./")


def image_basename(value: str) -> str:
    return Path(normalize_image_key(value)).name


def normalize_class_token(value: str) -> str:
    return "".join(
        character.lower()
        for character in str(value)
        if character.isalnum()
    )


def get_class_names_from_config() -> List[str]:
    """
    仅根据 CFG["initial_class_names"] 和 CFG["novel_class_names"]
    构建闭集分类器的类别顺序，不再依赖训练集目录。

    torchvision.datasets.ImageFolder 默认按类别文件夹名称排序后分配 class_id，
    因此这里也按不区分大小写的字母顺序排序，保证与训练阶段一致。
    """
    initial_names = [
        str(name).strip()
        for name in CFG.get("initial_class_names", [])
        if str(name).strip()
    ]
    novel_names = [
        str(name).strip()
        for name in CFG.get("novel_class_names", [])
        if str(name).strip()
    ]

    if not initial_names and not novel_names:
        raise RuntimeError(
            "initial_class_names 和 novel_class_names 不能同时为空。"
        )

    all_names = initial_names + novel_names
    normalized_to_original: Dict[str, str] = {}

    for class_name in all_names:
        normalized_name = normalize_class_token(class_name)

        if not normalized_name:
            raise ValueError(f"类别名称无效：{class_name!r}")

        if normalized_name in normalized_to_original:
            previous = normalized_to_original[normalized_name]
            raise ValueError(
                "类别名称重复或仅大小写/符号不同："
                f"{previous!r} 与 {class_name!r}"
            )

        normalized_to_original[normalized_name] = class_name

    class_names = sorted(
        all_names,
        key=lambda name: name.casefold(),
    )

    initial_set = set(initial_names)
    novel_set = set(novel_names)

    overlap = initial_set & novel_set
    if overlap:
        raise ValueError(
            f"initial_class_names 与 novel_class_names 存在重复类别："
            f"{sorted(overlap)}"
        )

    print(f"Detected {len(class_names)} closed-set classes from CFG:")
    for class_id, class_name in enumerate(class_names):
        group = (
            "initial"
            if class_name in initial_set
            else "novel"
        )
        print(f"  {class_id}: {class_name} [{group}]")

    return class_names


def build_class_mapper(class_names: List[str]):
    normalized = {
        normalize_class_token(class_name): class_name
        for class_name in class_names
    }

    def map_class(raw_name: str) -> Optional[str]:
        override = CFG.get("gt_class_override")

        if override not in (None, ""):
            override = str(override)

            if override not in class_names:
                raise ValueError(
                    f"gt_class_override={override} 不在分类器类别中："
                    f"{class_names}"
                )
            return override

        return normalized.get(
            normalize_class_token(raw_name)
        )

    return map_class


# =============================================================================
# 检测器
# =============================================================================

def load_detector_model(
    config_path: Path,
    checkpoint_path: Path,
    device_name: str,
):
    print("[1/3] Loading MMDetection detector...")

    return init_detector(
        str(config_path),
        str(checkpoint_path),
        device=device_name,
    )


def parse_mmdet_result(result) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回：
        bboxes: shape=(N,4)
        scores: shape=(N,)
    """

    # MMDetection 3.x
    if hasattr(result, "pred_instances"):
        pred = result.pred_instances

        if pred is None or len(pred) == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        bboxes = pred.bboxes.detach().cpu().numpy()
        scores = pred.scores.detach().cpu().numpy()

        return (
            np.asarray(bboxes[:, :4], dtype=np.float32),
            np.asarray(scores, dtype=np.float32),
        )

    # MMDetection 2.x：通常是 list[class]，当前检测器为类无关单类
    if isinstance(result, tuple):
        result = result[0]

    if isinstance(result, list):
        arrays = []

        for item in result:
            array = np.asarray(item)

            if array.size == 0:
                continue

            if array.ndim == 1:
                array = array.reshape(1, -1)

            if array.shape[1] >= 5:
                arrays.append(array[:, :5])

        if not arrays:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        merged = np.concatenate(arrays, axis=0)

        return (
            np.asarray(merged[:, :4], dtype=np.float32),
            np.asarray(merged[:, 4], dtype=np.float32),
        )

    if isinstance(result, np.ndarray):
        array = np.asarray(result)

        if array.size == 0:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        return (
            np.asarray(array[:, :4], dtype=np.float32),
            np.asarray(array[:, 4], dtype=np.float32),
        )

    raise TypeError(
        f"无法解析 MMDetection 返回类型：{type(result)}"
    )


def run_detection(
    detector,
    image_bgr: np.ndarray,
) -> List[Dict[str, object]]:
    result = inference_detector(detector, image_bgr)
    bboxes, scores = parse_mmdet_result(result)

    keep = scores >= float(CFG["det_score_thr"])
    bboxes = bboxes[keep]
    scores = scores[keep]

    if len(bboxes) > int(CFG["det_max_per_img"]):
        order = np.argsort(-scores)[
            :int(CFG["det_max_per_img"])
        ]
        bboxes = bboxes[order]
        scores = scores[order]

    order = np.argsort(-scores)

    detections: List[Dict[str, object]] = []
    for index in order:
        detections.append({
            "bbox": [
                float(value)
                for value in bboxes[index, :4]
            ],
            "score": float(scores[index]),
        })

    return detections


# =============================================================================
# ConvNeXt 分类器及与增量代码一致的预处理
# =============================================================================

def pad_to_square(
    image: Image.Image,
    fill: Tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    width, height = image.size
    side = max(width, height)

    pad_left = (side - width) // 2
    pad_top = (side - height) // 2
    pad_right = side - width - pad_left
    pad_bottom = side - height - pad_top

    return ImageOps.expand(
        image,
        border=(
            pad_left,
            pad_top,
            pad_right,
            pad_bottom,
        ),
        fill=fill,
    )


class PadToSquare:
    def __init__(
        self,
        fill: Tuple[int, int, int] = (255, 255, 255),
    ):
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        return pad_to_square(image, self.fill)


def build_convnext_eval_transform(
    input_size: int,
    imagenet_default_mean_and_std: bool = True,
):
    if imagenet_default_mean_and_std:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    else:
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)

    return transforms.Compose([
        PadToSquare(
            fill=tuple(CFG["crop_background_rgb"])
        ),
        transforms.Resize(
            (input_size, input_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=mean,
            std=std,
        ),
    ])


def register_convnext_repo(repo_path: Path) -> None:
    repo_text = str(repo_path)

    if repo_text not in sys.path:
        sys.path.insert(0, repo_text)

    for module_name in (
        "models.convnext",
        "models",
    ):
        try:
            importlib.import_module(module_name)
        except Exception:
            pass


def extract_state_dict(
    checkpoint: object,
    prefer_ema: bool,
) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError(
            "ConvNeXt checkpoint 不是字典格式。"
        )

    if prefer_ema:
        keys = [
            "model_ema",
            "state_dict_ema",
            "ema",
            "model",
            "model_state_dict",
            "state_dict",
        ]
    else:
        keys = [
            "model",
            "model_state_dict",
            "state_dict",
            "model_ema",
            "state_dict_ema",
            "ema",
        ]

    state_dict = None

    for key in keys:
        value = checkpoint.get(key)

        if isinstance(value, dict):
            state_dict = value
            break

    if (
        state_dict is None
        and checkpoint
        and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        )
    ):
        state_dict = checkpoint

    if state_dict is None:
        raise KeyError(
            "checkpoint 中未找到 model/model_ema/"
            "model_state_dict/state_dict。"
        )

    for nested_key in (
        "module",
        "state_dict",
        "model",
    ):
        if (
            nested_key in state_dict
            and isinstance(state_dict[nested_key], dict)
        ):
            nested_state = state_dict[nested_key]

            if any(
                isinstance(value, torch.Tensor)
                for value in nested_state.values()
            ):
                state_dict = nested_state
                break

    cleaned: Dict[str, torch.Tensor] = {}

    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue

        clean_key = key
        changed = True

        while changed:
            changed = False

            for prefix in (
                "module.",
                "_orig_mod.",
                "model.",
            ):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
                    changed = True

        cleaned[clean_key] = value

    return cleaned


def resolve_classifier_device() -> torch.device:
    requested = str(CFG["cls_device"]).lower()

    if requested == "auto":
        return torch.device(
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(requested)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            f"配置 cls_device={requested}，"
            "但当前 PyTorch 无法使用 CUDA。"
        )

    return device


def load_classifier_model(
    repo_path: Path,
    checkpoint_path: Path,
    class_names: List[str],
    device: torch.device,
):
    print("[2/3] Loading ConvNeXt closed-set classifier...")

    register_convnext_repo(repo_path)

    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "缺少 timm，请执行：pip install timm"
        ) from exc

    checkpoint = torch.load(
        str(checkpoint_path),
        map_location="cpu",
    )

    checkpoint_args = (
        checkpoint.get("args")
        if isinstance(checkpoint, dict)
        else None
    )

    model_name = str(CFG["cls_model_name"])
    input_size = int(CFG["cls_input_size"])
    imagenet_default = True

    if checkpoint_args is not None:
        model_name = str(
            getattr(
                checkpoint_args,
                "model",
                model_name,
            )
        )
        input_size = int(
            getattr(
                checkpoint_args,
                "input_size",
                input_size,
            )
        )
        imagenet_default = bool(
            getattr(
                checkpoint_args,
                "imagenet_default_mean_and_std",
                True,
            )
        )

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=len(class_names),
    )

    state_dict = extract_state_dict(
        checkpoint,
        prefer_ema=bool(CFG["prefer_ema"]),
    )

    incompatible = model.load_state_dict(
        state_dict,
        strict=False,
    )

    critical_missing = [
        key
        for key in incompatible.missing_keys
        if "head" in key
        or "classifier" in key
    ]

    if critical_missing:
        raise RuntimeError(
            "分类头未正确加载，通常表示 checkpoint 的类别数 "
            "与 initial_class_names + novel_class_names 不一致："
            f"{critical_missing}"
        )

    if incompatible.missing_keys:
        print(
            "[Warning] Missing classifier keys:",
            incompatible.missing_keys,
        )

    if incompatible.unexpected_keys:
        print(
            "[Warning] Unexpected classifier keys:",
            incompatible.unexpected_keys,
        )

    model.eval().to(device)

    transform = build_convnext_eval_transform(
        input_size=input_size,
        imagenet_default_mean_and_std=imagenet_default,
    )

    return model, transform, input_size


@torch.inference_mode()
def classify_crops(
    classifier: torch.nn.Module,
    transform,
    crops_bgr: List[np.ndarray],
    class_names: List[str],
    device: torch.device,
) -> List[Dict[str, object]]:
    if not crops_bgr:
        return []

    tensors: List[torch.Tensor] = []

    for crop_bgr in crops_bgr:
        crop_rgb = cv2.cvtColor(
            crop_bgr,
            cv2.COLOR_BGR2RGB,
        )
        pil_image = Image.fromarray(crop_rgb)
        tensors.append(transform(pil_image))

    batch_size = int(CFG["cls_batch_size"])
    use_amp = (
        bool(CFG["use_amp"])
        and device.type == "cuda"
    )

    outputs: List[Dict[str, object]] = []

    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(
            tensors[start:start + batch_size],
            dim=0,
        ).to(device, non_blocking=True)

        if use_amp:
            with torch.cuda.amp.autocast(
                dtype=torch.float16
            ):
                logits = classifier(batch)
        else:
            logits = classifier(batch)

        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        if isinstance(logits, dict):
            logits = logits["logits"]

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        confidences, indices = probabilities.max(
            dim=1
        )

        for class_id, confidence in zip(
            indices.cpu().tolist(),
            confidences.cpu().tolist(),
        ):
            outputs.append({
                "class_id": int(class_id),
                "class_name": class_names[
                    int(class_id)
                ],
                "cls_conf": float(confidence),
            })

    return outputs


# =============================================================================
# 裁剪：与增量代码一致
# =============================================================================

def clip_bbox_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> Tuple[int, int, int, int]:
    x1 = max(
        0,
        min(int(round(x1)), image_width - 1),
    )
    y1 = max(
        0,
        min(int(round(y1)), image_height - 1),
    )
    x2 = max(
        0,
        min(int(round(x2)), image_width - 1),
    )
    y2 = max(
        0,
        min(int(round(y2)), image_height - 1),
    )

    if x2 <= x1:
        x2 = min(
            image_width - 1,
            x1 + 1,
        )

    if y2 <= y1:
        y2 = min(
            image_height - 1,
            y1 + 1,
        )

    return x1, y1, x2, y2


def pad_bbox_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    pad_ratio: float,
) -> Tuple[float, float, float, float]:
    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = box_width * pad_ratio
    pad_y = box_height * pad_ratio

    return (
        x1 - pad_x,
        y1 - pad_y,
        x2 + pad_x,
        y2 + pad_y,
    )


def prepare_crops(
    image_bgr: np.ndarray,
    detections: List[Dict[str, object]],
) -> Tuple[
    List[np.ndarray],
    List[Dict[str, object]],
]:
    image_height, image_width = image_bgr.shape[:2]

    crops: List[np.ndarray] = []
    valid_items: List[Dict[str, object]] = []

    for detection in detections:
        raw_x1, raw_y1, raw_x2, raw_y2 = (
            detection["bbox"]
        )

        raw_bbox = clip_bbox_xyxy(
            raw_x1,
            raw_y1,
            raw_x2,
            raw_y2,
            image_width,
            image_height,
        )

        x1, y1, x2, y2 = raw_bbox

        if float(CFG["det_pad_ratio"]) > 0:
            x1, y1, x2, y2 = pad_bbox_xyxy(
                x1,
                y1,
                x2,
                y2,
                float(CFG["det_pad_ratio"]),
            )

        padded_bbox = clip_bbox_xyxy(
            x1,
            y1,
            x2,
            y2,
            image_width,
            image_height,
        )

        x1, y1, x2, y2 = padded_bbox

        if (
            (x2 - x1) < int(CFG["det_min_box"])
            or (y2 - y1) < int(CFG["det_min_box"])
        ):
            continue

        crop = image_bgr[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        crops.append(crop.copy())
        valid_items.append({
            "raw_bbox": list(raw_bbox),
            # 与增量代码一致：评价和可视化使用 pad 后 bbox
            "bbox": list(padded_bbox),
            "det_score": float(
                detection["score"]
            ),
        })

    return crops, valid_items


# =============================================================================
# Create ML JSON GT
# =============================================================================

def collect_json_files(label_path: Path) -> List[Path]:
    if label_path.is_file():
        if label_path.suffix.lower() != ".json":
            raise ValueError(
                f"label_path 文件必须是 JSON：{label_path}"
            )
        return [label_path]

    if label_path.is_dir():
        json_files = sorted(
            label_path.rglob("*.json")
        )

        if not json_files:
            raise RuntimeError(
                f"label_path 中未找到 JSON：{label_path}"
            )

        return json_files

    raise FileNotFoundError(
        f"label_path 不存在：{label_path}"
    )


def load_all_json_records(
    label_path: Path,
) -> Dict[str, List[dict]]:
    """
    支持：
    1. 每图一个 JSON；
    2. 一个 JSON 含多图记录；
    3. 多个 JSON，每个可含一条或多条记录。
    """
    records_by_image: Dict[str, List[dict]] = defaultdict(list)

    json_files = collect_json_files(label_path)

    for json_path in json_files:
        try:
            data = json.loads(
                json_path.read_text(
                    encoding="utf-8-sig"
                )
            )
        except Exception as exc:
            raise ValueError(
                f"无法读取 JSON：{json_path}\n{exc}"
            ) from exc

        if isinstance(data, dict):
            if (
                "image" in data
                and "annotations" in data
            ):
                records = [data]
            else:
                raise ValueError(
                    f"JSON 不符合 Create ML 格式："
                    f"{json_path}"
                )

        elif isinstance(data, list):
            records = data

        else:
            raise ValueError(
                f"JSON 顶层必须是 list 或 dict："
                f"{json_path}"
            )

        for record in records:
            if not isinstance(record, dict):
                continue

            image_value = record.get("image")
            annotations = record.get(
                "annotations",
                [],
            )

            if image_value in (None, ""):
                # 兼容每图一个 JSON 但未写 image 字段的情况
                image_value = json_path.stem

            if not isinstance(annotations, list):
                continue

            records_by_image[
                image_basename(str(image_value))
            ].extend(annotations)

    print(
        f"Loaded GT JSON: files={len(json_files)}, "
        f"images={len(records_by_image)}, "
        f"raw_annotations="
        f"{sum(len(v) for v in records_by_image.values())}"
    )

    return dict(records_by_image)


def annotations_to_gt(
    annotations: List[dict],
    image_width: int,
    image_height: int,
    class_names: List[str],
) -> List[Dict[str, object]]:
    mapper = build_class_mapper(class_names)

    mode = str(
        CFG.get("json_xy_mode", "center")
    ).lower()

    if mode not in {
        "center",
        "top_left",
    }:
        raise ValueError(
            "json_xy_mode 只能为 center 或 top_left。"
        )

    class_to_id = {
        class_name: class_id
        for class_id, class_name
        in enumerate(class_names)
    }

    ground_truth: List[Dict[str, object]] = []

    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue

        raw_label = str(
            annotation.get("label", "")
        ).strip()

        class_name = mapper(raw_label)

        if class_name is None:
            print(
                f"[GT Warning] 跳过未知类别："
                f"{raw_label}"
            )
            continue

        coordinates = annotation.get(
            "coordinates"
        )

        if not isinstance(coordinates, dict):
            continue

        try:
            x = float(coordinates["x"])
            y = float(coordinates["y"])
            width = float(coordinates["width"])
            height = float(coordinates["height"])
        except (
            KeyError,
            TypeError,
            ValueError,
        ):
            continue

        if (
            not all(
                np.isfinite(value)
                for value in (
                    x,
                    y,
                    width,
                    height,
                )
            )
            or width <= 0
            or height <= 0
        ):
            continue

        if mode == "center":
            x1 = x - width / 2.0
            y1 = y - height / 2.0
            x2 = x + width / 2.0
            y2 = y + height / 2.0
        else:
            x1 = x
            y1 = y
            x2 = x + width
            y2 = y + height

        bbox = clip_bbox_xyxy(
            x1,
            y1,
            x2,
            y2,
            image_width,
            image_height,
        )

        ground_truth.append({
            "class_id": class_to_id[class_name],
            "class_name": class_name,
            "bbox": list(bbox),
        })

    return ground_truth


# =============================================================================
# 指标计算
# =============================================================================

def safe_div(numerator: float, denominator: float) -> float:
    return (
        float(numerator) / float(denominator)
        if denominator != 0
        else 0.0
    )


def bbox_iou(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height

    area_a = (
        max(0.0, ax2 - ax1)
        * max(0.0, ay2 - ay1)
    )
    area_b = (
        max(0.0, bx2 - bx1)
        * max(0.0, by2 - by1)
    )

    union = area_a + area_b - intersection

    return (
        intersection / union
        if union > 0
        else 0.0
    )


def compute_ap_from_pr(
    recalls: np.ndarray,
    precisions: np.ndarray,
) -> float:
    if len(recalls) == 0:
        return 0.0

    mrec = np.concatenate(
        ([0.0], recalls, [1.0])
    )
    mpre = np.concatenate(
        ([0.0], precisions, [0.0])
    )

    for index in range(
        len(mpre) - 1,
        0,
        -1,
    ):
        mpre[index - 1] = max(
            mpre[index - 1],
            mpre[index],
        )

    changing = np.where(
        mrec[1:] != mrec[:-1]
    )[0]

    return float(
        np.sum(
            (
                mrec[changing + 1]
                - mrec[changing]
            )
            * mpre[changing + 1]
        )
    )


def compute_class_ap(
    predictions: List[Dict[str, object]],
    gt_dict: Dict[str, List[List[float]]],
    iou_thr: float,
) -> Tuple[
    float,
    np.ndarray,
    np.ndarray,
]:
    num_positive = sum(
        len(boxes)
        for boxes in gt_dict.values()
    )

    if num_positive == 0:
        return (
            0.0,
            np.array([]),
            np.array([]),
        )

    predictions = sorted(
        predictions,
        key=lambda item: float(item["score"]),
        reverse=True,
    )

    gt_used = {
        image_name: [False] * len(boxes)
        for image_name, boxes in gt_dict.items()
    }

    tp = np.zeros(
        len(predictions),
        dtype=np.float32,
    )
    fp = np.zeros(
        len(predictions),
        dtype=np.float32,
    )

    for prediction_index, prediction in enumerate(
        predictions
    ):
        image_name = str(
            prediction["image_name"]
        )
        predicted_bbox = prediction["bbox"]

        gt_boxes = gt_dict.get(
            image_name,
            [],
        )

        if not gt_boxes:
            fp[prediction_index] = 1.0
            continue

        best_iou = 0.0
        best_gt_index = -1

        for gt_index, gt_bbox in enumerate(
            gt_boxes
        ):
            iou = bbox_iou(
                predicted_bbox,
                gt_bbox,
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if (
            best_iou >= iou_thr
            and best_gt_index >= 0
            and not gt_used[
                image_name
            ][best_gt_index]
        ):
            tp[prediction_index] = 1.0
            gt_used[
                image_name
            ][best_gt_index] = True
        else:
            fp[prediction_index] = 1.0

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    recalls = (
        cumulative_tp
        / max(num_positive, 1e-12)
    )
    precisions = (
        cumulative_tp
        / np.maximum(
            cumulative_tp + cumulative_fp,
            1e-12,
        )
    )

    ap = compute_ap_from_pr(
        recalls,
        precisions,
    )

    return ap, recalls, precisions


def compute_map(
    all_predictions_by_class,
    all_gt_by_class,
    class_ids,
    iou_thr: float,
):
    ap_dict = {}
    valid_ap = []

    for class_id in class_ids:
        predictions = all_predictions_by_class.get(
            class_id,
            [],
        )
        gt_dict = all_gt_by_class.get(
            class_id,
            {},
        )

        gt_count = sum(
            len(boxes)
            for boxes in gt_dict.values()
        )

        if gt_count == 0:
            ap_dict[class_id] = None
            continue

        ap, _, _ = compute_class_ap(
            predictions,
            gt_dict,
            iou_thr=iou_thr,
        )

        ap_dict[class_id] = ap
        valid_ap.append(ap)

    map50 = (
        float(np.mean(valid_ap))
        if valid_ap
        else 0.0
    )

    return ap_dict, map50


def greedy_match(
    predictions: List[Dict[str, object]],
    ground_truth: List[Dict[str, object]],
    iou_thr: float,
):
    gt_used = [False] * len(ground_truth)
    matches = []
    unmatched_prediction_indices = []

    order = list(range(len(predictions)))
    order.sort(
        key=lambda index: float(
            predictions[index]["det_score"]
        ),
        reverse=True,
    )

    for prediction_index in order:
        predicted_bbox = predictions[
            prediction_index
        ]["bbox"]

        best_gt_index = -1
        best_iou = 0.0

        for gt_index, gt_item in enumerate(
            ground_truth
        ):
            if gt_used[gt_index]:
                continue

            iou = bbox_iou(
                predicted_bbox,
                gt_item["bbox"],
            )

            if (
                iou >= iou_thr
                and iou > best_iou
            ):
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index >= 0:
            gt_used[best_gt_index] = True

            matches.append((
                prediction_index,
                best_gt_index,
                best_iou,
            ))
        else:
            unmatched_prediction_indices.append(
                prediction_index
            )

    unmatched_gt_indices = [
        index
        for index, used in enumerate(gt_used)
        if not used
    ]

    return (
        matches,
        unmatched_prediction_indices,
        unmatched_gt_indices,
    )


def harmonic_mean(
    first: float,
    second: float,
) -> float:
    return (
        2.0 * first * second
        / (first + second)
        if first + second > 0
        else 0.0
    )


# =============================================================================
# 可视化
# =============================================================================

def get_class_color(class_id: int) -> Tuple[int, int, int]:
    hue = (
        class_id * 0.618033988749895
    ) % 1.0

    saturation_choices = [
        0.60,
        0.72,
        0.85,
    ]
    value_choices = [
        0.95,
        0.82,
        0.70,
    ]

    saturation = saturation_choices[
        class_id % len(saturation_choices)
    ]
    value = value_choices[
        (
            class_id
            // len(saturation_choices)
        )
        % len(value_choices)
    ]

    red, green, blue = colorsys.hsv_to_rgb(
        hue,
        saturation,
        value,
    )

    return (
        int(blue * 255),
        int(green * 255),
        int(red * 255),
    )


def get_vis_style(
    image_height: int,
    image_width: int,
):
    base = max(
        image_height,
        image_width,
    )

    box_thickness = max(
        2,
        int(round(base / 900)),
    )
    font_scale = max(
        0.15,
        base / 4000,
    )
    text_thickness = max(
        1,
        int(round(base / 2200)),
    )
    padding = max(
        1,
        int(round(base / 800)),
    )

    return (
        box_thickness,
        font_scale,
        text_thickness,
        padding,
    )


def draw_label(
    image_bgr: np.ndarray,
    x1: int,
    y1: int,
    text: str,
    color_bgr: Tuple[int, int, int],
    font_scale: float,
    text_thickness: int,
    padding: int,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX

    (
        text_width,
        text_height,
    ), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        text_thickness,
    )

    label_x1 = x1
    label_y2 = max(0, y1 - 2)
    label_y1 = max(
        0,
        label_y2
        - text_height
        - baseline
        - padding * 2,
    )
    label_x2 = (
        label_x1
        + text_width
        + padding * 2
    )

    if (
        label_y2 - label_y1
        < text_height + baseline + padding * 2
        or label_y1 <= 0
    ):
        label_y1 = y1 + 2
        label_y2 = (
            label_y1
            + text_height
            + baseline
            + padding * 2
        )

    cv2.rectangle(
        image_bgr,
        (label_x1, label_y1),
        (label_x2, label_y2),
        color_bgr,
        thickness=-1,
    )

    cv2.putText(
        image_bgr,
        text,
        (
            label_x1 + padding,
            label_y2 - baseline - padding,
        ),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA,
    )


def draw_prediction_box(
    image_bgr: np.ndarray,
    bbox: Sequence[int],
    label_text: str,
    color_bgr: Tuple[int, int, int],
) -> None:
    image_height, image_width = image_bgr.shape[:2]

    (
        box_thickness,
        font_scale,
        text_thickness,
        padding,
    ) = get_vis_style(
        image_height,
        image_width,
    )

    x1, y1, x2, y2 = map(
        int,
        bbox,
    )

    cv2.rectangle(
        image_bgr,
        (x1, y1),
        (x2, y2),
        color_bgr,
        box_thickness,
        cv2.LINE_AA,
    )

    cv2.rectangle(
        image_bgr,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        max(1, box_thickness // 2),
        cv2.LINE_AA,
    )

    draw_label(
        image_bgr=image_bgr,
        x1=x1,
        y1=y1,
        text=label_text,
        color_bgr=color_bgr,
        font_scale=font_scale,
        text_thickness=text_thickness,
        padding=padding,
    )


def draw_summary_panel(
    image_bgr: np.ndarray,
    counts: Counter,
    class_names: List[str],
) -> None:
    visible_items = [
        (
            class_name,
            counts.get(class_name, 0),
        )
        for class_name in class_names
        if counts.get(class_name, 0) > 0
    ]

    if counts.get("Unknown", 0) > 0:
        visible_items.append((
            "Unknown",
            counts["Unknown"],
        ))

    if not visible_items:
        return

    panel_width = 270
    line_height = 26
    panel_height = (
        28
        + line_height
        * (len(visible_items) + 1)
    )

    overlay = image_bgr.copy()

    cv2.rectangle(
        overlay,
        (8, 8),
        (
            8 + panel_width,
            8 + panel_height,
        ),
        (255, 255, 255),
        thickness=-1,
    )

    cv2.addWeighted(
        overlay,
        0.86,
        image_bgr,
        0.14,
        0,
        image_bgr,
    )

    cv2.rectangle(
        image_bgr,
        (8, 8),
        (
            8 + panel_width,
            8 + panel_height,
        ),
        (40, 40, 40),
        thickness=1,
    )

    cv2.putText(
        image_bgr,
        f"Total: {sum(counts.values())}",
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    for row_index, (
        class_name,
        count,
    ) in enumerate(
        visible_items,
        start=1,
    ):
        y = 34 + row_index * line_height

        if class_name == "Unknown":
            color = (120, 120, 120)
        else:
            color = get_class_color(
                class_names.index(class_name)
            )

        cv2.circle(
            image_bgr,
            (22, y - 5),
            6,
            color,
            thickness=-1,
        )

        cv2.putText(
            image_bgr,
            f"{class_name}: {count}",
            (36, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )


# =============================================================================
# CSV / JSON
# =============================================================================

def save_rows_csv(
    output_path: Path,
    rows: List[Dict[str, object]],
) -> None:
    ensure_dir(output_path.parent)

    if not rows:
        output_path.write_text(
            "",
            encoding="utf-8-sig",
        )
        return

    fieldnames: List[str] = []
    field_set = set()

    for row in rows:
        for key in row.keys():
            if key not in field_set:
                field_set.add(key)
                fieldnames.append(key)

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def save_dict_csv(
    output_path: Path,
    row: Dict[str, object],
) -> None:
    save_rows_csv(
        output_path,
        [row],
    )


def format_percent(value) -> str:
    try:
        value = float(value)
    except (
        TypeError,
        ValueError,
    ):
        return "N/A"

    return (
        f"{value * 100:.2f}%"
        if np.isfinite(value)
        else "N/A"
    )


# =============================================================================
# 主程序：一次循环同时完成推理、可视化和指标累积
# =============================================================================

def main() -> None:
    input_dir = check_path(
        CFG["input_dir"],
        "input_dir",
        must_be_dir=True,
    )
    label_path = check_path(
        CFG["label_path"],
        "label_path",
    )
    output_dir = Path(
        CFG["output_dir"]
    )
    evaluation_dir = (
        output_dir
        / "evaluation_metrics"
    )

    ensure_dir(output_dir)
    ensure_dir(evaluation_dir)

    det_config = check_path(
        CFG["det_config"],
        "det_config",
        must_be_dir=False,
    )
    det_ckpt = check_path(
        CFG["det_ckpt"],
        "det_ckpt",
        must_be_dir=False,
    )
    convnext_repo = check_path(
        CFG["convnext_repo"],
        "convnext_repo",
        must_be_dir=True,
    )
    cls_ckpt = check_path(
        CFG["cls_ckpt"],
        "cls_ckpt",
        must_be_dir=False,
    )

    class_names = get_class_names_from_config()
    class_ids = list(
        range(len(class_names))
    )

    class_to_id = {
        class_name: class_id
        for class_id, class_name
        in enumerate(class_names)
    }

    det_device_name = str(
        CFG["det_device"]
    )
    cls_device = resolve_classifier_device()

    detector = load_detector_model(
        det_config,
        det_ckpt,
        det_device_name,
    )

    (
        classifier,
        classifier_transform,
        effective_input_size,
    ) = load_classifier_model(
        convnext_repo,
        cls_ckpt,
        class_names,
        cls_device,
    )

    gt_records = load_all_json_records(
        label_path
    )

    image_paths = iter_images(
        input_dir,
        CFG["image_extensions"],
    )

    if not image_paths:
        raise RuntimeError(
            f"输入目录中没有图片：{input_dir}"
        )

    print("[3/3] Single-pass inference and evaluation")
    print(
        f"[OK] detector device={det_device_name}, "
        f"classifier device={cls_device}"
    )
    print(
        f"[OK] det_score_thr={CFG['det_score_thr']}, "
        f"max_per_img={CFG['det_max_per_img']}, "
        f"pad_ratio={CFG['det_pad_ratio']}, "
        f"min_box={CFG['det_min_box']}, "
        f"iou_thr={CFG['iou_thr']}"
    )
    print(
        f"[OK] classifier input={effective_input_size}, "
        f"batch={CFG['cls_batch_size']}, "
        f"use_cls_score_for_ap="
        f"{CFG['use_cls_score_for_ap']}"
    )
    print(
        "[OK] class source=initial_class_names + novel_class_names; "
        f"class_to_idx={{{', '.join(f'{name}: {idx}' for idx, name in enumerate(class_names))}}}"
    )

    # ---------- 输出行 ----------
    instance_rows: List[Dict[str, object]] = []
    image_summary_rows: List[Dict[str, object]] = []
    timing_rows: List[Dict[str, object]] = []

    # ---------- 总计 ----------
    total_images = 0
    total_gt = 0
    total_predictions = 0

    total_run_start = time.perf_counter()
    total_inference_seconds = 0.0

    # ---------- 类无关检测 ----------
    det_tp = 0
    det_fp = 0
    det_fn = 0

    # ---------- 分类 ----------
    cls_tp = {
        class_id: 0
        for class_id in class_ids
    }
    cls_fp = {
        class_id: 0
        for class_id in class_ids
    }
    cls_fn = {
        class_id: 0
        for class_id in class_ids
    }

    confusion = {
        gt_class_id: {
            pred_class_id: 0
            for pred_class_id in class_ids
        }
        for gt_class_id in class_ids
    }

    gt_count_per_class = {
        class_id: 0
        for class_id in class_ids
    }
    pred_count_per_class = {
        class_id: 0
        for class_id in class_ids
    }

    abs_error_per_class_sum = {
        class_id: 0.0
        for class_id in class_ids
    }
    squared_error_per_class_sum = {
        class_id: 0.0
        for class_id in class_ids
    }

    total_abs_error = 0.0
    total_squared_error = 0.0

    # ---------- AP ----------
    all_predictions_by_class = {
        class_id: []
        for class_id in class_ids
    }
    all_gt_by_class = {
        class_id: {}
        for class_id in class_ids
    }

    all_detection_predictions = []
    all_detection_gt = {}

    # ---------- Initial / Novel ----------
    matched_pairs_all: List[
        Dict[str, str]
    ] = []

    successfully_processed = 0

    for image_index, image_path in enumerate(
        image_paths,
        start=1,
    ):
        print(
            f"[{image_index}/{len(image_paths)}] "
            f"{image_path.name}",
            flush=True,
        )

        image_total_start = time.perf_counter()

        try:
            image_bgr = imread_unicode(
                image_path
            )
        except Exception as exc:
            print(
                f"  [Error] read failed: {exc}"
            )
            continue

        image_height, image_width = (
            image_bgr.shape[:2]
        )

        annotations = gt_records.get(
            image_path.name,
            [],
        )

        ground_truth = annotations_to_gt(
            annotations,
            image_width,
            image_height,
            class_names,
        )

        # ---------- 检测 ----------
        detection_start = time.perf_counter()

        detections = run_detection(
            detector,
            image_bgr,
        )

        detection_seconds = (
            time.perf_counter()
            - detection_start
        )

        crops_bgr, valid_items = (
            prepare_crops(
                image_bgr,
                detections,
            )
        )

        # ---------- 分类 ----------
        classification_start = time.perf_counter()

        classifier_outputs = classify_crops(
            classifier,
            classifier_transform,
            crops_bgr,
            class_names,
            cls_device,
        )

        classification_seconds = (
            time.perf_counter()
            - classification_start
        )

        inference_seconds = (
            detection_seconds
            + classification_seconds
        )
        total_inference_seconds += (
            inference_seconds
        )

        predictions: List[
            Dict[str, object]
        ] = []

        for instance_id, (
            item,
            cls_output,
        ) in enumerate(
            zip(
                valid_items,
                classifier_outputs,
            ),
            start=1,
        ):
            det_score = float(
                item["det_score"]
            )
            cls_conf = float(
                cls_output["cls_conf"]
            )

            final_conf = (
                det_score * cls_conf
                if bool(
                    CFG["use_joint_conf"]
                )
                else cls_conf
            )

            pred_class = str(
                cls_output["class_name"]
            )
            pred_class_id = int(
                cls_output["class_id"]
            )

            if (
                cls_conf
                < float(CFG["cls_conf_thr"])
            ):
                pred_class = "Unknown"

            if bool(
                CFG["use_cls_score_for_ap"]
            ):
                score_for_ap = (
                    det_score
                    * max(cls_conf, 0.0)
                )
            else:
                score_for_ap = det_score

            prediction = {
                "image_key": (
                    image_path
                    .relative_to(input_dir)
                    .as_posix()
                ),
                "image_name": image_path.name,
                "instance_id": instance_id,
                "bbox": list(item["bbox"]),
                "raw_bbox": list(
                    item["raw_bbox"]
                ),
                "det_score": det_score,
                "class_id": pred_class_id,
                "pred_class": pred_class,
                "cls_conf": cls_conf,
                "final_conf": final_conf,
                "score_for_ap": score_for_ap,
            }

            predictions.append(prediction)

        print(
            f"  boxes={len(detections)}, "
            f"valid={len(predictions)}, "
            f"gt={len(ground_truth)}, "
            f"inference={inference_seconds:.3f}s"
        )

        total_images += 1
        successfully_processed += 1
        total_gt += len(ground_truth)
        total_predictions += len(predictions)

        # ---------- GT AP 累积 ----------
        for class_id in class_ids:
            all_gt_by_class[
                class_id
            ].setdefault(
                image_path.name,
                [],
            )

        for gt_item in ground_truth:
            class_id = int(
                gt_item["class_id"]
            )
            gt_count_per_class[
                class_id
            ] += 1

            all_gt_by_class[
                class_id
            ][image_path.name].append(
                gt_item["bbox"]
            )

        all_detection_gt.setdefault(
            image_path.name,
            [],
        )

        for gt_item in ground_truth:
            all_detection_gt[
                image_path.name
            ].append(
                gt_item["bbox"]
            )

        # ---------- Prediction AP 累积 ----------
        for prediction in predictions:
            class_id = int(
                prediction["class_id"]
            )

            pred_count_per_class[
                class_id
            ] += 1

            all_predictions_by_class[
                class_id
            ].append({
                "image_name": image_path.name,
                "score": float(
                    prediction["score_for_ap"]
                ),
                "bbox": prediction["bbox"],
            })

            all_detection_predictions.append({
                "image_name": image_path.name,
                "score": float(
                    prediction["det_score"]
                ),
                "bbox": prediction["bbox"],
            })

        # ---------- 类无关贪婪匹配 ----------
        (
            matches,
            unmatched_prediction_indices,
            unmatched_gt_indices,
        ) = greedy_match(
            predictions,
            ground_truth,
            iou_thr=float(CFG["iou_thr"]),
        )

        det_tp += len(matches)
        det_fp += len(
            unmatched_prediction_indices
        )
        det_fn += len(
            unmatched_gt_indices
        )

        # ---------- 分类混淆 ----------
        for (
            prediction_index,
            gt_index,
            match_iou,
        ) in matches:
            prediction = predictions[
                prediction_index
            ]
            gt_item = ground_truth[
                gt_index
            ]

            pred_class_id = int(
                prediction["class_id"]
            )
            gt_class_id = int(
                gt_item["class_id"]
            )

            if (
                gt_class_id in confusion
                and pred_class_id
                in confusion[gt_class_id]
            ):
                confusion[
                    gt_class_id
                ][pred_class_id] += 1

            if pred_class_id == gt_class_id:
                cls_tp[gt_class_id] += 1
            else:
                cls_fp[pred_class_id] += 1
                cls_fn[gt_class_id] += 1

            matched_pairs_all.append({
                "gt_class": gt_item[
                    "class_name"
                ],
                "pred_class": prediction[
                    "pred_class"
                ],
            })

        for prediction_index in (
            unmatched_prediction_indices
        ):
            pred_class_id = int(
                predictions[
                    prediction_index
                ]["class_id"]
            )
            cls_fp[pred_class_id] += 1

        for gt_index in unmatched_gt_indices:
            gt_class_id = int(
                ground_truth[
                    gt_index
                ]["class_id"]
            )
            cls_fn[gt_class_id] += 1

        # ---------- 计数 ----------
        gt_count_image = {
            class_id: 0
            for class_id in class_ids
        }
        pred_count_image = {
            class_id: 0
            for class_id in class_ids
        }

        for gt_item in ground_truth:
            gt_count_image[
                int(gt_item["class_id"])
            ] += 1

        for prediction in predictions:
            pred_count_image[
                int(prediction["class_id"])
            ] += 1

        total_error = (
            len(predictions)
            - len(ground_truth)
        )
        total_abs_error += abs(
            total_error
        )
        total_squared_error += (
            total_error ** 2
        )

        for class_id in class_ids:
            class_error = (
                pred_count_image[class_id]
                - gt_count_image[class_id]
            )

            abs_error_per_class_sum[
                class_id
            ] += abs(class_error)

            squared_error_per_class_sum[
                class_id
            ] += class_error ** 2

        # ---------- 实例 CSV ----------
        for prediction in predictions:
            x1, y1, x2, y2 = (
                prediction["bbox"]
            )
            rx1, ry1, rx2, ry2 = (
                prediction["raw_bbox"]
            )

            instance_rows.append({
                "image_path": str(image_path),
                "image_name": image_path.name,
                "instance_id": prediction[
                    "instance_id"
                ],
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "raw_x1": rx1,
                "raw_y1": ry1,
                "raw_x2": rx2,
                "raw_y2": ry2,
                "det_score": prediction[
                    "det_score"
                ],
                "class_id": prediction[
                    "class_id"
                ],
                "pred_class": prediction[
                    "pred_class"
                ],
                "cls_conf": prediction[
                    "cls_conf"
                ],
                "final_conf": prediction[
                    "final_conf"
                ],
                "score_for_ap": prediction[
                    "score_for_ap"
                ],
            })

        # ---------- 每图汇总 ----------
        counts = Counter(
            str(item["pred_class"])
            for item in predictions
        )

        image_summary = {
            "image_path": str(image_path),
            "image_name": image_path.name,
            "num_gt": len(ground_truth),
            "num_detections": len(
                predictions
            ),
            "det_tp": len(matches),
            "det_fp": len(
                unmatched_prediction_indices
            ),
            "det_fn": len(
                unmatched_gt_indices
            ),
            "detection_seconds": (
                detection_seconds
            ),
            "classification_seconds": (
                classification_seconds
            ),
            "inference_seconds": (
                inference_seconds
            ),
            "total_seconds": (
                time.perf_counter()
                - image_total_start
            ),
        }

        for class_name in class_names:
            image_summary[
                f"count_{class_name}"
            ] = counts.get(
                class_name,
                0,
            )
            image_summary[
                f"gt_count_{class_name}"
            ] = gt_count_image[
                class_to_id[class_name]
            ]

        image_summary_rows.append(
            image_summary
        )

        timing_rows.append({
            "image_key": (
                image_path
                .relative_to(input_dir)
                .as_posix()
            ),
            "num_predictions": len(
                predictions
            ),
            "detection_seconds": (
                detection_seconds
            ),
            "classification_seconds": (
                classification_seconds
            ),
            "total_seconds": (
                inference_seconds
            ),
        })

        # ---------- 单粒 crop ----------
        if bool(CFG["save_crops"]):
            crop_dir = (
                output_dir
                / "_crops"
                / image_path.stem
            )
            ensure_dir(crop_dir)

            for crop_index, (
                crop_bgr,
                prediction,
            ) in enumerate(
                zip(
                    crops_bgr,
                    predictions,
                ),
                start=1,
            ):
                crop_name = (
                    f"{crop_index:04d}_"
                    f"{prediction['pred_class']}_"
                    f"{prediction['final_conf']:.4f}"
                    f".jpg"
                )
                imwrite_unicode(
                    crop_dir / crop_name,
                    crop_bgr,
                )

        # ---------- 可视化 ----------
        if bool(CFG["save_vis"]):
            visualization = image_bgr.copy()

            for prediction in predictions:
                class_id = int(
                    prediction["class_id"]
                )
                color = get_class_color(
                    class_id
                )

                if bool(
                    CFG["show_instance_conf"]
                ):
                    label_text = (
                        f"{prediction['pred_class']} "
                        f"{prediction['final_conf']:.3f}"
                    )
                else:
                    label_text = str(
                        prediction["pred_class"]
                    )

                draw_prediction_box(
                    image_bgr=visualization,
                    bbox=prediction["bbox"],
                    label_text=label_text,
                    color_bgr=color,
                )

            if bool(
                CFG["show_summary_panel"]
            ):
                draw_summary_panel(
                    visualization,
                    counts,
                    class_names,
                )

            relative_path = (
                image_path
                .relative_to(input_dir)
            )

            imwrite_unicode(
                output_dir / relative_path,
                visualization,
            )

    # =========================================================================
    # 汇总指标
    # =========================================================================

    if total_images == 0:
        raise RuntimeError(
            "没有成功处理任何测试图片。"
        )

    total_run_seconds = (
        time.perf_counter()
        - total_run_start
    )

    # ---------- 检测 P/R/F1 ----------
    det_precision = safe_div(
        det_tp,
        det_tp + det_fp,
    )
    det_recall = safe_div(
        det_tp,
        det_tp + det_fn,
    )
    det_f1 = harmonic_mean(
        det_precision,
        det_recall,
    )

    # ---------- 分类 Micro ----------
    micro_tp = sum(cls_tp.values())
    micro_fp = sum(cls_fp.values())
    micro_fn = sum(cls_fn.values())

    micro_precision = safe_div(
        micro_tp,
        micro_tp + micro_fp,
    )
    micro_recall = safe_div(
        micro_tp,
        micro_tp + micro_fn,
    )
    micro_f1 = harmonic_mean(
        micro_precision,
        micro_recall,
    )

    # ---------- 分类 Per-class / Macro ----------
    per_class_rows: List[
        Dict[str, object]
    ] = []

    macro_precision_all_values = []
    macro_recall_all_values = []
    macro_f1_all_values = []

    macro_precision_present_values = []
    macro_recall_present_values = []
    macro_f1_present_values = []

    macro_precision_active_values = []
    macro_recall_active_values = []
    macro_f1_active_values = []

    for class_id in class_ids:
        tp = cls_tp[class_id]
        fp = cls_fp[class_id]
        fn = cls_fn[class_id]

        precision = safe_div(
            tp,
            tp + fp,
        )
        recall = safe_div(
            tp,
            tp + fn,
        )
        f1 = harmonic_mean(
            precision,
            recall,
        )

        gt_support = gt_count_per_class[
            class_id
        ]
        pred_support = pred_count_per_class[
            class_id
        ]

        macro_precision_all_values.append(
            precision
        )
        macro_recall_all_values.append(
            recall
        )
        macro_f1_all_values.append(
            f1
        )

        if gt_support > 0:
            macro_precision_present_values.append(
                precision
            )
            macro_recall_present_values.append(
                recall
            )
            macro_f1_present_values.append(
                f1
            )

        if (
            gt_support > 0
            or pred_support > 0
        ):
            macro_precision_active_values.append(
                precision
            )
            macro_recall_active_values.append(
                recall
            )
            macro_f1_active_values.append(
                f1
            )

        class_count_mae = safe_div(
            abs_error_per_class_sum[
                class_id
            ],
            total_images,
        )
        class_count_rmse = math.sqrt(
            safe_div(
                squared_error_per_class_sum[
                    class_id
                ],
                total_images,
            )
        )

        per_class_rows.append({
            "class_id": class_id,
            "class_name": class_names[
                class_id
            ],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "gt_count": gt_support,
            "pred_count_at_threshold": (
                pred_support
            ),
            "count_mae": (
                class_count_mae
            ),
            "count_rmse": (
                class_count_rmse
            ),
        })

    def mean_or_zero(values):
        return (
            float(np.mean(values))
            if values
            else 0.0
        )

    macro_precision_all = mean_or_zero(
        macro_precision_all_values
    )
    macro_recall_all = mean_or_zero(
        macro_recall_all_values
    )
    macro_f1_all = mean_or_zero(
        macro_f1_all_values
    )

    macro_precision_present = mean_or_zero(
        macro_precision_present_values
    )
    macro_recall_present = mean_or_zero(
        macro_recall_present_values
    )
    macro_f1_present = mean_or_zero(
        macro_f1_present_values
    )

    macro_precision_active = mean_or_zero(
        macro_precision_active_values
    )
    macro_recall_active = mean_or_zero(
        macro_recall_active_values
    )
    macro_f1_active = mean_or_zero(
        macro_f1_active_values
    )

    # 输出中的 Macro-F1 保持原评估代码语义：仅平均 GT 中存在的类别
    macro_f1 = macro_f1_present

    # ---------- AP / mAP@50 ----------
    ap_dict, map50 = compute_map(
        all_predictions_by_class,
        all_gt_by_class,
        class_ids,
        iou_thr=float(CFG["iou_thr"]),
    )

    for row in per_class_rows:
        row["ap50"] = ap_dict.get(
            int(row["class_id"])
        )

    det_ap_dict, det_map50 = compute_map(
        {0: all_detection_predictions},
        {0: all_detection_gt},
        [0],
        iou_thr=float(CFG["iou_thr"]),
    )

    det_ap50 = (
        det_ap_dict[0]
        if det_ap_dict[0] is not None
        else 0.0
    )

    # ---------- 匹配分类准确率 ----------
    matched_classification_accuracy = (
        safe_div(
            sum(
                pair["gt_class"]
                == pair["pred_class"]
                for pair in matched_pairs_all
            ),
            len(matched_pairs_all),
        )
        if matched_pairs_all
        else 0.0
    )

    initial_class_names = set(
        CFG["initial_class_names"]
    )
    novel_class_names = set(
        CFG["novel_class_names"]
    )

    initial_pairs = [
        pair
        for pair in matched_pairs_all
        if pair["gt_class"]
        in initial_class_names
    ]
    novel_pairs = [
        pair
        for pair in matched_pairs_all
        if pair["gt_class"]
        in novel_class_names
    ]

    initial_class_accuracy = (
        safe_div(
            sum(
                pair["gt_class"]
                == pair["pred_class"]
                for pair in initial_pairs
            ),
            len(initial_pairs),
        )
        if initial_pairs
        else math.nan
    )

    novel_class_accuracy = (
        safe_div(
            sum(
                pair["gt_class"]
                == pair["pred_class"]
                for pair in novel_pairs
            ),
            len(novel_pairs),
        )
        if novel_pairs
        else math.nan
    )

    h_score = (
        harmonic_mean(
            initial_class_accuracy,
            novel_class_accuracy,
        )
        if (
            np.isfinite(
                initial_class_accuracy
            )
            and np.isfinite(
                novel_class_accuracy
            )
        )
        else math.nan
    )

    # ---------- 计数 ----------
    total_count_mae = safe_div(
        total_abs_error,
        total_images,
    )
    total_count_rmse = math.sqrt(
        safe_div(
            total_squared_error,
            total_images,
        )
    )

    classwise_count_mae = float(
        np.mean([
            row["count_mae"]
            for row in per_class_rows
        ])
    )
    classwise_count_rmse = float(
        np.mean([
            row["count_rmse"]
            for row in per_class_rows
        ])
    )

    # ---------- 速度 ----------
    mean_seconds_per_image = safe_div(
        total_inference_seconds,
        total_images,
    )
    fps = safe_div(
        total_images,
        total_inference_seconds,
    )

    metrics = {
        "iou_threshold": float(
            CFG["iou_thr"]
        ),
        "det_score_threshold": float(
            CFG["det_score_thr"]
        ),
        "det_pad_ratio": float(
            CFG["det_pad_ratio"]
        ),
        "det_min_box": int(
            CFG["det_min_box"]
        ),
        "max_dets": int(
            CFG["det_max_per_img"]
        ),
        "use_cls_score_for_ap": bool(
            CFG["use_cls_score_for_ap"]
        ),
        "num_images": total_images,
        "num_ground_truth_instances": (
            total_gt
        ),
        "num_predictions_all": (
            total_predictions
        ),
        "num_predictions_at_threshold": (
            total_predictions
        ),
        "map50": map50,
        "micro_precision": (
            micro_precision
        ),
        "micro_recall": (
            micro_recall
        ),
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "macro_precision_all": (
            macro_precision_all
        ),
        "macro_recall_all": (
            macro_recall_all
        ),
        "macro_f1_all": macro_f1_all,
        "macro_precision_present": (
            macro_precision_present
        ),
        "macro_recall_present": (
            macro_recall_present
        ),
        "macro_f1_present": (
            macro_f1_present
        ),
        "macro_precision_active": (
            macro_precision_active
        ),
        "macro_recall_active": (
            macro_recall_active
        ),
        "macro_f1_active": (
            macro_f1_active
        ),
        "localization_ap50": det_ap50,
        "localization_map50": det_map50,
        "localization_precision": (
            det_precision
        ),
        "localization_recall": (
            det_recall
        ),
        "localization_f1": det_f1,
        "matched_classification_accuracy": (
            matched_classification_accuracy
        ),
        "initial_class_accuracy": (
            initial_class_accuracy
        ),
        "novel_class_accuracy": (
            novel_class_accuracy
        ),
        "h_score": h_score,
        "total_count_mae": (
            total_count_mae
        ),
        "total_count_rmse": (
            total_count_rmse
        ),
        "classwise_count_mae": (
            classwise_count_mae
        ),
        "classwise_count_rmse": (
            classwise_count_rmse
        ),
        "total_inference_seconds": (
            total_inference_seconds
        ),
        "total_run_seconds": (
            total_run_seconds
        ),
        "mean_seconds_per_image": (
            mean_seconds_per_image
        ),
        "fps": fps,
    }

    # ---------- Confusion rows ----------
    confusion_rows = []

    for gt_class_id in class_ids:
        row = {
            "gt_class_id": gt_class_id,
            "gt_class_name": class_names[
                gt_class_id
            ],
        }

        for pred_class_id in class_ids:
            row[
                f"pred_{class_names[pred_class_id]}"
            ] = confusion[
                gt_class_id
            ][pred_class_id]

        confusion_rows.append(row)

    # =========================================================================
    # 保存所有原输出
    # =========================================================================

    closed_set_instances_csv = (
        output_dir
        / "closed_set_instances.csv"
    )
    closed_set_summary_csv = (
        output_dir
        / "closed_set_image_summary.csv"
    )
    closed_set_run_info_json = (
        output_dir
        / "closed_set_run_info.json"
    )

    end2end_predictions_csv = (
        evaluation_dir
        / "end2end_predictions.csv"
    )
    end2end_metrics_json = (
        evaluation_dir
        / "end2end_metrics.json"
    )
    end2end_metrics_csv = (
        evaluation_dir
        / "end2end_metrics.csv"
    )
    end2end_per_class_csv = (
        evaluation_dir
        / "end2end_per_class_metrics.csv"
    )
    end2end_timing_csv = (
        evaluation_dir
        / "end2end_image_timing.csv"
    )
    confusion_csv = (
        evaluation_dir
        / "end2end_confusion_matrix.csv"
    )

    save_rows_csv(
        closed_set_instances_csv,
        instance_rows,
    )
    save_rows_csv(
        closed_set_summary_csv,
        image_summary_rows,
    )

    run_info = {
        "input_dir": str(input_dir),
        "label_path": str(label_path),
        "output_dir": str(output_dir),
        "num_input_images": len(
            image_paths
        ),
        "num_processed_images": (
            successfully_processed
        ),
        "num_total_instances": (
            total_predictions
        ),
        "total_seconds": (
            total_run_seconds
        ),
        "mean_seconds_per_image": (
            mean_seconds_per_image
        ),
        "class_names": class_names,
        "class_to_idx": {
            class_name: class_id
            for class_id, class_name in enumerate(class_names)
        },
        "overall_counts": dict(
            Counter(
                row["pred_class"]
                for row in instance_rows
            )
        ),
        "config": CFG,
    }

    closed_set_run_info_json.write_text(
        json.dumps(
            run_info,
            ensure_ascii=False,
            indent=4,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    # 与原评估脚本字段形式一致
    end2end_prediction_rows = []

    for row in instance_rows:
        end2end_prediction_rows.append({
            "image_key": normalize_image_key(
                str(
                    Path(row["image_path"])
                    .relative_to(input_dir)
                )
            ),
            "image_name": row["image_name"],
            "instance_id": row[
                "instance_id"
            ],
            "x1": row["x1"],
            "y1": row["y1"],
            "x2": row["x2"],
            "y2": row["y2"],
            "det_score": row[
                "det_score"
            ],
            "class_id": row[
                "class_id"
            ],
            "pred_class": row[
                "pred_class"
            ],
            "cls_conf": row[
                "cls_conf"
            ],
            "final_conf": row[
                "final_conf"
            ],
        })

    save_rows_csv(
        end2end_predictions_csv,
        end2end_prediction_rows,
    )
    save_dict_csv(
        end2end_metrics_csv,
        metrics,
    )
    save_rows_csv(
        end2end_per_class_csv,
        per_class_rows,
    )
    save_rows_csv(
        end2end_timing_csv,
        timing_rows,
    )
    save_rows_csv(
        confusion_csv,
        confusion_rows,
    )

    end2end_metrics_json.write_text(
        json.dumps(
            metrics,
            ensure_ascii=False,
            indent=4,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # 控制台输出：保持原整合脚本内容
    # =========================================================================

    print("\n" + "=" * 78)
    print("END-TO-END CLOSED-SET TEST METRICS")
    print("=" * 78)
    print(
        f"End-to-end mAP@50          : "
        f"{format_percent(metrics['map50'])}"
    )
    print(
        f"Micro Precision            : "
        f"{format_percent(metrics['micro_precision'])}"
    )
    print(
        f"Micro Recall               : "
        f"{format_percent(metrics['micro_recall'])}"
    )
    print(
        f"Micro-F1                   : "
        f"{format_percent(metrics['micro_f1'])}"
    )
    print(
        f"Macro-F1                   : "
        f"{format_percent(metrics['macro_f1'])}"
    )
    print(
        f"Localization AP@50         : "
        f"{format_percent(metrics['localization_ap50'])}"
    )
    print(
        f"Localization Precision     : "
        f"{format_percent(metrics['localization_precision'])}"
    )
    print(
        f"Localization Recall        : "
        f"{format_percent(metrics['localization_recall'])}"
    )
    print(
        f"Localization F1            : "
        f"{format_percent(metrics['localization_f1'])}"
    )
    print(
        f"Matched classification Acc.: "
        f"{format_percent(metrics['matched_classification_accuracy'])}"
    )
    print(
        f"Initial-class accuracy     : "
        f"{format_percent(metrics['initial_class_accuracy'])}"
    )
    print(
        f"Novel-class accuracy       : "
        f"{format_percent(metrics['novel_class_accuracy'])}"
    )
    print(
        f"H-score                    : "
        f"{format_percent(metrics['h_score'])}"
    )
    print(
        f"Total-count MAE / RMSE     : "
        f"{metrics['total_count_mae']:.4f} / "
        f"{metrics['total_count_rmse']:.4f}"
    )
    print(
        f"Class-count MAE / RMSE     : "
        f"{metrics['classwise_count_mae']:.4f} / "
        f"{metrics['classwise_count_rmse']:.4f}"
    )
    print(
        f"Mean time per image        : "
        f"{metrics['mean_seconds_per_image']:.4f} s"
    )
    print(
        f"FPS                        : "
        f"{metrics['fps']:.4f}"
    )
    print("=" * 78)

    print("\nPer-class metrics:")

    for row in per_class_rows:
        if int(row["gt_count"]) == 0:
            continue

        print(
            f"  {row['class_name']}: "
            f"GT={row['gt_count']}, "
            f"AP50={format_percent(row['ap50'])}, "
            f"P={format_percent(row['precision'])}, "
            f"R={format_percent(row['recall'])}, "
            f"F1={format_percent(row['f1'])}"
        )

    print("\nOutputs:")
    print(
        f"  Visualizations : {output_dir}"
    )
    print(
        f"  Instance CSV   : "
        f"{closed_set_instances_csv}"
    )
    print(
        f"  Summary CSV    : "
        f"{closed_set_summary_csv}"
    )
    print(
        f"  Predictions CSV: "
        f"{end2end_predictions_csv}"
    )
    print(
        f"  Metrics JSON   : "
        f"{end2end_metrics_json}"
    )
    print(
        f"  Metrics CSV    : "
        f"{end2end_metrics_csv}"
    )
    print(
        f"  Per-class CSV  : "
        f"{end2end_per_class_csv}"
    )
    print(
        f"  Timing CSV     : "
        f"{end2end_timing_csv}"
    )
    print(
        f"  Confusion CSV  : "
        f"{confusion_csv}"
    )

    present_class_count = sum(
        int(row["gt_count"]) > 0
        for row in per_class_rows
    )

    if present_class_count == 1:
        print(
            "\n说明：当前 GT 只有一个类别，"
            "因此 mAP@50 等于该类别 AP@50；"
            "Initial-class accuracy 和 H-score "
            "可能为 N/A。"
        )

    print(
        "\n协议说明：本脚本只运行一次；"
        f"所有指标均基于 det_score >= "
        f"{CFG['det_score_thr']:.2f} 的同一批预测。"
    )


if __name__ == "__main__":
    main()
