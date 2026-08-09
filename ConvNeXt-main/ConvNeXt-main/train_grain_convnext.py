# -*- coding: utf-8 -*-
"""
Joint Retraining：ConvNeXt 训练 + 独立测试集评估 + 资源开销统计

基于原启动脚本扩展，直接运行本文件即可完成：
1. 调用仓库中的 main.py 训练 ConvNeXt；
2. 自动查找训练输出目录中的 checkpoint；
3. 在独立 test/ ImageFolder 数据集上计算：
   - Initial-class accuracy
   - Novel-class accuracy
   - H-score
   - Macro-F1
   - Micro-F1
   - Classification mAP
4. 统计：
   - Training time
   - Peak GPU memory
   - Checkpoint size
5. 可选：若提供整图检测 GT/PRED CSV，计算真正的 detection mAP@50。

重要：
- 单粒分类数据只能计算 Classification mAP，不能天然得到整图检测 mAP@50。
- 论文中的 mAP@50 应由“固定检测器 + ConvNeXt 分类结果 + GT框”计算。
"""

import csv
import importlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =============================================================================
# 你主要修改这里
# =============================================================================

MODEL = "convnext_tiny"
INPUT_SIZE = 224

# 4个初始类别 + 1个新增类别
NB_CLASSES = 5

EPOCHS = 30
BATCH_SIZE = 64
LR = 5e-4
WEIGHT_DECAY = 0.05
DROP_PATH = 0.1
WARMUP_EPOCHS = 3
NUM_WORKERS = 4
SEED = 42

TRAIN_DIR = r"E:\Keyan\mmde\fenleiceshi\dataset\train"
VAL_DIR = r"E:\Keyan\mmde\fenleiceshi\dataset\val"
TEST_DIR = r"E:\Keyan\mmde\fenleiceshi\dataset\test"

RUN_DIR = r"E:\Keyan\mmde\fenleiceshi\runs\convnext_tiny_224_run_Red_sorghum"
LOG_DIR = r"E:\Keyan\mmde\fenleiceshi\runs\convnext_tiny_224\logs_run_Red_sorghum"

# 推荐改成本地权重，避免网络问题
FINETUNE = "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth"
# FINETUNE = r"F:\mmde\fenleiceshi\weights\convnext_tiny_1k_224_ema.pth"

# 文件夹名称必须与 train/val/test 下的类别文件夹名称完全一致
INITIAL_CLASS_NAMES = [
    "Corn",
    "Rice",
    "Soybean",
    "Wheat",
]

NOVEL_CLASS_NAMES = [
    "Red_sorghum",
]

# 是否优先加载 checkpoint 中的 EMA 参数
USE_EMA_FOR_EVAL = True

# 是否先训练；仅评估已有 checkpoint 时改成 False
RUN_TRAINING = True

# 手动指定 checkpoint；留空则自动在 RUN_DIR 中查找
CHECKPOINT_PATH = ""

# -------------------- 可选：真正的整图 detection mAP@50 --------------------
# 若留空，脚本会正常运行，但 detection mAP@50 显示为 N/A。
#
# GT CSV 必须含列：
# image_id,class_name,x1,y1,x2,y2
#
# Prediction CSV 必须含列：
# image_id,class_name,score,x1,y1,x2,y2
#
# 预测 CSV 应由：
# 固定 Cascade R-CNN 检测框 + 本脚本训练的 ConvNeXt 分类结果
# 共同生成。
DETECTION_GT_CSV = ""
DETECTION_PRED_CSV = ""

# =============================================================================


def set_random_seed(seed: int) -> None:
    """设置评估阶段随机种子。训练阶段的 seed 同时传递给 main.py。"""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_paths(repo_root: Path) -> None:
    required = {
        "main.py": repo_root / "main.py",
        "TRAIN_DIR": Path(TRAIN_DIR),
        "VAL_DIR": Path(VAL_DIR),
        "TEST_DIR": Path(TEST_DIR),
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "以下路径不存在，请先修改脚本顶部配置：\n" + "\n".join(missing)
        )


def build_train_command() -> List[str]:
    return [
        sys.executable,
        "main.py",
        "--model",
        MODEL,
        "--input_size",
        str(INPUT_SIZE),
        "--drop_path",
        str(DROP_PATH),
        "--epochs",
        str(EPOCHS),
        "--batch_size",
        str(BATCH_SIZE),
        "--lr",
        str(LR),
        "--weight_decay",
        str(WEIGHT_DECAY),
        "--warmup_epochs",
        str(WARMUP_EPOCHS),
        "--mixup",
        "0",
        "--cutmix",
        "0",
        "--model_ema",
        "true",
        "--model_ema_eval",
        "true",
        "--data_set",
        "image_folder",
        "--nb_classes",
        str(NB_CLASSES),
        "--data_path",
        TRAIN_DIR,
        "--eval_data_path",
        VAL_DIR,
        "--output_dir",
        RUN_DIR,
        "--log_dir",
        LOG_DIR,
        "--finetune",
        FINETUNE,
        "--use_amp",
        "true",
        "--opt",
        "adamw",
        "--seed",
        str(SEED),
        "--num_workers",
        str(NUM_WORKERS),
    ]


def query_gpu_memory_for_pid(pid: int) -> Optional[float]:
    """
    使用 nvidia-smi 查询指定进程显存，单位 MB。
    nvidia-smi 不可用或无权限时返回 None。
    """
    command = [
        "nvidia-smi",
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            creationflags=(
                subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            ),
        )
    except (FileNotFoundError, OSError):
        return None

    if result.returncode != 0:
        return None

    total_mb = 0.0
    found = False

    for line in result.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) != 2:
            continue

        try:
            row_pid = int(parts[0])
            used_mb = float(parts[1])
        except ValueError:
            continue

        if row_pid == pid:
            total_mb += used_mb
            found = True

    return total_mb if found else 0.0


def monitor_peak_gpu_memory(
    pid: int,
    stop_event: threading.Event,
    result_holder: Dict[str, Optional[float]],
    interval_seconds: float = 0.5,
) -> None:
    peak_mb: Optional[float] = None

    while not stop_event.is_set():
        current_mb = query_gpu_memory_for_pid(pid)

        if current_mb is not None:
            if peak_mb is None or current_mb > peak_mb:
                peak_mb = current_mb

        stop_event.wait(interval_seconds)

    # 结束前再采样一次
    current_mb = query_gpu_memory_for_pid(pid)
    if current_mb is not None:
        if peak_mb is None or current_mb > peak_mb:
            peak_mb = current_mb

    result_holder["peak_gpu_memory_mb"] = peak_mb


def run_training() -> Tuple[float, Optional[float]]:
    """
    运行训练子进程。

    Returns:
        training_time_seconds:
            从 main.py 启动到退出的总运行时间。
        peak_gpu_memory_mb:
            通过 nvidia-smi 轮询得到的训练进程峰值显存。
    """
    command = build_train_command()
    print("\nRunning command:\n")
    print(" ".join(f'"{item}"' if " " in item else item for item in command))
    print()

    start_time = time.perf_counter()

    process = subprocess.Popen(command)

    stop_event = threading.Event()
    gpu_result: Dict[str, Optional[float]] = {"peak_gpu_memory_mb": None}

    monitor_thread = threading.Thread(
        target=monitor_peak_gpu_memory,
        args=(process.pid, stop_event, gpu_result),
        daemon=True,
    )
    monitor_thread.start()

    return_code = process.wait()

    stop_event.set()
    monitor_thread.join(timeout=3.0)

    training_time_seconds = time.perf_counter() - start_time

    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)

    return training_time_seconds, gpu_result["peak_gpu_memory_mb"]


def checkpoint_epoch(path: Path) -> int:
    match = re.search(r"checkpoint[-_](\d+)", path.stem)
    return int(match.group(1)) if match else -1


def find_checkpoint(run_dir: Path) -> Path:
    if CHECKPOINT_PATH:
        checkpoint = Path(CHECKPOINT_PATH)
        if not checkpoint.exists():
            raise FileNotFoundError(f"指定 checkpoint 不存在：{checkpoint}")
        return checkpoint

    preferred_names = [
        "checkpoint-best-ema.pth",
        "checkpoint_best_ema.pth",
        "checkpoint-best.pth",
        "checkpoint_best.pth",
        "best.pth",
        "best.pt",
    ]

    for name in preferred_names:
        candidate = run_dir / name
        if candidate.exists():
            return candidate

    candidates = list(run_dir.glob("*.pth")) + list(run_dir.glob("*.pt"))
    if not candidates:
        candidates = list(run_dir.rglob("*.pth")) + list(run_dir.rglob("*.pt"))

    if not candidates:
        raise FileNotFoundError(
            f"在 {run_dir} 中没有找到 .pth 或 .pt checkpoint。"
        )

    # 优先选择 epoch 最大的 checkpoint；无法解析 epoch 时选修改时间最新的
    candidates.sort(
        key=lambda path: (checkpoint_epoch(path), path.stat().st_mtime),
        reverse=True,
    )
    return candidates[0]


def register_local_convnext_models() -> None:
    """
    官方 ConvNeXt 仓库通常通过导入本地 models 包向 timm 注册模型。
    导入失败不立即中止，后续仍尝试直接用 timm 创建。
    """
    for module_name in ("models.convnext", "models"):
        try:
            importlib.import_module(module_name)
        except Exception:
            pass


def extract_state_dict(checkpoint: object, prefer_ema: bool) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint 不是字典，无法提取模型参数。")

    preferred_keys = (
        ["model_ema", "state_dict_ema", "ema", "model", "state_dict"]
        if prefer_ema
        else ["model", "state_dict", "model_ema", "state_dict_ema", "ema"]
    )

    state = None

    for key in preferred_keys:
        value = checkpoint.get(key)
        if isinstance(value, dict):
            state = value
            break

    # checkpoint 本身就是 state_dict
    if state is None and checkpoint:
        if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            state = checkpoint

    if state is None:
        raise KeyError(
            "无法从 checkpoint 中找到 model/model_ema/state_dict 参数。"
            f"现有键：{list(checkpoint.keys())}"
        )

    # 某些 EMA 保存格式还会再嵌套一层
    for nested_key in ("module", "state_dict", "model"):
        if (
            nested_key in state
            and isinstance(state[nested_key], dict)
        ):
            nested = state[nested_key]
            if any(isinstance(value, torch.Tensor) for value in nested.values()):
                state = nested
                break

    cleaned: Dict[str, torch.Tensor] = {}

    prefixes = (
        "module.",
        "_orig_mod.",
        "model.",
    )

    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue

        clean_key = key
        changed = True

        while changed:
            changed = False
            for prefix in prefixes:
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
                    changed = True

        cleaned[clean_key] = value

    return cleaned


def build_model_and_load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> torch.nn.Module:
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "缺少 timm，请在当前环境执行：pip install timm"
        ) from exc

    register_local_convnext_models()

    model = timm.create_model(
        MODEL,
        pretrained=False,
        num_classes=NB_CLASSES,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = extract_state_dict(
        checkpoint,
        prefer_ema=USE_EMA_FOR_EVAL,
    )

    incompatible = model.load_state_dict(state_dict, strict=False)

    if incompatible.missing_keys:
        print("\n[Warning] Missing keys:")
        for key in incompatible.missing_keys:
            print("  ", key)

    if incompatible.unexpected_keys:
        print("\n[Warning] Unexpected keys:")
        for key in incompatible.unexpected_keys:
            print("  ", key)

    # 分类头缺失通常表示 checkpoint 与当前类别数不匹配，直接中止
    critical_missing = [
        key
        for key in incompatible.missing_keys
        if "head" in key or "classifier" in key
    ]
    if critical_missing:
        raise RuntimeError(
            "checkpoint 的分类头与当前 NB_CLASSES 不匹配："
            + ", ".join(critical_missing)
        )

    model.to(device)
    model.eval()
    return model


def build_eval_transform() -> transforms.Compose:
    resize_size = int(round(INPUT_SIZE / 0.875))

    return transforms.Compose(
        [
            transforms.Resize(
                resize_size,
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def build_test_loader() -> Tuple[datasets.ImageFolder, DataLoader]:
    transform = build_eval_transform()

    train_index_dataset = datasets.ImageFolder(TRAIN_DIR)
    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=transform,
    )

    if train_index_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError(
            "train 与 test 的类别文件夹或类别顺序不一致。\n"
            f"train: {train_index_dataset.class_to_idx}\n"
            f"test:  {test_dataset.class_to_idx}"
        )

    if len(test_dataset.classes) != NB_CLASSES:
        raise ValueError(
            f"TEST_DIR 中发现 {len(test_dataset.classes)} 个类别，"
            f"但 NB_CLASSES={NB_CLASSES}。\n"
            f"类别为：{test_dataset.classes}"
        )

    loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return test_dataset, loader


@torch.inference_mode()
def evaluate_classifier(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    class_to_idx: Dict[str, int],
) -> Dict[str, object]:
    y_true_parts: List[np.ndarray] = []
    y_pred_parts: List[np.ndarray] = []
    y_prob_parts: List[np.ndarray] = []

    use_amp = device.type == "cuda"

    for images, targets in data_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            outputs = model(images)

        if isinstance(outputs, (list, tuple)):
            outputs = outputs[0]

        if isinstance(outputs, dict):
            if "logits" not in outputs:
                raise KeyError(
                    f"模型输出为 dict，但不含 logits。现有键：{outputs.keys()}"
                )
            outputs = outputs["logits"]

        if outputs.ndim != 2 or outputs.shape[1] != NB_CLASSES:
            raise RuntimeError(
                f"模型输出形状异常：{tuple(outputs.shape)}，"
                f"预期为 [batch, {NB_CLASSES}]。"
            )

        probabilities = torch.softmax(outputs, dim=1)
        predictions = probabilities.argmax(dim=1)

        y_true_parts.append(targets.cpu().numpy())
        y_pred_parts.append(predictions.cpu().numpy())
        y_prob_parts.append(probabilities.float().cpu().numpy())

    if not y_true_parts:
        raise RuntimeError("测试集为空。")

    y_true = np.concatenate(y_true_parts)
    y_pred = np.concatenate(y_pred_parts)
    y_prob = np.concatenate(y_prob_parts, axis=0)

    missing_initial = [
        name for name in INITIAL_CLASS_NAMES if name not in class_to_idx
    ]
    missing_novel = [
        name for name in NOVEL_CLASS_NAMES if name not in class_to_idx
    ]

    if missing_initial or missing_novel:
        raise ValueError(
            f"类别名与文件夹不一致。"
            f"缺失初始类：{missing_initial}；缺失新类：{missing_novel}；"
            f"实际映射：{class_to_idx}"
        )

    initial_ids = [class_to_idx[name] for name in INITIAL_CLASS_NAMES]
    novel_ids = [class_to_idx[name] for name in NOVEL_CLASS_NAMES]

    initial_mask = np.isin(y_true, initial_ids)
    novel_mask = np.isin(y_true, novel_ids)

    if not initial_mask.any():
        raise ValueError("测试集中没有初始类别样本。")

    if not novel_mask.any():
        raise ValueError("测试集中没有新增类别样本。")

    initial_accuracy = accuracy_score(
        y_true[initial_mask],
        y_pred[initial_mask],
    )
    novel_accuracy = accuracy_score(
        y_true[novel_mask],
        y_pred[novel_mask],
    )

    denominator = initial_accuracy + novel_accuracy
    h_score = (
        2.0 * initial_accuracy * novel_accuracy / denominator
        if denominator > 0
        else 0.0
    )

    labels = list(range(NB_CLASSES))

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    micro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="micro",
        zero_division=0,
    )

    # 单粒分类的一对其余 AP；它不是整图检测 mAP@50
    per_class_ap: Dict[str, Optional[float]] = {}

    for class_name, class_id in class_to_idx.items():
        binary_true = (y_true == class_id).astype(np.int32)

        # AP 需要同时存在正样本与负样本
        if binary_true.sum() == 0 or binary_true.sum() == len(binary_true):
            per_class_ap[class_name] = None
            continue

        per_class_ap[class_name] = float(
            average_precision_score(
                binary_true,
                y_prob[:, class_id],
            )
        )

    valid_ap = [
        value
        for value in per_class_ap.values()
        if value is not None
    ]
    classification_map = (
        float(np.mean(valid_ap))
        if valid_ap
        else float("nan")
    )

    return {
        "initial_class_accuracy": float(initial_accuracy),
        "novel_class_accuracy": float(novel_accuracy),
        "h_score": float(h_score),
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "classification_map": classification_map,
        "per_class_ap": per_class_ap,
        "num_test_samples": int(len(y_true)),
        "class_to_idx": class_to_idx,
    }


def box_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """连续插值的 Pascal VOC AP。"""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])

    changing_points = np.where(mrec[1:] != mrec[:-1])[0]
    return float(
        np.sum(
            (mrec[changing_points + 1] - mrec[changing_points])
            * mpre[changing_points + 1]
        )
    )


def read_detection_csv(
    path: Path,
    is_prediction: bool,
) -> List[Dict[str, object]]:
    required = {
        "image_id",
        "class_name",
        "x1",
        "y1",
        "x2",
        "y2",
    }
    if is_prediction:
        required.add("score")

    rows: List[Dict[str, object]] = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError(f"CSV没有表头：{path}")

        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} 缺少列：{sorted(missing)}")

        for row in reader:
            item: Dict[str, object] = {
                "image_id": str(row["image_id"]),
                "class_name": str(row["class_name"]),
                "bbox": [
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row["x2"]),
                    float(row["y2"]),
                ],
            }
            if is_prediction:
                item["score"] = float(row["score"])
            rows.append(item)

    return rows


def compute_detection_map50(
    gt_csv: Path,
    pred_csv: Path,
    class_names: Iterable[str],
    iou_threshold: float = 0.5,
) -> Tuple[float, Dict[str, Optional[float]]]:
    """
    根据整图 GT/PRED CSV 计算 detection mAP@50。
    """
    ground_truth = read_detection_csv(gt_csv, is_prediction=False)
    predictions = read_detection_csv(pred_csv, is_prediction=True)

    gt_by_class_image: Dict[
        str,
        Dict[str, List[Dict[str, object]]],
    ] = defaultdict(lambda: defaultdict(list))

    for gt in ground_truth:
        class_name = str(gt["class_name"])
        image_id = str(gt["image_id"])
        gt_by_class_image[class_name][image_id].append(
            {
                "bbox": gt["bbox"],
                "matched": False,
            }
        )

    pred_by_class: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for pred in predictions:
        pred_by_class[str(pred["class_name"])].append(pred)

    per_class_ap: Dict[str, Optional[float]] = {}

    for class_name in class_names:
        class_gt = gt_by_class_image.get(class_name, {})
        total_gt = sum(len(items) for items in class_gt.values())

        if total_gt == 0:
            per_class_ap[class_name] = None
            continue

        class_predictions = sorted(
            pred_by_class.get(class_name, []),
            key=lambda item: float(item["score"]),
            reverse=True,
        )

        true_positive = np.zeros(len(class_predictions), dtype=np.float64)
        false_positive = np.zeros(len(class_predictions), dtype=np.float64)

        # 每个类别开始前重置 matched
        for image_items in class_gt.values():
            for item in image_items:
                item["matched"] = False

        for index, prediction in enumerate(class_predictions):
            image_id = str(prediction["image_id"])
            candidates = class_gt.get(image_id, [])

            best_iou = 0.0
            best_gt_index = -1

            for gt_index, gt_item in enumerate(candidates):
                iou = box_iou_xyxy(
                    prediction["bbox"],
                    gt_item["bbox"],
                )
                if iou > best_iou:
                    best_iou = iou
                    best_gt_index = gt_index

            if (
                best_gt_index >= 0
                and best_iou >= iou_threshold
                and not bool(candidates[best_gt_index]["matched"])
            ):
                true_positive[index] = 1.0
                candidates[best_gt_index]["matched"] = True
            else:
                false_positive[index] = 1.0

        cumulative_tp = np.cumsum(true_positive)
        cumulative_fp = np.cumsum(false_positive)

        recalls = cumulative_tp / max(float(total_gt), np.finfo(float).eps)
        precisions = cumulative_tp / np.maximum(
            cumulative_tp + cumulative_fp,
            np.finfo(float).eps,
        )

        per_class_ap[class_name] = voc_ap(recalls, precisions)

    valid_ap = [
        value
        for value in per_class_ap.values()
        if value is not None
    ]

    map50 = float(np.mean(valid_ap)) if valid_ap else float("nan")
    return map50, per_class_ap


def save_metrics(
    metrics: Dict[str, object],
    output_dir: Path,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "joint_retraining_metrics.json"
    csv_path = output_dir / "joint_retraining_metrics.csv"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    flat_metrics = {
        key: value
        for key, value in metrics.items()
        if not isinstance(value, dict)
    }

    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(flat_metrics.keys()),
        )
        writer.writeheader()
        writer.writerow(flat_metrics)

    return json_path, csv_path


def percent(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    if not np.isfinite(value):
        return "N/A"
    return f"{value * 100.0:.2f}%"


def number(value: Optional[float], unit: str = "") -> str:
    if value is None:
        return "N/A"
    if not np.isfinite(value):
        return "N/A"
    return f"{value:.2f}{unit}"


def main() -> None:
    set_random_seed(SEED)

    repo_root = Path(__file__).resolve().parent
    os.chdir(repo_root)

    validate_paths(repo_root)

    run_dir = Path(RUN_DIR)
    log_dir = Path(LOG_DIR)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    training_time_seconds: Optional[float] = None
    peak_gpu_memory_mb: Optional[float] = None

    if RUN_TRAINING:
        training_time_seconds, peak_gpu_memory_mb = run_training()
    else:
        print("RUN_TRAINING=False：跳过训练，仅评估已有 checkpoint。")

    checkpoint_path = find_checkpoint(run_dir)
    checkpoint_size_mb = checkpoint_path.stat().st_size / (1024.0 ** 2)

    print(f"\nUsing checkpoint: {checkpoint_path}")
    print(f"Checkpoint size: {checkpoint_size_mb:.2f} MB")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}")

    test_dataset, test_loader = build_test_loader()

    print("\nClass mapping:")
    for class_name, class_id in test_dataset.class_to_idx.items():
        print(f"  {class_id}: {class_name}")

    model = build_model_and_load_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    classification_metrics = evaluate_classifier(
        model=model,
        data_loader=test_loader,
        device=device,
        class_to_idx=test_dataset.class_to_idx,
    )

    detection_map50: Optional[float] = None
    detection_per_class_ap50: Dict[str, Optional[float]] = {}

    if DETECTION_GT_CSV and DETECTION_PRED_CSV:
        gt_path = Path(DETECTION_GT_CSV)
        pred_path = Path(DETECTION_PRED_CSV)

        if not gt_path.exists():
            raise FileNotFoundError(f"DETECTION_GT_CSV不存在：{gt_path}")
        if not pred_path.exists():
            raise FileNotFoundError(f"DETECTION_PRED_CSV不存在：{pred_path}")

        detection_map50, detection_per_class_ap50 = compute_detection_map50(
            gt_csv=gt_path,
            pred_csv=pred_path,
            class_names=test_dataset.classes,
            iou_threshold=0.5,
        )

    metrics: Dict[str, object] = {
        "method": "Joint Retraining with ConvNeXt Softmax",
        "model": MODEL,
        "seed": SEED,
        "num_initial_classes": len(INITIAL_CLASS_NAMES),
        "num_novel_classes": len(NOVEL_CLASS_NAMES),
        "num_total_classes": NB_CLASSES,
        "num_test_samples": classification_metrics["num_test_samples"],
        "initial_class_accuracy": classification_metrics[
            "initial_class_accuracy"
        ],
        "novel_class_accuracy": classification_metrics[
            "novel_class_accuracy"
        ],
        "h_score": classification_metrics["h_score"],
        "macro_f1": classification_metrics["macro_f1"],
        "micro_f1": classification_metrics["micro_f1"],
        "classification_map": classification_metrics[
            "classification_map"
        ],
        # 真正的整图检测 mAP@50。未提供两个CSV时为 None。
        "detection_map50": detection_map50,
        "training_time_seconds": training_time_seconds,
        "training_time_minutes": (
            training_time_seconds / 60.0
            if training_time_seconds is not None
            else None
        ),
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "checkpoint_size_mb": checkpoint_size_mb,
        "checkpoint_path": str(checkpoint_path),
        "class_to_idx": classification_metrics["class_to_idx"],
        "classification_per_class_ap": classification_metrics[
            "per_class_ap"
        ],
        "detection_per_class_ap50": detection_per_class_ap50,
    }

    json_path, csv_path = save_metrics(metrics, run_dir)

    print("\n" + "=" * 76)
    print("JOINT RETRAINING RESULTS")
    print("=" * 76)
    print(
        f"Initial-class accuracy : "
        f"{percent(metrics['initial_class_accuracy'])}"
    )
    print(
        f"Novel-class accuracy   : "
        f"{percent(metrics['novel_class_accuracy'])}"
    )
    print(
        f"H-score                : "
        f"{percent(metrics['h_score'])}"
    )
    print(
        f"Macro-F1               : "
        f"{percent(metrics['macro_f1'])}"
    )
    print(
        f"Micro-F1               : "
        f"{percent(metrics['micro_f1'])}"
    )
    print(
        f"Classification mAP     : "
        f"{percent(metrics['classification_map'])}"
    )
    print(
        f"Detection mAP@50       : "
        f"{percent(metrics['detection_map50'])}"
    )
    print(
        f"Training time          : "
        f"{number(metrics['training_time_minutes'], ' min')}"
    )
    print(
        f"Peak GPU memory        : "
        f"{number(metrics['peak_gpu_memory_mb'], ' MB')}"
    )
    print(
        f"Checkpoint size        : "
        f"{number(metrics['checkpoint_size_mb'], ' MB')}"
    )
    print("=" * 76)

    if detection_map50 is None:
        print(
            "\n说明：当前未提供 DETECTION_GT_CSV 和 DETECTION_PRED_CSV，"
            "因此 Detection mAP@50 为 N/A。"
        )
        print(
            "单粒 ImageFolder 测试可直接得到 Classification mAP，"
            "但不能替代论文中的整图检测 mAP@50。"
        )

    print(f"\nMetrics JSON: {json_path}")
    print(f"Metrics CSV : {csv_path}")


if __name__ == "__main__":
    main()
