# -*- coding: utf-8 -*-
"""
将 Red_sorghum 图片随机且互不重复地划分为：
- train: 150 张
- val:    40 张
- test:   10 张

特点：
1. 三个子集之间绝不重复；
2. 使用固定随机种子，可复现；
3. 自动检查源图片数量是否足够；
4. 默认要求目标目录为空，防止混入旧图片；
5. 输出 split_manifest.csv，记录每张图片的来源与去向。
"""

import csv
import random
import shutil
from pathlib import Path
from typing import Dict, List


# =============================================================================
# 配置
# =============================================================================

SOURCE_DIR = Path(
    r"E:\Keyan\mmde\fenleiceshi\novel_prototypes1\White\Green_soybeans"
)

DESTINATIONS: Dict[str, Path] = {
    "train": Path(
        r"E:\Keyan\mmde\fenleiceshi\dataset\train\Green_soybeans"
    ),
    "val": Path(
        r"E:\Keyan\mmde\fenleiceshi\dataset\val\Green_soybeans"
    ),
    "test": Path(
        r"E:\Keyan\mmde\fenleiceshi\dataset\test\Green_soybeans"
    ),
}

SPLIT_COUNTS = {
    "train": 150,
    "val": 40,
    "test": 10,
}

# 固定随机种子，保证每次划分结果一致
RANDOM_SEED = 42

# False：如果目标目录已有图片，直接报错，避免混入旧数据
# True：运行前删除目标目录中已有的图片文件
CLEAR_EXISTING_IMAGES = False

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# =============================================================================
# 工具函数
# =============================================================================

def collect_images(root: Path) -> List[Path]:
    """递归收集图片，并按绝对路径去重。"""
    if not root.exists():
        raise FileNotFoundError(f"源目录不存在：{root}")

    if not root.is_dir():
        raise NotADirectoryError(f"源路径不是文件夹：{root}")

    unique_images = {}

    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            resolved = path.resolve()
            unique_images[str(resolved).lower()] = path

    images = sorted(unique_images.values())

    if not images:
        raise RuntimeError(f"源目录中没有找到图片：{root}")

    return images


def prepare_destination(destination: Path) -> None:
    """创建目标目录，并检查或清理已有图片。"""
    destination.mkdir(parents=True, exist_ok=True)

    existing_images = [
        path
        for path in destination.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not existing_images:
        return

    if not CLEAR_EXISTING_IMAGES:
        raise RuntimeError(
            f"目标目录中已经存在 {len(existing_images)} 张图片：\n"
            f"{destination}\n"
            "为保证 train/val/test 数量准确且互不重复，请先清空该目录，"
            "或将 CLEAR_EXISTING_IMAGES 改为 True。"
        )

    for path in existing_images:
        path.unlink()

    print(
        f"[清理] {destination}："
        f"已删除 {len(existing_images)} 张已有图片"
    )


def get_unique_destination_path(
    destination_dir: Path,
    source_path: Path,
) -> Path:
    """
    防止源目录中不同子文件夹出现同名图片。
    若目标文件名冲突，则自动追加 __1、__2 等后缀。
    """
    candidate = destination_dir / source_path.name

    if not candidate.exists():
        return candidate

    stem = source_path.stem
    suffix = source_path.suffix

    index = 1
    while True:
        candidate = destination_dir / f"{stem}__{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def verify_no_overlap(splits: Dict[str, List[Path]]) -> None:
    """检查三个子集之间不存在同一源文件。"""
    split_names = list(splits.keys())

    for i, first_name in enumerate(split_names):
        first_set = {
            str(path.resolve()).lower()
            for path in splits[first_name]
        }

        for second_name in split_names[i + 1:]:
            second_set = {
                str(path.resolve()).lower()
                for path in splits[second_name]
            }

            overlap = first_set & second_set

            if overlap:
                raise RuntimeError(
                    f"{first_name} 与 {second_name} 存在 "
                    f"{len(overlap)} 张重复图片。"
                )


# =============================================================================
# 主程序
# =============================================================================

def main() -> None:
    total_required = sum(SPLIT_COUNTS.values())
    source_images = collect_images(SOURCE_DIR)

    print("=" * 72)
    print(f"源目录：{SOURCE_DIR}")
    print(f"源图片总数：{len(source_images)}")
    print(f"需要图片总数：{total_required}")
    print("=" * 72)

    if len(source_images) < total_required:
        raise RuntimeError(
            f"源图片数量不足：当前有 {len(source_images)} 张，"
            f"但至少需要 {total_required} 张。"
        )

    # 固定种子随机打乱
    rng = random.Random(RANDOM_SEED)
    shuffled_images = source_images.copy()
    rng.shuffle(shuffled_images)

    # 只取前 200 张；剩余图片不复制
    selected_images = shuffled_images[:total_required]

    train_end = SPLIT_COUNTS["train"]
    val_end = train_end + SPLIT_COUNTS["val"]

    splits: Dict[str, List[Path]] = {
        "train": selected_images[:train_end],
        "val": selected_images[train_end:val_end],
        "test": selected_images[val_end:total_required],
    }

    # 数量检查
    for split_name, expected_count in SPLIT_COUNTS.items():
        actual_count = len(splits[split_name])

        if actual_count != expected_count:
            raise RuntimeError(
                f"{split_name} 数量异常："
                f"期望 {expected_count}，实际 {actual_count}"
            )

    # 重复检查
    verify_no_overlap(splits)

    # 准备目标目录
    for destination in DESTINATIONS.values():
        prepare_destination(destination)

    manifest_rows = []

    # 复制图片
    for split_name in ("train", "val", "test"):
        destination_dir = DESTINATIONS[split_name]

        print(
            f"\n[{split_name}] "
            f"开始复制 {len(splits[split_name])} 张图片到："
        )
        print(destination_dir)

        for index, source_path in enumerate(
            splits[split_name],
            start=1,
        ):
            destination_path = get_unique_destination_path(
                destination_dir,
                source_path,
            )

            shutil.copy2(
                source_path,
                destination_path,
            )

            manifest_rows.append({
                "split": split_name,
                "index": index,
                "source_path": str(source_path),
                "destination_path": str(destination_path),
                "source_filename": source_path.name,
                "destination_filename": destination_path.name,
            })

        print(
            f"[{split_name}] 完成："
            f"{len(splits[split_name])} 张"
        )

    # 输出划分清单
    manifest_path = SOURCE_DIR / "split_manifest.csv"

    with manifest_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "index",
                "source_path",
                "destination_path",
                "source_filename",
                "destination_filename",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    # 最终验证
    copied_counts = {}

    for split_name, destination_dir in DESTINATIONS.items():
        copied_counts[split_name] = sum(
            1
            for path in destination_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    print("\n" + "=" * 72)
    print("划分完成")
    print("=" * 72)
    print(f"train：{copied_counts['train']} 张")
    print(f"val  ：{copied_counts['val']} 张")
    print(f"test ：{copied_counts['test']} 张")
    print("三个子集之间重复：0 张")
    print(f"随机种子：{RANDOM_SEED}")
    print(f"划分清单：{manifest_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
