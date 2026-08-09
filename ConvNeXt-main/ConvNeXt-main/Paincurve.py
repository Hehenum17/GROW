# -*- coding: utf-8 -*-
"""
功能：
1. 读取每行一个JSON的训练日志
2. 提取常用分类评价指标
3. 绘制并保存图像

适用日志字段（自动识别存在的字段）：
- epoch
- train_loss
- train_class_acc
- test_loss
- test_acc1
- test_acc5
- test_loss_ema
- test_acc1_ema
- test_acc5_ema
- train_lr
- train_min_lr
"""

import os
import json
import math
import pandas as pd
import matplotlib.pyplot as plt


def parse_log_file(log_path):
    records = []

    with open(log_path, "r", encoding="utf-8") as f:
        for line_id, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)

                # 处理 Infinity / inf
                for k, v in data.items():
                    if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
                        data[k] = None

                records.append(data)

            except json.JSONDecodeError:
                print(f"[警告] 第 {line_id} 行不是合法JSON，已跳过：{line[:120]}")

    if not records:
        raise ValueError("没有解析到任何有效日志记录，请检查日志格式。")

    df = pd.DataFrame(records)

    # 尽量保证 epoch 存在
    if "epoch" not in df.columns:
        df["epoch"] = range(len(df))

    df = df.sort_values("epoch").reset_index(drop=True)
    return df


def plot_metrics(df, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    # 可选指标列表，存在才画
    metric_groups = {
        "loss_curve.png": [ "test_loss_ema"],
        "accuracy_curve.png": ["test_acc1_ema"],
        "lr_curve.png": ["train_lr", "train_min_lr"],
    }

    for filename, metrics in metric_groups.items():
        existing_metrics = [m for m in metrics if m in df.columns]
        if not existing_metrics:
            continue

        plt.figure(figsize=(10, 6))
        for m in existing_metrics:
            plt.plot(df["epoch"], df[m], marker="o", linewidth=1.8, markersize=4, label=m)

        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Value", fontsize=12)
        plt.title(filename.replace(".png", "").replace("_", " ").title(), fontsize=14)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()

        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[已保存] {save_path}")


def plot_all_in_one(df, save_dir):
    """
    画一个综合图：Loss / Accuracy / LR 三联图
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(12, 14))

    # 1) Loss
    loss_metrics = [m for m in ["train_loss", "test_loss", "test_loss_ema"] if m in df.columns]
    for m in loss_metrics:
        axes[0].plot(df["epoch"], df[m], marker="o", linewidth=1.8, markersize=4, label=m)
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    if loss_metrics:
        axes[0].legend()

    # 2) Accuracy
    acc_metrics = [m for m in ["train_class_acc", "test_acc1", "test_acc5", "test_acc1_ema", "test_acc5_ema"] if m in df.columns]
    for m in acc_metrics:
        axes[1].plot(df["epoch"], df[m], marker="o", linewidth=1.8, markersize=4, label=m)
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    if acc_metrics:
        axes[1].legend()

    # 3) Learning Rate
    lr_metrics = [m for m in ["train_lr", "train_min_lr"] if m in df.columns]
    for m in lr_metrics:
        axes[2].plot(df["epoch"], df[m], marker="o", linewidth=1.8, markersize=4, label=m)
    axes[2].set_title("Learning Rate Curves")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    if lr_metrics:
        axes[2].legend()

    plt.tight_layout()
    save_path = os.path.join(save_dir, "all_metrics.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[已保存] {save_path}")


def save_csv(df, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, "metrics_summary.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[已保存] {csv_path}")


if __name__ == "__main__":
    # ====== 这里改成你的日志路径 ======
    log_path = r"F:\mmde\fenleiceshi\runs\convnext_tiny_224_run3\log.txt"

    # ====== 输出文件夹 ======
    save_dir = r"F:\mmde\fenleiceshi\runs\convnext_tiny_224_run3"

    df = parse_log_file(log_path)

    print("解析到的字段：")
    print(df.columns.tolist())
    print(df.head())

    save_csv(df, save_dir)
    plot_metrics(df, save_dir)
    plot_all_in_one(df, save_dir)

    print("全部完成。")