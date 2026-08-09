import os
import csv
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

# 关键：导入你仓库的模型定义，让 timm 注册 convnext_tiny 等名字
import models.convnext  # noqa: F401
from timm.models import create_model

# ===================== ① 你只需要改这里（配置区） =====================
CFG = {
    # 模型与输入
    "model_name": "convnext_tiny",
    "input_size": 224,
    "use_amp": True,  # GPU 上建议 True

    # 权重路径（训练输出目录里找）
    "ckpt_path": r"F:\mmde\fenleiceshi\runs\convnext_tiny_224\checkpoint-best.pth",

    # 你要测试的图片：可以是“文件夹”或“单张图片路径”
    "input_path": r"F:\mmde\fenleiceshi\my_test_crops",

    # 用 train 目录来推断类别顺序（ImageFolder 规则：按文件夹名排序）
    "train_dir_for_classes": r"F:\mmde\fenleiceshi\dataset\train",

    # 输出
    "output_csv": r"F:\mmde\fenleiceshi\my_test_crops_predictions.csv",

    # 可视化（如果不想保存标注图片，把它设为空字符串 ""）
    "out_vis_dir": r"F:\mmde\fenleiceshi\my_test_crops_vis",

    # 输出 TopK（例如想同时看 Top-3）
    "topk": 1,  # 1 就是只输出top1；3 就输出 top3
}
# ===================================================================


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size=224):
    # 与常见验证/测试一致：Resize(256)->CenterCrop(224)->Normalize
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_classes_from_train(train_dir: str):
    p = Path(train_dir)
    classes = sorted([d.name for d in p.iterdir() if d.is_dir()])
    if not classes:
        raise RuntimeError(f"train_dir 下没找到类别文件夹：{train_dir}")
    return classes


def load_checkpoint(model, ckpt_path: str):
    try:
        # PyTorch 2.6+：默认 weights_only=True，会触发你看到的安全报错
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        # 老版本 torch 没有 weights_only 参数
        ckpt = torch.load(ckpt_path, map_location="cpu")

    # ConvNeXt repo 常见格式：{"model": state_dict, ...}
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    # 去掉可能的 module. 前缀
    new_state = {}
    for k, v in state_dict.items():
        new_state[k.replace("module.", "")] = v

    msg = model.load_state_dict(new_state, strict=False)
    return msg


@torch.no_grad()
def predict_topk(model, img_path: Path, tfm, device, use_amp=True, topk=1):
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    if use_amp and device.type == "cuda":
        with torch.amp.autocast("cuda"):
            logits = model(x)
    else:
        logits = model(x)

    prob = torch.softmax(logits, dim=1)[0]
    topk = min(topk, prob.numel())
    confs, idxs = torch.topk(prob, k=topk)
    return idxs.cpu().tolist(), confs.cpu().tolist()


def draw_label_on_image(img_path: Path, text: str, out_path: Path):
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()

    x, y = 10, 10
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle(bbox, fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def collect_images(input_path: str):
    p = Path(input_path)
    if p.is_dir():
        imgs = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            imgs += list(p.glob(ext))
        return sorted(imgs)
    else:
        return [p]


def main():
    # ---- 读取配置 ----
    model_name = CFG["model_name"]
    input_size = int(CFG["input_size"])
    use_amp = bool(CFG["use_amp"])
    ckpt_path = CFG["ckpt_path"]
    input_path = CFG["input_path"]
    train_dir = CFG["train_dir_for_classes"]
    output_csv = CFG["output_csv"]
    out_vis_dir = CFG["out_vis_dir"].strip()
    topk = int(CFG.get("topk", 1))

    device = torch.device("cpu")
    print("Device:", device)

    # ---- 类别顺序（非常重要）----
    classes = load_classes_from_train(train_dir)
    print("Classes (index -> name):")
    for i, c in enumerate(classes):
        print(f"  {i} -> {c}")
    num_classes = len(classes)

    # ---- 构建模型 & 加载权重 ----
    model = create_model(model_name, num_classes=num_classes)
    model.to(device)
    model.eval()

    msg = load_checkpoint(model, ckpt_path)
    print("Loaded checkpoint:", msg)

    # ---- 收集图片 ----
    img_list = collect_images(input_path)
    if not img_list:
        raise RuntimeError(f"没找到任何图片：{input_path}")
    print("Num images:", len(img_list))

    tfm = build_transform(input_size)

    # ---- 输出 CSV ----
    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # 动态写 CSV 表头（支持 topk>1）
    header = ["image"]
    for k in range(topk):
        header += [f"top{k+1}_idx", f"top{k+1}_label", f"top{k+1}_conf"]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for img_path in img_list:
            idxs, confs = predict_topk(model, img_path, tfm, device, use_amp=use_amp, topk=topk)

            row = [str(img_path)]
            parts_for_print = []

            for idx, conf in zip(idxs, confs):
                label = classes[idx]
                row += [idx, label, f"{conf:.6f}"]
                parts_for_print.append(f"{label}({conf:.3f})")

            writer.writerow(row)
            print(f"{img_path.name} -> " + " | ".join(parts_for_print))

            # 可视化只画 top1
            if out_vis_dir:
                top1_label = classes[idxs[0]]
                top1_conf = confs[0]
                vis_text = f"{top1_label} {top1_conf:.2f}"
                out_vis_path = Path(out_vis_dir) / img_path.name
                draw_label_on_image(img_path, vis_text, out_vis_path)

    print("Done.")
    print("CSV saved to:", out_csv.resolve())
    if out_vis_dir:
        print("Visualized images saved to:", Path(out_vis_dir).resolve())


if __name__ == "__main__":
    main()