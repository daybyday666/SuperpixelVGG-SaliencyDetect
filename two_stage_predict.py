# -*- coding: utf-8 -*-
"""
两阶段显著性检测独立脚本
流程：首次检测 → 屏蔽最显著超像素 → 二次检测
输出：三联/四联/五联图、热力图、屏蔽后图像、二次检测四联图
"""
import os
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.segmentation import slic
from skimage.segmentation import mark_boundaries
from skimage.util import img_as_float
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import MobileNet_V2_Weights

# ====================== 配置参数 ======================
FEATURE_EXTRACTOR_WEIGHTS = "feature_extractor_best_duts.pth"
MLP_WEIGHTS = "saliency_mlp_best_duts.pth"
SLIC_SEGMENTS = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_IMAGE_PATH = "./DUTS/DUTS-TE/DUTS-TE-Image/ILSVRC2012_test_00000792.jpg"
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ====================== 模型定义 ======================
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        self.mobilenet = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = self.mobilenet.features
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 1280

    def forward(self, x):
        features = self.features(x)
        pooled = self.avg_pool(features)
        flattened = torch.flatten(pooled, 1)
        return flattened

class SaliencyMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=[512, 256], output_dim=1):
        super(SaliencyMLP, self).__init__()
        layers = []
        for h_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            input_dim = h_dim
        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).squeeze()

# ====================== 加载权重 ======================
def load_trained_model():
    feature_extractor = FeatureExtractor().to(DEVICE)
    mlp = SaliencyMLP(input_dim=feature_extractor.feature_dim).to(DEVICE)
    fe_state_dict = torch.load(FEATURE_EXTRACTOR_WEIGHTS, map_location=DEVICE)
    feature_extractor.load_state_dict(fe_state_dict)
    mlp_state_dict = torch.load(MLP_WEIGHTS, map_location=DEVICE)
    mlp.load_state_dict(mlp_state_dict)
    feature_extractor.eval()
    mlp.eval()
    return feature_extractor, mlp

# ====================== 显著性预测 ======================
TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_saliency_from_rgb(image_rgb, feature_extractor, mlp):
    image_float = img_as_float(image_rgb)
    segments = slic(image_float, n_segments=SLIC_SEGMENTS, compactness=10, start_label=0)
    labels = np.unique(segments)

    segment_features = []
    for i in labels:
        mask = segments == i
        coords = np.argwhere(mask)
        if len(coords) == 0:
            segment_features.append(torch.zeros(3, 224, 224))
            continue
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        patch = image_rgb[y_min:y_max+1, x_min:x_max+1]
        patch = cv2.resize(patch, (224, 224))
        segment_features.append(TRANSFORM(patch))

    segment_features = torch.stack(segment_features).to(DEVICE)
    with torch.no_grad():
        feats = feature_extractor(segment_features)
        saliency_probs = mlp(feats).cpu().numpy()

    pixel_saliency = np.zeros(image_rgb.shape[:2])
    for idx, i in enumerate(labels):
        pixel_saliency[segments == i] = saliency_probs[idx]

    return image_rgb.copy(), pixel_saliency, segments

def predict_saliency_from_path(image_path, feature_extractor, mlp):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise ValueError(f"无法读取图片: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return predict_saliency_from_rgb(image_rgb, feature_extractor, mlp)

# ====================== GT加载（DUTS结构） ======================
def load_gt_mask(image_path, target_size):
    dir_path, fname = os.path.split(image_path)
    base, _ = os.path.splitext(fname)
    gt_dir = dir_path.replace("DUTS-TE-Image", "DUTS-TE-Mask")
    gt_candidates = [
        os.path.join(gt_dir, base + ".png"),
        os.path.join(gt_dir, base + ".jpg"),
        os.path.join(gt_dir, base + ".jpeg"),
    ]
    gt_path = next((p for p in gt_candidates if os.path.exists(p)), None)
    if gt_path is None:
        raise FileNotFoundError("未找到对应GT掩码: \n  - " + "\n  - ".join(gt_candidates))
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    th, tw = target_size
    if gt.shape[:2] != (th, tw):
        gt = cv2.resize(gt, (tw, th), interpolation=cv2.INTER_NEAREST)
    gt = gt.astype(np.float32)
    if gt.max() > 1.0:
        gt = gt / 255.0
    return gt

# ====================== 可视化 ======================
def save_saliency_heatmap(image_original, pixel_saliency, save_path):
    plt.figure(figsize=(12, 6), dpi=100)
    plt.subplot(1, 2, 1)
    plt.imshow(image_original)
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(image_original, alpha=0.5)
    im = plt.imshow(pixel_saliency, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    plt.title("Saliency Heatmap")
    plt.axis("off")
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label("Saliency Probability (0~1)")
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close()

def save_comparison_figure(image_original, gt_mask, segments, pixel_saliency, save_path, mode="four"):
    if mode not in ("three", "four", "five"):
        raise ValueError("mode 只能为 'three'、'four' 或 'five'")
    if mode == "four":
        plt.figure(figsize=(16, 4), dpi=120)
        plt.subplot(1, 4, 1); plt.imshow(image_original); plt.title("原图"); plt.axis("off")
        plt.subplot(1, 4, 2); plt.imshow(gt_mask, cmap="gray", vmin=0, vmax=1); plt.title("真实显著性掩码 (GT)"); plt.axis("off")
        plt.subplot(1, 4, 3); plt.imshow(mark_boundaries(image_original, segments, color=(1,0,0))); plt.title("超像素分割（边界）"); plt.axis("off")
        plt.subplot(1, 4, 4); plt.imshow(pixel_saliency, cmap="gray", vmin=0, vmax=1); plt.title("预测显著性 (灰度)"); plt.axis("off")
    elif mode == "three":
        plt.figure(figsize=(12, 4), dpi=120)
        plt.subplot(1, 3, 1); plt.imshow(image_original); plt.title("原图"); plt.axis("off")
        plt.subplot(1, 3, 2); plt.imshow(gt_mask, cmap="gray", vmin=0, vmax=1); plt.title("真实显著性掩码 (GT)"); plt.axis("off")
        plt.subplot(1, 3, 3); plt.imshow(pixel_saliency, cmap="gray", vmin=0, vmax=1); plt.title("预测显著性 (灰度)"); plt.axis("off")
    else:  # five
        plt.figure(figsize=(20, 4), dpi=120)
        plt.subplot(1, 5, 1); plt.imshow(image_original); plt.title("原图"); plt.axis("off")
        plt.subplot(1, 5, 2); plt.imshow(gt_mask, cmap="gray", vmin=0, vmax=1); plt.title("真实显著性掩码 (GT)"); plt.axis("off")
        plt.subplot(1, 5, 3); plt.imshow(mark_boundaries(image_original, segments, color=(1,0,0))); plt.title("超像素分割（边界）"); plt.axis("off")
        plt.subplot(1, 5, 4); plt.imshow(pixel_saliency, cmap="gray", vmin=0, vmax=1); plt.title("预测显著性 (灰度)"); plt.axis("off")
        plt.subplot(1, 5, 5); plt.imshow(image_original, alpha=0.5); plt.imshow(pixel_saliency, cmap="jet", alpha=0.5, vmin=0, vmax=1); plt.title("显著性热力图叠加"); plt.axis("off")
    plt.tight_layout(); plt.savefig(save_path, bbox_inches="tight", dpi=200); plt.close()

def save_second_stage_five_figure(original_image, masked_image, segments, pixel_saliency, save_path):
    """
    二阶段五联图：原图 / 屏蔽后图像 / 超像素边界 / 二次显著性灰度 / 二次热力图叠加
    """
    plt.figure(figsize=(20, 4), dpi=120)
    # 1 原图
    plt.subplot(1, 5, 1); plt.imshow(original_image); plt.title("原图"); plt.axis("off")
    # 2 屏蔽后图像
    plt.subplot(1, 5, 2); plt.imshow(masked_image); plt.title("屏蔽首要显著区域后"); plt.axis("off")
    # 3 超像素分割（边界）
    plt.subplot(1, 5, 3); plt.imshow(mark_boundaries(masked_image, segments, color=(1,0,0))); plt.title("超像素分割（边界）"); plt.axis("off")
    # 4 二次显著性（灰度）
    plt.subplot(1, 5, 4); plt.imshow(pixel_saliency, cmap="gray", vmin=0, vmax=1); plt.title("二次预测显著性 (灰度)"); plt.axis("off")
    # 5 二次热力图叠加
    plt.subplot(1, 5, 5); plt.imshow(masked_image, alpha=0.5); plt.imshow(pixel_saliency, cmap="jet", alpha=0.5, vmin=0, vmax=1); plt.title("二次显著性热力图叠加"); plt.axis("off")
    plt.tight_layout(); plt.savefig(save_path, bbox_inches="tight", dpi=200); plt.close()

# ====================== 屏蔽最显著超像素 ======================
def _compute_superpixel_means(pixel_saliency, segments):
    labels = np.unique(segments)
    means = np.array([pixel_saliency[segments == i].mean() for i in labels])
    return labels, means

def _select_top_labels(labels, means, strategy="ratio", ratio=0.9, top_percent=10, top_k=5):
    if means.size == 0:
        return np.array([], dtype=labels.dtype)
    max_val = means.max()
    if strategy == "ratio":
        thr = ratio * max_val
        selected = labels[means >= thr]
    elif strategy == "percent":
        thr = np.percentile(means, 100 - top_percent)
        selected = labels[means >= thr]
    elif strategy == "topk":
        idx = np.argsort(means)[::-1]
        selected = labels[idx[:top_k]]
    else:
        selected = labels[[np.argmax(means)]]
    if selected.size == 0:
        selected = labels[[np.argmax(means)]]
    return selected

def mask_top_salient_superpixels(
    image_rgb,
    pixel_saliency,
    segments,
    strategy="ratio",
    ratio=0.9,
    top_percent=10,
    top_k=5,
    fill="mean_color",
):
    labels, means = _compute_superpixel_means(pixel_saliency, segments)
    selected = _select_top_labels(labels, means, strategy=strategy, ratio=ratio, top_percent=top_percent, top_k=top_k)
    masked = image_rgb.copy()
    masked_pixels = np.isin(segments, selected)
    if fill == "mean_color":
        mean_color = image_rgb.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        masked[masked_pixels] = mean_color
    else:
        mean_color = image_rgb.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        masked[masked_pixels] = mean_color
    return masked, selected, masked_pixels

def refine_stage2_saliency(pixel_saliency, mask_to_ignore, renormalize=True):
    """
    将被屏蔽的区域置零，并对剩余区域进行重新归一化（可选）。
    """
    refined = pixel_saliency.copy()
    refined[mask_to_ignore] = 0.0
    if renormalize:
        remain = refined[~mask_to_ignore]
        if remain.size > 0:
            min_v = float(remain.min())
            max_v = float(remain.max())
            if max_v > min_v:
                # 线性归一化到 [0,1]
                scaled = (remain - min_v) / (max_v - min_v)
                refined[~mask_to_ignore] = scaled
            else:
                # 若剩余区域显著性一致，保持为0或常值
                pass
    return refined

# ====================== 主流程 ======================
def main():
    parser = argparse.ArgumentParser(description="Two-stage saliency detection")
    parser.add_argument("--image", type=str, default=DEFAULT_IMAGE_PATH, help="Input image path")
    parser.add_argument("--out_prefix", type=str, default="two_stage", help="Output file prefix")
    parser.add_argument("--mask_strategy", type=str, choices=["ratio", "percent", "topk"], default="ratio", help="Tiered masking strategy")
    parser.add_argument("--mask_ratio", type=float, default=0.9, help="Ratio of max saliency for 'ratio' strategy")
    parser.add_argument("--mask_top_percent", type=float, default=10.0, help="Top percent for 'percent' strategy")
    parser.add_argument("--mask_top_k", type=int, default=5, help="Top-K count for 'topk' strategy")
    parser.add_argument("--fill_mode", type=str, choices=["mean_color"], default="mean_color", help="Fill mode for masked area")
    args = parser.parse_args()

    feature_extractor, mlp = load_trained_model()

    # Stage 1
    image_original, pixel_saliency, segments = predict_saliency_from_path(args.image, feature_extractor, mlp)
    try:
        gt_mask = load_gt_mask(args.image, image_original.shape[:2])
    except Exception as e:
        gt_mask = np.zeros_like(pixel_saliency, dtype=np.float32)
        print(f"[WARN] GT未找到或读取失败：{e}")

    # 仅保存首次检测五联图
    save_comparison_figure(image_original, gt_mask, segments, pixel_saliency, f"{args.out_prefix}_five.png", mode="five")

    # Stage 2 (mask & re-detect)
    masked_image, selected_labels, masked_pixels = mask_top_salient_superpixels(
        image_original,
        pixel_saliency,
        segments,
        strategy=args.mask_strategy,
        ratio=args.mask_ratio,
        top_percent=args.mask_top_percent,
        top_k=args.mask_top_k,
        fill=args.fill_mode,
    )
    stage2_image, stage2_saliency, stage2_segments = predict_saliency_from_rgb(masked_image, feature_extractor, mlp)
    # 将被屏蔽区域置零并重新归一化剩余显著性
    stage2_saliency_refined = refine_stage2_saliency(stage2_saliency, masked_pixels, renormalize=True)
    # 仅保存二次检测五联图（展示p图过程）
    save_second_stage_five_figure(image_original, stage2_image, stage2_segments, stage2_saliency_refined, f"{args.out_prefix}_second_five.png")

    print("\n🎉 两阶段显著性检测完成！")

if __name__ == "__main__":
    main()
