# -*- coding: utf-8 -*-
"""
独立的单张图片显著性检测预测脚本
功能：加载训练好的模型，对任意图片生成显著性热力图
"""
import os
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

# ====================== 1. 可配置参数（根据你的实际情况修改） ======================
# 训练好的模型权重路径（请替换为你自己的.pth文件路径）
FEATURE_EXTRACTOR_WEIGHTS = "feature_extractor_best_duts.pth"  # 特征提取器权重
MLP_WEIGHTS = "saliency_mlp_best_duts.pth"  # MLP权重
# 超像素数量（必须和训练时的SLIC_SEGMENTS一致，否则会报错）
SLIC_SEGMENTS = 200
# 设备配置：自动使用GPU（如果可用），否则用CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 输入图片路径（替换为你要预测的图片路径，支持jpg/png/jpeg等格式）
INPUT_IMAGE_PATH = "./DUTS/DUTS-TE/DUTS-TE-Image/ILSVRC2012_test_00005995.jpg"  # 示例：/home/upc/SOD/test/your_image.jpg
# 结果保存路径（热力图会保存到这个路径）
OUTPUT_HEATMAP_PATH = "saliency_heatmap1.png"
# 四联图与三联图的输出路径
COMPARISON_FOUR_PATH = "comparison_four1.png"
COMPARISON_THREE_PATH = "comparison_three1.png"
COMPARISON_FIVE_PATH = "comparison_five1.png"
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 用于显示中文标签

# ====================== 2. 模型定义（必须和训练时的模型结构完全一致） ======================
class FeatureExtractor(nn.Module):
    """特征提取器：冻结的MobileNetV2，输出1280维特征"""
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        # 加载预训练的MobileNetV2（和训练时一致）
        self.mobilenet = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.features = self.mobilenet.features  # 取卷积特征层
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化
        self.feature_dim = 1280  # 特征维度（固定）

    def forward(self, x):
        features = self.features(x)  # [n_segments, 1280, 7, 7]
        pooled = self.avg_pool(features)  # [n_segments, 1280, 1, 1]
        flattened = torch.flatten(pooled, 1)  # [n_segments, 1280]
        return flattened

class SaliencyMLP(nn.Module):
    """显著性预测MLP：输入1280维特征，输出0~1的显著性概率"""
    def __init__(self, input_dim, hidden_dims=[512, 256], output_dim=1):
        super(SaliencyMLP, self).__init__()
        layers = []
        for h_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))  # 和训练时的Dropout概率一致
            input_dim = h_dim
        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        layers.append(nn.Sigmoid())  # 输出0~1的概率
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).squeeze()  # 挤压维度，输出[n_segments]

# ====================== 3. 加载训练好的模型 ======================
def load_trained_model():
    """加载模型权重，返回评估模式的模型"""
    # 初始化模型
    feature_extractor = FeatureExtractor().to(DEVICE)
    mlp = SaliencyMLP(input_dim=feature_extractor.feature_dim).to(DEVICE)

    # 加载权重（处理路径和设备问题）
    try:
        # 加载特征提取器权重
        fe_state_dict = torch.load(FEATURE_EXTRACTOR_WEIGHTS, map_location=DEVICE)
        feature_extractor.load_state_dict(fe_state_dict)
        # 加载MLP权重
        mlp_state_dict = torch.load(MLP_WEIGHTS, map_location=DEVICE)
        mlp.load_state_dict(mlp_state_dict)
        print(f"✅ 成功加载模型权重：")
        print(f"  - 特征提取器：{FEATURE_EXTRACTOR_WEIGHTS}")
        print(f"  - MLP模型：{MLP_WEIGHTS}")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"\n❌ 模型权重文件不存在：{e}\n请检查权重文件路径是否正确！")
    except RuntimeError as e:
        raise RuntimeError(f"\n❌ 模型权重加载失败（结构不匹配）：{e}\n请确保模型结构和训练时完全一致！")

    # 设置为评估模式（关闭Dropout、BatchNorm等训练层）
    feature_extractor.eval()
    mlp.eval()
    return feature_extractor, mlp

# ====================== 4. 单张图片的显著性预测 ======================
def predict_saliency(image_path, feature_extractor, mlp):
    """
    对单张图片进行显著性预测
    参数：
        image_path: 图片路径
        feature_extractor: 特征提取器模型
        mlp: MLP预测模型
    返回：
        image_original: 原始RGB图片（用于可视化）
        pixel_saliency: 像素级的显著性图（和原图尺寸一致）
        segments: SLIC 超像素分割标签图（与原图同尺寸）
    """
    # 1. 读取图片（BGR→RGB）
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"\n❌ 无法读取图片：{image_path}\n请检查图片路径是否正确！")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换为RGB格式
    image_original = image_rgb.copy()  # 保存原图

    # 2. SLIC超像素分割（和训练时的参数一致）
    image_float = img_as_float(image_rgb)
    segments = slic(
        image_float,
        n_segments=SLIC_SEGMENTS,
        compactness=10,  # 和训练时一致
        start_label=0
    )
    n_segments = len(np.unique(segments))  # 实际的超像素数量（可能和设定值略有差异）

    # 3. 预处理：提取每个超像素的特征（和训练时的预处理逻辑一致）
    img_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),  # 和训练时一致
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet均值
            std=[0.229, 0.224, 0.225]    # ImageNet标准差
        )
    ])

    segment_features = []
    for i in range(n_segments):
        # 找到当前超像素的坐标
        mask = segments == i
        coords = np.argwhere(mask)
        if len(coords) == 0:
            # 空超像素，添加全零特征
            segment_features.append(torch.zeros(3, 224, 224))
            continue
        # 裁剪超像素区域
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        patch = image[y_min:y_max+1, x_min:x_max+1]  # 取BGR图片的patch（不影响预处理）
        # 调整大小并预处理
        patch = cv2.resize(patch, (224, 224))
        segment_features.append(img_transform(patch))

    # 4. 模型推理（关闭梯度计算，提升速度）
    segment_features = torch.stack(segment_features).to(DEVICE)
    with torch.no_grad():
        feats = feature_extractor(segment_features)  # 提取特征
        saliency_probs = mlp(feats).cpu().numpy()    # 预测显著性概率（0~1）

    # 5. 映射为像素级的显著性图（和原图尺寸一致）
    pixel_saliency = np.zeros(image_rgb.shape[:2])
    for i in range(n_segments):
        pixel_saliency[segments == i] = saliency_probs[i]

    return image_original, pixel_saliency, segments

# ====================== 5.1 加载对应的真实显著性掩码（GT） ======================
def load_gt_mask(image_path, target_size):
    """
    根据输入图片路径自动定位 DUTS 的 GT 掩码并读取
    参数：
        image_path: 原始图片路径（例如 DUTS-TE-Image 下的 jpg）
        target_size: 期望尺寸（H, W），一般为原图尺寸
    返回：
        gt_mask: float32 数组，范围 [0, 1]，与原图同尺寸
    """
    # 推断 GT 路径：将目录从 DUTS-TE-Image 替换为 DUTS-TE-Mask，并尝试 .png/.jpg
    dir_path, fname = os.path.split(image_path)
    base, ext = os.path.splitext(fname)
    gt_dir = dir_path.replace("DUTS-TE-Image", "DUTS-TE-Mask")
    gt_candidates = [
        os.path.join(gt_dir, base + ".png"),
        os.path.join(gt_dir, base + ".jpg"),
        os.path.join(gt_dir, base + ".jpeg"),
    ]
    gt_path = None
    for p in gt_candidates:
        if os.path.exists(p):
            gt_path = p
            break
    if gt_path is None:
        raise FileNotFoundError(
            f"\n❌ 未找到对应GT掩码：尝试路径为\n  - " + "\n  - ".join(gt_candidates)
        )

    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise ValueError(f"\n❌ 无法读取GT掩码：{gt_path}")

    # 尺寸不一致时，使用最近邻插值保持掩码离散性
    th, tw = target_size
    if gt.shape[:2] != (th, tw):
        gt = cv2.resize(gt, (tw, th), interpolation=cv2.INTER_NEAREST)

    # 归一化到 [0,1]
    gt = gt.astype(np.float32)
    if gt.max() > 1.0:
        gt = gt / 255.0
    return gt

# ====================== 5. 生成并保存显著性热力图 ======================
def save_saliency_heatmap(image_original, pixel_saliency, save_path):
    """
    绘制并保存显著性热力图（原图+热力图叠加）
    参数：
        image_original: 原始RGB图片
        pixel_saliency: 像素级显著性图
        save_path: 热力图保存路径
    """
    # 创建画布
    plt.figure(figsize=(12, 6), dpi=100)

    # 子图1：原始图片
    plt.subplot(1, 2, 1)
    plt.imshow(image_original)
    plt.title("Original Image", fontsize=12)
    plt.axis("off")  # 关闭坐标轴

    # 子图2：原图+显著性热力图叠加（jet色板，alpha控制透明度）
    plt.subplot(1, 2, 2)
    plt.imshow(image_original, alpha=0.5)  # 原图作为底图
    # 绘制热力图（vmin/vmax固定为0~1，保证颜色一致）
    im = plt.imshow(pixel_saliency, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    plt.title("Saliency Heatmap", fontsize=12)
    plt.axis("off")  # 关闭坐标轴

    # 添加颜色条（显示显著性概率的范围）
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label("Saliency Probability (0~1)", fontsize=10)

    # 保存图片（去除白边，提高分辨率）
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"\n✅ 显著性热力图已保存：{save_path}")

# ====================== 5.2 三联图 / 四联图 ======================
def save_comparison_figure(image_original, gt_mask, segments, pixel_saliency, save_path, mode="four"):
    """
        保存三联图 / 四联图 / 五联图：
            - three: 原图 / GT掩码 / 预测显著性（灰度）
            - four:  原图 / GT掩码 / 超像素分割 / 预测显著性（灰度）
            - five:  原图 / GT掩码 / 超像素分割 / 预测显著性（灰度）/ 热力图叠加
    """
    if mode not in ("four", "three", "five"):
        raise ValueError("mode 只能为 'three'、'four' 或 'five'")

    if mode == "four":
        plt.figure(figsize=(16, 4), dpi=120)
        # 1 原图
        plt.subplot(1, 4, 1)
        plt.imshow(image_original)
        plt.title("原图")
        plt.axis("off")

        # 2 GT 掩码
        plt.subplot(1, 4, 2)
        plt.imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        plt.title("真实显著性掩码 (GT)")
        plt.axis("off")

        # 3 超像素分割（边界叠加）
        plt.subplot(1, 4, 3)
        sp_vis = mark_boundaries(image_original, segments, color=(1, 0, 0))
        plt.imshow(sp_vis)
        plt.title("超像素分割（边界）")
        plt.axis("off")

        # 4 预测显著性（灰度，无叠加）
        plt.subplot(1, 4, 4)
        plt.imshow(pixel_saliency, cmap="gray", vmin=0, vmax=1)
        plt.title("预测显著性 (灰度)")
        plt.axis("off")
    elif mode == "three":
        plt.figure(figsize=(12, 4), dpi=120)
        # 1 原图
        plt.subplot(1, 3, 1)
        plt.imshow(image_original)
        plt.title("原图")
        plt.axis("off")

        # 2 GT 掩码
        plt.subplot(1, 3, 2)
        plt.imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        plt.title("真实显著性掩码 (GT)")
        plt.axis("off")

        # 3 预测显著性（灰度）
        plt.subplot(1, 3, 3)
        plt.imshow(pixel_saliency, cmap="gray", vmin=0, vmax=1)
        plt.title("预测显著性 (灰度)")
        plt.axis("off")
    else:  # five
        plt.figure(figsize=(20, 4), dpi=120)
        # 1 原图
        plt.subplot(1, 5, 1)
        plt.imshow(image_original)
        plt.title("原图")
        plt.axis("off")

        # 2 GT 掩码
        plt.subplot(1, 5, 2)
        plt.imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        plt.title("真实显著性掩码 (GT)")
        plt.axis("off")

        # 3 超像素分割（边界叠加）
        plt.subplot(1, 5, 3)
        sp_vis = mark_boundaries(image_original, segments, color=(1, 0, 0))
        plt.imshow(sp_vis)
        plt.title("超像素分割（边界）")
        plt.axis("off")

        # 4 预测显著性（灰度，无叠加）
        plt.subplot(1, 5, 4)
        plt.imshow(pixel_saliency, cmap="gray", vmin=0, vmax=1)
        plt.title("预测显著性 (灰度)")
        plt.axis("off")

        # 5 热力图（原图 + 显著性叠加）
        plt.subplot(1, 5, 5)
        plt.imshow(image_original, alpha=0.5)
        plt.imshow(pixel_saliency, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        plt.title("显著性热力图叠加")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"\n✅ 对比图已保存：{save_path}")

# ====================== 主函数：执行预测流程 ======================
if __name__ == "__main__":
    print("=" * 50)
    print("单张图片显著性检测预测脚本")
    print("=" * 50)

    # 步骤1：加载模型
    feature_extractor, mlp = load_trained_model()

    # 步骤2：预测显著性（返回原图、像素显著性、超像素分割）
    image_original, pixel_saliency, segments = predict_saliency(INPUT_IMAGE_PATH, feature_extractor, mlp)

    # 步骤2.1：加载对应的GT掩码
    gt_mask = load_gt_mask(INPUT_IMAGE_PATH, image_original.shape[:2])

    # 仅保存五联图
    save_comparison_figure(image_original, gt_mask, segments, pixel_saliency, COMPARISON_FIVE_PATH, mode="five")

    print("\n🎉 预测完成！")