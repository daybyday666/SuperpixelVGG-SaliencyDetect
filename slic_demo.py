# -*- coding: utf-8 -*-
"""
SLIC 超像素示意脚本：读取示例图像，执行 SLIC，并保存输入/输出对比图。
生成的图像包含：
- 原始输入图像
- SLIC 边界叠加图
- 超像素均值颜色图（每个超像素内颜色取均值）
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from skimage.util import img_as_float
from skimage.segmentation import slic, mark_boundaries
from skimage.color import label2rgb

# 路径与参数（可根据需要修改）
IMAGE_PATH = os.path.join("./DUTS/DUTS-TE/DUTS-TE-Image", "ILSVRC2012_test_00001405.jpg ")
OUTPUT_PATH = "slic_demo.png"
N_SEGMENTS = 200       # 超像素数量（典型 100~500）
COMPACTNESS = 10       # 紧致度（越大越接近方块，越小越贴近颜色）


def main():
    # 1) 读取输入图像（RGB）并转为浮点归一化到 [0, 1]
    image = io.imread(IMAGE_PATH)
    image_float = img_as_float(image)

    # 2) 计算 SLIC 超像素标签图（与输入尺寸一致）
    segments = slic(
        image_float,
        n_segments=N_SEGMENTS,
        compactness=COMPACTNESS,
        start_label=0,
    )

    # 3) 可视化：边界叠加；以及按超像素均值色重建的图
    boundaries_vis = mark_boundaries(image, segments, color=(1, 0, 0))
    avg_color_vis = label2rgb(segments, image, kind="avg")

    # 4) 绘制并保存三联图
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=120)
    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(boundaries_vis)
    axes[1].set_title("SLIC Boundaries")
    axes[1].axis("off")

    axes[2].imshow(avg_color_vis)
    axes[2].set_title("Superpixel Mean Colors")
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, bbox_inches="tight")
    print(f"Saved demo to {OUTPUT_PATH}; segments={len(np.unique(segments))}")


if __name__ == "__main__":
    main()
