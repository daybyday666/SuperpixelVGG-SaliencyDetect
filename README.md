# 基于超像素与深度特征的图像显著性检测

本仓库实现了一个超像素级图像显著性检测流程：先通过 SLIC 将图像分解为结构一致的超像素单元，再融合深度特征，通过 MLP 预测每个超像素的显著性概率，最终重建像素级显著图与热力图，可用于单目标与多目标场景。

## 1. 实验简介

- 实验名称：基于超像素与 VGG 特征的图像显著性检测
- 技术核心：SLIC 超像素分割 + 预训练深度特征 + MLP 显著性回归
- 数据集：DUTS（训练 10553 张，测试 5019 张）
- 输出形式：显著性灰度图、热力图叠加图、超像素边界可视化、两阶段检测结果图

> 说明：文档中的理论描述按“VGG 特征融合”组织；当前仓库代码推理脚本使用的是 `MobileNetV2` 作为特征提取主干（见 `predict.py` 与 `two_stage_predict.py`）。

---

## 2. 方法设计

### 2.1 核心思路

将图像从像素级处理转为超像素级处理：

1. 对输入图像进行 SLIC 分割，得到约 200 个超像素；
2. 以超像素为基本单元提取深度语义特征；
3. 使用 MLP 预测超像素显著性概率（0~1）；
4. 将超像素概率回填为像素图，生成显著性掩码与热力图。

### 2.2 关键步骤

#### Step 1：数据预处理

- 使用 DUTS 数据集图像与像素级 GT 掩码；
- 将像素级标注映射为超像素级监督：在每个超像素内对 GT 取均值并归一化到 [0, 1]。

#### Step 2：SLIC 超像素分割

- 典型配置：`n_segments=200`，`compactness=10`；
- 作用：保留局部结构、降低计算复杂度、稳定后续特征学习单元。

#### Step 3：深度特征提取

- 理论实验设计：可融合“自身超像素 + 邻域超像素 + 全局上下文”多维深度特征；
- 当前代码实现：采用预训练 `MobileNetV2` 提取每个超像素 patch 的 1280 维特征。

#### Step 4：MLP 显著性预测

当前实现网络结构（与代码一致）：

| MLP 层 | 维度 | 核心操作 | 作用 |
|---|---|---|---|
| 隐藏层1 | 1280 → 512 | 全连接 + ReLU + Dropout(0.3) | 初步抽取判别特征 |
| 隐藏层2 | 512 → 256 | 全连接 + ReLU + Dropout(0.3) | 强化非线性关联 |
| 输出层 | 256 → 1 | 全连接 + Sigmoid | 输出显著性概率（0~1） |

#### Step 5：模型训练

- 损失函数：MSELoss（连续显著性概率回归）；
- 优化器：自适应学习率优化器（如 Adam）；
- 训练轮数：约 20 轮，按验证集表现选择最优权重。

---

## 3. 两阶段显著性检测（后处理）

本仓库提供两阶段检测：

1. 第一阶段：得到初始显著图；
2. 屏蔽最显著超像素区域；
3. 第二阶段：在剩余区域再检测，提升多目标发现能力。

支持三种显著超像素筛选策略：

- `ratio`：选择均值显著性 >= 0.9 * 最大显著性的超像素；
- `percent`：选择显著性 Top 10% 的超像素；
- `topk`：选择显著性前 K（默认 5）个超像素。

---

## 4. 实验效果（DUTS 测试集）

- AUC：0.8951
- F-measure：0.6480
- MAE：0.1478

结论：

- 单目标场景下可准确聚焦主体；
- 多目标场景下可识别多个显著区域并保持边界可分性。

---

## 5. 环境依赖

- Python：3.8+
- 建议硬件：NVIDIA GPU（可选，用于加速）
- 主要库：
  - PyTorch
  - torchvision
  - opencv-python
  - numpy
  - scikit-image
  - matplotlib

可参考安装命令：

```bash
pip install torch torchvision opencv-python numpy scikit-image matplotlib
```

---

## 6. 目录结构

```text
SuperpixelVGG-SaliencyDetect/
├── DUTS/
│   ├── DUTS-TR/
│   │   ├── DUTS-TR-Image/
│   │   └── DUTS-TR-Mask/
│   └── DUTS-TE/
│       ├── DUTS-TE-Image/
│       └── DUTS-TE-Mask/
├── predict.py
├── two_stage_predict.py
├── slic_demo.py
├── feature_extractor_best_duts.pth
└── saliency_mlp_best_duts.pth
```

---

## 7. 快速开始

### 7.1 单张图片显著性预测

编辑 `predict.py` 中的输入图路径，然后运行：

```bash
python predict.py
```

默认会输出热力图与对比图（如 `saliency_heatmap1.png`、`comparison_*`）。

### 7.2 两阶段显著性检测

```bash
python two_stage_predict.py \
  --image ./DUTS/DUTS-TE/DUTS-TE-Image/ILSVRC2012_test_00000792.jpg \
  --out_prefix two_stage \
  --mask_strategy ratio \
  --mask_ratio 0.9
```

可选策略：

- `--mask_strategy ratio`
- `--mask_strategy percent --mask_top_percent 10`
- `--mask_strategy topk --mask_top_k 5`

### 7.3 SLIC 超像素示意

```bash
python slic_demo.py
```

输出示意图：`slic_demo.png`。

---

## 8. 可视化输出说明

典型输出包含：

- 原图
- GT 显著性掩码
- 超像素边界图
- 预测显著性灰度图
- 显著性热力图叠加图
- 两阶段检测五联图（含屏蔽后再检测效果）

---

## 9. 常见问题

### Q1：运行时提示找不到权重文件？

请确认以下文件位于仓库根目录，或在脚本中修改权重路径：

- `feature_extractor_best_duts.pth`
- `saliency_mlp_best_duts.pth`

### Q2：GT 掩码无法自动匹配？

请确保图片目录遵循 DUTS 标准结构：

- 测试图：`DUTS-TE-Image`
- 掩码图：`DUTS-TE-Mask`

---

## 10. 致谢

- DUTS 显著性检测数据集
- ImageNet 预训练模型与开源生态（PyTorch / scikit-image / OpenCV）

欢迎在 Issue 中反馈问题或改进建议。
