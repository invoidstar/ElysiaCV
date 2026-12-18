<a id="top"></a>

<div align="center">
  <picture>
    <source media="(max-width: 650px)" srcset="docs/assets/readme/hero-mobile.svg" />
    <img src="docs/assets/readme/hero.svg" width="100%" alt="ElysiaCV 概念插画：统一视觉研究框架，覆盖图像分类、目标检测与语义分割；插画不代表实际模型预测结果。" />
  </picture>

  <h3>让视觉研究聚焦模型，让工程基础设施持续复用。</h3>
  <p>面向 Classification、Detection、Segmentation 与 Action Recognition 的模块化研究框架，统一配置、模型插件、共享组件与训练生命周期。</p>

  <p>
    <a href="pyproject.toml"><img src="docs/assets/readme/badge-python.svg" height="28" alt="Python 3.10+" /></a>
    <a href="pyproject.toml"><img src="docs/assets/readme/badge-pytorch.svg" height="28" alt="Backend PyTorch" /></a>
    <a href="docs/status/current.md"><img src="docs/assets/readme/badge-version.svg" height="28" alt="Version 0.5.0 Alpha" /></a>
    <a href="LICENSE"><img src="docs/assets/readme/badge-license.svg" height="28" alt="Apache-2.0 License" /></a>
    <a href=".github/workflows/ci.yml"><img src="https://github.com/invoidstar/ElysiaCV/actions/workflows/ci.yml/badge.svg" height="28" alt="CI status" /></a>
  </p>

  <p>
    <a href="#overview">项目概览</a> ·
    <a href="#vision-tasks">视觉任务</a> ·
    <a href="#architecture">系统架构</a> ·
    <a href="#quick-start">快速开始</a> ·
    <a href="#models">模型与组件</a> ·
    <a href="#roadmap">开发路线</a> ·
    <a href="#docs">文档导航</a>
  </p>
</div>

---

<a id="overview"></a>
## One foundation. Many vision experiments.

**ElysiaCV 是面向计算机视觉研究的长期工程基础设施，而不是单一模型的训练脚本合集。** 它希望让不同的视觉任务共享清晰的配置合同、可复用的组件和统一的训练机制；模型自身的结构、损失函数和任务语义则由各自的插件实现。

项目借鉴了 [ElysiaRobot](https://github.com/invoidstar/ElysiaRobot) 的模块化与训练工程经验，但 ElysiaCV 关注的是通用计算机视觉任务，而非 VLA 的动作预测与仿真环境。

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>01 · 插件式模型</h3>
      <p>模型以独立目录管理，通过 <code>plugin.py</code> 声明身份，使用 <code>runtime.py</code> 封装任务逻辑。</p>
    </td>
    <td width="33%" valign="top">
      <h3>02 · 可组装组件</h3>
      <p>共享 Backbone、Neck、Head、Loss 和 Metric，减少实验之间的重复实现。</p>
    </td>
    <td width="33%" valign="top">
      <h3>03 · 配置驱动</h3>
      <p>YAML、<code>_base_</code> 继承、环境变量与命令行覆盖，帮助维护可追溯的实验配置。</p>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <h3>04 · 统一训练内核</h3>
      <p>复用训练循环、优化器、调度器、梯度累积、分布式策略与 Hook 回调机制。</p>
    </td>
    <td valign="top">
      <h3>05 · 实验生命周期</h3>
      <p>围绕 CVConfig、日志、Checkpoint 和指标收集组织运行过程。支持 <code>--resume</code> 断点续训。</p>
    </td>
    <td valign="top">
      <h3>06 · 现代化训练技巧</h3>
      <p>Model EMA 权重平均、MixUp/CutMix/Mosaic 数据增强、PR 曲线、训练曲线自动记录。</p>
    </td>
  </tr>
</table>

> **当前阶段：v0.5.0 · Alpha / 工程原型。** 分类、检测（FCOS + YOLO v10/v11/v12/v26 + HDMS-YOLO）、语义分割（FCN）、**动作识别（16 种视频模型）** 四类任务均已完成真实端到端训练闭环。YOLO 纯 PyTorch 自实现，零 ultralytics 依赖，21 变体全部可训。内置 ADE20K/Cityscapes 分割数据集、VideoDataset (UCF101/Kinetics) 视频数据集、EarlyStopping、SWA、TTA、ClassBalancedSampler、CachedDataset 数据缓存、`tools/profile.py` FLOPs 分析。140+ 个测试，52% 代码覆盖率。GitHub Actions CI 自动化 lint + test + coverage。详细的模块完成状态见 [当前工程状态](docs/status/current.md)。

<a id="vision-tasks"></a>
## Vision tasks · 从图像理解到像素级预测

<img src="docs/assets/readme/tasks.svg" width="100%" alt="图像分类、目标检测、语义分割的概念示意图；非真实数据样例，也不是模型输出。" />

| 任务 | 研究目标 | 当前示例 |
| --- | --- | --- |
| **Image Classification** | 将输入图像映射为类别，用于分类基线与模型架构对比。 | ResNet 系列；Cassava 的 MLP、SimpleCNN、ResNet、ViT 配置与 Runtime。 |
| **Object Detection** | FCOS-style anchor-free 单阶段检测，多尺度 FPN 特征 + center-sampling。 | ResNet-50/101 + FPN + DetHead，支持 COCO 数据加载、真损失、NMS 和 COCO mAP。 |
| **Semantic Segmentation** | 为图像中的像素预测语义类别。 | ResNet-50/101 + SegHead，CE / Dice 损失，MeanIoU 指标。 |
| **Action Recognition** | 为视频片段预测动作类别，支持 2D CNN + temporal 聚合 (TSN/TSM)、3D CNN (R3D/X3D/SlowFast)、ViT-based (MViT/TimeSformer/VideoMAE)、CLIP-based (X-CLIP/ST-Adapter) 四大范式。 | TSN(ResNet) / TSM(ResNet) / MViTv2 / R3D-18 / MC3-18 / R2Plus1D-18 / S3D / X3D / SlowFast / X-CLIP / ST-Adapter / UniFormerV2 / TimeSformer / VideoMAE。 |

三条任务共用研究基础设施，**模型实现、数据接入、真损失和标准评测指标均已完成端到端闭环**。上方配图是原创概念图，不代表实验结果。

<a id="architecture"></a>
## Architecture · 清晰的核心合同与插件边界

<picture>
  <source media="(max-width: 650px)" srcset="docs/assets/readme/architecture-mobile.svg" />
  <img src="docs/assets/readme/architecture.svg" width="100%" alt="ElysiaCV 架构：YAML 与配置计划进入训练引擎，插件、注册组件和数据适配分别提供任务实现。" />
</picture>

| 层级 | 职责 | 主要位置 |
| --- | --- | --- |
| **Config & Plan** | 配置继承、类型化解析、运行参数编译与校验。 | [`config/`](src/elysia_cv/config/) · [`training/plan.py`](src/elysia_cv/training/plan.py) |
| **Model Plugins** | 声明模型规格，构建模型并定义专属训练 / 测试前向。 | [`models/`](src/elysia_cv/models/) |
| **Component Registry** | 注册与组装可复用模型零件、损失函数和评测指标。 | [`core/registry.py`](src/elysia_cv/core/registry.py) · [`components/`](src/elysia_cv/components/) |
| **Training Engine** | 组织训练循环、分布式执行（DDP/FSDP）、调度、Hook 与 Checkpoint。 | [`training/`](src/elysia_cv/training/) |
| **Data Pipeline** | COCO/ImageFolder 数据集、per-sample 与 batch 级变换管线、采样器和异步预取。 | [`data/`](src/elysia_cv/data/) |

**模型插件**负责"如何构建模型、如何定义任务 Loss"；**共享引擎**负责"何时迭代、何时更新权重、何时记录或保存"。更详细的设计见 [架构合同](docs/infrastructure/architecture.md)。

<a id="lifecycle"></a>
## Experiment lifecycle · 一条可复用的实验主路径

<img src="docs/assets/readme/workflow.svg" width="100%" alt="概念实验流程：配置、模型插件、任务前向、优化器及训练回调、结果制品。" />

配置与模型规范进入训练计划，Task Runtime 负责前向及 Loss，训练循环管理更新策略，Hook 负责日志、评估与 Checkpoint。ElysiaCV 将这几项职责分开，是为了允许模型替换，而不需要重写外围工程。

现有训练实现包含梯度累积、DDP·FSDP 同步策略、Model EMA、MetricsRuntime 与多种 Hook（Logger/Checkpoint/Eval/LrScheduler/ModelEMA/MetricHistory）；它们是**可复用的工程模块**。详见 [性能指南](docs/infrastructure/performance.md)。

<a id="quick-start"></a>
## Quick start · 从仓库和配置入口开始

### 1. 获取代码并准备环境

```bash
git clone https://github.com/invoidstar/ElysiaCV.git
cd ElysiaCV

conda create -n elysia-cv python=3.10 -y
conda activate elysia-cv

# 请先按本机 CUDA / GPU 环境选择匹配的 PyTorch 版本
python -m pip install -e .
```

仓库要求 **Python 3.10+**，基于 **PyTorch**。

### 2. 启动训练

```bash
# 分类训练（ImageNet 结构的 ResNet-50 示例）
elysia train configs/experiments/resnet50_imagenet.yaml

# 检测训练（COCO，需要 COCO 数据集）
elysia train configs/detection/fcos_resnet50_coco.yaml \
  --set data.train.dataset_root=/data/coco data.val.dataset_root=/data/coco

# 断点续训
elysia train configs/detection/fcos_resnet50_coco.yaml --resume

# 查看完整展开配置
elysia config dump configs/detection/fcos_resnet50_coco.yaml
```

### 3. 测试与推理

| 入口 | 用途 | 说明 |
| --- | --- | --- |
| `elysia train` | 配置驱动训练 | 支持 `--resume`、`--set`、DDP/FSDP |
| `elysia test` | 加载 checkpoint 评测 | 自动检测分类/检测/分割任务 |
| `elysia infer` | 单张图像推理 | 支持 `-i` 输入路径 |
| `elysia config dump` | 展开完整配置 | 含 `_base_` 继承和 `--set` overrides |
| `tools/train.py` | 薄壳启动器 | 等价于 `elysia train` |
| `tools/test.py` | 薄壳启动器 | 等价于 `elysia test` |
| `tools/infer.py` | 薄壳启动器 | 等价于 `elysia infer` |

<a id="models"></a>
## Models & components · 可复用而不强制同构

### Model plugin catalog

| Plugin | 任务 | 已有规格或组件 |
| --- | --- | --- |
| [`resnet`](src/elysia_cv/models/classification/resnet/) | Classification | ResNet-18 / 34 / 50 / 101 |
| [`cassava`](src/elysia_cv/models/classification/cassava/) | Classification | MLP、SimpleCNN、ResNet-18/34/50、ViT-B/16、ViT-L/16、Swin-T/B |
| [`fcos`](src/elysia_cv/models/detection/fcos/) | Detection | FCOS-style anchor-free，ResNet + FPN + DetHead，真损失 + NMS + COCO mAP |
| [`yolo`](src/elysia_cv/models/detection/yolo/) | Detection | YOLOv10/v11/v12/YOLO26 (n/s/m/l/x, 18 variants) + HDMS-YOLO (3 variants)。纯 PyTorch，零 ultralytics。CSPDarkNet+A2C2f+PAN+双头。TAL+CIoU+DFL+BCE。NMS-free (v10)。[方案](../plans/yolo_integration.md) |
| [`fcn`](src/elysia_cv/models/segmentation/fcn/) | Segmentation | ResNet-50/101 + SegHead，CE / Dice 损失，MeanIoU |
| [`action_recognition`](src/elysia_cv/models/action_recognition/) | Action Recognition | **16 种视频模型**：TSN/TSM (2D+temporal)、MViTv2 (multi-scale ViT)、R3D/MC3/R2Plus1D/S3D (3D CNN)、X3D (expandable)、SlowFast (dual-pathway)、X-CLIP/ST-Adapter (CLIP-based)、UniFormerV2 (CNN+ViT)、TimeSformer/VideoMAE (transformers)。统一 `model_builder.py` 注册表路由 + `common_video_forward.py` 共享训练逻辑。 |

### Shared building blocks

| 模块 | 代表性实现 |
| --- | --- |
| **Backbones** | MLP · SimpleCNN · ResNet · ViT · Swin |
| **Necks & Heads** | FPN · IdentityNeck · LinearClsHead · ClsHead · DetHead · SegHead |
| **Losses & Metrics** | CrossEntropy · Focal · SmoothL1 · IoU/GIoU · Dice · Accuracy · MeanIoU · MeanAP (COCO-standard) |
| **优化 & 调度** | SGD · AdamW · Adam · RMSprop + MultiStepLR / CosineAnnealing / StepLR / ReduceLROnPlateau / ConstantLR · Warmup |
| **训练技巧** | Model EMA (影子权重) · SWA (周期平均) · EarlyStopping (自动终止) · TTA (multi-scale + flip 投票) · 梯度累积 · 混合精度 (AMP/bf16) · 梯度裁剪 |
| **数据增强** | RandomFlip · ColorJitter · RandomErasing · PhotoMetricDistortion · RandomRotation · RandomAffine · **MixUp** · **CutMix** · **Mosaic** (检测) |
| **训练采样** | ClassBalancedSampler (类平衡采样) · compute_class_weights (effective-number / 逆频率 loss 权重) |
| **数据集** | COCO / ImageFolder / Cassava / **ADE20K** / **Cityscapes** + CachedDataset (内存/LMDB 数据缓存) |
| **Training Hooks** | Logger (EMA平滑) · Checkpoint · Evaluation · LR Scheduler · ModelEMA · MetricHistory · **EarlyStopping** · **SWAHook** |
| **Data Pipeline** | Compose transforms (per-sample + batch) · COCO dataset · ImageFolder · ADE20K · Cityscapes · DataPrefetcher (async GPU) · CachedDataset |
| **可视化 & 分析** | `draw_bboxes` · `draw_segmentation_overlay` · `draw_gt_pred_comparison` (GT vs 预测对比) · `plot_pr_curves` (per-class PR 曲线) · 训练曲线 (`MetricHistory`) · 混淆矩阵 · GradCAM · **FLOPs/参数量分析** (`tools/profile.py`) |
| **CI/CD** | GitHub Actions: lint (ruff) + test (py3.10/3.11) + coverage (≥30%, artifact upload) |

完整的插件发现、模型接口及扩展步骤见 [扩展指南](docs/guides/extension.md)。

<a id="roadmap"></a>
## Roadmap · 先完成基础闭环，再扩展模型覆盖

| 阶段 | 重点 | 状态 |
| --- | --- | --- |
| **P1 · 核心闭环** | AMP 混合精度、`elysia test`/`infer` CLI、METRICS 注册表、Cassava 解耦。 | ✅ |
| **P2 · 多任务支持** | COCO 数据加载、真检测训练（FCOS 风格）、真 COCO mAP、分类/检测/分割训练闭环。 | ✅ |
| **P3 · 开发者体验** | `--resume` 断点续训、MessageHub 状态总线、EMA 日志平滑、DataPrefetcher、`config dump`、`set_epoch()`。 | ✅ |
| **P4 · 质量修补** | fcos 重命名、detection config 校验、Data Adapter、优化器扩展、tools、可视化、FSDP。 | ✅ |
| **P5 · 训练生态** | Model EMA、MixUp/CutMix/Mosaic、RandomRotation/RandomAffine、PR 曲线、训练曲线、GT vs Pred 可视化、CI/CD、163 tests、52% coverage。 | ✅ |
| **P6 · 训闭推进** | EarlyStopping (patience 自动终止)、SWA (周期权重平均)、TTA (multi-scale + flip 投票)、ClassBalancedSampler (类平衡采样)、ADE20K/Cityscapes 分割数据集、多任务 Loss 权重配置、FLOPs/参数量分析 (`tools/profile.py`)、CachedDataset (内存/LMDB 缓存)。 | ✅ |
| **P7 · YOLO 集成** | 纯 PyTorch 自实现 YOLOv10/v11/v12/YOLO26 (n/s/m/l/x) + HDMS-YOLO。21 变体、22 配置 YAML、18 预训练 URL。共享 CSPDarkNet/A2C2f/PAN/DetectHead。Ultralytics-free .pt 权重加载。详见 [方案文档](docs/plans/yolo_integration.md)。 | ✅ |
| **P8 · 动作识别** | 16 种视频模型全覆盖：TSN/TSM (2D+temporal)、MViTv2 (multi-scale ViT)、R3D/MC3/R2Plus1D/S3D (3D CNN)、X3D (expandable)、SlowFast (dual-pathway)、X-CLIP/ST-Adapter (CLIP-based)、UniFormerV2 (CNN+ViT)、TimeSformer/VideoMAE (transformers)。`model_builder.py` 注册表统一路由 (18 types)、`common_video_forward.py` 共享 loss/logic、VideoDataset (UCF101/Kinetics) 数据加载。 | ✅ |
| **P9 · 代码质量** | 消除 cli/engine 间 ~420 行重复路由代码、`_cfg_to_dict` __dict__ 遍历替代 manual key whitelist、删除 dead code (simple_cnn.py)、config schema A→B normalize、checkpoint_utils 复用、`_cmd_infer` 分类/检测/视频多模态重写。版本号统一至 v0.5.0。 | ✅ |

状态更新以 [`docs/status/current.md`](docs/status/current.md) 为准。

<a id="docs"></a>
## Documentation · 按问题找到入口

| 想了解什么 | 文档 |
| --- | --- |
| 当前实现与待完成事项 | [工程状态](docs/status/current.md) |
| 如何理解系统边界 | [架构合同](docs/infrastructure/architecture.md) |
| 如何组织 YAML | [配置指南](docs/guides/config.md) · [配置索引](configs/README.md) |
| 如何使用训练配置与 Checkpoint | [训练指南](docs/guides/training.md) |
| 如何增加自己的模型和组件 | [模型扩展指南](docs/guides/extension.md) |
| 训练性能与分布式设计 | [性能指南](docs/infrastructure/performance.md) |
| 版本变更历史 | [CHANGELOG](CHANGELOG.md) |

完整文档导航：[`docs/README.md`](docs/README.md)。

<details>
<summary><strong>Repository structure · 展开查看项目结构</strong></summary>

```text
ElysiaCV/
├── .github/workflows/ci.yml   # CI: lint + test + coverage
├── configs/                   # 分类 / 检测 / 分割 / 动作识别 YAML
├── docs/                      # 指南、架构、状态、README 插画
│   └── assets/readme/         # 本地 SVG 图形资源
├── src/elysia_cv/
│   ├── core/                  # Plugin、Registry 与 API 合同
│   ├── config/                # YAML 解析、校验与配置对象
│   ├── data/                  # Dataset / Dataloader / Transforms / Prefetcher
│   ├── models/                # 各任务模型插件与 Runtime
│   │   └── action_recognition/# 16 种视频模型 (TSN/TSM/MViT/R3D/X3D/SlowFast/...)
│   ├── components/            # Backbone / Neck / Head
│   ├── losses/                # 注册式 Loss
│   ├── metrics/               # 注册式 Metric (MeanAP, MeanIoU, Accuracy)
│   ├── training/              # Engine、Loop、Hooks、DDP、EMA、MessageHub
│   ├── optim/                 # Optimizer 与 Scheduler
│   ├── utils/                 # 可视化等工具
│   ├── model_builder.py       # 统一模型路由注册表 (单一事实源)
│   ├── checkpoint_utils.py    # Checkpoint 自动发现与加载工具
│   └── cli.py                 # 统一 CLI (train/test/infer/config dump)
├── tools/                     # Train / Test / Infer CLI 薄壳入口
├── scripts/                   # 实验辅助脚本
├── tests/                     # 140+ 个 pytest 测试
└── pyproject.toml             # 依赖、打包与 CLI 声明
```

</details>

## Contributing & license

欢迎通过 [Issues](https://github.com/invoidstar/ElysiaCV/issues) 反馈问题、讨论新模型和提交改进。建议新增功能前先阅读 [架构合同](docs/infrastructure/architecture.md) 与 [扩展指南](docs/guides/extension.md)，保持插件、共享组件和训练内核的职责边界清晰。

本项目代码采用 [Apache License 2.0](LICENSE)。第三方模型、权重与数据集遵循各自的使用和分发条款。

---

<div align="center">
  <img src="docs/assets/readme/logo.svg" width="52" height="52" alt="ElysiaCV 项目图标" /><br />
  <strong>ElysiaCV</strong><br />
  <sub>One foundation. More room for vision ideas.</sub><br /><br />
  <a href="#top">返回顶部 ↑</a> · <a href="docs/README.md">阅读文档</a> · <a href="docs/status/current.md">查看进展</a>
</div>