# 智影下沉 - 基层 MRI 影像智能增强平台

这是面向“互联网+”参赛和基层医疗场景的演示原型，用 FastAPI、Streamlit、OpenCV 和医学影像模型适配层实现 MRI 图像增强、病灶分割入口、指标面板和报告预览。

> 本项目用于工程演示和学习，不提供医学诊断结论。真实临床使用需要经过合规数据、模型验证和医生复核。

## 技术栈

- 前端演示：Streamlit、Pandas、streamlit-image-comparison
- 后端接口：FastAPI、Pydantic、python-multipart、REST API
- 图像处理：OpenCV、NumPy、Pillow
- AI 模型适配：TorchScript、PyTorch、ONNX、MONAI BraTS bundle
- 可选分析：DeepSeek API 环境变量接入，本地规则兜底分析

## 架构

当前版本使用 FastAPI + Streamlit 分层架构：

```text
浏览器
  ↓
Streamlit 前端 app.py
  ↓ HTTP API
FastAPI 后端 backend/main.py
  ↓
ai_core 图像处理与超分推理模块
  ├─ OpenCV 演示增强
  ├─ TorchScript / PyTorch 模型
  ├─ ONNX 模型
  └─ MONAI BraTS 四模态病灶分割模型
```

核心接口：

```text
GET  /api/health
POST /api/enhance
POST /api/report-preview
POST /api/analyze-result
POST /api/segment-brats
```

## 实现功能

- 深色科技医疗风格界面
- 上传 `.png`、`.jpg`、`.nii` / `.nii.gz` 影像
- 模拟去噪、超分和细节增强
- 原图与增强图左右对比
- AI 病灶分割 Mask 模拟
- MONAI BraTS 四模态 NIfTI 病灶自动勾画
- PSNR、SNR、病灶检出概率指标面板
- 电子诊断报告预览与增强图下载
- DeepSeek 结果分析与本地规则兜底分析
- JSON/CSV 数据导出
- 基层医疗网络 24 小时流量图

## 公开仓库说明

公开仓库只保留可运行源码、依赖清单和接入说明，不上传本地隐私文件、模型权重、外部克隆源码、临时图像和商业计划书导出物。

以下目录按需在本地自行准备：

```text
weights/                         真实超分模型权重
bundles/brats_mri_segmentation/  MONAI BraTS bundle
vendor/MRI-Super-Resolution/     可选外部参考源码
temp/                            运行时临时文件
```

如果没有准备真实模型，系统会自动回退到 OpenCV 演示增强流程，仍可完成上传、增强、对比、指标和报告预览。

## 安装依赖

建议使用 Python 3.11+。

```bash
pip install -r requirements.txt
```

真实医学影像模型依赖：

```bash
pip install -r requirements-ai.txt
```

## 接入真实超分模型

项目已预留真实超分推理入口。默认仍使用 OpenCV 演示增强；在侧边栏展开“真实超分模型”，勾选“启用真实超分推理”后，可以填写模型路径。

支持两种更稳的接入方式：

- `weights/super_resolution.ts`：推荐，把训练好的模型导出为 TorchScript。
- `weights/super_resolution.onnx`：推荐，把训练好的模型导出为 ONNX。
- `weights/generator_epoch_*.pth`：支持 `theobaur13/MRI-Super-Resolution` 训练出的 ESRGAN 生成器权重。
- `weights/pretrain_epoch_*.pth`：支持 `theobaur13/MRI-Super-Resolution` 预训练 ESRGAN 生成器权重。
- `weights/fsrcnn_epoch_*.pth`：支持 `theobaur13/MRI-Super-Resolution` 训练出的 FSRCNN 权重。

也支持 MONAI Bundle 目录，只要目录中能找到以下文件之一：

```text
models/model.ts
models/model.pt
models/model.pth
models/model.onnx
```

## 接入真实病灶分割模型

当前项目已经接入 `MONAI/brats_mri_segmentation` bundle，用于脑肿瘤病灶自动分割。这个模型不是读取单张 JPG，而是读取标准 BraTS 四模态 3D MRI：

```text
T1c / T1CE  增强 T1
T1          原生 T1
T2          T2 加权
FLAIR       T2-FLAIR
```

输入文件要求：

- 格式：`.nii` 或 `.nii.gz`
- 四个序列必须是同一个病例
- 四个序列必须完成配准，shape 一致，方向一致
- 推荐使用 BraTS 标准预处理数据，通常是 1 x 1 x 1 mm、四模态对齐后的 NIfTI

模型输出：

```text
TC  tumor core
WT  whole tumor
ET  enhancing tumor
```

默认真实分割模型路径：

```text
bundles/brats_mri_segmentation/models/model.ts
```

后端接口：

```text
POST /api/segment-brats
```

表单字段：

```text
t1c    file
t1     file
t2     file
flair  file
device cpu/cuda
```

返回内容包括：预览叠加图、彩色 mask、切片编号、三个肿瘤区域体素统计、生成的 `.nii.gz` 分割结果路径。

注意：侧边栏的 JPG 上传仍适合课堂演示“超分、去噪、伪分割流程”；真正符合医学影像分割标准的入口是页面中的“标准 NIfTI 病灶分割 / MONAI BraTS 四模态自动找病灶”。

如果使用 MONAI Model Zoo 的 bundle，可以按官方方式下载：

```bash
python -m monai.bundle download "<bundle_name>" --bundle_dir "bundles"
```

注意：当前 `Project-MONAI/model-zoo` 仓库主要提供分割、分类、生成等 bundle；我检查了 `models/` 目录，没有发现明确的超分辨率 bundle。因此你已经训练好的超分模型最好导出成 TorchScript 或 ONNX，再放到 `weights/` 目录。

项目已内置 ESRGAN/FSRCNN state_dict 加载适配器。训练后的权重文件需要放到 `weights/` 目录，例如：

```text
weights/generator_epoch_20.pth
weights/pretrain_epoch_3.pth
weights/fsrcnn_epoch_20.pth
```

## 运行 FastAPI 后端

如果要启用 DeepSeek 分析，先在启动后端的同一个终端设置环境变量。不要把密钥写进源码。

```powershell
$env:DEEPSEEK_API_KEY="你的 DeepSeek API Key"
$env:DEEPSEEK_MODEL="deepseek-v4-flash"
```

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

接口文档：

```text
http://127.0.0.1:8000/docs
```

## 运行 Streamlit 前端

```bash
streamlit run app.py
```

当前已验证可用的本地地址：

```text
FastAPI:   http://127.0.0.1:8000
Streamlit: http://127.0.0.1:8501
```

如果没有准备影像文件，应用会自动生成一张模拟低场强 MRI 图像用于演示。
