# 基于深度学习的肺部 CT 肺实质区域分割

《人工智能专业综合设计》（XX200180）课程项目。

## 目标

构建一条从原始 DICOM 到可解释肺实质分割的完整流水线，并以**定量实验**回答三个问题：

1. 在 6 GB 显存的消费级 GPU 上，2.5D 与 3D 分割的实际精度/成本权衡是什么？
2. 边界感知监督（BANet）能否在不显著增加参数的前提下改善 HD95 与边界召回？
3. 层间一致性正则能否用 2D 的显存代价换到接近 3D 的 z 方向平滑性？

## 结果摘要（test，30 例，1 mm 体素）

| 模型 | Dice | HD95 / mm | ASSD / mm |
|---|---|---|---|
| 阈值法（传统基线） | 0.9647 | 41.24 | 7.16 |
| U-Net 2D | 0.9846 | 1.262 | 0.723 |
| U-Net 2.5D | 0.9852 | 1.193 | 0.702 |
| BANet 2D | 0.9856 | 1.166 | 0.632 |
| **BANet 2D + 3D 后处理** | **0.9858** | **1.138** | **0.545** |

三分类（背景 / 右肺 / 左肺）U-Net：前景平均 Dice **0.9791**（右 0.9796、左 0.9786），像素准确率 0.9957。

> 训练参考掩膜来自 lungmask 自动标注；详细的实验设置、统计检验与误差分析见 [docs/实验记录.md](docs/实验记录.md)，
> 论文见 [docs/基于深度学习的肺部CT肺实质区域分割.docx](docs/基于深度学习的肺部CT肺实质区域分割.docx)。

## 目录结构

```
program/
├── configs/             # YAML 配置（数据 / 模型 / 训练）
├── data/
│   ├── raw/             # 原始 DICOM / .nii.gz / .mhd（不进版本库）
│   ├── interim/         # 中间产物
│   └── processed/       # 预处理缓存 imagesTr/ masksTr/ meta/ qc_report.csv
├── src/
│   ├── data/            # DICOM 读取、重采样、增强、Dataset
│   ├── models/          # U-Net / BANet / 损失
│   ├── engine/          # 评价指标、训练循环、后处理
│   ├── infer/           # 滑动窗口、TTA、推理
│   └── utils/           # 日志、随机种子、可视化
├── scripts/             # 00_setup_env / 01_preprocess / 02_make_masks / 03_train ...
├── experiments/         # 每次运行的 cfg/log/ckpt/metrics
├── app/                 # Gradio 演示
├── docs/                # 计划、文献表、报告草稿、日志
└── tests/               # 单元测试
```

## 快速开始

```powershell
# 1) 环境（Anaconda，环境名 lungseg，Python 3.11 + torch cu121）
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\00_setup_env.ps1

# 2) 激活
conda activate lungseg

# 3) 没有真实数据时，先生成一个合成体模跑通全链路
python .\scripts\00_make_demo_data.py
python .\scripts\01_preprocess.py --src .\data\demo\dicom --mask-root .\data\demo\mask --overwrite

# 3b) 下载 LIDC-IDRI 子集（走 IDC + Google 云存储，实测 20+ MB/s）
python .\scripts\02_download_lidc.py --n 5 --list-only     # 先看选哪些
python .\scripts\02_download_lidc.py --n 200               # 约 17–24 GB，可重复执行续传

# 3c) 用 lungmask 生成肺实质掩膜（弱标签，约 6 s/例）
python .\scripts\03_make_lung_masks.py --src .\data\raw\lidc

# 3d) 图像 + 掩膜一起预处理，并出质控图
python .\scripts\01_preprocess.py --src .\data\raw\lidc --mask-root .\data\raw\lidc_masks
python .\scripts\04_visualize_case.py --sample 24

# 3e) 按病例划分数据集（自动剔除几何异常病例）
python .\scripts\05_make_splits.py --seed 42

# 3f) 训练与评估
python .\scripts\06_train.py --name unet2d --channels 1 --epochs 40
python .\scripts\07_eval.py --ckpt experiments\unet2d\best.pth --split test

# 3g) 汇总与显著性检验
python .\scripts\08_compare.py            # 跨实验对比表
python .\scripts\09_stats.py --all        # 配对 Wilcoxon
python .\scripts\11_seed_summary.py       # 3-seed mean±std

# 3h) 演示（答辩现场）
python .\app\demo.py                      # http://127.0.0.1:7860 （二分类）
python .\app\demo_mc.py                   # http://127.0.0.1:7861 （3类：背景/右肺/左肺）

# 3i) 3 类（背景/右肺/左肺）模型 —— 满足任务要求"自动分割左右肺"
python scripts\14_make_multiclass_masks.py
python scripts\15_train_mc.py --name unet3c_v2 --epochs 15
python scripts\16_eval_mc.py --ckpt experiments\unet3c_v2\best.pth --split test
python scripts\16_eval_mc.py --ckpt experiments\unet3c_v2\best.pth --split test --postprocess

# 3j) 对新 CT 推理（DICOM 序列目录 或 .nii/.nii.gz）→ 掩膜 + 体积
python scripts\17_predict.py --src "D:\ct\case001" --out predictions\case001
python scripts\17_predict.py --src D:\lidc_refine\in\LIDC-IDRI-0007\image.nii.gz
# 输出：<out>/mask.nii.gz（0=背景 1=右肺 2=左肺，1mm）、summary.json、preview.png

# 4) 真实数据：单个 DICOM 序列 / NIfTI + 掩膜 / 批量根目录
python .\scripts\01_preprocess.py --src "D:\ct\case001" --case-id case001
python .\scripts\01_preprocess.py --src .\data\raw\covid19\ct\coronacases_001.nii.gz `
    --mask .\data\raw\covid19\lung\coronacases_001.nii.gz
python .\scripts\01_preprocess.py --src .\data\raw\lidc --mask-root .\data\raw\lidc_masks --limit 5

# 5) 单元测试
python -m pytest tests -q
```

## 输出

```
data/processed/
├── imagesTr/{case}.npy   float16, 肺窗归一化到 [0,1], (Z,Y,X)
├── masksTr/{case}.npy    uint8 0/1（有掩膜时）
├── meta/{case}.json      几何、HU 统计、告警信息
└── qc_report.csv         逐病例质控表（层数、间距、HU 范围、告警）
```

## 两个已踩过的坑（写进报告可当"工程实践"）

1. **MONAI 版本与 torch 冲突**：MONAI ≥1.6 要求 torch≥2.8，`pip install` 会把已装好的
   cu121 torch 悄悄换成 PyPI 的 CPU 版，导致 `torch.cuda.is_available()` 变 False。
   `requirements.txt` 已锁 `monai<1.5`，`00_setup_env.ps1` 末尾也会强制重装 cu121 版。
2. **ITK 打不开中文路径**：SimpleITK 在含中文的 Windows 路径上读写 NIfTI 会失败，
   因此 NIfTI 一律走 nibabel，SimpleITK 只做内存中的重采样。

## 环境

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.11 | conda 环境 `lungseg` |
| PyTorch | 2.5.1 + cu121 | RTX 4050 Laptop (6 GB, sm_89) |
| MONAI | ≥1.3 | 数据变换、损失、滑动窗口推理 |
| SimpleITK / pydicom / nibabel | — | 医学影像 IO |
| 其余 | 见 `requirements.txt` | `requirements.lock.txt` 为冻结版本 |

## 当前进度

- [x] 目录骨架、依赖清单、一键环境脚本（`lungseg` 环境已装好并验证 CUDA）
- [x] 评价指标模块 + 单元测试（`tests/test_metrics.py`，20 个用例）
- [x] DICOM/NIfTI → npy 预处理 + QC 报告（`tests/test_preprocess.py`，22 个用例）
- [x] 掩膜质控模块 + 单测（`src/engine/qc.py`，8 个用例）
- [x] 合成体模生成器，可在无数据时跑通全链路
- [x] LIDC-IDRI 下载（IDC + GCS）与肺掩膜预标注（lungmask）+ 可视化
- [x] 数据划分（按病例，几何异常自动剔除）与质控记录（`docs/数据质控记录.md`）
- [ ] 人工精修 40 例金标准
- [x] 数据增强 / Dataset / 训练循环（`tests/test_train.py`，21 个用例）
- [x] U-Net 2D 基线（Dice 0.9846 / HD95 1.26 mm）
- [x] U-Net 2.5D（Dice 0.9852 / HD95 1.19 mm），见 `docs/实验记录.md`
- [x] 3D 解剖先验后处理（`src/engine/postprocess.py`，8 个用例）
- [x] BANet 边界双头（Dice 0.9856 / HD95 1.166，优于 2D 与 2.5D，p<0.05）
- [x] 3D 后处理消融（ASSD −13%~−20%）
- [x] 配对显著性检验（`scripts/09_stats.py`）
- [x] 配对显著性检验 + 3-seed 稳定性（`scripts/09_stats.py`、`11_seed_summary.py`）
- [x] TTA（`src/infer/tta.py`；结论：无收益，训练已含翻转增强）
- [x] Gradio 演示（`app/demo.py` 二分类、`app/demo_mc.py` 三分类）
- [x] **3 类模型（背景 / 右肺 / 左肺）：test 前景平均 Dice 0.9791**（`experiments/unet3c_v2/`）
- [x] 3 类后处理：ASSD 0.83→0.73、0.84→0.69 mm
- [—] ISC（层间一致性）训练（新要求下暂不要求）
- [—] 人工精修 40 例（2026-12-22 按要求取消，改用 lungmask 自动标注）
- [ ] 报告与答辩材料

> 任务要求对照见 [docs/任务要求对照检查.md](docs/任务要求对照检查.md)。

详细方案见 [docs/实现计划.md](docs/实现计划.md)。
