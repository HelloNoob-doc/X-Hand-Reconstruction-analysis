# HAMER_and_HAWOR 项目完整报告

> **版本**: v1.0 (2026-08-10)  
> **项目周期**: 2026-08-04 至 2026-08-10  
> **文档类型**: 阶段性项目总结报告  
> **覆盖范围**: 项目建立 → 三管线全量推理 → 双算法级 Bug 定位与修复 → HandFlow 集成 → 修复后全量评估 → 深度专项分析 → 误差成分分解 → 异常归档库建立

---

## 目录

1. [项目背景与动机](#1-项目背景与动机)
2. [项目结构](#2-项目结构)
3. [三个算法概览](#3-三个算法概览)
4. [评测框架](#4-评测框架)
5. [指标体系](#5-指标体系)
6. [踩坑全记录](#6-踩坑全记录)
7. [实验结果](#7-实验结果)
8. [误差分析与异常分类](#8-误差分析与异常分类)
9. [结论与后续计划](#9-结论与后续计划)
10. [经验教训](#10-经验教训)

---

## 1. 项目背景与动机

### 1.1 问题起源

项目起源于生产环境中观察到的 **Dyn-HaMR 手部重建深度异常**：重建出的手部与相机之间的距离明显不符合物理常识（手部被推到离相机极远处），导致渲染/下游使用时出现手部畸变。

### 1.2 初始假设

- **Dyn-HaMR 机理缺陷**：Dyn-HaMR 使用"弱透视手部深度 + SLAM 背景深度"联合优化恢复度量尺度，两类深度误差叠加可能导致手部深度系统性偏离真值；
- **HaWoR 对照方案**：HaWoR 直接估计真实尺度手部几何、与 SLAM 解耦，理论上可规避该耦合误差。

### 1.3 项目目标

1. 在 **EgoDex** 数据集（第一人称灵巧操作视频，1920×1080，focal=736.6339，主点 (960, 540)，带 GT 双手 21 关节与相机轨迹）上对多个方法做同口径定量对比；
2. 定位 Dyn-HaMR 深度异常的根因（真实性、机理、严重度）；
3. 后期扩展 **HandFlow**（生成式 Flow Matching）加入对比，形成"优化式 vs 直估式 vs 生成式"三范式谱系；
4. 最终产出完整的根因分析与对比实验文档。

### 1.4 分工模式

- **执行 agent**：实验执行、算法代码修复、批跑调度；
- **文档 agent**：只读监督、独立复算校验、问题汇报，后期转为算法原理阅读与结果分析文档撰写。

---

## 2. 项目结构

### 2.1 工作区目录布局

工作区根目录：`/video_check/data/lyc/HAMER_and_HAWOR/`

```
HAMER_and_HAWOR/
├── configs/                     # 配置文件
├── data/egodex/test/            # EgoDex 测试集（~100 类任务，229 条 episode）
│   └── <task>/<idx>.mp4 + GT   # MP4 视频 + HDF5 GT
├── ego_eval/                    # 评测 Python 包
│   ├── egodex/                  # GT 数据加载器
│   ├── geometry/                # SE(3)/Sim(3) 变换工具
│   ├── methods/                 # 预测 I/O
│   └── metrics/                 # 手部 & 轨迹指标
├── predictions/                 # 统一格式预测 npz 文件
│   ├── dynhamr/                 # 225 条（229 中 4 条 run_opt 失败）
│   ├── hawor/                   # 1746 条（含单手 episode）
│   └── handflow/                # 220 条
├── scripts/                     # 运行与转换脚本
│   ├── run_hawor.py             # HaWoR 驱动（管线直写统一 npz）
│   ├── run_dynhamr.py           # Dyn-HaMR 驱动
│   ├── convert_dynhamr_out.py   # Dyn-HaMR 格式转换
│   ├── run_handflow.py          # HandFlow 驱动
│   ├── handflow_demo_wrapper.py # HandFlow demo 包装器
│   ├── convert_handflow_out.py  # HandFlow 格式转换
│   ├── run_all.py               # 批调度脚本（GPU 分片+断点续跑）
│   ├── evaluate.py              # 主评测聚合脚本
│   ├── analyze_depth.py         # 深度专项指标 M1-M6
│   ├── plot_depth.py            # 深度分析可视化
│   ├── postfix_axis_fix.py      # Dyn-HaMR 轴系 postfix 修复
│   ├── render_overlay.py        # 单方法快速验证渲染
│   ├── build_anomaly_tables.py  # 异常分布表生成
│   └── render_abnormal_samples.py # 异常样例批量渲染
├── tools/                       # 辅助工具
│   ├── render_video.py          # 多方法对比诊断渲染
│   ├── render_check.py          # 渲染检查
│   └── ablation_flip_algebra.py # HaWoR 镜像消融验证
├── results/                     # 所有结果输出
│   ├── full_eval.json           # 主评测聚合结果
│   ├── depth_analysis/          # 深度专项报告 (depth_report.json + per_task.csv)
│   ├── render_check/{normal,abnormal}/  # 渲染输出自动分类
│   ├── error_composition/       # 误差成分分解
│   ├── abnormal_samples/        # 异常样例归档库（140 个视频）
│   └── hawor_frozen_cache.json  # HaWoR 冻结段全量缓存
├── schedules/                   # 分片批跑脚本与日志
└── docs/                        # 工作记录与本文档
```

### 2.2 统一预测格式 (npz 字段约定)

```python
frames                  (T,)      int          # 帧号
left_joints_world       (T, 21, 3) float64     # 左手 MANO 21 关节世界坐标 (m)
right_joints_world      (T, 21, 3) float64     # 右手 MANO 21 关节世界坐标 (m)
left_valid              (T,)      bool         # 左手有效掩码
right_valid             (T,)      bool         # 右手有效掩码
T_world_cam             (T, 4, 4) float64     # ★ 直接存 c2w: [R_c2w | 相机中心]
intrinsic               (3, 3)    float64     # 相机内参
meta_json               str                    # 元信息 JSON 字符串
```

> **关键约定**：`T_world_cam` 直接存储 c2w 矩阵（`[R_c2w | camera_center]`），**不是** `inv(c2w)`。渲染/评测侧投影公式：`p_cam = (p_world − c) @ R_c2w`。wrist 索引 = 0（MANO 布局）。

### 2.3 环境体系

原则：**每算法一个隔离 conda 环境（均 Python 3.10），subprocess 调用，跨环境只传 npz**，避免版本污染。

| 环境名称 | 服务对象 | 选择理由 |
|----------|----------|----------|
| `hawor` | run_hawor.py、HaWoR demo、MANO 前向验证 | PyTorch3D/aitviewer 版本敏感 |
| `ego_eval` | run_dynhamr.py、evaluate、深度分析、批调度 | 通用 numpy/torch 分析与 Dyn-HaMR 优化栈 |
| `handflow` | run_handflow.py、HandFlow demo | FM denoiser 依赖与前者冲突 |
| `handflow_vipe` | ViPE SLAM 子进程 | HandFlow 内部约定，单独隔离 |

### 2.4 批调度系统

`run_all.py` 提供 GPU 分片批跑能力：
- 按 GPU 分片：`--gpus 1 2 3 5 6 7`
- 断点续跑：npz 已存在即自动跳过
- 日志集中：`schedules/logs/`
- 支持方法开关：`--skip_handflow` / `--skip_hawor` / `--skip_dynhamr`

### 2.5 双模式渲染体系

| 特性 | `scripts/render_overlay.py` | `tools/render_video.py` |
|------|----------------------------|------------------------|
| **用途** | 单方法跑完快速目视检查 | GT + 多方法横向对比诊断 |
| **骨架颜色** | 红=左手 / 绿=右手 | 绿=GT / 红=Dyn-HaMR / 橙=HaWoR / 青=HandFlow |
| **特性** | — | HaWoR 冻结段 FROZEN 红框标记、normal/abnormal 自动分类 |
| **输出** | `predictions/<method>/<uid>_overlay.mp4` | `results/render_check/<normal\|abnormal>/videos/` |
| **用法** | `--npz --mp4` 参数 | 直接传 uid 列表 |

---

## 3. 三个算法概览

三种方法构成"优化式 vs 直估式 vs 生成式"的三范式谱系。

| 方法 | 范式 | 仓库位置 | 相机估计 | 度量尺度来源 |
|------|------|----------|----------|--------------|
| **Dyn-HaMR** | 优化式 | `Dyn-HaMR-Vipe/Dyn-HaMR-vipe` | DROID-SLAM | 弱透视深度 + SLAM 深度联合优化 |
| **HaWoR** | 直估式 | `do-as-i-do/.../HaWoR` | 自带 DROID-SLAM | 单帧直接估计真实尺度 |
| **HandFlow** | 生成式 | `lyc/HandFlow` | ViPE | 生成模型直出 + SLAM 提升 |

### 3.1 Dyn-HaMR（优化式）

```
视频 → HaMeR 逐帧检测
     → DROID-SLAM 相机轨迹
     → 弱透视手部深度 + SLAM 背景深度联合优化（root_fit → smooth_fit）
     → MANO 参数输出
```

- **关键特性**：将手部深度估计问题转化为优化问题，通过最小化弱透视重建误差与 SLAM 深度一致性约束，联合优化手部位置与尺度
- **潜在弱点**：弱透视假定深度范围有限，SLAM 尺度与手部深度尺度的耦合可能导致度量尺度偏差
- **注意**：其 `cameras.json` 为 **y-up z-back 轴系**（相机前方 z < 0），需转换到 OpenCV z-forward 约定

### 3.2 HaWoR（直估式）

```
视频 → detect → track → reconstruct (HaMeR 系)
     → SLAM 提升相机系
     → world-space infiller 补全缺失帧
     → MANO 输出
```

- **关键特性**：直接从图像回归真实尺度的手部参数，与 SLAM 相机轨迹解耦
- **左手路径**：翻图 → 右手模型推理 → 镜像还原（forward 内 tx 取反 + 中心还原、pose 轴角 y/z 分量取反）→ `run_mano_left` 过左手 MANO 模型
- **镜像链路**：经验证自洽且必需（镜像恒等式 `f_left(conj(pose), t) = M·f_right(raw, M·t)` 残差 0.0000m）

### 3.3 HandFlow（生成式）

```
视频 → Online HaMeR (ViT-H 在线检测+跟踪)
     → 图像特征 + 2D 骨架（多模态条件）
     → Rectified Flow Denoiser (Flux 式双流 Transformer)
        整段序列一次性去噪，逐帧直接回归 MANO 参数 (pose 48D + trans 3D)
     → MANO FK → 相机系关节 → ViPE SLAM c2w → 世界系
```

- **关键特性**：Flow Matching 生成模型，利用条件流在 MANO 参数空间中逐步去噪
- **左手支持**：模型仅用右手训练，通过"输入翻转（图像+landmarks+cx）→ 右手空间推理 → 输出镜像（pose 轴角 y/z 取反 + trans x 取反）"实现，经历 v1~v7 七版迭代
- **已知限制**：左手需重新提取 image_tokens（5.8s vs 右手 0.2s），ViPE 部分 episode 存在尺度崩溃

---

## 4. 评测框架

### 4.1 EgoDex 数据集

- **规模**：~100 类第一人称灵巧操作任务，229 条测试 episode
- **视频规格**：1920×1080，focal=736.6339，主点 (960, 540)
- **GT 标注**：HDF5 格式，包含双手 MANO 21 关节世界坐标（wrist=j0）和相机轨迹 `T_world_cam`
- **任务类别**：涵盖 pick & place、assembly、cooking、washing、card games 等 ~100 类日常操作

### 4.2 评测包架构 (`ego_eval/`)

```
ego_eval/
├── egodex/
│   ├── dataset.py     # GT 加载（load_episode_gt）
│   └── joints.py      # MANO 21 关节定义
├── geometry/
│   └── transforms.py  # SE(3) 逆、Sim(3) Umeyama、投影
├── methods/
│   └── prediction_io.py # 预测 npz 加载
└── metrics/
    ├── hand_metrics.py  # MPJPE、PA-MPJPE、PCK
    └── traj_metrics.py  # ATE、旋转误差、RPE
```

---

## 5. 指标体系

### 5.1 主评测指标

**手部指标**（`hand_metrics.py`，计算于 Sim(3) 对齐后）：

| 指标 | 定义 | 单位 |
|------|------|------|
| **W MPJPE** | Umeyama Sim(3) 对齐后的逐关节平均位置误差 | mm |
| **PA-MPJPE** | 逐帧 Procrustes 相似对齐后的位置误差 | mm |
| **rootrel MPJPE** | 腕部归零（root-relative）后的位置误差 | mm |
| **PCK@20/30/50mm** | 在各阈值下的正确关键点百分比 | — |
| **PCK-AUC** | PCK 曲线下归一化面积（积分上限 50mm） | — |
| **ŝ (sim3_scale)** | 逐手 Sim(3) 拟合尺度（pred→GT, `g ≈ ŝ·R·p + t`） | — |

**相机轨迹指标**（`traj_metrics.py`，Sim(3) 对齐）：

| 指标 | 定义 | 单位 |
|------|------|------|
| **ATE** | 对齐后相机中心绝对轨迹误差（RMSE/Mean/Median） | m |
| **rot_err** | 逐帧测地旋转误差 | ° |
| **RPE** | 相对位姿误差（平移+旋转） | m / ° |

### 5.2 深度专项指标 M1-M6

> **设计动机**：Sim(3) 对齐的均匀尺度 s 会吸收纯尺度形态误差，导致 W MPJPE 对度量深度误差"盲视"。投影又是尺度不变的，2D 叠加图同样看不出距离问题。因此必须配系内不变量指标交叉验证。

| 指标 | 定义 | 作用 |
|------|------|------|
| **M1 HCDE** | 手-相机距离误差：预测系内 `∥wrist − camera∥` 与 GT 系内距离之差 | 距离问题的核心证据（系内不变量） |
| **M2 W-MPJPE-Rt** | 固定 scale=1 的刚体对齐 MPJPE（与含尺度 Sim(3) 版对比） | 暴露 Sim(3) 吸收掉的尺度误差 |
| **M3 CDE** | 相机系 wrist 深度 z 误差（含 ŝ 校正版） | 分离"纯尺度"与"剩余深度畸变" |
| **M4** | 相对误差 vs 真实距离的相关性（散点+分箱+回归） | 检验弱透视机理 |
| **M5** | ŝ 与 M1 交叉统计 + ŝ 分布直方图 | 验证误差的全局尺度性 |
| **M6** | 预测相机系 z≤0 帧占比 | 镜像异常哨兵 |

配套可视化 V1~V6：距离时序、M4 散点、无尺度对齐 3D 轨迹、配对散点、ŝ 直方图、逐手深度时序。输出至 `results/depth_analysis/`。

### 5.3 指标关系与使用建议

```
M1  + M2  → 证明距离问题存在
M4  + r   → 证明为全局尺度性（非逐帧距离相关）
M2 vs W MPJPE → 揭示 Sim(3) 对齐的盲区
hawor vs dynhamr 对比 → 体现缓解程度
M6 → 镜像异常哨兵（已证实 dynhamr 侧为轴系假象）
```

---

## 6. 踩坑全记录

### 6.1 Dyn-HaMR 转换器轴系 Bug（项目最大数据事故）

- **现象**：M6 报告"右手 98.2% 帧在相机背后"——物理上不可能
- **根因**（两处叠加）：
  1. `cameras.json` 为 y-up z-back 轴系（相机前方 z<0），转换器原样写入，评测按 OpenCV z-forward 解读
  2. 转换器对左手做整体点反演，而仓库约定只翻 x 轴——全反演恰好把左手 z 翻正，造成"左手正常/右手全错"不对称假象
- **修复**：数学等价 postfix (`postfix_axis_fix.py`)，逐条 1e-9 核验，旧数据备份
- **修复后效果**：M6 neg_frac 98.2%→1.6%/1.8%，ŝ 中位 0.187→0.763，MPJPE 72.2→40.1mm，PCK-AUC 0.142→0.402
- **全量重跑后**：M6 进一步降至 0.3%/0.3%，相机轨迹大幅改善

### 6.2 HaWoR 左手异常（含一次误修）

- **症状**：左手被放到画面右侧贴住右手，腕间距中位 174mm，21% episode 双手重叠，左手 ŝ 0.31 vs 右手 0.70
- **三层审计**：npz 层 → 实验脚本层 → HaWoR 源码层
- **误修教训**：注释 `pred_cam[...,1]*=-1` —— 判据用 trans(root) 投影对比 GT wrist，差 `R@δ≈0.1m`（~200px），指标被系统偏移污染
- **真根因**：`MANO_LEFT.pkl` 是 MANO_RIGHT 的完全拷贝（md5sum 相同），rest wrist 均为 x=+0.096
- **修复**：替换为真左手模型（rest wrist x=−0.096），镜像恒等式残差 0.25m→0.0000m
- **误修回滚**：GT 实验证明原版镜像逻辑正确且必需（左手腕投影 12.3px vs 误修 180.7px）

### 6.3 `T_world_cam` 约定坑

项目约定 `T_world_cam` 直接存 c2w。集成 handflow 时误写 `inv(c2w)`，导致渲染偏移 200–1000px 且随帧累积。教训：集成新算法前先读既有转换脚本。

### 6.4 HaWoR 部署期三坑

| 坑 | 修复 |
|----|------|
| `hawor_slam.py` 中 `video_folder` 未定义（5 处） | 统一替换为 `seq_folder` |
| `eglInitialize failed (0x3001)`（无头服务器） | 创建 NVIDIA EGL vendor 配置 |
| demo.py ffmpeg 找不到 PNG 帧 | aitviewer 已直出视频时直接复制 |

### 6.5 HandFlow 集成五坑

1. `--vipe_env` 参数透传 → wrapper 过滤私有参数
2. `TORCH_HOME` 覆盖导致 gdown 下载失败 → 移除覆盖
3. betas 维度 `(1,T,10)` 未处理 → 新增分支
4. subprocess 不继承 `MANO_ROOT` → 显式注入 fallback
5. `inv(c2w)` 事故 → 改为直接存 c2w

### 6.6 环境类通用坑

- Conda 环境迁移后 `conda run -n` 失效（建软链接 / 直接调用解释器）
- `depth_report.json` 的 M1 字段名为 `rel_signed_mean`
- OpenCV 画线前须过滤 NaN/溢出坐标
- `--cleanup_after` 虽省磁盘，但会使 bug 修复失去"重转换"退路

---

## 7. 实验结果

### 7.1 各方法 npz 总量

| 方法 | npz 数量 | 备注 |
|------|:--------:|------|
| Dyn-HaMR | 225 | 4 条 run_opt 失败（stool__24/41、legos__14/23） |
| HaWoR | 1746 | 全量（含单手 episode） |
| HandFlow | 220 | 全量 |

### 7.2 手部指标（全量评估）

| 指标 | Dyn-HaMR (225 eps) | HaWoR (1746 eps) | HandFlow (220 eps) |
|------|:-----------:|:--------:|:-----------:|
| **MPJPE** (mm) | **40.38** | 58.67 | 70.97 |
| MPJPE left / right (mm) | 39.30 / 43.11 | 58.57 / 59.92 | 76.76 / 71.48 |
| **rootrel MPJPE** (mm) | **46.37** | 59.88 | 70.82 |
| **PA-MPJPE** (mm) | **12.34** | 33.07 | 33.50 |
| **PCK-AUC** | **0.402** | 0.179 | 0.150 |

### 7.3 相机轨迹指标

| 指标 | Dyn-HaMR | HaWoR | HandFlow |
|------|:--------:|:-----:|:---------:|
| **ATE** (m) | 0.0065 | 0.0108 | **0.0054** |
| **rot_err** (°) | **0.58** | 2.16 | 0.82 |

### 7.4 深度专项指标 (M1-M6)

| 指标 | Dyn-HaMR | HaWoR | HandFlow |
|------|:--------:|:-----:|:---------:|
| **M1 HCDE signed** | +342mm | +71mm | +61mm |
| **M1 HCDE rel** | +96.8% | +21.2% | +18.4% |
| **M2 sim3 / rigid** (mm) | 40.4 / 206.8 | 58.7 / 248.6 | 71.0 / **13193** ⚠️ |
| **M3 corr epmed** | 220.9mm | 179.3mm | 225.3mm |
| **M4 slope / r** | +0.089 / +0.001 | −0.874 / −0.292 | −1.204 / −0.509 |
| **M5 ŝ 中位 / corr(ŝ, M1)** | 0.762 / −0.395 | 0.741 / +0.007 | 0.718 / −0.071 |
| **M6 L/R neg_frac** | 0.3% / 0.3% | 1.0% / 0.3% | 0.0% / 0.0% |

### 7.5 核心发现

1. **Dyn-HaMR 手部精度全面领先**：
   - PA-MPJPE 12.34mm 为 HaWoR 的 37%、HandFlow 的 37%
   - PCK-AUC 0.402 为第二名（HaWoR 0.179）的 2.2 倍
   - 相机旋转最优（rot_err 0.58°）

2. **HaWoR 左手修复后表现正常**：
   - MPJPE 58.67mm，左右手对称（58.57 vs 59.92）
   - 较旧版假模型时代（~78mm）大幅改善

3. **HandFlow 误差画像独特**：
   - MPJPE 较高（70.97mm）但 PA-MPJPE 与 HaWoR 接近（33.50 vs 33.07）
   - 表明误差主要来自全局尺度/平移，局部姿态精度与 HaWoR 相当

4. **深度/尺度高估是 Dyn-HaMR 当前最大短板**：
   - M1 HCDE +342mm（rel +96.8%），远高于其他方法
   - M2 rigid 206.8mm 表明去掉 Sim(3) 尺度吸收后误差放大 5 倍
   - 指向 DROID-SLAM 度量尺度与弱透视深度耦合

---

## 8. 误差分析与异常分类

### 8.1 误差成分分解（阶段二 D2）

将 M2_rigid（刚体对齐总误差）近似分解为三成分：

```
M2_rigid − W MPJPE    → 尺度成分（Sim(3) 吸收掉的部分）
W MPJPE − PA-MPJPE    → 平移成分（全局旋转/平移残余）
PA-MPJPE              → 姿态成分（纯构型/姿态误差）
```

**帧数加权核心结果**（full 口径）：

| 方法 | 尺度成分 | 平移成分 | 姿态成分 | ŝ 中位 |
|------|:------:|:------:|:------:|:------:|
| **Dyn-HaMR** | **37.5%** | 38.4% | 24.1% | 0.762 |
| **HaWoR** | 16.0% | 36.3% | **47.7%** | 0.742 |
| **HandFlow** | 29.1%* | 26.8% | 44.2%* | 0.720 |

> *HandFlow 未裁剪均值被 21 条尺度坍塌 episode 支配；裁剪后（rigid≤500mm）为 scale 16.7% / trans 31.2% / pose 52.2%。

**三种截然不同的误差画像**：

1. **Dyn-HaMR = "尺度+平移"型**：尺度成分三方法最高，22.2% 帧在尺度主导 episode 中（重尾分布），但姿态成分最低（24.1%）
2. **HaWoR = "姿态"型**：误差近一半来自关节内部构型，尺度成分最小（16.0%），验证"与 SLAM 解耦"设计收益
3. **HandFlow = 双峰分布**：主体为"姿态"型，但叠加重尾——9.5% episode 尺度坍塌（ŝ<0.05），贡献几乎全部米级误差

### 8.2 异常分布分析

在可比口径（三管线交集 213 条）下的互斥分类结果：

| 算法 | 评测范围 | 异常数 | 异常率 | 主分类 |
|------|:---:|:---:|:---:|------|
| **Dyn-HaMR** | 225 | 34 | 15.1% | slam_drift 20 · slam_collapse 6 · depth_overestimation 4 · hand_pose_error 4 |
| **HandFlow** | 220 | 21 | 9.5% | m2_rigid_anomaly 21（全部 ŝ<0.05, 无独立 high_mpjpe） |
| **HaWoR** | 213 | 15 | 7.0% | frozen_pose 13 · high_mpjpe 2 |

**分类规则**（优先级互斥）：

| 优先级 | 类别 | 判定条件 |
|:---:|------|------|
| 1 | `slam_collapse` | ŝ < 0.05（轨迹坍塌） |
| 2 | `depth_overestimation` | ŝ ≥ 0.05 且 M1 rel > 200% |
| 3 | `slam_drift` | ŝ ≥ 0.05 且 ATE > 0.015m 或 rot_err > 2° |
| 4 | `hand_pose_error` | PA-MPJPE > 15mm |
| — | `frozen_pose`（HaWoR） | 冻结帧占比 > 10% |
| — | `high_mpjpe` | MPJPE > 150mm |

### 8.3 异常样例归档库

按「算法 → 错误类型 → 渲染模式」三层组织，共 **140 个视频**（70 条异常 × 2 模式）：

```
results/abnormal_samples/
├── dynhamr/
│   ├── slam_collapse/{single,all_methods}/        # 6+6
│   ├── depth_overestimation/{single,all_methods}/ # 4+4
│   ├── slam_drift/{single,all_methods}/           # 20+20
│   └── hand_pose_error/{single,all_methods}/      # 4+4
├── handflow/
│   ├── m2_rigid_anomaly/{single,all_methods}/     # 21+21
│   └── high_mpjpe/                                # 空（记录结论）
└── hawor/
    ├── frozen_pose/{single,all_methods}/          # 13+13
    └── high_mpjpe/{single,all_methods}/           # 2+2
```

### 8.4 关键异常发现

1. **Dyn-HaMR 76% 异常（26/34）与 SLAM/尺度直接相关**：slam_drift（20 条）为最大类，与视频长度正相关（平均 518 帧 vs 全局 354 帧）
2. **HandFlow 高 MPJPE 完全由 ViPE 轨迹尺度坍塌解释**：12 条 MPJPE>150mm 全部落在 21 条 ŝ<0.05 内，不存在独立的手部姿态短板
3. **HaWoR 冻结段**为正式缺陷：world-space infiller 对检测丢失段填入默认位姿但标记 valid=True，交集 13 条/全量 194 条（长尾分布，全局冻结帧仅占有效帧 1.56%）
4. 存在 **9 条跨 dynhamr/handflow 的共同困难 episode**（basic_fold、insert_remove_bagging 等），为根因分析优先样本

---

## 9. 结论与后续计划

### 9.1 已完成工作

| # | 任务 | 状态 |
|---|------|:--:|
| 1 | EgoDex 评测框架搭建与三算法环境部署 | ✅ |
| 2 | Dyn-HaMR / HaWoR 全量首跑与指标评测 | ✅ |
| 3 | 深度专项指标 M1-M6 设计与实现 | ✅ |
| 4 | Dyn-HaMR 轴系 bug 定位与修复（含全量重跑） | ✅ |
| 5 | HaWoR 假 MANO_LEFT 模型 bug 定位与修复 | ✅ |
| 6 | HandFlow 算法集成（含左手支持 v1~v7） | ✅ |
| 7 | 三管线修复后全量聚合指标与深度分析 | ✅ |
| 8 | 三管线异常分布分析与异常样例归档库（140 视频） | ✅ |
| 9 | 三方法误差成分分解（尺度/平移/姿态） | ✅ |
| 10 | 错误类型学 v0（A 几何 × B 时序 × C 归因） | ✅ |
| 11 | 四合一可视化抽样（10 个三管线齐全 episode） | ✅ |

### 9.2 待办事项

| # | 任务 | 优先级 |
|---|------|:--:|
| 1 | 排查 4 个 Dyn-HaMR 失败 episode（run_opt rc=1） | 高 |
| 2 | 排查 HandFlow ViPE 尺度坍塌根因（21 条 ŝ<0.05） | 高 |
| 3 | Dyn-HaMR 深度高估根因分析定稿（DROID 尺度 × 弱透视耦合） | 高 |
| 4 | 各方案效果评估报告（per-task/逐手/序列长度分层） | 中 |
| 5 | 阶段 C 中间产物重跑验证（5~10 条，保留 DROID disps） | 中 |
| 6 | 论文级结果表撰写 | 低 |
| 7 | HaWoR infiller 冻结段修复/上报 | 低 |

### 9.3 核心结论

1. **Dyn-HaMR 综合最优**：手部精度（PA-MPJPE 12.34mm）和相机旋转（rot_err 0.58°）全面领先，是当前 EgoDex 上首选手部重建方法
2. **深度/尺度高估是其最大短板**：M1 HCDE +342mm（+96.8%），需在后续版本中改进 SLAM 尺度传导机制
3. **HaWoR 的直估式设计在尺度稳健性上占优**：尺度误差最小（16.0%），姿态精度（PA-MPJPE 33.07mm）是其天花板
4. **HandFlow 作为新范式具潜力**：姿态精度与 HaWoR 接近，当前瓶颈在 ViPE 尺度估计，手部去噪模型本身无独立短板
5. **工程层面验证了多算法对比项目的最佳实践**：隔离环境 + subprocess + 统一 npz 交换 + 系内不变量交叉验证 + Sim(3) 盲区意识

---

## 10. 经验教训

### 10.1 方法论

1. **Sim(3) 对齐是双刃剑**：均匀尺度 s 吸收纯尺度误差，W MPJPE 对度量深度问题"盲视"。必须配系内不变量指标（M1 HCDE）交叉验证
2. **MANO/HMR 平移验证必须用 wrist(joint0) 投影对比 GT**，不能用 trans/root 投影（差 `R@δ≈0.1m`）
3. **怀疑镜像链路时先做 rest pose 检验 + md5 校验模型文件**，假模型能伪造出一切"镜像逻辑错误"的表象
4. **修复上游源码前先构造可复算的数值判据**，修复后回归——判据本身的正确性至关重要

### 10.2 工程

1. **每算法一个隔离环境 + subprocess + npz 交换**是多算法对比项目避免依赖污染的可靠模式
2. **`--cleanup_after` 虽省磁盘但危险**：会使 bug 修复失去"重转换"退路，批跑建议保留优化产物
3. **集成新算法前先读既有转换脚本的 convention**（如 `T_world_cam` 语义），勿想当然
4. **第三方模型文件不要信任文件名**，`md5sum` 对照后再用
5. **subprocess 注意环境变量继承**（非 login shell 会丢失 `.bashrc` 中变量）

---

## 附录

### A. 分篇日志索引

| 文件 | 内容 |
|------|------|
| `0806-1.md` | HandFlow 集成调试记录（五坑修复） |
| `0806-2.md` | 单视频全链路测试与双模式渲染体系 |
| `0806-3.md` | HandFlow 左手支持 v1~v7 迭代 |
| `0806-4.md` | HaWoR 部署与 Bug 修复（EGL/video_folder/ffmpeg） |
| `0806-5.md` | Dyn-HaMR 相机来源修复（cameras.json → cam_R/cam_t） |
| `0806-6.md` | 项目总记录：搭建、环境选择、HaWoR 左手完整排查史 |
| `0807.md` | Dyn-HaMR 全量重跑与三管线全量对比 |
| `0810-1.md` | 三管线异常分布分析与异常样例归档库 |
| `depth_analysis_metric_spec.md` | 深度/距离异常分析指标规范 M1-M6 |
| `phase1_project_report.md` | 阶段一完整项目文档（v0.3 汇总） |
| `phase2_plan.md` | 阶段二规划（根因分析+错误类型学） |
| `phase2_d2_error_composition.md` | 阶段二 D2：三方法误差成分分解 |

### B. 关键文件路径

| 文件 | 路径 |
|------|------|
| 主评测聚合 | `results/full_eval.json` |
| 深度专项报告 | `results/depth_analysis/depth_report.json` |
| 逐任务深度表 | `results/depth_analysis/per_task.csv` |
| 误差成分分解 | `results/error_composition/composition.csv` |
| 异常归档库 | `results/abnormal_samples/` |
| HaWoR 冻结缓存 | `results/hawor_frozen_cache.json` |
| Dyn-HaMR 旧数据备份 | `predictions/dynhamr_axisbug_v1_backup/` |

### C. 复跑命令速查

```bash
# 主评测
/视频路径/envs/ego_eval/bin/python scripts/evaluate.py

# 深度专项分析
/视频路径/envs/ego_eval/bin/python scripts/analyze_depth.py

# 异常分布表
/视频路径/envs/ego_eval/bin/python scripts/build_anomaly_tables.py

# 异常批量渲染
/视频路径/envs/ego_eval/bin/python scripts/render_abnormal_samples.py

# 单方法快速验证
/视频路径/envs/ego_eval/bin/python scripts/render_overlay.py \
    --npz predictions/<method>/<uid>.npz \
    --mp4 data/egodex/test/<task>/<idx>.mp4

# 多方法对比诊断
/视频路径/envs/ego_eval/bin/python tools/render_video.py <uid1> <uid2> ...
```

---

*本报告由文档 agent 基于项目内 12 篇分篇文档、评测代码、实验结果与项目记忆汇总整理，2026-08-10 定稿 v1.0。*
