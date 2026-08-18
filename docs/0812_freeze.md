# 0812 — 项目暂时冻结，现状与对外接口总结

> **日期**: 2026-08-12
> **状态**: 项目暂时冻结
> **覆盖**: 异常分布现状 / EgoDex 数据集视频与 GT 对外使用接口

---

## 1. 项目状态

HAMER_and_HAWOR 项目（Dyn-HaMR vs HaWoR vs HandFlow 三管线第一人称手部重建对比评估）自 2026-08-12 起**暂时冻结**，不再进行新的实验执行与算法修改。

### 已完成的里程碑

| # | 任务 | 状态 |
|---|------|:--:|
| 1 | EgoDex 评测框架搭建 + 三算法隔离环境部署 | ✅ |
| 2 | Dyn-HaMR / HaWoR / HandFlow 全量推理（baseline 213 交集 + focal=700 消融） | ✅ |
| 3 | 深度专项指标 M1–M6 设计与计算 | ✅ |
| 4 | Dyn-HaMR 轴系 bug、HaWoR 假 MANO_LEFT 模型定位与修复 | ✅ |
| 5 | 三管线修复后全量聚合指标 + 深度分析 | ✅ |
| 6 | 三方法误差成分分解（尺度/平移/姿态） | ✅ |
| 7 | 统一口径异常分类（11 类）与归档库（506 视频） | ✅ |
| 8 | focal=700 消融实验（三管线，213 交集） | ✅ |
| 9 | 项目完整报告（PROJECT_REPORT.md, v1.0） | ✅ |

---

## 2. 当前异常分布

> 基于统一口径 11 类判据（`scripts/build_anomaly_tables_unified.py`），
> baseline（focal=736.6339 真值）与 focal=700 消融实验的对照数据。

### 2.1 异常分类定义（优先级从高到低）

| 优先级 | 类别 | phase2 标签 | 判据 |
|:---:|------|:--:|------|
| 1 | `slam_collapse` | A1 极端 | ŝ < 0.05 |
| 2 | `mirror_solution` | A6 | max(left/right neg_frac) > 0.3 |
| 3 | `chirality_error` | A5 | PA 不对称度 > 1.0 |
| 4 | `frozen_pose` | B1 | 冻结占比 > 10% |
| 5 | `depth_overestimation` | A1 轻度 | M1 rel > 200% |
| 6 | `depth_distortion` | A2 | M3 校正残差 robust-z > 3 且残差 > 2mm |
| 7 | `root_displacement` | A3 | rootrel−PA gap robust-z > 3 且 gap > 35mm |
| 8 | `traj_outlier` | C3 | ATE/rot robust-z > 3 且 ATE > 0.02m 或 rot > 3° |
| 9 | `pose_outlier` | A4 | PA-MPJPE robust-z > 3 |
| 10 | `mpjpe_outlier` | 兜底 | MPJPE robust-z > 3 且 MPJPE > 80mm |
| — | `normal` | — | 以上均未命中 |

### 2.2 Baseline 异常分布（focal=736.6339）

**总计: 123 条异常 episode → 246 渲染视频（含 single + all_methods 双模式）**

#### HaWoR: 50 条

| 类别 | 数量 |
|------|:--:|
| traj_outlier | 12 |
| depth_distortion | 8 |
| frozen_pose | 9 |
| root_displacement | 8 |
| mirror_solution | 4 |
| mpjpe_outlier | 4 |
| slam_collapse | 3 |
| pose_outlier | 2 |

#### Dyn-HaMR: 28 条

| 类别 | 数量 |
|------|:--:|
| root_displacement | 10 |
| slam_collapse | 6 |
| depth_distortion | 4 |
| traj_outlier | 3 |
| depth_overestimation | 3 |
| mpjpe_outlier | 1 |
| mirror_solution | 1 |

#### HandFlow: 45 条

| 类别 | 数量 |
|------|:--:|
| slam_collapse | 22 |
| depth_distortion | 13 |
| mpjpe_outlier | 8 |
| traj_outlier | 2 |

### 2.3 Focal=700 异常分布

**总计: 130 条异常 episode → 260 渲染视频**

与 baseline 的对照：

| 算法 | baseline | focal700 | 变化 |
|------|:--:|:--:|:--:|
| HaWoR | 50 | 52 | +2 |
| Dyn-HaMR | 28 | 30 | +2 |
| HandFlow | 45 | 48 | +3 |

### 2.4 关键结论

- **HaWoR** 异常面最稳，traj_outlier（12→14）为主要瓶颈
- **Dyn-HaMR** 主异常类为 root_displacement 和 slam_collapse，深度高估（M1 rel ~70%）是核心短板
- **HandFlow** slam_collapse（22 条）因 ViPE SLAM 尺度坍塌占主导，对焦距最敏感
- 统一口径 v3（双阈值）已过滤"统计离群但肉眼不可见"的伪异常，506 条渲染视频均有明确视觉表现

### 2.5 异常归档库路径

```
results/anomaly_unified/
├── baseline/          # 246 视频（123 条异常 × single + all_methods）
└── focal700/          # 260 视频（130 条异常 × single + all_methods）
```

---

## 3. EgoDex 数据集视频与 GT 对外使用接口

### 3.1 数据集概览

- **路径**: `data/egodex/test/`
- **规模**: ~100 类第一人称灵巧操作任务，229 条测试 episode
- **视频规格**: 1920×1080, focal=736.6339, 主点 (960, 540)
- **GT 格式**: HDF5（每 episode 一个 `.hdf5`），配对其命名 `.mp4` 视频

### 3.2 目录结构

```
data/egodex/test/
├── <task_name>/
│   ├── 0.hdf5          # Ground Truth（双手关节 + 相机轨迹 + 内参）
│   ├── 0.mp4           # 第一人称视频
│   ├── 1.hdf5
│   ├── 1.mp4
│   └── ...
└── ...
```

### 3.3 HDF5 GT 字段

每个 `.hdf5` 文件包含：

| 路径 | 形状 | 说明 |
|------|------|------|
| `camera/intrinsic` | (3, 3) | 相机内参矩阵 |
| `transforms/camera` | (N, 4, 4) | 世界←相机位姿（ARKit world frame，每帧） |
| `transforms/leftHand` | (N, 4, 4) | 左手腕世界位姿 |
| `transforms/rightHand` | (N, 4, 4) | 右手腕世界位姿 |
| `transforms/{side}{Finger}{Subpart}` | (N, 4, 4) | 各手指关节世界位姿（25 关节/手，详见 joints.py） |
| `confidences/{joint}` | (N,) | 关节置信度（可选） |

> **坐标系约定**: 所有 transforms 表达在 ARKit world 原点系，`T_world_cam` 为 c2w 矩阵（`[R_c2w | camera_center]`），**不是** inv(c2w)。

### 3.4 Python 编程接口 (`ego_eval` 包)

#### 3.4.1 数据集遍历与 GT 加载

```python
from ego_eval.egodex import list_episodes, load_episode_gt, EpisodeGT

# 列出所有 episode
episodes = list_episodes("data/egodex/test")
# 按任务白名单过滤
episodes = list_episodes("data/egodex/test", tasks=["basic_pick_place", "stack"])

# 加载单条 GT
ep = episodes[0]
print(ep.uid)             # "basic_pick_place__0"
print(ep.hdf5_path)       # 绝对路径
print(ep.mp4_path)        # 绝对路径

gt: EpisodeGT = load_episode_gt(ep)

# gt 属性:
gt.intrinsic              # (3, 3)  相机内参
gt.T_world_cam            # (N, 4, 4)  世界←相机位姿
gt.cam_centers_world      # (N, 3)  相机世界坐标
gt.hand_joints_world      # (N, 2, 21, 3)  左/右手 MANO 21 关节世界坐标 (m)
gt.hand_valid             # (N, 2)  bool 掩码
gt.confidences            # (N, 2)  腕部置信度 [0, 1]
gt.joint_map              # dict[left/right: JointMap]  MANO→EgoDex 索引映射
gt.n_frames               # 帧数
```

#### 3.4.2 GT 相机系坐标转换

```python
from ego_eval.egodex import gt_hand_joints_cam

joints_cam = gt_hand_joints_cam(gt)  # (N, 2, 21, 3) camera-frame joints
```

#### 3.4.3 关节布局

MANO 21 关节顺序（`ego_eval.egodex.joints.MANO_JOINTS`）：

```
0: wrist
1-4:   index  (MCP → PIP → DIP → TIP)
5-8:   middle (MCP → PIP → DIP → TIP)
9-12:  pinky  (MCP → PIP → DIP → TIP)
13-16: ring   (MCP → PIP → DIP → TIP)
17-20: thumb  (CM → MP → IP → TIP)
```

EgoDex → MANO 映射通过 `build_joint_map(egodex_joint_names, side)` 构建，
返回的 `JointMap.mano_to_egodex` (21,) int 数组记录每个 MANO 关节对应的 EgoDex 索引（-1 表示无对应）。

### 3.5 预测格式（与 GT 对接）

方法预测统一保存为 `.npz`，格式定义于 `ego_eval/methods/prediction_io.py`：

| 字段 | 形状 | 类型 | 说明 |
|------|------|------|------|
| `frames` | (M,) | int64 | 视频帧号 |
| `left_joints_world` | (M, 21, 3) | float64 | 左手 MANO 21 关节世界坐标 (m) |
| `right_joints_world` | (M, 21, 3) | float64 | 右手 MANO 21 关节世界坐标 (m) |
| `left_valid` | (M,) | bool | 左手有效掩码 |
| `right_valid` | (M,) | bool | 右手有效掩码 |
| `T_world_cam` | (M, 4, 4) | float64 | 可选，相机位姿（c2w，与 GT 同约定） |
| `intrinsic` | (3, 3) | float64 | 使用的相机内参 |
| `meta_json` | str | — | 元信息 JSON 字符串 |

> **注意**: 方法的世界坐标系通常与 EgoDex ARKit world 差一个 Sim(3) 变换，评测时自动对齐。

### 3.6 评测指标接口

#### 3.6.1 手部指标（`ego_eval.metrics.hand_metrics`）

```python
from ego_eval.metrics.hand_metrics import compute_hand_metrics

summary = compute_hand_metrics(pred, gt, valid=valid)
# HandMetricsSummary:
#   .mpjpe          (mm)
#   .mpjpe_rootrel  (mm)
#   .pa_mpjpe       (mm)
#   .pck_at         {20mm: 0.xx, 30mm: 0.xx, 50mm: 0.xx}
#   .pck_auc        [0, 1]
#   .num_frames
```

#### 3.6.2 相机轨迹指标（`ego_eval.metrics.traj_metrics`）

```python
from ego_eval.metrics.traj_metrics import compute_traj_metrics

summary = compute_traj_metrics(pred_T, gt_T, valid=valid)
# TrajMetricsSummary:
#   .ate_rmse_m
#   .ate_mean_m / .ate_median_m
#   .rot_err_mean_deg / .rot_err_median_deg
#   .rpe_trans_rmse_m / .rpe_rot_rmse_deg
#   .sim3_scale
```

#### 3.6.3 几何工具（`ego_eval.geometry.transforms`）

```python
from ego_eval.geometry.transforms import (
    se3_inverse,          # SE(3) 逆
    transform_points,     # 点云刚性变换
    project_points,       # 透视投影
    umeyama_sim3,         # Sim(3) Umeyama 对齐
    apply_sim3,           # Sim(3) 应用
    align_trajectory,     # 轨迹 Sim(3) 对齐
    rotation_angle_error, # 旋转角误差 (rad)
)
```

### 3.7 脚本入口速查

| 脚本 | 用途 | 示例命令 |
|------|------|------|
| `scripts/evaluate.py` | 主评测（手部 + 轨迹） | `python scripts/evaluate.py --pred_root predictions --methods dynhamr hawor handflow` |
| `scripts/analyze_depth.py` | 深度专项 M1–M6 | `python scripts/analyze_depth.py --pred_root predictions --methods dynhamr hawor handflow` |
| `scripts/render_overlay.py` | 单方法快速可视化 | `--npz predictions/hawor/uid.npz --mp4 data/egodex/test/task/0.mp4` |
| `tools/render_video.py` | 多方法 GT 对比诊断 | `python tools/render_video.py uid1 uid2 uid3` |
| `scripts/build_anomaly_tables_unified.py` | 统一口径异常分类 | 生成 `results/anomaly_unified/` 表 |
| `scripts/render_abnormal_samples.py` | 异常批量渲染 | 自动按类别目录组织 video 输出 |

### 3.8 环境依赖

```bash
# ego_eval 评测环境
conda run -n ego_eval python scripts/evaluate.py ...

# 其他算法环境（仅推理时使用，评测只需 ego_eval）
# hawor   : PyTorch3D / aitviewer 敏感
# handflow : FM denoiser 依赖
# handflow_vipe : ViPE SLAM 子进程
```

---

## 4. 附录：文件索引

### 预测结果

| 路径 | 内容 |
|------|------|
| `predictions/dynhamr/` | Dyn-HaMR baseline 225 条 npz |
| `predictions/hawor/` | HaWoR baseline 1746 条 npz |
| `predictions/handflow/` | HandFlow baseline 220 条 npz |
| `predictions_focal700/{hawor,dynhamr,handflow}/` | focal=700 消融各 213 条 npz |

### 评测结果

| 路径 | 内容 |
|------|------|
| `results/full_eval.json` | 主评测聚合（per-episode + summary） |
| `results/focal700_eval.json` | focal700 评测结果 |
| `results/depth_analysis/depth_report.json` | 深度专项 M1–M6 |
| `results/focal700_depth/depth_report.json` | focal700 深度分析 |
| `results/error_composition/composition.csv` | 误差成分分解（尺度/平移/姿态） |
| `results/anomaly_unified/baseline/` | 统一口径 baseline 异常归档库 |
| `results/anomaly_unified/focal700/` | 统一口径 focal700 异常归档库 |
| `results/hawor_frozen_cache.json` | HaWoR 冻结段全量缓存 |

### 关键脚本

| 文件 | 说明 |
|------|------|
| `scripts/evaluate.py` | 主评测聚合 |
| `scripts/analyze_depth.py` | 深度 M1–M6 分析 |
| `scripts/build_anomaly_tables_unified.py` | 统一 11 类异常分类 |
| `tools/render_video.py` | GT+多方法对比诊断渲染 |

---

*本文档为项目冻结时点快照，记录异常分布现状与对外接口，供后续接手参考。*
