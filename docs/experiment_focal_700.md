# 实验：固定 focal=700 对三算法的影响评估

> **版本**: v1.0 (2026-08-10)
> **实验类型**: 消融实验（相机内参鲁棒性）
> **执行方**: 执行 agent
> **分析方**: 文档 agent

---

## 1. 实验动机

当前三管线评测均在 `--focal 736.6339`（EgoDex 数据集 Apple 相机真值）下进行，但生产环境中手机拍摄的视频没有已知内参。本实验模拟生产场景——将所有算法的 focal 统一硬编码为 `700`（典型手机主摄的合理近似值），观察各算法对内参偏差的敏感度。

| 参数 | 真值 | 本实验值 | 相对偏差 |
|------|:---:|:---:|:---:|
| focal | 736.6339 | 700 | **−4.97%** |
| cx | 960 | 960 | 0（不变） |
| cy | 540 | 540 | 0（不变） |

> **设计原则**：700 是一个"典型的手机 focal"近似，偏差约 5%——这比各算法默认值（600/1500/688）都更接近真值，但仍有意引入一个有控偏差来探测鲁棒性。

---

## 2. 实验设计

### 2.1 整体方案

```
Baseline（已完成）: --focal 736.6339 → predictions/{dynhamr,hawor,handflow}/
Test（本次实验）:   --focal 700       → predictions_focal700/{dynhamr,hawor,handflow}/
```

只改变 focal，其余参数不变。评估时用**同一套 GT** 做对比。

### 2.2 样本选择

不需要全量重跑，选取 **20 个 episode** 覆盖以下分层：

| 分层维度 | 选择标准 | 数量 |
|----------|----------|:--:|
| **三管线交集** | dynhamr/hawor/handflow 均有有效 npz | 必需 |
| **正常样本** | 当前评测中三方法均无异常标记 | 10 |
| **Dyn-HaMR 异常** | slam_drift 或 depth_overestimation | 3 |
| **HaWoR 异常** | frozen_pose | 3 |
| **HandFlow 异常** | m2_rigid_anomaly（ViPE 坍塌） | 2 |
| **共同困难** | 跨 dynhamr/handflow 同时异常的 episode | 2 |

### 2.3 推荐 episode 清单

#### 正常样本（10 条）

这些 episode 在三管线当前评测中表现正常，用于测量 focal 偏差的"纯净"影响：

| # | uid | task | 理由 |
|---|------|------|------|
| 1 | `assemble_disassemble_furniture_bench_lamp__29` | 家具组装 | 双手操作，SLAM 正常 |
| 2 | `knead_slime__10` | 揉捏 | 近距离精细操作 |
| 3 | `lock_unlock_key__16` | 开锁 | 小物体操作 |
| 4 | `point_and_click_remote__18` | 遥控器 | 中等距离 |
| 5 | `stack_unstack_bowls__12` | 叠碗 | 重复动作 |
| 6 | `stack_unstack_cups__9` | 叠杯 | 简单堆叠 |
| 7 | `stack_unstack_tupperware__4` | 叠保鲜盒 | 日常操作 |
| 8 | `write__16` | 写字 | 精细手部动作 |
| 9 | `scoop_dump_ice__30` | 舀冰 | 手持工具 |
| 10 | `insert_remove_usb__10` | 插拔 USB | 小物体精确定位 |

#### 异常样本（10 条）

| # | uid | 类型 | 理由 |
|---|------|------|------|
| 11 | `basic_fold__2` | dynhamr depth_overestimation | M1 rel +276%，看 focal 变化是否改善/恶化 |
| 12 | `assemble_disassemble_furniture_bench_drawer__64` | dynhamr slam_drift + hawor frozen | 跨方法异常 |
| 13 | `wipe_screen__0` | dynhamr depth_overestimation | M1 rel +569%，极端深度高估 |
| 14 | `pick_place_food__28` | hawor frozen_pose | 左手冻结 53% |
| 15 | `gather_roll_dice__6` | hawor frozen_pose | 右手冻结 71% |
| 16 | `insert_remove_bagging__6` | handflow m2_rigid_anomaly + dynhamr 异常 | ŝ=0.007，共同困难 |
| 17 | `clip_unclip_papers__3` | dynhamr slam_drift | 共同困难 episode |
| 18 | `wrap_unwrap_food__3` | handflow m2_rigid_anomaly | ŝ≈0，ViPE 坍塌典型案例 |
| 19 | `stock_unstock_fridge__3` | hawor high_mpjpe | MPJPE 162mm，纯重建误差 |
| 20 | `pour__14` | dynhamr slam_collapse | ŝ=0.043，SLAM 坍塌 |

---

## 3. 执行步骤

### 3.1 目录准备

```bash
# 创建独立输出目录，不污染现有 predictions/
mkdir -p /video_check/data/lyc/HAMER_and_HAWOR/predictions_focal700/{dynhamr,hawor,handflow}
```

### 3.2 HaWoR（20 条）

```bash
# 生成 uid 文件
cat > /tmp/focal700_uids.txt << 'EOF'
assemble_disassemble_furniture_bench_lamp__29
knead_slime__10
lock_unlock_key__16
point_and_click_remote__18
stack_unstack_bowls__12
stack_unstack_cups__9
stack_unstack_tupperware__4
write__16
scoop_dump_ice__30
insert_remove_usb__10
basic_fold__2
assemble_disassemble_furniture_bench_drawer__64
wipe_screen__0
pick_place_food__28
gather_roll_dice__6
insert_remove_bagging__6
clip_unclip_papers__3
wrap_unwrap_food__3
stock_unstock_fridge__3
pour__14
EOF

# 逐条运行（HaWoR 依赖 est_focal.txt 缓存，需注意）
CUDA_VISIBLE_DEVICES=0 /video_check/data/envs/hawor/bin/python \
    /video_check/data/lyc/HAMER_and_HAWOR/scripts/run_hawor.py \
    --egodex_root /video_check/data/lyc/HAMER_and_HAWOR/data/egodex/test \
    --hawor_root /video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR \
    --out_root /video_check/data/lyc/HAMER_and_HAWOR/predictions_focal700 \
    --focal 700 \
    --uid_file /tmp/focal700_uids.txt
```

> ⚠️ **重要**：HaWoR 会写 `est_focal.txt` 缓存文件。如果某个 episode 之前跑过 `--focal 736.6339`，`est_focal.txt` 里存的是 `736.6339`，不传 `--focal` 时会读缓存而非用 fallback。但这里我们传了 `--focal 700`，会覆盖写入。**但要注意 work 目录可能已有缓存**——建议对每个 test episode 清理 work 目录或使用 `--uid_file` 逐条跑时确保每次都是全新 work 目录。

### 3.3 Dyn-HaMR（20 条）

```bash
CUDA_VISIBLE_DEVICES=1 /video_check/data/envs/ego_eval/bin/python \
    /video_check/data/lyc/HAMER_and_HAWOR/scripts/run_dynhamr.py \
    --egodex_root /video_check/data/lyc/HAMER_and_HAWOR/data/egodex/test \
    --out_root /video_check/data/lyc/HAMER_and_HAWOR/predictions_focal700 \
    --uid_file /tmp/focal700_uids.txt \
    --max_frames 900 --focal 700 --gpu 0
```

> **注意**：Dyn-HaMR 的 staging 目录（默认 `predictions_focal700/dynhamr_staging/`）中会生成 `intrins/egodex.txt`，内容为 `700 700 960.0 540.0`。20 条 episode 共享同一 staging，无需重复生成。

### 3.4 HandFlow（20 条）

```bash
CUDA_VISIBLE_DEVICES=2 /video_check/data/envs/ego_eval/bin/python \
    /video_check/data/lyc/HAMER_and_HAWOR/scripts/run_handflow.py \
    --egodex_root /video_check/data/lyc/HAMER_and_HAWOR/data/egodex/test \
    --handflow_root /video_check/data/lyc/HandFlow \
    --fm_ckpt /video_check/data/lyc/HandFlow/weights/handflow_denoiser.pt \
    --out_root /video_check/data/lyc/HAMER_and_HAWOR/predictions_focal700 \
    --uid_file /tmp/focal700_uids.txt \
    --max_frames 900 --focal 700 --gpu 0
```

---

## 4. 评估步骤

### 4.1 运行主评测

对 `predictions_focal700/` 下的三个方法分别跑 `evaluate.py`，与 baseline（`predictions/`）对比。

```bash
cd /video_check/data/lyc/HAMER_and_HAWOR

# 评估 focal=700 的结果
/video_check/data/envs/ego_eval/bin/python scripts/evaluate.py \
    --pred_root predictions_focal700 \
    --egodex_root data/egodex/test \
    --out results/focal700_eval.json
```

### 4.2 运行深度专项分析

```bash
/video_check/data/envs/ego_eval/bin/python scripts/analyze_depth.py \
    --pred_root predictions_focal700 \
    --egodex_root data/egodex/test \
    --out results/focal700_depth
```

### 4.3 对比维度

对每条 episode 逐方法计算 Δ：

| 指标 | baseline (focal=736.63) | test (focal=700) | Δ | 关注点 |
|------|:---:|:---:|:---:|------|
| **MPJPE** (mm) | B | T | T−B | 全局误差变化 |
| **PA-MPJPE** (mm) | B | T | T−B | 构型误差是否受影响 |
| **rootrel MPJPE** (mm) | B | T | T−B | 根节点稳定性 |
| **PCK-AUC** | B | T | T−B | 精度曲线变化 |
| **ATE** (m) | B | T | T−B | 相机轨迹受影响程度 |
| **rot_err** (°) | B | T | T−B | 旋转误差 |
| **sim3_scale ŝ** | B | T | T−B | **关键**：尺度是否系统性偏移 |
| **M1 HCDE** (mm) | B | T | T−B | 手-相机距离 |
| **M2 rigid** (mm) | B | T | T−B | 去尺度后误差 |

---

## 5. 预期假设

### 5.1 理论推导

focal 减少 5% 的影响链路：

```
focal: 736.63 → 700 (−5%)
  │
  ├─→ DROID-SLAM 三角化: depth ∝ focal × disparity
  │     depth 被低估 ~5% → 世界尺度放大 ~5%
  │     影响: Dyn-HaMR, HaWoR（两者都用 DROID-SLAM）
  │
  ├─→ HaMeR 检测器的透视约束（如果使用了 focal）
  │     camera-space 深度估计偏移
  │     影响: HaWoR motion_estimation, HandFlow Online HaMeR
  │
  └─→ Dyn-HaMR 弱透视+SLAM 联合优化
        两个深度源同时偏移 → 耦合效应不确定
```

### 5.2 分方法假说

| 算法 | 预期敏感度 | 假说 |
|------|:---:|------|
| **Dyn-HaMR** | **高** | SLAM 深度和弱透视深度同时受 focal 影响，联合优化的尺度链可能放大 5% 的 focal 误差。可能看到 ŝ 系统性偏移和 M1 HCDE 恶化 |
| **HaWoR** | **中** | 直估式设计使手部尺度与 SLAM 部分解耦，但 SLAM 轨迹仍受影响 → ATE 可能劣化，手部指标相对稳健 |
| **HandFlow** | **低** | HandFlow 的 FM Denoiser 直接从图像特征回归 MANO 参数，focal 不参与去噪过程。但 ViPE SLAM c2w 受 focal 影响 → 相机轨迹劣化 |

---

## 6. 输出要求

### 6.1 执行 agent 产出

1. `predictions_focal700/{dynhamr,hawor,handflow}/` — 20 条 episode 的 npz
2. `results/focal700_eval.json` — 主评测结果
3. `results/focal700_depth/` — 深度专项报告
4. 执行日志，记录各算法成功/失败数

### 6.2 文档 agent 产出

基于执行 agent 产出的结果：
1. 逐 episode 的 Δ 表（20 条 × 3 方法）
2. 聚合对比表（baseline vs focal=700）
3. 结论：各算法对 focal 偏差的鲁棒性排序
4. 生产选型建议（如果证明某个算法在无内参时更稳健）

---

## 7. 注意事项

1. **不要覆盖 baseline npz**：必须输出到独立的 `predictions_focal700/` 目录
2. **评估时用同一 GT**：GT 数据不变，只换预测 npz 的路径
3. **HaWoR 的 est_focal.txt 缓存**：确保每个 test episode 的 work 目录干净，避免读到旧缓存
4. **GPU 分配**：可多卡并行（HaWoR/Dyn-HaMR/HandFlow 用不同 GPU），缩短实验时间
5. **失败的 episode 记录**：如果某条 700 下失败但 736 下成功，这也是有价值的信号
6. **全量评估的可选性**：如果 20 条的结果显示出明显的模式（如某算法几乎不受影响），可决定是否扩展到全量

---

*本实验方案由文档 agent 设计，2026-08-10。*
