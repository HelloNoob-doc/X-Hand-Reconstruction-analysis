# HAMER_and_HAWOR 项目第一阶段文档

> **版本**:v0.3(异常分布分析与归档库建成,2026-08-10)
> **覆盖范围**:项目建立 → Dyn-HaMR / HaWoR 双方法全量首跑与指标评测 → 深度专项分析 → 两个算法级 bug 定位与修复 → HandFlow 集成 → Dyn-HaMR 全量重跑 → 三方法修复后全量聚合指标与深度分析 → 三管线异常分布分析与异常样例归档库
> **未覆盖**(后续回填,文中以 ⏳ 标记):根因分析定稿、HandFlow ViPE 尺度坍塌排查、Dyn-HaMR 4 个失败 episode 排查
> **本文档定位**:不是 README,而是项目全过程的完整记录——建立动机、架构决策、算法原理、评测体系、所有踩坑与教训。分篇日志见 `0806-1`~`0806-6`、`0807`、`0810-1`,本文为汇总稿。

---

## 1. 项目背景与建立动机

### 1.1 问题起源:Dyn-HaMR 的手-相机距离异常

项目起源于生产环境中观察到的 **Dyn-HaMR 手部重建深度异常**:重建出的手部与相机之间的距离明显不符合物理常识(手部被推到离相机极远处),导致渲染/下游使用时出现手部畸变。

初始假设:

- **Dyn-HaMR 机理缺陷**:Dyn-HaMR 用"弱透视手部深度 + SLAM 背景深度"联合优化恢复度量尺度,两类深度误差叠加可能导致手部深度系统性偏离真值;
- **HaWoR 对照方案**:HaWoR 直接估计真实尺度手部几何、与 SLAM 解耦,理论上可规避该耦合误差。

### 1.2 项目目标

1. 在 **EgoDex** 数据集(第一人称灵巧操作视频,1920×1080,focal=736.6339,主点 (960,540),带 GT 双手 21 关节与相机轨迹)上对多个方法做同口径定量对比;
2. 定位 Dyn-HaMR 深度异常的根因(真实性、机理、严重度);
3. 后期扩展 **HandFlow**(生成式 Flow Matching)加入对比,形成"优化式 vs 直估式 vs 生成式"三范式谱系;
4. 最终产出完整的根因分析与对比实验文档。

### 1.3 分工模式

- **执行 agent**:实验执行、算法代码修复、批跑调度;
- **监督/文档 agent**:只读监督、独立复算校验、问题汇报,后期转为算法原理阅读与结果分析文档撰写。

---

## 2. 三个算法概览

| 方法 | 范式 | 仓库位置 | 相机估计 | 度量尺度来源 |
|---|---|---|---|---|
| Dyn-HaMR | 优化式 | `/video_check/data/Dyn-HaMR-Vipe/Dyn-HaMR-vipe` | DROID-SLAM(从 VIPE 切换) | 弱透视深度 + SLAM 深度联合优化 |
| HaWoR | 直估式 | `/video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR` | 自带 DROID-SLAM | 单帧直接估计真实尺度 |
| HandFlow | 生成式 | `/video_check/data/lyc/HandFlow` | ViPE | 生成模型直出 + SLAM 提升 |

### 2.1 Dyn-HaMR(优化式)

HaMeR 逐帧检测 → DROID-SLAM 相机轨迹 → 弱透视手部深度与 SLAM 背景深度联合优化(root_fit → smooth_fit)→ MANO 参数。深度异常假设正指向"SLAM 尺度 + 弱透视深度耦合"这一环。注意其 `cameras.json` 为 **y-up z-back 轴系**(踩坑 §7.1)。

### 2.2 HaWoR(直估式)

detect → track → reconstruct(HaMeR 系)→ SLAM 提升相机系 → world-space infiller 补丢帧 → MANO。左手路径:翻图 → 右手模型推理 → 镜像还原(forward 内 tx 取反 + 中心还原、pose 轴角 y/z 分量取反)→ `run_mano_left` 过左手 MANO 模型。该镜像链路经验证**自洽且必需**(踩坑 §7.3)。

### 2.3 HandFlow(生成式,阶段后期加入)

*Fully Generative 4D Hand Recovery with Flow Matching*(V1 仅推理版):

```
视频 → Online HaMeR(ViT-H 在线检测+跟踪)
     → 图像特征 + 2D 骨架(多模态条件)
     → Rectified Flow Denoiser(Flux 式双流 Transformer)
       整段序列一次性去噪,逐帧直接回归 MANO 参数(pose 48D + trans 3D)
     → MANO FK → 相机系关节 → ViPE SLAM c2w → 世界系
```

- 条件流细节:z 流 = 1 beta token + T pose token + T trans token;条件流 = 每帧 2 token(冻结 HaMeR 特征经 8 层 cross-attention 池化 + 2D 骨架经 ray-direction PE 编码);RoPE 位置编码;
- 左手支持:模型仅用右手训练,通过"输入翻转(图像+landmarks+cx)→ 右手空间推理 → 输出镜像(pose 轴角 y/z 取反 + trans x 取反)"实现,无需重训(踩坑 §7.4,经历 v1~v7 七版迭代)。

---

## 3. 评测框架与项目结构

### 3.1 目录结构(工作区 `/video_check/data/lyc/HAMER_and_HAWOR`)

```
data/egodex/test/          # 数据集(task/<idx>.mp4 + GT hdf5)
ego_eval/                  # 评测包:egodex(GT加载)/geometry/methods/metrics
scripts/                   # 运行与转换脚本
  run_hawor.py             # HaWoR 驱动(管线直写统一 npz,无转换层)
  run_dynhamr.py + convert_dynhamr_out.py
  run_handflow.py + handflow_demo_wrapper.py + convert_handflow_out.py
  run_all.py               # 批调度:按 GPU 分片,断点续跑(npz 已存在则跳过)
  evaluate.py / analyze_depth.py / plot_depth.py / postfix_axis_fix.py
  render_overlay.py        # 单方法快速验证渲染
predictions/<method>/      # 统一格式 npz;<method>_work/ 为各算法中间产物
tools/                     # render_video.py(对比渲染)/ render_check.py /
                           # ablation_flip*.py / check_left_pose.py
results/                   # final_report / depth_analysis / render_check{normal,abnormal}
docs/                      # 工作记录与本文档
schedules/                 # 分片批跑脚本与日志
```

### 3.2 统一预测格式(npz 字段约定)

```
frames                  (T,)      int
left/right_joints_world (T,21,3)  MANO 21 关节世界坐标(m),wrist=j0
left/right_valid        (T,)      bool
T_world_cam             (T,4,4)   ★ 直接存 c2w 矩阵 [R_c2w | 相机中心],不是 inv(c2w)
intrinsic               (3,3)
meta_json               str       元信息 JSON
```

渲染/评测侧投影均按 c2w 约定:`p_cam = (p_world − c) @ R_c2w`。该约定曾引发集成事故(踩坑 §7.2)。

### 3.3 环境体系

原则:**每算法一个隔离 conda 环境(均 Python 3.10),subprocess 调用,跨环境只传 npz**,避免 torch/pytorch3d/gdown 等版本互相污染。

| 环境 | 服务对象 | 选择理由 |
|---|---|---|
| `hawor` | run_hawor.py、HaWoR demo | PyTorch3D/aitviewer 版本敏感 |
| `ego_eval` | run_dynhamr.py、evaluate、深度分析 | 通用分析 + Dyn-HaMR 优化栈 |
| `handflow` | run_handflow.py、HandFlow demo | FM denoiser 依赖与前两者冲突 |
| `handflow_vipe` | ViPE SLAM 子进程 | HandFlow 约定单独隔离 |

### 3.4 批调度

`run_all.py` 按 GPU 分片(`--gpus 1 2 3 5 6 7`),每 shard 一个 `schedules/shardN.sh` + uid 清单;断点续跑(npz 已存在即跳过);日志集中 `schedules/logs/`。GPU 0 曾被 VLLM 占用,一律显式 `CUDA_VISIBLE_DEVICES`。

### 3.5 渲染体系(两套)

| | `scripts/render_overlay.py` | `tools/render_video.py` |
|---|---|---|
| 用途 | 单方法跑完快速目视检查 | GT + 多方法横向对比诊断 |
| 骨架 | 红=左手 / 绿=右手 | 绿=GT / 红=dynhamr / 橙=hawor / 青=handflow |
| 特性 | — | HaWoR 冻结段 FROZEN 红框标记、normal/abnormal 自动归类 |
| 输出 | `predictions/<method>/<uid>_overlay.mp4` | `results/render_check/<normal\|abnormal>/videos/` |

---

## 4. 指标体系

### 4.1 主评测指标(`ego_eval/metrics`,聚合脚本 `evaluate.py`)

- **手部**:W MPJPE(Sim(3) 对齐)、PA-MPJPE、root-relative MPJPE、PCK@20/30/50mm 与 PCK-AUC、逐手 Sim(3) 尺度 ŝ(pred→GT,`g ≈ ŝ·R·p + t`);
- **轨迹**:ATE(mean/median/RMSE)、旋转误差、RPE、轨迹 Sim(3) 尺度。
- **Sim(3) 对齐盲区**(本项目核心方法学发现):均匀尺度 s 会吸收纯尺度形态误差,导致 W MPJPE 对度量深度误差"盲视";投影又是尺度不变的,2D 叠加图同样看不出距离问题——因此必须配深度专项指标。

### 4.2 深度专项指标(`analyze_depth.py`,规范见 `depth_analysis_metric_spec.md`)

| 指标 | 定义 | 作用 |
|---|---|---|
| M1 HCDE | 手-相机距离误差(各自系内范数,系内不变量) | 距离问题的核心证据 |
| M2 W-MPJPE-Rt | 固定 scale=1 的刚体对齐 MPJPE | 暴露 Sim(3) 吸收掉的尺度误差 |
| M3 CDE | 相机系 wrist 深度 z 误差(含 ŝ 校正版) | 分离"纯尺度"与"剩余深度畸变" |
| M4 | 相对误差 vs 真实距离相关性 | 检验弱透视机理 |
| M5 | ŝ 与 M1 交叉统计 + ŝ 分布 | 验证误差的全局尺度性 |
| M6 | 预测相机系 z≤0 帧占比 | 镜像异常哨兵(后发现 dynhamr 侧为轴系假象) |

配套可视化 V1~V6(距离时序、M4 散点、无尺度对齐 3D 轨迹、配对散点、ŝ 直方图、逐手深度时序),输出 `results/depth_analysis/`。

### 4.3 无 GT 生产质检方案(由深度分析派生)

生产环境无 ŝ 可用,改用预测系内手-相机距离 d^p 作质检信号:d^p 与 log(ŝ) 相关 r=−0.88;阈值 ≤0.6m 正常 / 0.6–0.8m 灰区 / >0.8m 打回(回测命中 46 条中抓住 18/20 灾难样本)。可作为 Dyn-HaMR 类系统入库前的质量门控。

---

## 5. 修复前首跑结果(2026-08-05,含已知 bug)

> **注意**:本节为首跑原始数据,HaWoR 使用了假 MANO_LEFT 模型(见 §7.3),Dyn-HaMR 转换器存在轴系 bug(见 §7.1)——两项均已修复。修复后的全量结果见 §8。

| 指标 | HaWoR(217 条,假左手模型) | Dyn-HaMR(218 条,轴系 bug 未修) |
|---|---|---|
| W MPJPE | 78.8mm | 72.2mm(被左手全反演污染) |
| rootrel MPJPE | 115.4mm | 101.1mm |
| PCK-AUC | 0.093 | 0.142 |
| ŝ 中位 | ~0.65 | 0.187(假象) |
| M1 signed/rel | +71mm / +21% | +788mm / +217% |
| M2 刚体 vs Sim(3) | 94.2 vs 78.8mm | 650.8 vs 72.2mm |
| M6 右手 neg_frac | 0.2% | 98.2%(假象) |

首跑即暴露两大异常:dynhamr 的 M6"98% 帧在相机背后"与 HaWoR 的左手渲染全面畸变——两者后来均定性为**工程 bug 而非算法本质**(见 §7)。

---

## 6. HandFlow 集成

### 6.1 数据流与三个集成脚本

```
EgoDex MP4 → run_handflow.py
  ├─ subprocess: handflow_demo_wrapper.py → demo.py --side right → right.npz
  ├─ subprocess: handflow_demo_wrapper.py → demo.py --side left  → left.npz
  └─ subprocess: convert_handflow_out.py → predictions/handflow/<uid>.npz
```

- `handflow_demo_wrapper.py`:不改 HandFlow 源码,monkey-patch `run_vipe_slam` 默认环境名(`vipe`→`handflow_vipe`);用 `importlib.util.spec_from_file_location` 直接加载外部 `demo.py`,规避与本项目 `scripts/` 的命名冲突;
- `convert_handflow_out.py`:MANO FK 得相机系关节 → `j_w = R·j_c + t` 提升世界系 → 统一格式;
- `run_all.py` 增加 handflow 调度(`--skip_handflow` 可跳过);`render_video.py` 增加青色骨架。

### 6.2 集成验证

make_sandwich__8 单例全链路通过:左右手各约 4 分钟(ViPE ~50-70s、HaMeR ~10-15s、渲染占大头),GT vs HandFlow 右手腕 2D 投影偏差 ~20-60px(算法自身正常水平)。

---

## 7. 踩坑全记录(按算法分组)

### 7.1 Dyn-HaMR 转换器轴系 bug(本项目最大数据事故)

**现象**:M6 报告"右手 98.2% 帧在相机背后"——物理上不可能。

**根因**(两处叠加):
1. `cameras.json` 为 **y-up z-back 轴系**(相机前方 z<0),转换器原样写入,评测侧按 OpenCV z-forward 解读,真实在前方的帧全被判"背后";
2. 转换器对左手做整体点反演(`joints*sign` 全反),而仓库 `run_mano` 约定只翻 x 轴——全反演恰好把左手 z 翻正,造成"左手正常/右手全错"的不对称假象。

**修复**:因 `--cleanup_after` 已删 212 条 run 目录无法重转换,改用数学等价 postfix(`postfix_axis_fix.py`,逐条 1e-9 核验),旧数据备份 `predictions/dynhamr_axisbug_v1_backup/`。

**postfix 修复后**(2026-08-05,数学等价补丁,因 `--cleanup_after` 已删中间产物无法重转换):双手 neg_frac 1.6%/1.8%、ŝ 中位 0.187→0.763、MPJPE 72.2→**40.1mm**、PCK-AUC 0.142→0.402。M3 符号矛盾消失。

**全量重跑确认**(2026-08-07,新版 convert 直接产出,225/229 成功):手部指标与 postfix 版一致(PA-MPJPE 12.34mm),M6 进一步降至 0.3%/0.3%,相机轨迹大幅改善(ATE 0.0065m、rot_err 0.58° vs postfix 版 ATE 0.0093m、rot_err 2.88°)。详细重跑过程见 `0807.md`,三管线全量对比见 §8。

**真实遗留问题**:深度/尺度系统性高估(M1 +342mm/+96.8%),指向 DROID 度量尺度与弱透视深度耦合——原始观察的真实成分,但被 Sim(3) 吸收故 W MPJPE 不体现。

### 7.2 `T_world_cam` 约定坑

项目约定 `T_world_cam` 直接存 c2w(`[R_c2w | 相机中心]`)。集成 handflow 时误写 `inv(c2w)`,导致渲染偏移 200–1000px 且随帧累积。教训:集成新算法前先读既有转换脚本的 convention,勿想当然。

### 7.3 HaWoR 左手异常(最大排查工程,含一次误修)

**症状**(全量 189 条双手 episode):左手被放到画面右侧贴住右手(腕间距中位 174mm、21% 双手重叠);逐手 ŝ 左 0.31 vs 右 0.70;左手 2D 投影误差中位 410px;纯 x 取反修复无效(609px→596px)。

**三层审计**:npz 层(异常来自管线本身)→ 实验脚本层(run_hawor.py 与官方一致)→ HaWoR 源码层(镜像链路逐环验证)。

**误修教训**:代数消融显示"去掉 tx 取反误差 200.7→25.4px",据此注释 `pred_cam[...,1]*=-1`——**判据本身有缺陷**:消融用 trans(MANO root)投影对比 GT wrist,两者差 `R@δ`(δ≈0.096m,投影约 200px),指标被系统偏移污染。

**真根因**:rest pose 检验发现左手模型手腕 x=+0.096 与右手相同 → `md5sum` 证实 **MANO_LEFT.pkl 是 MANO_RIGHT 的完全拷贝**。`run_mano_left` 一直输出右手几何,手性/构型/表观位置全错。修复:替换真左手模型(来源 Dyn-HaMR 仓库,rest wrist x=−0.096),镜像恒等式残差 0.25m→**0.0000m**。

**误修回滚**(GT 决定性实验,wipe_kitchen_surfaces__0):保留原版 tx 取反 + conj pose + 真左模型 = 左手腕投影 **12.3px**;去掉 tx 取反(误修版)= 180.7px。即原版镜像逻辑**正确且必需**,已回滚并加警示注释。旧 hawor npz 全部作废需重跑。

### 7.4 HaWoR 部署期三坑

| 坑 | 修复 |
|---|---|
| `hawor_slam.py` 中 `video_folder` 未定义(5 处) | 统一替换为 `seq_folder` |
| `eglInitialize failed (0x3001)`(无头服务器) | 创建 `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` 指向 `libEGL_nvidia.so.0` |
| demo.py ffmpeg 找不到 PNG 帧 | aitviewer 已直出视频时直接复制为 overlay.mp4 |

### 7.5 HaWoR 冻结位姿段(独立次要现象,已量化定案)

部分 episode 某只手 valid=True 但相机系坐标逐帧恒定(钉在 z≈0.003m 光心附近):world-space infiller 对检测丢失段的固有填充行为。早期小样本统计为左手 8 条 / 右手 1 条;全量 1746 条扫描后修正为 **194 条(11.1%)冻结占比>10%**(长尾分布:中位 0%、p95 36.9%;全局冻结帧仅占有效帧 1.56%)。三管线交集 213 条口径下为 **13 条**,已列入异常归档库 `hawor/frozen_pose/`。这些帧 M1 rel≈−80% 与全局高估趋势部分抵消,污染聚合指标。属 HaWoR 上游 infiller 问题,**已定性为正式缺陷**(见 §8.7 与 `0810-1.md`)。

### 7.6 HandFlow 集成五坑

1. `--vipe_env` 参数透传给 demo.py 触发 argparse 报错 → wrapper 过滤私有参数;
2. `TORCH_HOME` 覆盖导致 ViPE 找不到已缓存的 droid.pth,触发 gdown 下载且 `fuzzy` 参数不兼容 → 移除覆盖,用默认缓存路径;
3. betas 维度 `(1,T,10)` 未处理 → 新增分支并改用 `compute_joints_global`;
4. subprocess 非 login shell 不继承 `MANO_ROOT` → `_build_env` 显式注入 fallback;
5. `inv(c2w)` 事故(同 §7.2)→ 改为直接存 c2w。

### 7.7 HandFlow 左手支持(v1~v7 迭代)

FM 模型仅右手训练,左手需"输入翻转+输出镜像"。关键教训:
- 必须**同时**翻转 landmarks x 与 cx 才能保证 skeleton encoder 射线方向正确(只翻其一或误翻 fx 均错);
- ViT 有位置编码,**不能直接翻转预计算特征**,须让 denoiser 从翻转图重新提取(左手推理 5.8s vs 右手 0.2s);
- 输出镜像:pose 轴角 `(rx,ry,rz)→(rx,−ry,−rz)`、trans `(tx,ty,tz)→(−tx,ty,tz)`、beta 不变。

### 7.8 环境类通用坑

conda 环境迁移后 `conda run -n` 失效(建软链接 / 直接用目标环境解释器);DROID 权重缓存约定 `~/.cache/torch/hub/droid_slam/droid.pth` 不可覆盖 `TORCH_HOME`;`depth_report.json` 的 M1 字段名为 `rel_signed_mean`(非 `rel_mean`);einsum 坐标变换平移项需 `[:,None,:]` 扩维;OpenCV 画线前须过滤 NaN/溢出坐标。

---

## 8. 修复后全量结果(2026-08-07,三管线)

> 详细分项报告见 `docs/0807.md`。本节仅汇总核心数据。

### 8.1 Dyn-HaMR 全量重跑概况

| 项目 | 详情 |
|------|------|
| 策略 | 新版 convert 直接产出(非 postfix),8 GPU 并行 |
| 参数 | `--max_frames 900 --focal 736.6339` |
| 耗时 | ~16 分钟 |
| 成功/失败 | 225 / 4 |
| 失败 episode | `assemble_disassemble_furniture_bench_stool__24/41`、`assemble_disassemble_legos__14/23`(均 `run_opt.py` rc=1) |

### 8.2 手部指标

| 指标 | Dyn-HaMR (225 eps) | HaWoR (1746 eps) | HandFlow (220 eps) |
|------|:-----------:|:--------:|:-----------:|
| **MPJPE** (mm) | **40.38** | 58.67 | 70.97 |
| MPJPE left / right | 39.30 / 43.11 | 58.57 / 59.92 | 76.76 / 71.48 |
| **rootrel** (mm) | **46.37** | 59.88 | 70.82 |
| **PA-MPJPE** (mm) | **12.34** | 33.07 | 33.50 |
| **PCK-AUC** | **0.402** | 0.179 | 0.150 |

### 8.3 相机轨迹指标

| 指标 | Dyn-HaMR | HaWoR | HandFlow |
|------|:--------:|:-----:|:---------:|
| **ATE** (m) | 0.0065 | 0.0108 | **0.0054** |
| **rot_err** (°) | **0.58** | 2.16 | 0.82 |

### 8.4 深度专项指标(M1-M6)

| 指标 | Dyn-HaMR | HaWoR | HandFlow |
|------|:--------:|:-----:|:---------:|
| **M1 HCDE signed** | +342mm | +71mm | +61mm |
| **M1 HCDE rel** | +96.8% | +21.2% | +18.4% |
| **M2 sim3 / rigid** (mm) | 40.4 / 206.8 | 58.7 / 248.6 | 71.0 / **13193** ⚠️ |
| **M3 corr epmed** | 220.9mm | 179.3mm | 225.3mm |
| **M4 slope / r** | +0.089 / +0.001 | −0.874 / −0.292 | −1.204 / −0.509 |
| **M5 ŝ 中位 / corr(ŝ,M1)** | 0.762 / −0.395 | 0.741 / +0.007 | 0.718 / −0.071 |
| **M6 L/R neg_frac** | 0.3% / 0.3% | 1.0% / 0.3% | 0.0% / 0.0% |

### 8.5 关键发现

1. **Dyn-HaMR 手部精度全面领先**:PA-MPJPE 12.34mm 为 HaWoR 的 37%、HandFlow 的 37%;PCK-AUC 0.402 为第二名(HaWoR 0.179)的 2.2 倍。

2. **轴系修复完全验证**:M6 镜像异常从 98%→0.3%,与正常方法持平。Dyn-HaMR 相机旋转最优(rot_err 0.58°)。

3. **HaWoR 左手修复后表现正常**:MPJPE 58.67mm,左右手对称(58.57 vs 59.92),较旧版假模型时代(~78mm)大幅改善。

4. **HandFlow MPJPE 较高(70.97mm)但 PA-MPJPE 与 HaWoR 接近(33.50 vs 33.07)**,表明其误差主要来自全局尺度/平移,局部姿态精度与 HaWoR 相当。

5. **深度/尺度高估是 Dyn-HaMR 当前最大短板**:M1 +342mm(M1 rel +96.8%),远高于其他方法。M2 rigid 206.8mm 表明去掉 Sim(3) 尺度吸收后误差放大 5 倍。

6. **HandFlow M2 rigid 异常(13193mm)**:个别 episode 的 ŝ 极小(如 `wrap_unwrap_food__3` ŝ≈0.000),导致刚性对齐崩溃,待排查。

7. **M4 斜率趋势差异**:Dyn-HaMR 斜率 +0.089(近零,无系统 bias-direction 关联),HaWoR/HandFlow 均为负(−0.874/−1.204),说明后两者在低真值距离区间偏差更大。

### 8.6 四合一可视化抽样

从 42 个中期测试样例之外随机抽取 10 个三管线齐全的 episode,用 `tools/render_video.py` 生成四合一 overlay 视频(GT 绿 + Dyn-HaMR 红 + HaWoR 橙 + HandFlow 青),输出 `results/render_check/`。

> 完整报告:`results/full_eval.json`、`results/depth_analysis/depth_report.json`、`results/depth_analysis/per_task.csv`

### 8.7 异常分布分析与异常样例归档库(2026-08-10)

> 详细报告见 `docs/0810-1.md`。在 §8 全量结果上做优先级互斥分类,建成三层归档库 `results/abnormal_samples/`(算法→错误原因→single/all_methods 渲染),共 140 个视频。

| 算法 | 评测范围 | 异常数 | 分类分布 |
|------|:---:|:---:|----------|
| Dyn-HaMR | 225 | 34 (15.1%) | slam_collapse 6 · depth_overestimation 4 · slam_drift 20 · hand_pose_error 4 |
| HandFlow | 220 | 21 (9.5%) | m2_rigid_anomaly 21(ŝ<0.05 尺度坍塌,无独立 high_mpjpe) |
| HaWoR | **213(三管线交集)** | 15 (7.0%) | frozen_pose 13 · high_mpjpe 2 |

核心结论:

1. **Dyn-HaMR 76% 异常(26/34)与 SLAM/尺度直接相关**,slam_drift(20 条)为最大类且与视频长度正相关(平均 518 帧 vs 全局 354 帧),与聚合层 M1 +96.8% 短板一脉相承;
2. **HandFlow 高 MPJPE 完全由 ViPE 轨迹尺度坍塌解释**(12 条 MPJPE>150mm 全部落在 21 条 ŝ<0.05 内),§8.5-6 的 M2 rigid 13193mm 异常由此定案,待办升级为 ViPE 失败机理排查;
3. **HaWoR 冻结段定性为正式缺陷**(交集 13 条/全量 194 条),与另两算法异常几乎零重叠,源于自身 infiller 机制而非 episode 难度;
4. 存在 9 条跨 dynhamr/handflow 的共同困难 episode(basic_fold、insert_remove_bagging、clip_unclip_papers 等),可作根因分析优先样本。

配套工具:`scripts/build_anomaly_tables.py`(分布表,可复跑)+ `scripts/render_abnormal_samples.py`(断点续渲)。

---

## 9. 待办与后续计划

### 已完成

1. ✅ **Dyn-HaMR 全量重跑**:新版 convert 直接产出,225/229 成功;
2. ✅ **三管线全量聚合指标**:手部 + 深度 M1-M6 全量评估完成,见 §8 与 `0807.md`;
3. ✅ **四合一可视化抽样**:10 个新视频渲染完成;
4. ✅ **三管线异常分布分析与归档库**:70 条异常互斥分类 + 140 个渲染视频,见 §8.7 与 `0810-1.md`;HaWoR 冻结段定性为正式缺陷;

### 待办(⏳)

1. ⏳ **排查 4 个 Dyn-HaMR 失败 episode**:`assemble_disassemble_furniture_bench_stool__24/41`、`assemble_disassemble_legos__14/23`(均 `run_opt.py` rc=1);
2. ⏳ **排查 HandFlow ViPE 尺度坍塌**:21 条 episode ŝ<0.05(已定案为 HandFlow 全部重异常的根因,见 §8.7),需查 ViPE 在这些 episode 上的失败机理;
3. ⏳ **根因分析文档定稿**:整合深度高估机理(DROID 尺度 × 弱透视耦合)、三方法谱系对比、d^p 质检方案;9 条共同困难 episode 为优先样本;
4. ⏳ **论文级结果表撰写**;
5. ⏳ HaWoR infiller 冻结段的修复/上报方案(上游问题,与 HaWoR 仓库维护方沟通)。

---

## 10. 经验教训汇总

1. **MANO/HMR 平移验证必须用 wrist(joint0) 投影对比 GT**,不能用 trans/root 投影(差 `R@δ`≈0.1m);验证左手还应先用镜像恒等式重建真值目标;
2. 怀疑镜像链路时先做 **rest pose 检验 + md5 校验模型文件**——假模型能伪造出一切"镜像逻辑错误"的表象;第三方模型文件不要信任文件名;
3. **Sim(3) 对齐是双刃剑**:它吸收纯尺度误差,W MPJPE 对度量深度问题盲视,必须配系内不变量指标(M1)交叉验证;
4. `T_world_cam` 等项目内约定,集成新算法前先读既有转换脚本;
5. 修复上游源码前先构造可复算的数值判据,并在修复后回归——本次误修正因判据本身有缺陷而漏检;
6. 每算法一个隔离环境 + subprocess + npz 交换,是多算法对比项目避免依赖污染的可靠模式;
7. `--cleanup_after` 虽省磁盘,但会使 bug 修复失去"重转换"退路(本项目被迫用数学等价 postfix 补救)——批跑建议保留优化产物。

---

*本文档由文档 agent 基于 `0806-1`~`0806-6`、`0807`、`0810-1` 分篇日志、`depth_analysis_metric_spec.md`、`results/` 报告文件与项目记忆汇总整理。v0.3 已回填三管线全量结果与异常分布分析;后续待办完成后将升版为 v1.0。*
