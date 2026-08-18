# 深度/距离异常分析指标定义(阶段 A/B)

目标:定量+可视化回答——"Dyn-HaMR 是否因弱透视导致手-相机距离/深度系统性异常,
HaWoR 是否没有该问题"。

本阶段为纯后处理:只读 `predictions/{hawor,dynhamr}/*.npz` 与 EgoDex GT,
不改动任何推理代码。建议实现为 `scripts/analyze_depth.py`,输出到 `results/depth_analysis/`。

## 0. 记号

对 episode e、帧 t、手 s ∈ {L, R}:

- 关节:MANO 21 布局,`j=0` 为 wrist(root),GT 与预测一致
- GT:世界系关节 `J^g_{t,s}` ∈ R^{21×3},相机位姿 `T^g_wc,t`(world<-cam),有效掩码 `v^g`
- 预测:世界系关节 `J^p_{t,s}`,相机位姿 `T^p_wc,t`,有效掩码 `v^p`
- 相机中心:`c_t = T_wc,t[:3, 3]`
- 评估帧集合:`v^g ∧ v^p`(同 `evaluate.py` 的 conf_thresh=0.5 口径)
- episode 级 Sim(3) 尺度 `sim3_scale`(即现有 full_report.json 中的值,记为 ŝ)。
  **注意约定方向**:ŝ 是 pred→GT 的缩放,即 `g ≈ ŝ·R·p + t`;ŝ≈0.19 表示
  预测世界系比真实世界大约 5 倍,原始距离/深度在预测系内被整体放大

数据加载复用 `ego_eval.egodex.dataset.load_episode_gt` 与
`ego_eval.methods.prediction_io.load_prediction`。

## 阶段 A:定量指标

### M1 手-相机距离误差 HCDE(核心指标)

逐帧、单手定义(使用 wrist):

```
d^g_{t,s} = || J^g_{t,s}[0] − c^g_t ||
d^p_{t,s} = || J^p_{t,s}[0] − c^p_t ||          (在预测自己的世界系内计算)
e_{t,s}   = d^p_{t,s} − d^g_{t,s}                (有符号, m)
```

聚合(单位 m):

- 帧级:signed mean、abs mean、median、p90
- 相对误差:`|e| / d^g`(排除 d^g < 0.05m 的帧避免除零)
- episode 级输出以上统计;总体按帧数加权平均

预期:dynhamr 的 signed mean 显著为**正**(预测世界系偏大,距离被整体高估,
与 ŝ≈0.19 一致);hawor 的 signed mean 接近 0。
(实测已复核:dynhamr +788mm/rel +217%,hawor +71mm/rel +21%——hawor 也
存在系统性高估但量级小一个数量级,结论表述为"hawor 显著缓解"而非"没有问题")

### M2 不含尺度的世界系 MPJPE(W-MPJPE-Rt)

与 `evaluate.py` 的 Sim(3) 拟合相同,但 **固定 scale=1**(只做刚体对齐):

```
(R*, t*) = argmin Σ || R·p_i + t − g_i ||²     (Kobsch/Umeyama with_scale=False)
W-MPJPE-Rt = mean || R*·p + t* − g ||           (所有有效帧×关节, mm)
```

对每个 episode 同时输出含尺度版(现有 `mpjpe_mm`)与无尺度版,以及两者差值。
预期:dynhamr 无尺度版大幅劣化(尺度坍缩不再被吸收),hawor 两版接近。

### M3 相机系 root 深度误差 CDE

将 wrist 变换到各自相机系,比较 z(光轴方向深度):

```
z^g_{t,s} = [ (R^g_wc)ᵀ · (J^g_{t,s}[0] − c^g_t) ]_z
z^p_{t,s} = [ (R^p_wc)ᵀ · (J^p_{t,s}[0] − c^p_t) ]_z
误差: z^p − z^g (m)
尺度校正版: z^p / ŝ − z^g   (分离"纯尺度"与"剩余深度畸变")
```

输出 signed / abs 统计。尺度校正版若 dynhamr 仍显著非零,说明除全局尺度外
还存在帧间不一致的深度畸变(对应手部畸变观察)。

**统计口径注意**:尺度校正版的帧池均值会被极少数 ŝ≈0.004 的 episode 放大到
数十米,不可直接引用;聚合应使用逐 episode 中位数或按 ŝ≥0.05 裁剪后加权
(实现中两者均输出,见 `m3_robust`)。

### M4 距离误差 vs 真实距离相关性(弱透视机理验证)

弱透视深度误差应随真实距离增大。对每个方法汇集所有帧:

```
x = d^g_{t,s},  y = 相对误差 (d^p − d^g)/d^g
```

- 分箱(如 0.1m 宽)箱线图 + 线性回归斜率、Pearson r
- 预期:dynhamr 斜率/r 显著为正(远处手误差更大);hawor 近零
- (实测:斜率 +5.7 方向符合,但 r≈0.04 近零——误差主要是全局尺度/镜像性的,
  并非逐帧距离相关的弱透视误差;V2 图建议按 episode 着色)

### M5 与 sim3_scale 的交叉统计

- 逐 episode:ŝ 与 M1 signed mean 的散点+相关(预期强正相关,验证 HCDE 主要
  由全局尺度偏差贡献)
- ŝ 分布直方图(两方法叠加,已有数据可复用)
- (实测:corr(ŝ,M1)≈-0.17~-0.28,弱于纯尺度模型的预期,提示误差并非单一
  全局尺度,与 M6 镜像异常互为印证)

### 汇总表

- 逐任务(task)表:每任务 M1 abs mean / M2 / ŝ,两方法并列
- 总表:总体指标 + dynhamr 劣化 top20 episode 清单(按 M1 abs mean 排序),
  作为阶段 B 可视化选例依据

### M6 镜像异常(相机后方手腕占比)— 复核中新发现的核心异常

逐帧检查预测手腕在**预测自身相机系**下的深度 z^p_{t,s},统计 z^p ≤ 0
(手腕位于相机平面后方,物理上不可能)的帧占比,逐手、逐 episode 输出:

```
neg_frac_{s} = mean_t [ z^p_{t,s} <= 0 ]
聚合:逐手帧加权占比;mostly_behind = neg_frac > 0.5 的 episode 数
```

透视投影具有镜像歧义(点沿光轴取反后 2D 投影不变),优化可能收敛到镜像解。
若某只手 neg_frac 系统性接近 1,即为最严重的深度异常形态,也是
"手-相机距离异常"的直接根因线索(待追查:优化收敛镜像解 vs 转换轴向错误)。

> ⚠️ **更正(见文末"复核更正"章节)**:dynhamr 的 M6 结果已被证实为
> 轴系约定+转换器实现问题造成的假象,不可作为镜像解证据引用。

## 阶段 B:可视化(matplotlib,输出 PNG 至 `results/depth_analysis/figs/`)

### V1 逐帧距离时间序列(异常 case)

选 M1 排序 top 5~8 条 + 2 条正常对照:每图三条线(GT、dynhamr、hawor 的
d_{t} 均值 over 双手),x=帧号,y=距离(m)。展示 dynhamr 距离整体压低及
帧间抖动。

### V2 M4 散点/分箱图

两方法并排:x=GT 距离,y=相对误差,含回归线与分位数箱。根因论证主图。

### V3 3D 轨迹(不做尺度对齐)

选 2~3 条异常 case:世界系下 wrist 轨迹 + 相机中心轨迹,GT 与预测同图
(预测用原始尺度,仅做刚体对齐或完全不对齐,各出一版)。matplotlib 3D
或俯视/侧视两视角。展示 dynhamr 轨迹整体收缩。

### V4 总体分布图

- 逐 episode M1 abs mean:dynhamr vs hawor 配对散点(对角线参考)
- 全体帧相对误差 violin 图(两方法)

### V5 ŝ 分布直方图

两方法叠加,标注中位数(dynhamr≈0.19, hawor≈0.65)。

### V6 逐手相机系深度时间序列(复核补充,强烈推荐)

选 M6 异常 episode:每图两条曲线(左/右手 z^p_{t}),y=深度(m),加零线。
dynhamr 右手曲线整体位于零线下方,镜像异常一图即明,是最有力的可视化证据。

## 实现注意事项

- wrist 索引 = 0(MANO 布局,`ego_eval/egodex/joints.py` 已确认)
- 有效帧口径与 `evaluate.py` 保持一致(conf_thresh=0.5)
- 预测相机轨迹 `T_world_cam` 在 npz 中可直接取得;dynhamr 的
  `basic_pick_place__5` 与 hawor 的 `play_piano__15`、`tie_untie_rubberband__18`
  缺失,自动跳过
- 输出 JSON(`results/depth_analysis/depth_report.json`)+ CSV(逐任务表)
  + figs/,便于文档引用
- 所有路径只读访问 predictions/ 与 data/egodex/,不得写回

## 阶段 A 实测结果(2026-08-05 全量复核后回填)

| 指标 | HaWoR (217) | Dyn-HaMR (218) |
|---|---|---|
| M1 signed / rel | +71mm / +21% | +788mm / +217% |
| M2 刚体 vs Sim(3) MPJPE | 94.2 vs 78.8mm | 650.8 vs 72.2mm |
| M3 signed(中位) | +62mm(98%为正) | −404mm(95%为负) |
| M3 校正版(逐ep中位) | +0.24m | −0.99m |
| M4 斜率 / r | −1.20 / −0.40 | +5.70 / +0.04 |
| M5 ŝ 中位 / corr(ŝ,M1) | 0.648 / −0.28 | 0.187 / −0.17 |
| **M6 右手 neg_frac** | **0.2%**(1/217 mostly) | **98.2%**(205/218 mostly) |

关键结论:
1. dynhamr 高估手-相机距离(预测世界约 5 倍偏大),方向与本 spec 初版预期相反;
2. **镜像异常**:dynhamr 右手 98.2% 的帧被放在相机背面(左手正常 0.3%),
   系统性而非偶发,是深度异常的最严重形态与首要根因线索;
3. hawor 同样存在 +21% 的系统性距离高估,应表述为"显著缓解";
4. M4/M5 表明误差并非单一全局尺度,也非距离相关的弱透视误差,
   与镜像异常互为印证。

## 复核更正(2026-08-06):M6"镜像异常"为假象,根因定位为转换环节

针对 M6 结果(dynhamr 右手 98.2% 帧在相机背后)的深入排查结论:
**不是优化器收敛镜像解,而是轴系约定不匹配 + 转换器实现错误叠加的统计假象。**

### 根因 1:相机轴系不匹配(主因)

Dyn-HaMR 的 `cameras.json` 存储 **y-up, z-back** 轴系(相机前方 = z<0)。
证据:Dyn-HaMR 源码 `preproc/run_slam.py::save_keyframe_map` 注释
"Saves everything with x right y up z back";`geometry/camera.py::convert_yup`
("x right y down z forward → x right y up z back")。
`convert_dynhamr_out.py` 将其原样写入统一格式 `T_world_cam`,而 M3/M6 按
OpenCV z-forward(前方=z>0)解读 → 真实在前方的帧全部被判为"背后"。
(GT 已确认为 z-forward:抽查 3 条 episode,GT 右手相机系 z 全部为正。)

### 根因 2:左手被转换器整体取反(造成左右不对称)

- 仓库 `body_model/utils.py::run_mano`(第 54 行)对左手**只翻转 x 轴**:
  `joints[:,:,:,0] = (2*is_right-1)*joints[:,:,:,0]`
- `convert_dynhamr_out.py` 第 93-94 行写成 `joints = joints * sign`
  (左手三坐标**全反演**,点反演)
- 全反演恰好把左手相机系 z 符号翻正 → 左手"看起来正常"(neg_frac 0.3%),
  右手保持真实符号 → 98.2%"背后"。左右不对称纯属实现差异的巧合。

### 数值验证(wipe_kitchen_surfaces__0,对相机系向量施加 F=diag(1,−1,−1) 修正)

| 候选 | 与 GT 相机系差(中位) | z 中位 | 结论 |
|---|---|---|---|
| 右手(无翻转,轴修正) | 320mm | +0.709m | 在相机前方,无镜像解 |
| 左手 当前(全反演) | 961mm | −0.427m | 真被翻到相机背后 |
| 左手 仅 x 翻转(仓库约定) | 386mm | +0.708m | 在前方,最接近 GT |

优化原始输出自洽:两条 track 的 trans 范数 0.65/0.60 同尺度空间,
`world_scale=0.853`;MANO forward 复现与最终 npz 完全一致
——问题全部出在转换/约定环节。

### 连带更正

1. **M3 符号矛盾澄清**:M3 的 dynhamr 深度符号被轴系整体翻反,
   真实方向为**深度高估**(约 +404mm),与 M1(+788mm)方向一致;
   此前"M3 与 M1 方向矛盾"不再存在。
2. **左右手 Sim(3) 尺度不一致**(单手对齐 0.02 vs 1.01)由左手全反演解释:
   点反演后的轨迹与 GT 相关性差,umeyama 尺度坍缩。
3. M4/M5 中"与镜像异常互为印证"的表述作废。

### 真实遗留问题(非假象)

1. **深度/尺度系统性高估**:右手相机系深度 0.709m vs GT 0.400m(+77%),
   全量 M1 rel +217% —— 指向 DROID 度量尺度与弱透视深度耦合不准,
   是原始"手-相机距离异常"观察的真实成分;
2. **转换器两处 bug**:左手应只翻 x;`T_world_cam` 需 z-back→z-forward
   轴系修正(c2w 旋转右乘 F=diag(1,−1,−1),即 `R' = R·F`,平移不变)。

### 修复建议(由执行 agent 实施)

修复 `convert_dynhamr_out.py` 两处后**只需重跑转换**(优化产物
`*_world_results.npz` 均已保留,无需重跑推理),再重算 M3/M6 与深度报告。
修复后预期:双手 neg_frac ≈ 0,M3 符号与 M1 一致(均为高估)。

### 修复实施记录(2026-08-06,已完成)

注:批跑时 `--cleanup_after` 已删除 212 条的 run 目录,无法重转换;
改用数学等价的 postfix(`scripts/postfix_axis_fix.py`):
左手 `J_new = J_old·diag(1,−1,−1)`、相机 `R_new = R_old·diag(1,−1,−1)`
(相机中心不变),在 wipe_kitchen_surfaces__0 上验证与修复版 convert
的变换关系逐位一致(diff=0)。旧数据备份于
`predictions/dynhamr_axisbug_v1_backup/`。

修复后实测(预期全部命中):

| 指标 | 修复前 | 修复后 | 预期 |
|---|---|---|---|
| M6 双手 neg_frac | L 0.3% / R 98.2% | **L 1.6% / R 1.8%** | ≈0 ✓ |
| M3 校正版逐ep中位 | −0.99m | **+0.50m** | 与 M1 同号 ✓ |
| M5 ŝ 中位 | 0.187 | **0.763** | 尺度恢复正常 ✓ |
| M2 刚体 MPJPE | 650.8mm | **210.3mm** | 大幅改善 ✓ |
| M1 signed / rel | +788mm / +217% | +1189mm / +332% | 真实高估暴露 |

主评测联动变化(dynhamr):MPJPE 72.2→**40.1mm**,PCK-AUC 0.142→**0.402**,
s_mean 0.25→0.70——此前左手全反演严重污染了 Sim(3) 拟合与手部指标;
轨迹旋转误差 0.55°→3.62°(修复前常量轴系偏差被旋转对齐部分吸收,
修复后为真实值,略差于 hawor 的 2.41°),ATE 基本不变(0.0109m)。
真实遗留问题仅剩深度/尺度系统性高估(M1 rel +332%,M3 校正 +0.50m)。

## 阶段 C(暂不实施,备忘)

若需验证"手部位置背景深度缺失/误差叠加"一环,需选 5~10 条(异常+正常)
不带 `--cleanup_after` 重跑,保留 DROID `disps` 与 HaMeR 相机系初始深度,
对比:弱透视初始深度 vs SLAM 背景深度(手部像素处) vs 优化后深度。
