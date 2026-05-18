# FA 分析标准流程（草案）

## 1. 目标

本文档用于定义一个可复现、可批量执行的 FA 分析流程，适用于多个数据集（如 `DS1W1`、`DS2W1`、`DS3W2` 等）。

协作约定：
- 先统一本文件内容。
- 细节修改以本文件为准。
- 所有数据集后续严格按本文件执行。

## 2. 数据集命名与范围

## 2.1 数据集 ID 规范
- 标准格式：`DSxWy`
- 示例：`DS1W1`、`DS2W3`、`DS7W1`

## 2.2 目录规范
- 原始数据根目录：`/data3/<raw_dataset_folder>`
- 分析输出根目录：`/data3/fa_analysis/<dataset_id_or_experiment_name>`

推荐目录结构：

```text
/data3/fa_analysis/<DATASET>/
  averaged/
  labels_seq/
  labels.npy
  tracks.json
  measurements.csv
  run_meta.json
  report/
    report.md
    jump_events.csv
    temporal/
    per_phase/
    per_cell/
    segmentation/
    jump_examples/
```

## 3. 分析流程分阶段

## 3.1 阶段 A：数据导入与元数据确认
输入：
- 原始 TIFF 序列（或已平均后的帧）
- 实验元数据（曝光、平均倍数、protocol 时间轴）

输出：
- `run_meta.json`
- 统一确认后的帧间隔（seconds/frame）

检查项：
- 帧数正确
- 总时长与 protocol 预期一致
- 元数据字段完整

## 3.2 阶段 B：预处理
输入：
- 原始 TIFF 序列

核心步骤：
- 逐帧平均（如 5ms x 100 -> 有效帧）
- 输出到 `averaged/`

输出：
- `averaged/*.tif`

检查项：
- 输出帧数
- 强度范围合理
- 无丢帧、无重复帧索引

## 3.3 阶段 C：分割
输入：
- `averaged/*.tif`
- 分割模型与参数

核心步骤：
- 运行分割模型
- 导出 labels

输出：
- `labels.npy`
- `labels_seq/*.tif`

检查项：
- 每帧目标数在合理范围
- 代表帧可视化抽检通过

## 3.4 阶段 D：追踪与测量
输入：
- 阶段 C 的 labels

核心步骤：
- 跨帧链接轨迹
- 提取逐对象测量指标

输出：
- `tracks.json`
- `measurements.csv`

检查项：
- 轨迹总数与寿命分布合理
- 测量列完整（`intensity_mean`、`area`、`centroid_x/y`、`speed` 等）

## 3.5 阶段 E：细胞归属/区域归属
输入：
- `tracks.json`
- `measurements.csv`
- 归属模型或人工映射

核心步骤：
- 为每条轨迹/对象分配 `cell_id`

输出：
- 映射文件（如 `report/cell_mapping.pkl`）
- 带 `cell_id` 的分析数据

检查项：
- 归属覆盖率（已分配轨迹比例）
- 空间一致性检查（归属区域合理）

## 3.6 阶段 F：Splice 校正（删帧拼接）
输入：
- `measurements.csv`
- protocol phase 定义（必须包含 baseline 与刺激段）
- 细胞初始映射（用于估计空间参考位置）

核心步骤（标准逻辑）：
1. 复制原始强度到 `intensity_mean_raw`，避免覆盖原始信息。
2. 按细胞平均强度曲线检测热致下跌窗口（peak→trough），并执行删帧拼接（splice-excision）。
3. 对拼接后轨迹执行 frame 重编号（post 段前移）与强度平移（保证 pre/post 连续性）。
4. 对每个细胞的 FA 平均强度曲线做最小值对齐（minimum alignment），用于跨细胞可比性。
5. 在拼接点附近检测异常跳变；若跳变幅度超过阈值，删除异常点后再重建曲线与统计。
6. 下限裁剪（clip）避免出现非物理负强度或接近 0 的异常值。

输出：
- 校正后测量表（推荐文件名：`measurements_corrected.csv`；若覆盖原表，必须保留 `intensity_mean_raw` 列）
- 校正参数摘要（推荐：`report/splice_correction_meta.json`）

检查项（必须通过）：
- 在 stim_start 附近的残余向下跃变显著减少（可用 `archive/legacy_scripts_20260516/repo_root/check_residual_drop.py` 规则验证）
- 细胞平均强度曲线最小值已完成对齐，并有对齐前后对照记录
- 拼接点附近异常跳变点已按规则剔除，并有删除点数量记录
- 响应组 jump 幅度保真（避免“去伪差同时抹掉真实响应”）
- 校正前后核心统计对比已落盘（jump 总数、up/down 比、中位 |amp|）

## 3.7 阶段 G：全局分析
输入：
- `measurements.csv`
- `tracks.json`
- 细胞映射结果

核心步骤：
- 全局统计与汇总图
- 强度轨迹 jump 检测（统一使用旧版 step-function 逻辑）

输出：
- `report/report.md`
- `report/fig*.png|svg`
- `report/jump_events.csv`

检查项：
- jump 检测统计合理（总数、up/down 比）
- jump 检测方法与旧版一致：
  - 每条轨迹、每个 phase 内仅搜索 1 个最优断点（最大前后均值差）
  - 最小帧数阈值：`min_frames_per_phase = 20`
- 全局图集完整

## 3.8 阶段 H：时序/phase 分析
输入：
- `report/jump_events.csv`
- protocol phase 定义

核心步骤：
- 时序曲线分析
- 分 phase 聚合比较

输出：
- `report/temporal/*`
- `report/per_phase/*`

检查项：
- phase 时间窗与 protocol 严格一致
- 图名和表结构符合统一命名规范

## 3.9 阶段 I：单细胞与空间分析
输入：
- 核心输出 + 映射文件

核心步骤：
- per-cell 统计
- 空间叠加图与 jump 定位
- 动力学参数计算（必须）：
  - 向心速度 / 离心速度（radial velocity, inward/outward）
  - 收缩速度 / 扩张速度（`dA/dt`，负值=收缩，正值=扩张）
  - 速率参数（总速率、分相位速率、按 cell 的中位/均值速率）
  - 计算公式与历史脚本保持一致（锁定）：
    - 径向距离：`r(t) = sqrt((y_s(t)-y_c)^2 + (x_s(t)-x_c)^2)`，`(x_c,y_c)` 为 cell center。
    - 径向速度：`vr(t) = gradient(r, dt)`；`vr<0` 记为向心，`vr>0` 记为离心。
    - 面积变化率：`dA/dt = gradient(A_s, dt)`；`dA/dt<0` 记为收缩，`dA/dt>0` 记为扩张。
    - 轨迹速率（speed）：相邻帧质心位移除以时间间隔：`speed_i = ||p_i-p_{i-1}|| / Δt`。
  - 平滑策略与历史脚本一致：
    - 先对质心/面积做滑动平滑（窗口 `SMOOTH_W`），再求梯度；
    - `vr` 与 `dA/dt` 梯度后再分别做 `VR_SMOOTH`、`DA_SMOOTH` 平滑（当轨迹长度满足窗口条件）。

输出：
- `report/per_cell/*`
- `report/segmentation/*`
- `report/jump_examples/*`
- `report/kinetics/*`（新增：速度与速率结果）
- `report/step_heatmaps/demo_steprate_3s_wholeFOV*.png|svg`（语义为 jump density；同时保留 `demo_jump_density_3s_wholeFOV*` 别名；必须覆盖全部 3s bin 子图，必要时分页 `pageXX`）
- `report/jump_heatmaps/panels_3s/tbinXX_*.png|svg`（每个 3s bin 一个空间 panel）
- `report/jump_heatmaps/panels_3s_csv/jumprate_wholeFOV_tbinXX_*.csv`（每个 panel 对应数值网格）
- jump density 数值定义统一为矩形网格 `Σ(1/N_FA_active)`（非原始整数计数）；`N_FA_active` 为该 3s 窗口内活跃 FA 数

检查项：
- 单细胞对比完整
- 空间结果可视一致性良好
- 动力学参数文件齐全，且与 phase/cell 维度可对齐
- `kinetics` 与 `speed` 热图必须输出“全 3s bin 子图”（不能只保留前 10 个）
- 缺失值显示为白色，不得用最小值颜色代替
- 每类 panel 必须有对应 tbin CSV，并输出一致性检查文件（例如 `csv_panel_check_*.csv`）

## 3.10 阶段 J：打包与交付
核心步骤：
- 生成单数据集压缩包
- 生成跨数据集汇总行

输出：
- `<DATASET>_report_package.tar.gz` 或 `.zip`
- 跨数据集汇总表行

## 4. 必填标准参数（待定稿）

批量运行前需统一：
- 分割模型与版本：
- `prob_thresh`：
- `nms_thresh`：
- 追踪 `iou_thresh`：
- 追踪 `max_displacement`：
- 追踪 `max_gap`：
- `min_track_len`：
- jump 检测方法与 penalty：
- 时序平滑窗口：

## 4.1 后处理加速规范（新增）

目标：在不改变核心统计结论的前提下，减少单数据集重跑耗时，优先保障 splice 校正与 jump 统计先完成。

推荐执行策略：
- 并行：jump 检测默认开启多进程（按 CPU 核数分配 worker，建议 24~64）。
- 复用旧分割：若 `labels.npy` 与 `tracks.json` 已存在且 QC 通过，禁止重复分割。
- 分层产出：先产出数值结果（`measurements_corrected.csv`、`jump_events.csv`、`config*.json`），再补全大图。
- 重图可跳过：允许在快速迭代时关闭高耗时图表，待参数冻结后再统一补图。
- 统一热图延后：`unified heatmap` 作为可选步骤，默认在批量初跑阶段关闭。

建议环境开关（示例）：
- `RUN_JUMP_HEATMAPS=0|1`：是否额外运行旧版 `gen_jump_heatmaps.py`（默认 `0`，避免重复 I/O）。
- `RUN_UNIFIED_HEATMAPS=0|1`：是否绘制统一尺度热图（高耗时）。
- `SKIP_REPORT_PLOTS=0|1`：是否跳过报告绘图，仅保留数值与元数据结果。
- `N_WORKERS=<int>`：jump 检测并行 worker 数（建议不超过物理核数）。

快速检查模式（推荐命令模板）：
```bash
SKIP_REPORT_PLOTS=1 RUN_JUMP_HEATMAPS=0 RUN_UNIFIED_HEATMAPS=0 N_WORKERS=48 python3 <dataset_runner>.py
```

完整交付模式（补图）：
```bash
SKIP_REPORT_PLOTS=0 RUN_JUMP_HEATMAPS=0 RUN_UNIFIED_HEATMAPS=1 N_WORKERS=48 python3 <dataset_runner>.py
```

## 4.2 避免重复 I/O 的执行模式（新增）

为避免每次参数微调都重复读取大体积 `tracks.json/measurements.csv` 并重跑 jump 检测，统一采用三段式：

1. `SPLICE_ONLY`（一次性）
- 只做删帧拼接、最小值对齐、拼接点异常剔除。
- 产出：`measurements_corrected.csv` 与 `config_*.json`。

2. `POSTPROC_ONLY`（高频迭代）
- 复用上一步 `measurements_corrected.csv` 与已存在 `jump_events.csv`。
- 只重建报告目录（`temporal/per_phase/per_cell/jump_examples/segmentation`）与 markdown。
- 禁止重复跑 splice / jump / 重写大表。

3. `HEATMAP_ONLY`（按需）
- 仅生成空间热图（jump、vr、dA/dt、speed）。
- 允许单独开关：`RUN_JUMP_HEATMAPS`、`RUN_KINETICS_HEATMAPS`、`RUN_SPEED_HEATMAPS`。
- 推荐默认：`RUN_JUMP_HEATMAPS=0`，由 `step_heatmaps` 统一主输出，`jump_heatmaps` 仅做兼容镜像。

推荐原则：
- 参数调试阶段：只跑 `POSTPROC_ONLY`。
- 数据冻结后：补跑 `HEATMAP_ONLY` 与完整图集。

## 5. 统一文件命名（待定稿）

为避免跨数据集命名漂移，需锁定唯一命名。

建议确认：
- 映射文件统一名：`cell_mapping.pkl`
- temporal 图名统一为：
  - `fig01_protocol_timeline`
  - `fig02_fa_count_time`
  - `fig03_intensity_time`
  - `fig04_area_time`
  - `fig05_jump_rate_time`
  - `fig06_phase_bars`
  - `fig07_turnover_time`
  - `fig08_heat_response`

## 5.1 动力学输出命名（新增）

必须新增并固定以下输出（每个 DSxWy 都有）：
- `report/kinetics/per_track_kinetics.csv`
- `report/kinetics/per_cell_kinetics.csv`
- `report/kinetics/per_phase_kinetics.csv`
- `report/kinetics/vr_heatmaps/*.csv`（向心/离心，`vr<0` 向心，`vr>0` 离心）
- `report/kinetics/dadt_heatmaps/*.csv`（收缩/舒张，`dA/dt<0` 收缩，`dA/dt>0` 舒张）
- `report/kinetics/speed_heatmaps/*.csv`（速率）
- `report/kinetics/demo_figures/*.png`（仅 png）
- `report/step_heatmaps/steprate_wholeFOV_tbin*.csv`（3s step-rate 网格）
- `report/step_heatmaps/demo_steprate_3s_wholeFOV.png`（3s step-rate demo）
兼容性：`report/jump_heatmaps/*` 仅保留为软链接镜像（来源 `report/step_heatmaps/*`），不再独立计算或独立存储。

## 6. 多数据集（DSxWy）批处理计划

## 6.1 运行清单
- 维护显式清单文件：`datasets_to_run.txt`
- 每行一个 dataset ID

示例：

```text
DS1W1
DS1W2
DS2W1
DS3W1
```

## 6.2 执行策略
- 可选串行（稳妥）或并行（高吞吐）
- 每个数据集独立日志文件

## 6.3 断点续跑策略
- 任一阶段失败后，只从失败阶段重跑
- 已通过阶段默认不覆盖，除非明确失效

## 7. 质控 Gate（通过后才算完成）

每个数据集都必须满足：
- `run_meta.json` 存在且字段完整
- `measurements.csv`、`tracks.json`、`jump_events.csv` 存在
- 所有预期 report 子目录齐全
- 强制图件无缺失
- 核心指标已写入跨数据集汇总表

## 8. 跨数据集汇总（DSxWy 维度）

输出 `all_datasets_summary.csv`，至少包含：
- `dataset_id`
- `frame_interval`
- `total_frames`
- `total_tracks`
- `total_measurements`
- `tracks_with_jumps`
- `total_jumps`
- `up_jumps`
- `down_jumps`
- `median_abs_jump`
- `mean_intensity`
- `mean_area`
- `mean_radial_inward_velocity`
- `mean_radial_outward_velocity`
- `mean_contraction_rate`
- `mean_expansion_rate`
- `median_speed`

可选对比输出：
- 按数据集对比的 violin/box 图
- 各 phase 响应热图

## 9. 变更控制

任何 pipeline 变更必须先记录：
- 变更日期
- 变更内容
- 变更原因
- 影响数据集范围

## 10. 你需要先修改确认的部分

请优先改这 5 项：
1. protocol phase 模板
2. 统一文件命名策略
3. 默认参数集合
4. `DSxWy` 与实际目录映射规则
5. 批处理策略（串行/并行）

---

你改完后，我们就把这份文件作为唯一 runbook，按它执行所有数据集分析。
