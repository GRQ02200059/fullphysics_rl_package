# DC-H2 + Thermal Forecast 项目说明

本目录包含两条关联但相对独立的代码链路：

1. `model_dc_h2.py`
   数据中心电-冷-热-氢耦合优化原型，基于 `Pyomo` 建模并调用 MILP 求解器求解。
2. `package/`
   机房聚合温度 `ev` 的一小时滚动预测最小交付包，核心模型为 `BiLSTM-Attention`。
3. `rl_env.py`、`generate_rl_episodes.py`、`export_expert_trajectories.py`
   面向强化学习的数据与环境脚手架，用于生成场景、导出优化专家轨迹。

这次已完成三件事：

- 梳理代码功能和依赖关系。
- 在当前环境重新跑通预测、优化和 RL 数据链路的烟测。
- 生成可视化结果并重写说明文档。

## 目录结构

```text
mode/
├─ model_dc_h2.py
├─ test_model_dc_h2.py
├─ rl_env.py
├─ generate_rl_episodes.py
├─ export_expert_trajectories.py
├─ fast_thermal_forecast_cache.csv
├─ fast_thermal_forecast_cache_meta.json
├─ datasets/
│  ├─ rl_scenarios.csv
│  ├─ rl_scenarios_smoke.csv
│  ├─ expert_trajectories.csv
│  └─ expert_trajectories_recheck.csv
├─ package/
│  ├─ dataset_B302_1 2026.01.15.csv
│  ├─ run_bilstm_attention_only.py
│  ├─ run_bilstm_only.py
│  ├─ requirements_minimal.txt
│  ├─ outputs_artifact_recheck/
│  └─ outputs_retrain_recheck/
├─ analysis_outputs/
│  ├─ forecast_case_comparison.png
│  ├─ forecast_metric_comparison.png
│  ├─ forecast_scatter.png
│  ├─ optimization_schedule.png
│  ├─ rl_data_overview.png
│  └─ summary.json
└─ generate_visual_report.py
```

## 功能分析

### 1. 温度预测链路

入口文件：`package/run_bilstm_attention_only.py`

功能：

- 从 `dataset_B302_1 2026.01.15.csv` 读取原始时序数据。
- 将多测点温度压缩为聚合特征温度 `ev`。
- 使用未来已知协变量 `mfr_*`、`st_*`、`power_*` 进行一小时滚动预测。
- 支持两种模式：
  - `artifact`：直接加载已有 `model_artifact.pt` 推理。
  - `retrain`：基于当前数据重新训练一个 one-step 模型，再递归展开 360 步。

预测输出：

- `metrics.csv`
- `predictions.csv`
- `case_forecast.csv`
- `run_metadata.json`
- `train_history.json`（仅 retrain 模式）

### 2. 电-冷-热-氢优化链路

入口文件：`model_dc_h2.py`

功能：

- 从数据集提取 `IT_Load_*`，聚合成优化侧的 `L_rigid` / `L_flex` 负荷。
- 复用热预测缓存，得到每小时的 `T_agg_pred`、`T_sa`、`mfr`。
- 构造包括电网、柔性任务、热泵、冷却、氢储运、储热、蓄冷的 MILP。
- 导出调度结果到 `dc_h2_schedule.csv`。

模型当前更接近“可求解研究原型”，不是物理细节完全闭合的工业级模型。

### 3. RL 链路

入口文件：

- `rl_env.py`
- `generate_rl_episodes.py`
- `export_expert_trajectories.py`

功能：

- `rl_env.py`：提供与优化模型一致的轻量环境，动作维度为 7。
- `generate_rl_episodes.py`：对基础参数做随机扰动，生成 RL 场景样本。
- `export_expert_trajectories.py`：对场景逐个调用优化器，导出专家状态-动作-奖励轨迹。

## 这次修复的工程问题

为保证从仓库根目录可直接执行，本次补了两类工程性修复：

- 所有关键脚本改为优先解析本地脚本目录，不再要求先 `cd mode`。
- 优化求解器改为自动选择 `highs/appsi_highs/cbc/glpk`，当前实测使用 `highs`。
- 热预测缓存不再强依赖上一台机器的绝对路径，当前仓库自带缓存可直接复用。

## 环境依赖

当前实际跑通所需依赖：

```bash
.venv\Scripts\python.exe -m pip install numpy pandas torch pyomo highspy matplotlib
```

说明：

- `highspy` 用于给 `Pyomo` 提供 HiGHS MILP 求解器。
- `matplotlib` 用于生成 `analysis_outputs/` 下的图表。

## 已执行测试

### 1. 预测模型推理测试

命令：

```bash
.venv\Scripts\python.exe mode\package\run_bilstm_attention_only.py --mode artifact --max_cases 8 --output_dir mode\package\outputs_artifact_recheck
```

结果：

- 运行成功。
- 成功生成预测结果文件。
- 关键指标：
  - `RMSE = 0.00015992`
  - `MAE = 0.00013073`
  - `R2 = 0.98536`
  - `Step360_RMSE = 0.00009454`

### 2. 预测模型最小重训练测试

命令：

```bash
.venv\Scripts\python.exe mode\package\run_bilstm_attention_only.py --mode retrain --max_cases 8 --epochs 1 --batch_size 64 --output_dir mode\package\outputs_retrain_recheck
```

结果：

- 运行成功。
- 1 个 epoch 即可完成最小重训练流程。
- 关键指标：
  - `RMSE = 0.00022301`
  - `MAE = 0.00018157`
  - `R2 = 0.97154`
  - `Step360_RMSE = 0.00017002`

结论：

- 已训练 artifact 明显优于 1 epoch 快速重训练，这符合预期。

### 3. 优化模型约束测试

命令：

```bash
.venv\Scripts\python.exe mode\test_model_dc_h2.py
```

结果：

- 运行成功，输出 `model_dc_h2 test passed`。
- 验证了电功率平衡、氢平衡、热平衡、冷平衡、热泵源侧关系及终端库存约束。

### 4. 优化模型主流程测试

命令：

```bash
.venv\Scripts\python.exe mode\model_dc_h2.py
```

结果：

- 运行成功，求解状态 `ok optimal`。
- 当前数据下优化时域为 `23` 小时。
- 汇总结果：
  - `目标函数值 = 54829.57`
  - `总购电量 = 78558.21`
  - `燃料电池总发电 = 0.00`
  - `总供热量 = 2912.37`
  - `期末 S_src = 5000.00`
  - `期末 S_loc = 4000.00`

### 5. RL 场景生成测试

命令：

```bash
.venv\Scripts\python.exe mode\generate_rl_episodes.py --episodes 2 --output mode\datasets\rl_scenarios_smoke.csv
```

结果：

- 运行成功。
- 生成 `2` 个 episode，共 `46` 行场景数据。

### 6. 专家轨迹导出测试

命令：

```bash
.venv\Scripts\python.exe mode\export_expert_trajectories.py --scenario_csv mode\datasets\rl_scenarios.csv --output mode\datasets\expert_trajectories_recheck.csv --max_episodes 1
```

结果：

- 运行成功。
- 导出 `1` 个 episode，共 `23` 行专家轨迹。

### 7. RL 环境交互烟测

执行了 `reset()` 和一次零动作 `step()`，环境可正常返回：

- 观测维度：`18`
- 动作维度：`7`
- 单步奖励：约 `-1606.86`

## 可视化结果

图表由以下命令生成：

```bash
.venv\Scripts\python.exe mode\generate_visual_report.py
```

输出目录：`mode/analysis_outputs/`

### 预测样例对比

![forecast case](analysis_outputs/forecast_case_comparison.png)

### 预测指标对比

![forecast metrics](analysis_outputs/forecast_metric_comparison.png)

### 预测最终步散点

![forecast scatter](analysis_outputs/forecast_scatter.png)

### 优化调度结果

![optimization schedule](analysis_outputs/optimization_schedule.png)

### RL 场景与专家轨迹概览

![rl overview](analysis_outputs/rl_data_overview.png)

汇总数据见：`analysis_outputs/summary.json`

## 快速复现顺序

```bash
.venv\Scripts\python.exe mode\test_model_dc_h2.py
.venv\Scripts\python.exe mode\model_dc_h2.py
.venv\Scripts\python.exe mode\package\run_bilstm_attention_only.py --mode artifact --max_cases 8 --output_dir mode\package\outputs_artifact_recheck
.venv\Scripts\python.exe mode\package\run_bilstm_attention_only.py --mode retrain --max_cases 8 --epochs 1 --batch_size 64 --output_dir mode\package\outputs_retrain_recheck
.venv\Scripts\python.exe mode\generate_rl_episodes.py --episodes 2 --output mode\datasets\rl_scenarios_smoke.csv
.venv\Scripts\python.exe mode\export_expert_trajectories.py --scenario_csv mode\datasets\rl_scenarios.csv --output mode\datasets\expert_trajectories_recheck.csv --max_episodes 1
.venv\Scripts\python.exe mode\generate_visual_report.py
```

## 当前限制

- 优化模型更偏研究原型，暂未体现完整工业约束和更细的设备运行逻辑。
- `run_bilstm_only.py` 目前与 `run_bilstm_attention_only.py` 基本重复，没有形成真正独立的 BiLSTM-only 流程。
- 当前优化结果中燃料电池和氢运输未被激活，说明在现参数下该路径不是最优策略，并不代表这部分代码无效。
- 热预测缓存是仓库自带结果，适合当前数据集快速复现；如果更换数据集，应重新生成缓存。

## SAC 强化学习训练

新增脚本：`train_sac_dc_h2.py`

功能：

- 生成多场景 RL 训练集。
- 调用优化模型导出专家轨迹。
- 将专家轨迹回放成环境 transition，作为 SAC replay buffer warm start。
- 先做一轮行为克隆预热，再进行在线 SAC 训练。
- 输出训练日志、模型权重、评估结果和可视化图表。

### 训练命令

```bash
.venv\Scripts\python.exe mode\train_sac_dc_h2.py --output_dir mode\sac_outputs_longrun
```

### 训练输出

目录：`mode/sac_outputs/`

主要文件：

- `datasets/rl_scenarios.csv`
- `datasets/expert_trajectories.csv`
- `best_sac_model.pt`
- `final_sac_model.pt`
- `training_episode_returns.csv`
- `update_history.csv`
- `eval_history.csv`
- `policy_episode_summary.csv`
- `policy_rollout_traces.csv`
- `metrics.json`
- `training_returns.png`
- `sac_losses.png`
- `eval_returns.png`
- `policy_rollout_comparison.png`

### 本次 SAC 实测结果

当前默认训练配置：

- 场景数：`64`
- 在线训练步数：`30000`
- replay buffer：`100000`
- `learning_starts = 1024`
- `random_steps = 512`
- `bc_epochs = 20`
- `eval_interval = 2500`

本次长训练实测配置：

- 场景数：`64`
- 训练/验证/测试划分：`45 / 10 / 9`
- 在线训练步数：`30000`
- 专家预填充 transition：`1035`

长训练结果摘要：

- 最佳验证回报：`-61044.23`
- 测试集 SAC 平均回报：`-60554.02`
- 测试集零动作基线平均回报：`-60601.54`
- 测试集专家动作映射平均回报：`-228228.31`

解释：

- 长训练后的 SAC 已略优于零动作基线，并继续显著优于“直接把优化专家解粗映射到 RL 动作空间”的 baseline。
- 训练曲线仍有波动，说明当前奖励设计、动作映射和训练稳定性还有继续优化空间。
