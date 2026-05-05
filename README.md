# Full-Physics RL Package

这个文件夹用于集中交付当前“物理模型 + RL 训练 + 结果分析”相关的关键内容，便于后续复现、归档和论文整理。

## 目录结构

- `code/`
  - 关键运行代码与 RL 算法脚本
  - 包含物理模型、环境、数据生成、PPO/SAC 训练、可视化与测试脚本
- `data/`
  - 关键输入数据与中间数据
  - 包含原始场景数据、热预测缓存、RL 场景数据、专家轨迹和调度结果
- `results/`
  - 已完成训练与分析结果
  - 包含 `ppo_outputs_fullphysics_500k` 和 `benchmark_reports_fullphysics`
- `docs/`
  - 说明文档与论文摘录
  - 包含历史版项目说明、训练方案和 Word 提取文本

## 关键文件

- 物理模型：[code/model_dc_h2.py](/e:/desktop/code/11/mode/fullphysics_rl_package/code/model_dc_h2.py)
- RL 环境：[code/rl_env.py](/e:/desktop/code/11/mode/fullphysics_rl_package/code/rl_env.py)
- PPO 训练：[code/train_ppo_dc_h2.py](/e:/desktop/code/11/mode/fullphysics_rl_package/code/train_ppo_dc_h2.py)
- SAC 训练：[code/train_sac_dc_h2.py](/e:/desktop/code/11/mode/fullphysics_rl_package/code/train_sac_dc_h2.py)
- 场景生成：[code/generate_rl_episodes.py](/e:/desktop/code/11/mode/fullphysics_rl_package/code/generate_rl_episodes.py)
- 基准测试汇总：[results/benchmark_reports_fullphysics/benchmark_summary.csv](/e:/desktop/code/11/mode/fullphysics_rl_package/results/benchmark_reports_fullphysics/benchmark_summary.csv)
- 最新完整物理模型训练结果：[results/ppo_outputs_fullphysics_500k/metrics.json](/e:/desktop/code/11/mode/fullphysics_rl_package/results/ppo_outputs_fullphysics_500k/metrics.json)

## 当前模型范围

当前交付包对应的是“完整物理链路增强版”环境，已经包含：

- 热感知数据中心负荷与冷却相关状态
- 绿电占比约束与缺口惩罚
- 绿电购入与本地绿电直接消纳
- 电解制氢 `P_el`
- 绿氢库存 `S_green_h2`
- 绿氢燃料电池出力 `P_fc_green`
- 基于 `MLP` 的 `PPO` 与 `SAC` 训练脚本

当前 `RL` 环境是高维连续控制问题，动作维度为 9，适合继续做奖励重塑、动作约束收敛和算法对比实验。

## 代表性结果

来自 [benchmark_summary.csv](/e:/desktop/code/11/mode/fullphysics_rl_package/results/benchmark_reports_fullphysics/benchmark_summary.csv) 的关键结果如下：

- `100k` 训练：相对零动作基线提升 `34702.85`
- `300k` 训练：相对零动作基线提升 `36095.68`
- `500k` 完整物理模型训练：相对零动作基线提升 `35850.40`

来自 [metrics.json](/e:/desktop/code/11/mode/fullphysics_rl_package/results/ppo_outputs_fullphysics_500k/metrics.json) 的 `500k PPO` 结果：

- `episodes = 224`
- `total_timesteps = 500000`
- `best_val_return = -69628.20`
- `test_mean_return = -69736.93`
- `test_zero_mean_return = -105587.34`

结论是：当前 `PPO` 策略已经稳定优于零动作基线，但 `300k` 到 `500k` 收益提升很小，训练基本进入平台区。

## 结果位置

- 完整物理模型长训结果目录：
  - [results/ppo_outputs_fullphysics_500k](/e:/desktop/code/11/mode/fullphysics_rl_package/results/ppo_outputs_fullphysics_500k)
- Benchmark 图表与汇总目录：
  - [results/benchmark_reports_fullphysics](/e:/desktop/code/11/mode/fullphysics_rl_package/results/benchmark_reports_fullphysics)
- 绿电诊断：
  - [results/ppo_outputs_fullphysics_500k/green_diagnostics](/e:/desktop/code/11/mode/fullphysics_rl_package/results/ppo_outputs_fullphysics_500k/green_diagnostics)
- 策略行为解释：
  - [results/ppo_outputs_fullphysics_500k/policy_behavior_report](/e:/desktop/code/11/mode/fullphysics_rl_package/results/ppo_outputs_fullphysics_500k/policy_behavior_report)

## 复现建议

在包根目录 `fullphysics_rl_package` 下执行。

安装最小依赖：

```powershell
pip install -r code\package\requirements_minimal.txt
```

运行模型测试：

```powershell
python code\test_model_dc_h2.py
```

重新生成 RL 场景数据：

```powershell
python code\generate_rl_episodes.py --dataset code\package\dataset_B302_1 2026.01.15.csv --output data\datasets\rl_scenarios.csv
```

重新训练 PPO：

```powershell
python code\train_ppo_dc_h2.py --dataset code\package\dataset_B302_1 2026.01.15.csv --output_dir results\ppo_outputs_retrain
```

重新生成训练诊断图：

```powershell
python code\generate_green_training_report.py --run_dir results\ppo_outputs_retrain
python code\generate_benchmark_report.py
python code\generate_policy_behavior_report.py --run_dir results\ppo_outputs_retrain
```

## 说明

- `docs/README.md` 是原项目说明文档，保留历史背景。
- 这个顶层 `README` 侧重“交付包视角”的使用说明。
- 如果后续继续研究，优先建议改奖励函数和动作空间，而不是单纯继续拉长训练时长。
