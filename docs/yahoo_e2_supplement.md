# E2 反馈尺度、密度匹配和标准化输入补做实验

本实验保留 `yahoo_habits/rl_v1`，只读复用其中 R0–R6 的 best.pt。新增结果写入独立目录；已有输出目录会被拒绝，不覆盖、不自动续跑。无须重跑 A/B/C。服务器必须保留原训练权重，不能用排除了 `.pt` 的压缩包作为 BASE_RL_ROOT。

## 设计

| 组 | 训练环境 | 五维习惯输入 |
|---|---|---|
| R7 | E2_scaled = 4 × E2_raw | 全零 |
| R8 | E2_scaled | 本人 E2_scaled |
| R9 | E2_scaled | 划分内打乱的 E2_scaled |
| R10 | E1_matched = c × E1 | 全零 |
| R11 | E2_raw | 本人 E2_raw 的校准集逐维 z-score |
| R12 | E2_raw | 划分内打乱的同一 z-score |

共 6 组 × 3 seed = **18 个新增模型**。原 R4 是标准化消融的零输入对照，R5/R6 是原数值本人／打乱输入对照，因此不再训练完全相同的零输入组。所有状态维数与原实验一致。

`alpha=4` 是常数曝光概率 25% 的敏感性假设，不是从 Yahoo 日志识别出的曝光概率。要求所有群组和潜在星级共享这个曝光概率，单有平均曝光率不足以成立。原第 2.3 节概率保持不变；任何概率超界直接报错，禁止截断。

每个 seed 用对应冻结 B 的 `P(r|u,i)`，在**全部校准用户 × 全部 1000 物品的均匀分布**上计算参考反馈率：

```
reference(table) = mean_{u in calibration, i in catalog} sum_r P_B(r|u,i) table[u,r]
c = reference(E2_scaled) / reference(E1)
```

因此 E1_matched 与 E2_scaled 的校准参考反馈率相等。正式预计约 8.7%，c 约 0.102；精确值按 seed 存入 design.json。系数不使用验证／测试结果，不按策略运行后的反馈率调整。不同策略实际访问的状态分布不同，实际反馈率不一定相等。匹配后比较仍包含问卷的个人异质性和五组概率结构等差异，不能称为只有曲线形状变化。

标准化均值、总体标准差（ddof=0）仅从校准用户的 E2_raw 表计算，应用到所有划分。标准差 < 1e-12 的维度用 scale=1，避免除零；不截断。标准化值只是网络输入，不作为环境反馈概率。R11/R12 的奖励、评分可见性、终止条件与 R4–R6 完全一致。打乱映射与原实验一致（seed 20261209，各划分内部置换）。

全部超参数直接继承 BASE_RL_ROOT/config.json，包括 20 × 10000 训练步、gamma=0.9、验证集折扣回报选模及 5 repeats，避免误用不同预算。冻结 B 的权重、用户映射、划分 SHA256 必须与原实验相同。原结果关键文件运行前后再次校验哈希。

## 评估和事先规定的比较

旧 R0–R6 与新 R7–R12，统一在 E1、E2_raw（文件中仍记 E2）、E2_scaled、E1_matched 评估；附每个环境的 random、greedy_rating、greedy_feedback。每个 seed 共 64 份评估，正式三 seed 共 192 份、1,040,640 个回合。贪心参考线使用完整模拟概率，信息条件强于 DQN。

跨环境时**保留训练输入**：R2 放到 E2_scaled 仍用问卷向量；R11 放到 E1 仍用原 E2 的 z-score。本次没有混入“替换为目标环境输入”的另一种协议。

事先规定比较在 paired_seed_differences.json 中完整输出：

- 在 E2_scaled：R7−R0、R7−R1、R7−R4，检查缩放环境适应；R8−R7、R8−R9，检查群组输入使用。
- 在 E2_scaled 和 E1_matched 两个共同测试环境分别比较 R7−R10，检查参考密度匹配后的机制差异；在 E1_matched 比较 R10−R1。
- 在 E2_raw：R7−R4、R8−R5，检查密集反馈训练后的迁移；R11−R4、R11−R5、R11−R12、R12−R6，检查仅改变输入编码的影响。

主要指标是同一环境中的折扣观测回报。次要指标包括实际反馈率、整轮／首步期望反馈、相对候选集反馈优势、潜在评分、低分风险、步数、零反馈回合比例、五组拆分结果。首步指标避免跨步生存权重，但模型之间的比较仍不等同于机制因果识别。

所有策略输出固定情境的隐藏／显示反馈探针；本人输入组 R2/R5/R8/R11 还输出固定用户、历史和候选集的本人→他人输入探针（含排除相同向量的结果）。统计先在用户内聚合。这证明输入敏感性，不证明主动获取终止信息。

训练诊断保留每轮反馈率、TD loss、验证曲线、所选轮次和非零奖励样本总数。不将 R7 反超或 R8≈R9 解释为“完全证实奖励饥饿”或“五组无用”。放大概率同时改变观察历史、采样和优化；三个 seed 也不能作为独立用户样本。

## 服务器运行

在仓库根目录、原来能跑 yahoo_habits 的 Python 环境执行：

```bash
git fetch origin
git switch codex/yahoo-e2-scale-ablation
git pull --ff-only origin codex/yahoo-e2-scale-ablation

em_root=visual_results/yahoo_em/formal_bc_50rounds_v1
base_root=visual_results/yahoo_habits/rl_v1

# 可选但建议：先跑短流程；此步骤在独立目录创建小训练预算的 R0-R6。
bash scripts/run_yahoo_e2.sh smoke "$em_root" "$base_root" visual_results/yahoo_e2/server_smoke_v1 cuda > yahoo_e2_smoke.log 2>&1

# 读取正式旧权重并检查身份、尺度、密度匹配及随机回合，不训练。
bash scripts/run_yahoo_e2.sh preflight "$em_root" "$base_root" visual_results/yahoo_e2/preflight_v1 cuda > yahoo_e2_preflight.log 2>&1

# 正式补做 18 个模型；结束时自动生成摘要并独立审计全部轨迹。
bash scripts/run_yahoo_e2.sh run "$em_root" "$base_root" visual_results/yahoo_e2/formal_v1 cuda > yahoo_e2_formal.log 2>&1
```

按顺序执行，前一步返回成功再继续。正式运行目录不能使用 preflight 目录。查看日志：

```bash
tail -f yahoo_e2_formal.log
```

完成后打包（保留服务器原始权重，传回包可排除权重）：

```bash
tar --exclude='*.pt' -czf yahoo_e2_results.tar.gz \
  visual_results/yahoo_e2/preflight_v1 \
  visual_results/yahoo_e2/formal_v1 \
  yahoo_e2_preflight.log yahoo_e2_formal.log
```

关键文件：`verification.json`、`source_preservation.json`、`summary.csv`、`paired_seed_differences.json`、`training_diagnostics.json`；每个 seed 的 `design.json`、`preflight.json`、`group_results.json` 和 `*_paired_probes.json`。

可独立复核归档，不需要权重：

```bash
python -m experiments.yahoo_e2.verify visual_results/yahoo_e2/formal_v1
```

如需重跑，请使用新输出目录。可用模块的 `--seeds 2022` 等参数拆分运行，必须属于原实验 seeds；每个输出会明确记录所含 seeds，不能把单 seed 结果当成三 seed。后续合并报告需显式处理，当前脚本不自动合并。

## 本地验证

新增单元测试覆盖：不截断缩放、校准集密度匹配、held-out 不参与拟合、标准化不改变环境、零方差处理、划分内打乱、跨环境保留训练输入、固定情境探针、权重／配置检查。并运行原 habits、selective、downstream 回归测试。

本地已有的小规模 EM 模型，E2 最大值约 0.2775，乘四非法，程序会拒绝。其端到端短流程使用显式 `--alpha 3`；这仅用于工程验证，不替代正式 alpha=4。四倍公式通过单元测试，正式归档 E2 最大值 0.2283 也已检查；服务器 smoke 使用全量正式 EM 划分，仍默认 alpha=4。
