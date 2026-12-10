# 问卷—行为独立分析与第2.3节七组推荐实验

分支 `codex/yahoo-habits-section23`。新的入口在 `experiments/yahoo_habits/`。
先完成真实数据分析A/B/C，再运行七组DQN。已有 `formal_q1_v1` 输出不覆盖。
只改动旧模块的浮点分类边界；原Q1实验入口仍保留，但不能当作老师第2.3节实验。

## 本次修复与原2.3节

- 修复 `experiments.yahoo_selective.analysis.patterns` 的0.2浮点边界，容差1e-10。
  例如 `1-4/5` 不再被误判为严格小于0.2。旧标签与旧子群模型不能自动变成新结果。
- **原2.3节分组直接复用 `experiments.yahoo_em.data.questionnaire_groups`**，不使用上述
  分析分类器：五题完全相同；两端均值均比中立高至少1；正向均值更高；负向均值更高；其他。
  全5400人原分组人数为2000/2201/934/184/81，数据读取时校验。
- 复用原 `estimate_propensities`：仅calibration用户，随机星级计数加0.5平滑，
  `mu_r=active_count_r/(N_cal*1000*random_marginal_r)`，截断[1e-5,1-1e-5]；
  `mu_ur=.5*global_mu_r+.5*group_mu_gr`。保存原始比值、边界截断和完整五组混合表。
- E2直接使用此mu；**不进行反馈率放大、用户内最大值归一化或额外截断**。
  数值边界处理属于原估计方法，与旧实验为了匹配85%反馈率的大规模截断不同。
- B保持冻结，不重新训练DeepFM；本次不需要C或记录网络权重。

## 三项真实数据分析

`python -m experiments.yahoo_habits.analyze` 不读取B权重或用户向量。
沿用EM根目录用户映射和calibration/validation/test划分，保留实际原始ID。
正式模式要求5400人、3238/1078/1084划分；smoke允许既有小样本EM产物。

### A：群体关联

问卷两个预先固定的连续对比：

- 高分偏向：Q5/Q6均值减Q2/Q3均值；
- 两极偏向：Q2/Q3/Q5/Q6均值减Q4。

分别按负、零、正分三组。空组保留；少于20人标记small_group，不按结果合并或挑组。
每组分别统计主动与随机星级分布（每星加0.5），输出相对富集率和两个行为指标：

- 高分对低分：`log(active_high/random_high)-log(active_low/random_low)`；
- 两极对中间：`log(active_extremes/random_extremes)-log(active_mid/random_mid)`。

high为4/5星、low为1/2星、mid为3星。分母分子均为对应来源中的比例。
计算正组减负组差值；每组内以用户为单位bootstrap1000次，始终成对重采样两类记录。
输出每个池，test为主，训练池和验证池仅作描述。95%区间未做多重比较校正，不自动宣称显著性。

### B：个体关联

行为估计过程不使用问卷、问卷分组、B模型或问卷网络。两个五维组成分布分别向calibration
的主动/随机总体分布平滑，`(个人计数+s*总体分布)/(个人总计数+s)`。
主平滑强度5，固定敏感性1/20，**不选择与问卷最相关的强度**。
从两类平滑分布计算与A一致的高分/两极行为对比，再与问卷对比计算跨用户Spearman。

报告全部、五题非恒定、历史10–19/20–49/50+三个样本量切片；相关性以用户bootstrap。
额外用500次条件Dirichlet抽样估计组成不确定性，判断行为对比的区间是否跨0；问卷方向为0
或行为方向不确定者都不强行标成一致/不一致。保存全部逐人指标、区间和计数。
这些区间忽略总体先验估计误差和来源间依赖，只是稀疏性诊断，不是客观反馈概率的后验。
五题全同者单独标记；跨用户对比相关性与“每人五题内部相关”不是同一种统计量。

### C：留出记录预测

三类输入：P0零问卷、P1本人问卷、P2打乱问卷。三者完全相同5→8→5结构与初始概率；
完整向量在各池内打乱，固定三个排列seed901/902/903；模型seed2022/2023/2024。
因此正式C有每seed 1+1+3=5次拟合，总计15次小模型训练；不能把排列和用户混作独立样本。

共同的非问卷喜好参照是每用户10条随机评分向calibration随机边际平滑（固定强度10）。
**允许留出用户随机评分作为共同输入，留出主动记录只作目标**。
它是“给定随机评分喜好参照后，预测历史记录”的任务，不是未来线上行为预测。
不使用已学习过目标历史的B用户向量，也不使用原第3.1节含问卷的喜好辅助模型。

模型预测mu，六类记录概率为`pi*mu`与`1-sum(pi*mu)`；拟合calibration的1000首歌计数，
验证NLL选模（包含epoch0），最多400轮、patience40、Adam .01、修正项L2权重.001。
三个条件均可学习整体基准；P0只有共同的零输入，P1/P2可以学习输入依赖。
保存重载后才计算test的记录NLL、总数MAE、星级计数MAE、已记录星级NLL。
保存P1−P0/P2逐用户配对区间；不把微小改进自动解读为个体自报准确。

## 七组策略实验

| 组 | 训练环境 | 五维习惯输入 |
|---|---|---|
| R0 | E0全反馈 | 全0 |
| R1 | E1问卷映射 `(q-1)/4` | 全0 |
| R2 | E1 | 本人E1反馈概率 |
| R3 | E1 | 池内打乱的E1反馈概率 |
| R4 | E2原第2.3节mu | 全0 |
| R5 | E2 | 本人E2反馈概率 |
| R6 | E2 | 池内打乱的E2反馈概率 |

全组同一状态维度：冻结B用户向量 + 有序、左补零的最近三条`[歌曲向量,已反馈原始评分或0,观测标记]`
+ 五维习惯概率。不输入潜在评分、低分计数器或问卷分组标签。
习惯向量按原概率输入，不逐人归一化；E2数值通常小于E1，跨环境输入幅度差异不能忽略。
打乱seed固定20261209，跨模型seed保持同一映射，训练/验证/测试绝不跨池。

- 冻结B采样1–5星；反馈时reward为原始星级，沉默为0。
- 潜在评分≤2累加连续低分，非低分清零；K=2或最长30步终止；禁止会话内重复。
- 独立Double DQN，与之前受控下游同一核心：128/128 ReLU，Adam .001，gamma .9，
  epsilon .1，warmup1000，batch128，replay20000，Huber，梯度裁剪10，target每320次更新。
- 默认20轮×10000step×7组×3seed=420万训练交互；一组一组顺序运行。
- **验证选模使用sum gamma^t observed_reward的平均值**，与训练折扣目标一致，并列取最早；
  同时保留不折扣奖励与潜在累计评分。保存第10轮模型与全部学习曲线，不按test修改轮数。
- 每位验证/test用户默认5次会话；各策略共享按原用户ID、seed、split、重复编号生成的随机流。
- 这是Standalone DQN，不是旧EasyRL4Rec collector的逐字复现。
- 仍是warm-user实验：冻结B使用过各池用户的历史主动记录，但新策略只从calibration交互训练。

### 反馈率预检查

`--preflight-only`只加载B并评估calibration用户，输出E0/E1/E2在均匀候选下的参考反馈率、
用户分位数、随机策略的实际反馈率/反馈次数/零反馈会话率。参考率<5%标记稀疏提示。
此提示不自动换概率或阻止原方法实验。完整训练也会保存同样预检查。
若要校准反馈率，必须另设明确版本；本实现只运行原始机制，不隐式提供替代结果。

### 交叉评价、E3与配对诊断

每组至少在E1和E2环境评价；R0另在E0评价。**跨环境时习惯输入仍是训练时的来源**。
例如R2_in_E2就是E3：仍输入问卷概率，但按原2.3节mu反馈。
主对比：R2−R1/R3在E1、R5−R4/R6在E2；R1−R0在E1、R4−R0在E2。
错配对比：R2_in_E2−R5_in_E2，以及R1_in_E2−R4_in_E2。

额外基线：random、greedy_rating、greedy_feedback均在三环境评估。后两者直接读取B概率，
信息条件更强，不能当作公平的同信息算法比较。

配对诊断使用相同用户、同一事实历史与候选掩码：

1. R2/R5本人习惯换成同池donor习惯，检查下一首是否改变及其反馈概率、期望评分、低分风险。
2. R2/R5替换成另一来源的习惯，明确标注可能超出训练输入分布。
3. 所有策略对刚发生的一步比较隐藏评分/展示同一潜在评分。额外单列两种观测均有正概率的子集；
   E0强制隐藏等不在支持范围内的情况不能作为自然行为结论。

最多每用户前3个事实决策位置，seed流与最终评价不同；事实会话终止后不制造下一步。
先在用户内平均，再跨用户平均，避免长会话用户权重过大。输入敏感性不等于主动信息获取。
沉默后与反馈后下一步指标另作描述汇总，有存活/用户/物品选择差异，不能直接作因果结论。

### 指标及输出

每步记录选择歌曲的期望反馈概率，及动作选择前**剩余候选歌曲**的平均反馈概率；两者差值
为feedback_advantage。另记录期望评分、低分风险、潜在采样星级、反馈标记、动作。
汇总折扣/不折扣回报、潜在累计评分、长度、静默离脱、覆盖率/首推集中度与沉默后行为。
根目录`summary.json/csv`为seed均值/样本SD，`paired_seed_differences.json`保留逐seed差值。
完整轨迹用于复核；seed×用户×重复不能作为相互独立的训练重复。

A/B的行为代理与E2不相同，结果文件明确分开。七组主结果不依赖A/B的个体分类，因此不把
由问卷构造出的E2当作独立真相，也不自动声称发现“言行不一致代价”。

## 服务器运行顺序

在原项目根目录，激活原NumPy/SciPy/PyTorch/matplotlib环境。无需安装新大型框架。
默认路径沿用服务器既有EM完整产物；如实际路径不同，替换`EM_ROOT`对应位置即可。
需要根目录`original_user_ids.npy`、`splits.json`及每seed的`B/best.pt`。
有`groups.npy`、`data_audit.json`、`expected_ratings.npy`时会进行额外核验。

```bash
git fetch origin codex/yahoo-habits-section23
git switch codex/yahoo-habits-section23
git pull --ff-only origin codex/yahoo-habits-section23

# 1. 小规模流程检查，使用服务器完整B模型也可以
bash scripts/run_yahoo_habits.sh smoke \
  visual_results/yahoo_em/formal_bc_50rounds_v1 \
  visual_results/yahoo_habits/server_smoke_v1 cuda \
  > yahoo_habits_smoke.log 2>&1
```

smoke包含三项分析、七组短训练、模型重载、配对诊断、图表和轨迹审计；分析使用该根目录的
全部用户但缩短bootstrap/模型轮数，RL只取各池前5人。最后应显示`status: passed`。

```bash
# 2. 三项真实数据分析（CPU即可，不读取B权重）
bash scripts/run_yahoo_habits.sh analysis \
  visual_results/yahoo_em/formal_bc_50rounds_v1 \
  visual_results/yahoo_habits/analysis_v1 cpu \
  > yahoo_habits_analysis.log 2>&1

# 3. 正式用户上的原始反馈率检查（不训练DQN）
bash scripts/run_yahoo_habits.sh preflight \
  visual_results/yahoo_em/formal_bc_50rounds_v1 \
  visual_results/yahoo_habits/preflight_v1 cuda \
  > yahoo_habits_preflight.log 2>&1
```

检查每seed的`preflight.json`与日志中的`calibration reference rates`，确认采用的是
未放大的原始E2。出现稀疏提示不代表程序失败，但意味着该环境的正奖励样本少。
按已确定的“原始E2”主实验执行下面命令即可；不要根据test表现临时改变概率或预算。

```bash
# 4. tmux内运行正式七组（21次DQN，每次20万step）
bash scripts/run_yahoo_habits.sh rl \
  visual_results/yahoo_em/formal_bc_50rounds_v1 \
  visual_results/yahoo_habits/rl_v1 cuda \
  > yahoo_habits_rl.log 2>&1
```

完整参数可用`python -m experiments.yahoo_habits.analyze --help`与
`python -m experiments.yahoo_habits.rl --help`查看。`--arms R0 R1 R2 R3 R4 R5 R6`可选组，
但正式主对比使用默认全部组。输出目录必须不存在；当前不支持自动断点续跑，重试请换目录。
CPU本地验证不能保证CUDA无平台问题，所以必须先跑服务器smoke。

## 结果打包

保留全部JSON、CSV、PNG、反馈表和日志，排除模型权重：

```bash
tar --exclude='*.pt' -czf yahoo_habits_results.tar.gz \
  visual_results/yahoo_habits/analysis_v1 \
  visual_results/yahoo_habits/preflight_v1 \
  visual_results/yahoo_habits/rl_v1 \
  yahoo_habits_analysis.log yahoo_habits_preflight.log yahoo_habits_rl.log
```

重点文件：

- analysis：A/B的`results.json`、B逐人CSV、C的各seed/排列预测指标及配对区间；三张诊断图。
- rl：`section23.json`、`feedback_and_inputs.npz`、`donors.json`、完整/实际用户池，
  每seed预检查、训练历史/选择、轨迹、配对上下文；根目录汇总/差值/学习曲线及`verification.json`。
- 不包含原始数据文件或B权重；包含匿名用户ID及反馈向量（E1向量由问卷映射），用于复核。

## 已实施的测试

测试覆盖0.2边界、原五组规则、2.3节手算和半全局半分组、留出随机评分隔离、
非问卷先验、平滑行为对比、池内完整向量打乱、真实E2无放大、隐藏评分不入状态、
剩余候选参考反馈率、折扣回报、观测标记配对干预、E3保持问卷输入、
修改测试目标不改变预测模型或DQN选模，以及合成问卷信号能否被预测模型学到。
自动轨迹审计独立检查终止、反馈边界、奖励、折扣累计值、无重复、每用户重复次数、
同seed七组初始化一致及按验证折扣回报选模。
本地运行只验证实现，不把小模型/短训练结果写成研究结论。


### 本地验证记录（2026-12-10）

15项新增测试、13项旧选择性反馈测试、5项原下游测试全部通过。
原2.3节生成的五组mu与本地两个seed旧`C_lambda_0.5/best.pt`中的mu逐值完全相同。
启动脚本完成三分析/七组/图表/审计；另用两个seed完成14个短程策略训练，核验48个
评价文件、480个会话、3161步。真实5400人数据的短程分析覆盖两个模型seed和三个
打乱排列，全部完成。短程训练和少量bootstrap仅作工程验证，不提供正式研究结论。
