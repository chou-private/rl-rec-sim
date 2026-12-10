# Yahoo R3：选择性反馈、静默离脱与言行一致性

> 历史版本说明：本页描述Q1两组实验，并非11月30日报告第2.3节五组方法。
> 新实验、分类边界修复和运行命令见 [yahoo_habits_section23.md](yahoo_habits_section23.md)。
> 原有子群模型受旧分类边界影响，不能直接作为修复后的子群结果。

入口：`python -m experiments.yahoo_selective.run`。实现本次四页方案的 E0–E4、
两种奖励、典型子群分别训练、E3 一致性分层，以及同环境跨策略比较。
原有实验文件不改动。正式实验由服务器执行，本地 smoke 仅证明流程可运行。

## 与方案对应的固定设置

- 冻结每个 seed 的 B 分类 DeepFM；采样 1–5 星作为**模拟潜在评分**，不是观测真值。
  共享该 B 的用户/歌曲向量，保持冻结。只依赖 B，不要求 C checkpoint。
- 沿用之前独立下游 Double DQN（`experiments.yahoo_downstream.core`），不是旧
  EasyRL4Rec/tianshou collector 的逐字复现。128/128 ReLU、Adam .001、gamma .9、
  epsilon .1、Huber、梯度裁剪10、target每320次更新、batch128、replay20000、warmup1000。
- 每组每 seed 10×10000 次交互；seed 2022/2023/2024。正式模式要求5400人，
  calibration/validation/test分别3238/1078/1084；smoke明确允许小模型。
- 状态为用户向量 + **按时间顺序左补零的三条** `[歌曲向量,已反馈原始评分或0,观测标记]`。
  这比旧版本最近三步均值更能保留低分顺序。所有实验组共享结构、维度和同 seed 初始化。
  隐藏评分、低分计数器、倾向向量不输入策略。
- 真实低分≤2，无论反馈与否都累加连续低分；非低分清零；K=2或30步终止。
  计入触发终止的推荐，禁止同会话重复。没有旧距离离脱规则。
- raw：反馈时奖励为原始1–5分，否则0。centered：反馈时为评分−3，否则0。
  中心化只改reward，不改状态里的可见原始评分。
- 每个 epoch 按**本组训练机制下验证用户的观测累计reward**选模，并列选最早。
  每位验证/测试用户默认重复5个会话，使用固定、配对的随机流；先重载所选模型再测试。
  环境随机流与探索/回放随机流分开；各组同一用户/重复编号的随机数相同。
- 各seed是B模型和DQN的联合重复，无法分离两种训练随机性。

## 倾向估计来源与一致性

老师提到的“第2.3节”在本次所附11月24日报告中没有同编号定义。因此不把某个
新估计器冒充该节的确定实现：主入口默认沿用仓库既有
`scripts/analyze_yahoo_questionnaire_recording.py` 的 **Q1两组 pooled ratio** 思路，
并提供另外两种来源。参数及公式均随结果保存；如需其他第2.3节产物，可再对接。

1. `--propensity-source q1`（默认）：Q1≥4与Q1≤3两组。
   `mu_g(r) = 历史星级记录数 / (组人数 × 1000 × 组随机评分比例)`。
   仅用 calibration 用户估计；随机评分计数加0.5平滑，截断至[1e-8,1]，记录原值与截断。
   缺组时回退全局并审计。组内用户共用曲线，**不是个体客观倾向**。
2. `--propensity-source history`：逐人历史星级占比向 calibration 的总体历史分布收缩
   （20条先验），除以 calibration 随机评分边际分布。它是相对选择倾向的**代理**，
   不是已识别的反馈概率；共同分母不能完全去除个体偏好差异。不直接把历史占比当概率。
3. `--propensity-source recording --recording-root ...`：加载第7节网络的本人问卷输出；
   校验划分与问卷哈希。网络本身输入Q2–Q6，故与问卷的相似性**不能作为独立言行一致证据**。

每次都额外保存 `history_proxy/consistency.json` 与逐人CSV，满足个体层面补充诊断。
所有来源只读取 calibration 的随机评分值；留出用户过去的自发记录允许用于个体画像，
与之前 warm-user 设定一致。留出随机评分不参与倾向校准、策略更新或选模。

逐人 Spearman采用平均秩处理并列；常量向量相关性未定义，CSV留空并单独计数，
**不当成0或删去后不报告**。输出总体、各用户池、去除五题全同者的相关/余弦分位数。
原始正向量的余弦可能普遍偏高，不宜单独用来判定一致。

形状规则预先固定：先除以用户内最大值，以0.2为阈值；range<0.2为flat；两端均比
中间高≥0.2为U型（优先判定）；高端均值−低端均值≥0.2为high，反向为low。
未归入四类的倒U或其他形状保留`other`，不强塞进flat。因此输出**5×5**混淆矩阵，
前四类是方案四类，额外类用于审计。两边均非other且同类为一致、不同类为不一致；
任一边other为未定类，单独列出。规则是描述性划分，不是统计显著性检验。

## 反馈触发与对齐

主实验 `--trigger probability`：问卷为 `(Q2:Q6−1)/4`；估计倾向先除以用户内最大值，
再用单一alpha缩放并截断到1。在calibration用户、均匀候选歌曲、冻结B评分分布下，
用二分法匹配E1的平均反馈率；校准后对验证/测试固定。匹配的是随机推荐参考率，
**不强行匹配策略最终获得的反馈率**，因为后者正是研究指标。

方案的alpha≤1不总能达到目标，因此允许alpha>1并截断、记录饱和格数；这项明确的
修订避免产生无效概率或悄悄匹配失败。不逐人匹配，以保留个体总体反馈意愿差异。

补充 `--trigger deterministic`：问卷≥4触发；估计倾向用全局top-m（m=0…5），
只在calibration选与问卷参考率最接近的m，边界并列全包含。离散规则一般不能精确
对齐，实际差距写入audit；不添加未指定的“问卷全低则改选最高分”回退。

## 条件与指标

- E0全反馈、E1问卷、E2选定估计来源；各自训练。
- E3就是输出`*_E1_in_E2`，复用E1模型，无重训。
- E4_high只反馈4/5分；E4_extremes反馈1/2/5分；E4_low只反馈1/2分。
- `--subgroups`：E1按问卷形状、E2按估计形状分别训练并在同形状的留出用户上评估。
  空池跳过并写原因/人数。smoke先分组再取少量用户，避免截断误清空全部小群体。
- 加入random、greedy_rating、greedy_feedback基线。
- E0/E1/E2模型均在E0/E1/E2环境交叉评估。优先比较同环境下的策略，例如
  E1_in_E1−E0_in_E1、E2_in_E2−E0_in_E2，E3比较E1_in_E2−E2_in_E2。
  跨环境reward不同不能直接解释为策略变好了。

输出反馈率、1–5星比例、高反馈区间（本用户触发概率≥0.5的**采样星级**）占比、
会话长度、低分离脱率、静默离脱/全部会话、静默离脱/低分离脱、观测累计reward、
模拟潜在累计评分、每步潜在评分、覆盖率、初推集中度。覆盖率基于全部评估重复的
动作集合，所有组重复数相同；不能直接和旧单次会话覆盖率比较。

`users`统计独立用户，`episodes`统计会话；比例指标按总step或总会话汇总。
均值/样本标准差按seed计算，不把seed×用户×重复作为独立样本。
三个seed的小标准差不能代替充分的统计证据。连续抽样仍允许策略记住评分分布；
centered对照也不能独立证明“主动获取信息”。本实验首先检验推荐行为对机制的适应。

## 服务器：获取与运行

在原仓库根目录、原Python环境中执行。先确保服务器自己的改动已处理，Git拒绝切换时
不要强制覆盖。沿用之前push分支→服务器fetch/切换→tmux运行的工作方式。

```bash
git fetch origin codex/yahoo-selective-feedback
git switch codex/yahoo-selective-feedback
git pull --ff-only origin codex/yahoo-selective-feedback

# 先小规模验证：使用服务器已有的完整B产物也可以
bash scripts/run_yahoo_selective.sh smoke \
  visual_results/yahoo_em/formal_bc_50rounds_v1 \
  visual_results/yahoo_selective/server_smoke_v1 cuda \
  > yahoo_selective_smoke.log 2>&1
```

看到`Completed`、图表导出成功且无Traceback后，在原tmux会话中正式运行：

```bash
bash scripts/run_yahoo_selective.sh formal \
  visual_results/yahoo_em/formal_bc_50rounds_v1 \
  visual_results/yahoo_selective/formal_q1_v1 cuda \
  > yahoo_selective_formal.log 2>&1
```

主脚本包含两种reward、E0/E1/E2/三个E4，以及子群；每个策略均为完整10万step。
比旧六组原型的总训练量更大，先观察smoke和首个epoch的耗时。若B目录不同，替换
第一个路径即可。模型要求每seed的`B/best.pt`、根目录`original_user_ids.npy`与
`splits.json`；有`expected_ratings.npy`时额外验证预测一致性。

建议随后跑**逐人历史代理的E1/E2/E3补充**，以检查Q1分组过粗的影响：

```bash
bash scripts/run_yahoo_selective.sh formal \
  visual_results/yahoo_em/formal_bc_50rounds_v1 \
  visual_results/yahoo_selective/formal_history_v1 cuda \
  --propensity-source history --arms E1 E2 \
  > yahoo_selective_history.log 2>&1
```

E1理论上不受E2来源改变影响，同seed将成为重复核验。确定性与K=3稳健性请分别使用
新的输出目录，添加`--trigger deterministic`或`--k 3`，每次只改一个因素。第7节网络
补充则添加`--propensity-source recording --recording-root visual_results/yahoo_recording_network/formal_v1`。
三种来源是替代设定，不能都称作真实反馈机制。

依赖NumPy、SciPy、PyTorch；图表需要matplotlib。纯CPU改为`cpu`。
输出目录必须不存在，不覆盖、不自动续跑；若中断，保留旧目录后另设新输出目录。
不需要重训DeepFM或原记录网络，也不需要上传原始数据。

## 发回的文件

每seed输出模型、训练history、选模记录、原始/实际用户池、数据模型哈希、反馈表、
一致性诊断、逐用户会话轨迹和分层结果。根目录有：

- `summary.json`：总体各指标seed均值/标准差。
- `summary_by_slice.csv`：所有一致性/模式切片的seed均值/标准差。
- `paired_seed_differences.json`：同seed、同测试机制下的策略差值。
- `raw_behavior.png`、`centered_behavior.png`：评分结构和反馈率。

将正式结果和日志打包发回（保留小体积反馈表，排除模型权重）：

```bash
tar --exclude='*.pt' -czf yahoo_selective_results.tar.gz \
  visual_results/yahoo_selective/formal_q1_v1 yahoo_selective_formal.log

# 如果也完成history补充，可一起打包
# tar --exclude='*.pt' -czf yahoo_selective_all_results.tar.gz \
#   visual_results/yahoo_selective/formal_q1_v1 \
#   visual_results/yahoo_selective/formal_history_v1 \
#   yahoo_selective_formal.log yahoo_selective_history.log
```

## 本地验证记录（2026-12-08）

- 新增13项单元测试：隐藏低分离脱与无泄露、低分计数重置、可见低分、状态顺序/标记、
  中心化奖励、步数上限/禁止重复、训练池专用反馈校准、零/全反馈、并列确定性规则、
  常量相关性/未定形状、终止TD target、汇总分母、留出随机评分隔离、分层汇总与seed差值。
- 原下游5项回归测试通过。
- 真实数据子集、两个B seed、所有E0–E4与两种reward、子群训练，端到端通过；
  已覆盖更新、选模、保存重载、交叉测试、CSV/图表导出。
- 另跑history+deterministic+K=3分支和记录网络分支。所有本地运行均是smoke，
  不报告为正式实验结果；CUDA留待服务器smoke验证。
