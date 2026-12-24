# 单卡条件下数学推理模型后训练方法比较：项目计划书

版本 v2 · 2026-11-18（基于 2026-10-21 v1 演进完善） · 用途：RL / Post-training 算法实习申请与全链路实战项目

> **v2 修订说明：** 保留 v1 全部核心研究问题、评测纪律、防泄漏机制与可证伪假设，结合已完成的 E0 / E0.5 / SFT 实测结果补充完善了五项关键环节：① **E0.5 采样潜能（无偏 `Pass@k`）、组内方差诊断与固定初始难度分层**；② **共享离线采样池（断点续采 + 丢弃成本入账，一次生成同时支撑 RSFT、DPO 与 RSFT-Matched）**；③ **将 PPO（Value Head + GAE）从可选扩展升级进核心在线 RL 对照线（与 GRPO / RLOO 直接对比）**；④ **后训练底层工程五条规范（Left/Right Padding、EOS 后填充截除、`top_k=0`、EOS/PAD 同 ID 掩码、FP32 主权重）**；⑤ **私有 Forge 云端跟踪 + 本地不可变源 + 持续沉淀的面试学习笔记闭环**。

---

## 1. 项目概述

**一句话描述：** 在单张 RTX 5070 Ti（16GB）上，以 `Qwen2.5-0.5B-Instruct`（Initial）为共同起点，在 GSM8K（及跨域 MATH-500）上系统跑通并对比 **Initial 基线（贪心 + 采样 `Pass@k`）→ SFT → RSFT → DPO → RLOO / GRPO / DAPO / DAPO-KL → PPO** 后训练全链路；E0–E6 采用原生 PyTorch 白盒实现（AI 编写代码 + 逐行带读拆解 + `trl==1.20.0` 数值对齐与 CI），E7 扩展到 TRL `RewardTrainer` 奖励建模与 Best-of-N 候选排序，E8 扩展到单卡 `verl + vLLM + Ray` 工业框架 925 轮同预算 GRPO 迁移，深入剖析各方法的核心公式、采样与掩码细节、机制消融与系统排障。

**最终成果：**

| 成果 | 内容 |
| --- | --- |
| 训练与评测仓库 | 含数据准备、批量采样池、验证与奖励（规则/符号验证器 + E7 TRL RM）、SFT/RSFT/DPO/RLOO/GRPO/DAPO/PPO 与 E8 `verl+vLLM` 训练、贪心/`Pass@k`/Best-of-N/`--final` 评测、TRL 数值对齐、487 项离线测试与 GitHub Actions CI |
| 云端与本地实验库 | 本地不可变 JSON/JSONL 权威记录 + 私有 Forge（W&B 协议）训练/评测曲线与逐题表 + 离线双栏案例对比页 |
| 实验报告与图表 | 主比较、机制消融、难度分层收益、成本分析、统计检验、逐题案例（如实包含负向结果，如官方参考解 SFT 掉点） |
| 实习面试手册 | [reports/notes/learning_notes.md](reports/notes/learning_notes.md) 持续沉淀每阶段真实数据、底层工程坑点、STAR 叙述与高频追问 |

---

## 2. 研究问题与可证伪假设

**四个核心研究问题：**

1. **分布与学习信号：** 从同一个指令微调起点出发，学外部人工参考解（SFT）、学自己答对的思维链（RSFT）、学正负回答对比（DPO）、在线接受结果奖励（RLOO / GRPO / PPO），各自带来什么收益或退步？
2. **探索上限与分布锐化（Sharpening）：** 后训练涨点到底是教会了模型原本不会的新知识，还是把模型多次采样原本就能触达的 `Pass@k` 潜能收敛到单次输出（贪心 / `Pass@1`）？
3. **计算成本与样本效率：** 把离线采样池、被过滤丢弃的样本与在线 Rollout 全部算进成本，哪种方法单位 GPU 时间 / token 收益最高？
4. **内部作用机制与 Critic 取舍：** 性能变化来自同分布格式、负样本排斥、组内优势归一化、长度归一化，还是带 Critic 的逐 token GAE（PPO）相对无 Critic 组基线（GRPO）的差异？

**实验前写下的可证伪假设**（结果相反也如实报告）：

| 编号 | 假设 | 对应实验 | 当前状态 |
| --- | --- | --- | --- |
| H0 | Initial 的 `Pass@8` 显著高于贪心准确率，且大部分题目在 `n=8` 采样下呈正负混合组，具备充足 RL 信号 | E0.5 | **已验证**（贪心 `61.8%` vs `Pass@8 = 81.4%`，混合组占 `76.2%`） |
| H1 | 用 GSM8K 官方简短参考解做 SFT，贪心准确率不升反降（外部 `<<...>>` 短写法与模型原有 CoT 冲突） | E1-SFT | **已验证**（`61.8% → 48.6%`，简单题暴跌 `21.3` 个百分点） |
| H2 | RSFT 采用模型同分布正确轨迹，能修复官方 SFT 的风格冲突掉点并提升贪心准确率，但 `Pass@大 k` 提升小于贪心（多样性收缩） | E1-RSFT | **部分验证**（较 SFT 回升 `+12.2 pp` 至 `60.8%`，与 Initial `61.8%` 持平，揭示纯正样本模仿上限） |
| H3 | DPO 引入负样本对比后优于或持平同题池 RSFT，但受限于偏好对覆盖率，且可能伴随回答长度漂移 | E1-DPO、E2、E6 | **验证集充分验证，盲测揭示离线泛化衰减**：Val-500 达 `66.0%`（超 Initial `+4.2 pp`、超同题 `RSFT-Matched 59.6%` **`+6.4 pp, p=0.0052`**）；但在 E6 封存 `GSM8K test`（1,319 题）上 DPO 遭遇全榜最大 Val→Test 落差（`−16.19 pp`），缩水至 `49.81%`（vs Initial `+1.21 pp, p=0.370`、vs `RSFT-Matched 49.05%` `+0.76 pp, p=0.612`），在 `MATH-500` 上微升 `+1.40 pp`（`32.40%`），显著弱于等预算在线 RL |
| H4 | 相同后训练 GPU 预算下 GRPO 在单次准确率（贪心 / `Pass@1`）上提升最显著，本质是将 `Pass@k` 潜能锐化到单次输出 | E1-GRPO、E6 | **验证集与双盲测全面证实**：Val-500 贪心 **`69.4%`**（`+7.6 pp, p=0.0011`；`Pass@1` `41.2%→61.1%`、`Pass@8` `81.4%→88.2%, p=5.85e-5`）；E6 封存 `GSM8K test`（1,319 题）登顶全榜第 1 **`55.04%`**（vs Initial **`+6.44 pp, p=1.53e-6`**，vs 等预算 DPO **`+5.23 pp, p=7.01e-5`**）；跨域 `MATH-500` 达 **`33.40%`**（`+2.40 pp`，L4 最高 `28.9%`） |
| H5 | 标准差缩放与序列长度归一化（`1/|o_i|` vs 固定常数 Dr.GRPO）会影响错误回答长度漂移与梯度稳定性 | E3、E6 | **三足拆解 + 跨域反转验证**：Val-500 与 `GSM8K test` 上标准 GRPO（`69.4% / 55.04%`）均领先 Dr.GRPO（`67.0% / 52.99%`）与 RLOO（`66.6% / 52.16%`，test 上 GRPO vs RLOO **`+2.88 pp, p=0.0226`**），实证 `1/σ` 对域内难题的放大效应；但迁移到跨域 **`MATH-500`** 时，最低 KL（`0.023`）+ 去 `1/σ` + 常数分母的 **`Dr.GRPO` 以 `34.80%`（`+3.80 pp, p=0.0586`）反超标准 GRPO（`33.40%`，主线 10 组居首；在含 v2 共 13 组中居第 4，并与 `DAPO v2` 并列 L5 `14.9%` 全场第 1）**，体现保守策略偏移更利于跨分布迁移 |
| H6 | 仅负样本更新比仅正样本更新更能保持策略熵与多样性；仅正样本收敛快但熵下降快 | E2 | 可选未跑（正/负对比主结论已由 `RSFT-Matched` vs `DPO` 实证） |
| H7 | 过滤零方差组（全对/全错，占 Initial 约 `23.8%`）能提高单步有效梯度利用率，但需计入被丢弃样本的真实采样成本 | E4、E6 | **旧版与 12-12/12-17 快照修复版（v2）三基准全部完成**：等 29,600 生成预算下旧版 `DAPO`（`kl=0`）省时 `24.0%`（`4.41h`）、Test `54.44%`、MATH `33.00%`，旧版 `DAPO-KL`（`kl=0.01`, `4.68h`）3/3 基准压低 `↓` 遗忘并达 Val `70.0%` / Test `53.90%` / MATH **`36.20%` (`#1*, p=0.0095`)**；**快照修复版（v2）三基准精准复现**：`DAPO v2`（`3.92h`）Val `67.2%` / Test `52.54%`（均长 `221.7`、截断仅 `11`） / MATH **`35.00%`**（L5 `14.9%` 并列第 1）；`DAPO-KL v2`（`4.65h`）Val **`70.6%`** / Test **`54.21%`**（vs Init `p=4.7e-5*`、vs DPO `p=6.9e-4*`） / MATH **`36.00%`**（`+5.00 pp vs Init, p=0.0144*`，截断 `54` 最低），并在 3/3 基准再次复现遗忘翻转下降（救回 `54%–60%`） |
| H8 | 在单卡结果型数学奖励下，PPO 因额外维护 Value Head 且存在 Critic 冷启动拟合误差，显存开销高于 GRPO，同等预算下未必优于无 Critic 的 GRPO / RLOO | E4-PPO、E6 | **充分验证并经双盲测坐实第一梯队**：共享主干 + L2 归一化零初始化 `ValueHead`（+897 参数）+ `γ=1, λ=1` 在零额外显存/耗时（`10.71 GiB / 5.79h`）下 `EV→0.233`，Val-500 登顶原主线第 1 **`70.4%`**（`+8.6 pp, p=8.7e-5`；vs DPO `+4.4 pp, p=0.028`）；E6 封存 `GSM8K test` **`54.59%`**（全场 #2，vs DPO **`+4.78 pp, p=0.000205`**，与 GRPO 仅差 `0.45 pp, p=0.768`）；跨域 `MATH-500` **`33.60%`**（原 11 组 #3、全 13 组 #5；L3 并列第 1 `44.8%`，Counting & Probability `31.6%` 零掉点，仅次于 `DAPO-KL v2 34.2%`） |

---

## 3. 约束、设计原则与底层工程规范

### 3.1 实验严谨性原则
- **共同起点：** 所有方法严格从同一个 `Qwen2.5-0.5B-Instruct`（固定 commit `7ae55760...`，报告中称 **Initial**，不称 Base）出发。
- **统一评测标尺：** 同一提示模板、`\boxed{}` 提取规则、`1e-6` 有理数容差、`512` 新增 token 上限、同一 500 题验证集。
- **完整成本口径：** 离线采样池中被淘汰的错误/截断样本、在线 RL 中零方差被过滤的样本，全部计入生成 token 与 GPU 时间成本；不把相同 optimizer step 当作相同成本。
- **测试集封存：** 调参、消融与选点全部基于固定 500 题验证集；最终测试集（GSM8K test 1,319 题、MATH-500）仅在方案冻结后加 `--final` 运行。
- **事实与推论分离：** 本地不可变 JSON/JSONL 为权威数据源；阶段笔记严格区分“实测事实（observations）”与“待验证假设（hypotheses）”。

### 3.2 后训练底层工程五条铁律（代码级硬约束）
1. **Padding 方向分离：** Teacher-forcing 前向（SFT / DPO / RL 计算 logprob）使用**右侧 Padding（Right Padding）**；批量自回归生成（Rollout / 采样评测）必须使用**左侧 Padding（Left Padding）**，确保每条样本最后一个真实 prompt token 紧邻首个生成位置。
2. **首个 EOS 后填充截除：** 批量并行生成时，提前命中 EOS 的短回答后续位置会被填充 `pad_token_id`；必须逐条截取到**首个合法 EOS（含）**为止，严禁把同批最长序列的末尾填充计入回答长度或 RL 长度归一化分母 `|o_i|`。
3. **采样分布与训练分布一致：** Hugging Face `GenerationConfig` 默认内置 `top_k=50`；温度采样默认显式设 `top_k=0`、`top_p=1.0`，保证采样策略 $\pi_{\text{old}}$ 严格等于全词表 $\text{softmax}(\text{logits}/T)$，避免在线 RL 重要性采样比 $\rho_{i,t}$ 产生隐性分布偏差。
4. **EOS 与 PAD 同 ID 保护：** Qwen2.5 中 `pad_token_id` 与合法结束符重合；构造监督 mask 时严禁写 `labels == pad_token_id`，必须由 `prompt_lengths` 位置索引与 `attention_mask` 决定有效回答区间，保留回答末尾真实 EOS 的梯度。
5. **混合精度主权重：** 全参数微调统一采用 **FP32 主权重（Master Weights）+ bf16 Autocast**，防止 `1e-6 ~ 1e-5` 小学习率更新量在纯 bf16 权重（7 位尾数）加法中下溢归零。

---

## 4. 实验平台与协作模式

| 项目 | 选择 |
| --- | --- |
| 硬件与系统 | 单张 NVIDIA RTX 5070 Ti（16GB，Blackwell `sm_120`），WSL2 Ubuntu |
| 主模型 | `Qwen2.5-0.5B-Instruct`（约 4.94 亿参数），全参数微调，FP32 主权重 + bf16 计算 |
| 可选规模验证 | `Qwen2.5-1.5B-Instruct` + LoRA（核心结论完成后按时间选做） |
| 生成后端 | E0–E6 采用批量左填充 HF SDPA 生成引擎（实测 `1,906 tok/s`，峰值约 `1.7 GiB`）；E8 已扩展至隔离环境 `vLLM 0.34.0` + `verl 0.10.0` + `Ray 2.61.0` |
| 训练与依赖栈 | 主环境 `uv` 锁定 Python 3.12、`torch 2.14.1+cu132`、`transformers 5.20.2`、`trl==1.20.0`（E0–E6 原生 PyTorch 白盒实现 + `tests/test_trl_alignment.py` 数值对齐；E7 `TRL RewardTrainer`；GitHub Actions 离线 CI）；E8 独立锁文件 [verl-requirements.txt](configs/verl-requirements.txt) |
| 实验跟踪与复盘 | 本地不可变 JSON/JSONL + 私有 Forge（W&B SDK）+ 双栏 HTML 复核页 + [learning_notes.md](reports/notes/learning_notes.md) |
| 代码协作模式 | **AI 白盒编写 + 带读模式**：基础设施与核心算法均由 AI 助手编写高可读中文注释实现与单测（非用户手写代码），用户把控实验设计/公平预算并结合真实 GPU 运行逐行拆解公式映射与面试考点 |

---

## 5. 数据方案与共享离线采样池

| 用途 | 数据集与规模 | 说明 |
| --- | --- | --- |
| 训练题库 | GSM8K `train` 留出验证集后 **6,973 题** | 固定 seed=42 划分，5-gram 去重审计通过；提供题目与参考答案 |
| 验证集 | GSM8K `train` 固定留出 **500 题** | 调参、周期监控、贪心对比、`Pass@k` 与固定初始难度分层 |
| 最终测试（封存） | GSM8K `test`（1,319 题）、MATH-500 | 方案冻结前禁止读取（10 组主线 2026-12-04 + `DAPO-KL` 2026-12-05 + `DAPO v2` / `DAPO-KL v2` 2026-12-17，13×2 = 26/26 齐平） |
| 可选难度扩展 | MATH `train` Level 1–3 | 若 GSM8K 上归一化消融差异过小，用于放大长度方差 |

**各方法的数据流与共享采样池设计：**

```
共同起点 Initial (Qwen2.5-0.5B-Instruct)
  ├── [直接读取官方参考解] ──────────────► SFT（外部简短 CoT 对照，已测 48.6%）
  │
  ├── [离线共享采样池：6,973 题 × G=4, T=0.8，支持断点续采，完整记录丢弃样本成本]
  │     ├── 筛 c ≥ 1 题目的 1 条正确自生成轨迹 ──► RSFT（同分布正向微调）
  │     ├── 筛 1 ≤ c ≤ G-1 混合题配 (y_w, y_l) ─► DPO（离线正负偏好对比）
  │     └── 仅取 DPO 同批混合题的相同 y_w ──────► RSFT-Matched（E2 剥离题目覆盖差异）
  │
  └── [在线训练中实时 Rollout：每步 B 题 × G 条采样 + 规则验证器打分]
        ├── 无 Critic 组均值/标准差基线 ────────► GRPO（及 Dr.GRPO 消融）
        ├── 无 Critic 留一法无偏基线 ───────────► RLOO
        └── 带 Value Head + 逐 token GAE ──────► PPO
```

---

## 6. 奖励与验证器规格（已完成并冻结）

- **提示模板：** `{question}\nReason step by step and put your final numerical answer in \boxed{}.`
- **答案提取：** 取最后一个未转义 `\boxed{}` 内的平衡花括号内容；缺失或未闭合记为 `format_failure`。
- **数值规范化：** 剥离千分位、货币符号及白名单单位，转为精确有理数 `Fraction`，固定绝对容差 `1e-6`（不执行 `eval`，不自动缩放百分号）；无法解析记为 `parse_failure`。
- **奖励与互斥分类：** 达到长度上限且未以 EOS 结束优先记为 `truncated`（奖励 0）；其余依次判定 `format_failure`（0）、`parse_failure`（0）、`incorrect`（0）、`correct`（1）。
- **测试保障：** 122 项验证器单元测试 + 60 条人工核对用例全部通过。

---

## 7. 评测协议（双轨制：贪心主标尺 + 采样 `Pass@k` 潜能标尺）

1. **主比较标尺（完整 500 题贪心评测，`evaluate.py`）：**
   - `do_sample=False`，`max_new_tokens=512`，每次模型变更必测并同步 Forge，输出总准确率、5 类结果占比、长度分位数，并与 Initial（`61.8%`）做同题配对翻转统计（错→对 / 对→错）。
2. **潜能与多样性标尺（完整 500 题温度采样评测，`evaluate_sampling.py`）：**
   - `n=8`，`T=1.0, top_p=1.0, top_k=0`，报告无偏估计
     $$\text{Pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}, \quad k \in \{1, 2, 4, 8\}$$
   - 同时报告 `all_correct / all_wrong / mixed` 组比例与组内奖励标准差，检验后训练是提升了上限还是收缩了多样性（验证 H2、H4）。
3. **固定初始难度分层（跨方法统一复用）：**
   - 依据 E0.5 中 Initial 对 500 题验证集 `n=8` 采样的通过率固定划分为：**Easy**（`c ∈ {6,7,8}`，122 题）、**Medium**（`c ∈ {3,4,5}`，157 题）、**Hard**（`c ∈ {0,1,2}`，221 题）。所有后续方法统一投影至该分层观察收益来源，不用各方法自身表现重新分组。

---

## 8. 方法与算法实现规格

| 方法 | 数据来源 | 核心目标函数 | 起点超参 |
| --- | --- | --- | --- |
| **SFT** | 官方人工参考解（6,973 题） | 回答区间 token-mean 交叉熵 | `lr=1e-5`，1 epoch，有效 batch 8（已完成） |
| **RSFT** | Initial 采样池（`G=4, T=0.8`）每题随机选 1 条正确自生成解 | 同 SFT（仅换为模型同分布正确轨迹） | `lr=1e-5`（及必要时温和学习率对照），1 epoch |
| **DPO** | 同一采样池混合组构造 `(x, y_w, y_l)` 对 | Bradley-Terry 隐式奖励偏好损失 | `β=0.1`，`lr=5e-7 ~ 1e-6`，1 epoch |
| **GRPO** | 在线采样（每步 `B` 题 × `G=8`，`T=1.0, top_k=0`） | 组内标准化优势 + PPO-Clip + 逐 token k3 KL | `lr=1e-6`，`ε=0.2`，`β ∈ {0, 0.04}` |
| **RLOO** | 同 GRPO 在线采样 | 留一法无偏基线优势 + 策略梯度 / Clip | 同 GRPO |
| **PPO** | 同在线采样框架 + 独立/共享 Value Head | 逐 token GAE（$\gamma=1, \lambda=0.95$）+ Actor Clip + Critic MSE | Actor `lr=1e-6`，Critic `lr=5e-6`，`ε=0.2` |

**核心数学公式（代码逐项对应）：**

```
1. DPO（离线偏好优化）:
   Δ_θ(x, y_w, y_l) = [log π_θ(y_w|x) − log π_ref(y_w|x)] − [log π_θ(y_l|x) − log π_ref(y_l|x)]
   L_DPO = −E [ log σ( β · Δ_θ(x, y_w, y_l) ) ]
   隐式奖励边距（监控指标）: margin = β · Δ_θ,  reward_acc = I(Δ_θ > 0)

2. GRPO（组内相对优势，无 Critic）:
   A_i   = (r_i − mean(r_1..r_G)) / (std(r_1..r_G) + eps)    （全对/全错组显式置 0）
   ρ_i,t = exp( log π_θ(o_i,t | x, o_i,<t) − log π_old(o_i,t | x, o_i,<t) )
   L_GRPO = −(1/G) Σ_i (1/Z_i) Σ_t min( ρ_i,t · A_i , clip(ρ_i,t, 1−ε, 1+ε) · A_i ) + β · KL_i,t
   其中 Z_i = |o_i|（标准序列均值）或 max_new_tokens（Dr.GRPO 常数归一化）
   逐 token KL（Schulman k3 无偏非负估计）: exp(log π_ref − log π_θ) − (log π_ref − log π_θ) − 1

3. RLOO（留一法无偏基线）:
   A_i = r_i − (1 / (G − 1)) Σ_{j ≠ i} r_j = (G / (G − 1)) · (r_i − mean(r_1..r_G))

4. PPO（Actor + Value Head + 逐 token GAE）:
   设回答长度为 T，末端结果奖励 R ∈ {0, 1} 置于最后有效 token t = T（中间步奖励 r_t = −β · KL_t，若 β=0 则中间步 r_t = 0，r_T = R）:
   TD 残差:  δ_t = r_t + γ · V_φ(s_{t+1}) − V_φ(s_t),   其中 V_φ(s_{T+1}) ≡ 0
   GAE 递推: Â_t = δ_t + γ · λ · Â_{t+1}                 （从 t = T 反向递推至 t = 1）
   回报目标: R̂_t = Â_t + V_φ,old(s_t)
   L_PPO = L_policy_clip(ρ_t, Â_t) + c_v · (1/2) (V_φ(s_t) − R̂_t)^2
```

**统一消融配置开关（YAML 驱动，不复制业务代码）：**
- `advantage_mode`: `group_mean`（GRPO）/ `leave_one_out`（RLOO）/ `gae`（PPO）
- `use_std_norm`: `true` / `false`
- `length_norm`: `per_sequence` / `constant`
- `update_signs`: `both` / `positive_only` / `negative_only`
- `filter_zero_variance`: `true` / `false`
- `kl_beta`: `0.0` / `0.04`
- `num_iterations`: 每批采样数据的梯度更新轮数（`1` vs `>1` 观察 clip 触发）

---

## 9. 分阶段实验路线图（最新执行序列）

| 阶段 | 状态 | 核心任务 | 关键产出与验收指标 |
| --- | --- | --- | --- |
| **E0.1–E0.4** | ✅ 已完成 | 环境锁定、GSM8K 划分去重、验证器、Initial 贪心基线 | 验证集贪心 **61.8%**（309/500），122 项验证器测试通过 |
| **E1-SFT** | ✅ 已完成 | 官方人工参考解 SFT + 周期监控闭环 + 配对复核 | 验证集贪心 **48.6%**（−13.2 pp），发现短参考解风格冲突与 exposure bias |
| **E0.5** | ✅ 已完成 | Initial `500×8` 温度采样、无偏 `Pass@k`、固定难度分层 | `Pass@1=41.2%`, `Pass@8=81.4%`，混合组 `76.2%`；定量定位 SFT 简单题暴跌 `21.3 pp` |
| **E1-Pool & RSFT** | ✅ 已完成 | `6,973×4` 共享离线采样池 → 筛正确自生成解跑 RSFT | 采样池 8.52M token；RSFT 贪心 **60.8%**（较同超参 SFT `+12.2 pp`，Easy 回升 `+18.85 pp`） |
| **E1-DPO & E2** | ✅ DPO 已完成（E2 可选） | 复用同一采样池 3,697 道混合组跑 DPO（`β=0.1, lr=5e-7`） | DPO 贪心 **`66.0%`**（超 Initial `+4.2 pp`、超 RSFT `+5.2 pp`），熵保持稳定且无长度膨胀 |
| **E1-GRPO** | ✅ 已完成（925 轮等预算正式版） | 等生成预算（`925` 轮 / `3,700` 题 / `8.84M` tok ≈ 离线池 `8.52M`）在线 GRPO 训练与同协议验证 | 贪心 **`69.4%`**（+7.6 pp vs Initial, `p=0.0011`；**+3.4 pp 反超 DPO**），Hard 难题 **`45.7%`**（+14.9 pp），0 格式/解析失败、截断降至 8 题 |
| **E3 Dr.GRPO / RLOO** | ✅ 已完成（双 925 轮三足对照） | 同 925 轮预算完成 Dr.GRPO（`std=False, const`）与 RLOO（`std=False, per_seq`）单变量消融 | **Dr.GRPO `67.0%`**（Easy `98.4%` / Medium `86.6%` 双冠）与 **RLOO `66.6%`**（Easy `98.4%` 并列第 1、P95 `429.3` 最紧凑）均超 Initial 与 DPO，三足对照彻底拆解 `1/σ` 难题加权效应 |
| **E4-PPO 对照** | ✅ 已完成（925 轮等预算正式版） | 在同一在线框架接入 L2 归一化 Value Head + GAE（`γ=1.0, λ=1.0, vf_coef=0.1`）跑同 925 轮 PPO | 贪心 **`70.4%`**（+8.6 pp vs Initial `p=8.7e-5`，**+4.4 pp vs DPO `p=0.028`**），Easy **`98.4%`** / Medium **`89.8%`** / P95 **`421.5 tok`** 最优，Critic `EV` 升至 `0.233` |
| **E4-DAPO 原版与 KL 消融** | ✅ 已完成（等 29,600 生成预算双对照） | `DAPO`（`kl_beta=0`）+ 单变量消融 **`DAPO-KL`（仅改 `kl_beta=0.01`）**（Clip-Higher `[0.8, 1.28]` + `token_mean` + 动态过滤零方差组凑批，验证 H7） | **`DAPO` (`kl=0`)**：Val `66.6%` (`80↑/56↓`)、耗时 `4.41h (-24%)`、错解 `289.2 tok`，熵降 `-51.9%`；**`DAPO-KL` (`kl=0.01`)**：仅多 `16.2 min`（`4.68h, -19.2%`），**Val 冲上 `70.0%`（350/500，无 Critic 第 1，`+8.2 pp vs Init p=1.89e-4`）**，翻转收紧为 **`79↑/38↓`**（砍掉 18 题遗忘），`T=1.0` 创全榜最高 **`64.11%`** |
| **E4-DAPO 旧策略快照修复复核（v2）** | ✅ 已完成（12-12 训练/Val + 12-17 `--final` 终评） | 入队前保存 CPU FP32 行为策略概率快照，seed=42、各 29,600 条生成，完成同协议指纹三基准评测 | **`DAPO v2`**（`3.92 h`）：Val `67.2%` / Test `52.54%`（截断 `11`） / MATH **`35.00%`**（L5 `14.9%`）；**`DAPO-KL v2`**（`4.65 h`）：Val **`70.6%`** / Test **`54.21%`**（vs Init `p=4.7e-5*`、vs DPO `p=6.9e-4*`） / MATH **`36.00%`**（`+5.00 pp vs Init, p=0.0144*`，截断 `54` 最低）；3/3 基准复现遗忘 `↓` 下降（救回 `54%–60%`） |
| **E6 最终盲测与收尾** | ✅ 已完成（13×2 = 26/26 齐平） | 10 组主线（12-04）+ `DAPO-KL`（12-05）+ `DAPO v2` / `DAPO-KL v2`（12-17）在 **`GSM8K test`（1,319 题，0/0 重叠）** 与跨域 **`MATH-500`（500 题）** `--final` 终评 | `GSM8K test`: **GRPO `55.04%` / PPO `54.59%` / DAPO `54.44%` / DAPO-KL v2 `54.21%` / DAPO-KL `53.90%`** 统计打平领跑；`MATH-500`: **`DAPO-KL 36.20%` (`p=0.0095*`) ≈ `DAPO-KL v2 36.00%` (`p=0.0144*`) / `DAPO v2 35.00%` / `Dr.GRPO 34.80%`** 领跑；`n=13` `Val↔Test ρ=0.856`、`Test↔MATH ρ=0.731`、`Val↔MATH ρ=0.919`；累计 12 张 PNG |
| **E7 奖励建模与候选排序** | ✅ 已完成 | TRL 1.20.0，3,697 对，固定正例替换 390 个负例。复用 Initial、GRPO 冻结验证候选 | N=8 时投票 66.2% / 76.8%，原配对 RM 66.4% / 73.8%，数值错解优先 RM 63.6% / 71.6%。[E7 记录](reports/notes/e7_reward_reranking.yaml) |
| **E8 verl + vLLM GRPO** | ✅ 已完成（32 轮预检 + 925 轮正式与两次 Val-500） | 3,700 题 × 8，单卡全参，Ray + FSDP（NO_SHARD），训练生成 8,277,051 token，1,850 次 AdamW 调用 | 同次 vLLM 贪心 62.8% → 68.8%，76↑ / 46↓，p=0.00838（Hard `+20` 题）。7 份权重通过核对，末轮回载通过。[正式记录](reports/notes/e8_verl_grpo_full.yaml) · [32 轮预检](reports/notes/e8_verl_grpo.yaml) |

---

### 路线 B：从多次采样到单次答对

**研究问题**　从同一个原生 GRPO-925 权重出发，针对贪心解码实际产生的错解做偏好优化，能否比随机采样错解更有效地提高单次答题正确率，同时保持原本答对的题和多样本覆盖率？

首批选用原生 GRPO 在线更新未覆盖的训练题，以控制重复练题的影响。此前用过的 3,700 题可单独考察重放收益。直接从现成 Initial 出发是独立的起点消融，需要按该模型自己的贪心和采样结果构造偏好对。两种起点的结论各自相对自身基线计算。

| 阶段 | 计划和验收依据 |
| --- | --- |
| E9 构造训练数据（已验收） | 固定 `i6wum5gg` 第 1,850 步，排除该次 GRPO 已用的 3,700 题。对另外 3,273 题按 seed 42 洗牌。每题贪心一次，只对失败题追加 8 次温度采样。[先导 512 题](reports/notes/e9_recovery_pilot.yaml) 产出 80 组，扩展 2,761 题产出 437 组。[冻结清单](reports/notes/e9_recovery_full.yaml) 共 517 组三元组。 |
| E10 受控比较（seed 42 已验收） | 复用原 GRPO 基线 A（347/500）。正例微调 B 为 341，采样负例 DPO C 为 344，贪心负例 DPO D 为 349。两组 DPO 的策略起点、冻结参考、正例、训练顺序、学习率、预热和更新数一致。[主比较 D 对 C](reports/notes/e10_recovery.yaml) 净增 5 题，p=0.653。 |
| E11 条件性自蒸馏 | 依据 E10 错例与退化分析，决定逐 token 指导是否值得投入。若开展，学生只看问题，教师额外看已验证的训练解答，在学生生成前缀上提供分布监督，单列教师前向成本。 |
| E12 复核 | 已验收训练种子 42 的 [500×8 采样](reports/notes/e12_recovery_sampling.yaml)。继续复核 C/D 的训练种子 43、44，固定样本和评测种子，比较 Val-500 贪心、原对转错、原错转对、分层收益与成本。最终测试遵循 `--final` 授权。 |

E9 先导采样前固定规则。贪心输出须为可解析的数值错解，8 个候选里须有正确回答及另一种数值错解。两份负例生成长度差至多 64 token，以减少长度混杂。按题号和种子独立抽取一个正例与一个符合条件的采样负例。记录全部采样、成本、排除原因和入选索引。训练采样使用批量贪心，主评测沿用单题贪心。

103 道潜能题由原 GRPO 的 Val-500 贪心失败且冻结的 8 个采样至少一次答对定义。该集合仅做诊断。固定分母 103，统计后续转为贪心答对的题数，同时统计原来 347 道正确题的退化。已观察过的验证集用于探索，随结果报告单种子差异和答案级奖励的局限。

## 10. 监控体系与异常诊断

1. **数据源层（本地权威）：** 每次训练/采样/评测写入独立目录（`metrics.jsonl`、`validation.jsonl`、`samples.jsonl` / `groups.jsonl`、带文件 SHA-256 的 `checkpoint.json`），失败运行保留已完成成本。
2. **云端面板层（私有 Forge）：** 实时记录训练优化步指标、周期验证曲线、评测逐题表与结果分布图；离线运行支持 `sync_forge.py` 无损补录。
3. **重点监控与诊断信号：**
   - **SFT / RSFT：** 训练/验证 teacher-forced loss 分离度、回答长度变化、生成格式遵循率；
   - **DPO：** `chosen` / `rejected` 对数概率变化方向、隐式奖励 `margin`、偏好分类准确率 `reward_acc`；
   - **GRPO / RLOO / PPO：** 平均奖励、混合组有效比例、策略熵（警惕熵塌缩）、Schulman KL、概率比 clip 比例、正确/错误回答长度分化、Critic Value 解释方差（PPO）；
   - **E7 / E8 扩展监控：** E7 关注成对训练损失、不同 N 下 RM vs 投票的配对翻转；E8 关注真实 AdamW 调用次数（后置钩子）、`rollout_corr/k3_kl` 后端概率偏移、Actor 峰值显存与阶段耗时拆解。

---

## 11. 仓库结构

```
rl-posttraining-lab/
├── .github/workflows/ci.yml # GitHub Actions 离线 CPU CI（Ruff、pytest、登记表导出与核心计划干跑）
├── README.md      # 仓库门面总览、E7/E8 与三基准成绩单、核心发现、工程坑点与复现命令
├── configs/       # E0–E8 实验 YAML 及 verl 隔离环境锁文件（verl-requirements.txt）
├── data/          # GSM8K 与 --final 封存测试集准备脚本、去重审计与带 SHA-256 的 manifest
├── src/
│   ├── rewards/   # verifier.py、math_verifier.py（math-verify）与 verl_math.py（E8 适配）
│   ├── rollout/   # hf_backend.py、pool.py、checkpoints.py 与 verl_shm.py（WSL 共享内存同步）
│   ├── algos/     # sft、rsft、dpo、grpo（含 Dr.GRPO/RLOO/DAPO/DAPO-KL）、ppo、reward_model、verl_optimizer
│   ├── eval/      # gsm8k.py、sampling.py & pass_at_k.py、final_test.py、reranking.py & reward_scoring.py
│   └── monitor/   # Forge 云同步、周期监控、实验对比、plots/final_plots 出图与双栏案例复核
├── tests/         # 487 条离线 CPU 单元测试（含 TRL 对齐、E7 排序、E8 预算回归）+ 5 个 --run-gpu 集成测试
├── scripts/       # 薄封装 CLI（含 E7 train_reward/evaluate_reranking、E8 train_verl、run_ci/run_core、notify_on_exit）
└── reports/       # 版本化实验登记（runs 13 条 / sampling_runs 2 条 / final_runs 26 条）、各阶段笔记与 learning_notes.md
```
