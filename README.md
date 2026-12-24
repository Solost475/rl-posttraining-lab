# rl-posttraining-lab

在单张 **NVIDIA RTX 5070 Ti（16GB）** 上，从同一个 **Qwen2.5-0.5B-Instruct**（Initial，固定 commit `7ae55760`）出发，用原生 PyTorch 比较数学推理后训练方法。11 组原始模型完成了 GSM8K 验证集、官方测试集和 MATH-500 三基准评测。2026-12-12 完成了 DAPO 与 DAPO-KL 的旧策略快照修复重跑（`DAPO v2` / `DAPO-KL v2`）及验证集复核，2026-12-17 补齐了两组修复版的 E6 `--final` 双盲评测（共 13 组 Val-500 + 26 次 `--final` 终评，全部协议指纹一致）。在线 RL 各生成 29,600 条回答，实际 token 数和训练时间按运行记录。

> **协作与透明度说明**：本项目采用 **AI 白盒实现 + 带读模式**（见 [AGENTS.md](AGENTS.md)）——E0–E6 核心算法由 AI 助手以带中文注释的原生 PyTorch 编写，E7 使用 TRL RewardTrainer，E8 使用 verl 和 vLLM，配有离线测试与显式 GPU 集成检查；研究问题设计、公平预算对齐、验证器人工核对与实验决策由项目负责人主导。所有结果均来自本地不可变 JSON/JSONL，并同步至私有 Forge（W&B 协议）项目。

---

## E9–E10　纠正贪心错误能否提升单次表现？

从同一 GRPO-925 出发，在该次在线更新未覆盖的 3,273 道训练题中筛出 517 组匹配样本。固定题目、正例和 DPO 训练参数，比较两种错解的训练效果。[E9 数据](reports/notes/e9_recovery_full.yaml) · [E10 记录](reports/notes/e10_recovery.yaml)

| HF Val-500，seed 42 | 答对 /500 | 原贪心错、采样命中 /103 | 保留原对 /347 | 原贪心错、采样全错 /50 |
| --- | ---: | ---: | ---: | ---: |
| A · 原 GRPO | 347 | 0 | 347 | 0 |
| B · 正例微调 | 341 | 11 | 327 | 3 |
| C · 采样负例 DPO | 344 | 14 | 329 | 1 |
| D · 贪心负例 DPO | 349 | 33 | 311 | 5 |

D 比 C 在 103 道潜能题上多答对 19 题，同时少保留 18 道原对题。全体验证题上两组净差 5 题（42↑ / 37↓，精确双侧 McNemar p=0.653），总体优势仍需复核。分组仅用于诊断。[分析与成本](reports/notes/learning_notes.md#e10对比同一模型的两种负例选择)

## E7　奖励模型能否选出正确答案？

从同一 Initial 分别训练两个 TRL RewardTrainer 标量奖励模型。固定 3,697 道训练题及正例，第一组使用 DPO 原配对，第二组将其中 390 条格式异常、无法解析或截断的负例换成同题数值错解。两次训练各 463 步，峰值显存约 8.72 GiB。验证时只向打分器提供题目和候选回答。[完整数据、成本及配对检验](reports/notes/e7_reward_reranking.yaml)

| 生成模型 | 每题候选数 | 随机选择期望 | 数值投票 | DPO 隐式奖励 | 原配对 RM | 数值错解优先 RM | Pass@N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 4 | 41.18% | 56.93% | 51.55% | 61.24% | 60.11% | 70.90% |
| Initial | 8 | 41.18% | 66.20% | 51.80% | 66.40% | 63.60% | 81.40% |
| GRPO | 4 | 61.10% | 71.36% | 62.76% | 72.33% | 71.13% | 82.30% |
| GRPO | 8 | 61.10% | 76.80% | 63.20% | 73.80% | 71.60% | 88.20% |

复用冻结 Val-500 的两份 500×8 候选，对每题穷举所有 N 子集后取均值。GRPO 八选一中原配对 RM 选回投票答错的 28 题，同时错失 43 题，净少 15 题（双侧 McNemar p=0.0959）。Pass@N 衡量覆盖率，只有评分阶段使用标准答案。[实验解读与全部 N](reports/notes/learning_notes.md)

## E8　单卡 verl + vLLM GRPO

在单张 16 GB RTX 5070 Ti 上，用 `verl.trainer.main_ppo`、Ray、FSDP（NO_SHARD）和 vLLM 从 Initial 完成 **925 轮 GRPO**。与原生 GRPO 使用相同的 3,700 道训练题及顺序，每题生成 8 条，共 8,277,051 token，实测 1,850 次 AdamW 调用。含初始化与两次验证共 5.88 小时。[正式实验记录](reports/notes/e8_verl_grpo_full.yaml)

| 同一 vLLM 贪心协议 | Val-500 | Easy /122 | Medium /157 | Hard /221 | 格式失败 | 截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 同次运行的 Initial | 314（62.8%） | 118 | 123 | 73 | 8 | 17 |
| 第 925 轮 | **344（68.8%）** | 119 | 132 | 93 | 0 | 12 |

同一次运行中，76 题转对、46 题转错，净增 **30 题（+6.0 个百分点，双侧精确 McNemar p=0.00838）**，其中 Hard 组净增 20 题。本次使用 seed 42，历史 HF 主线采用另一种解码协议。此前 32 轮流程预检独立记录，Val-500 为 62.4% → 62.6%。[预检记录](reports/notes/e8_verl_grpo.yaml) · [分层分析与成本](reports/notes/learning_notes.md)

## DAPO 旧策略快照修复后的三基准验证结果（v2）

旧版在样本出队时重算旧策略概率，等待中的样本可能已跨过参数更新。修复版在入队前计算并保存生成策略的逐 token 对数概率。两组重跑均使用 seed 42、相同的 3,700 道训练题，并在 2026-12-12（Val-500）与 2026-12-17（E6 `--final`）完成了与历史 11 组完全同协议指纹的三基准评测。[E6 修复版阶段笔记](reports/notes/e6_dapo_v2_final.yaml) · [回归与实验记录](reports/notes/learning_notes.md)

| 方法 | Val-500（旧 → 修复） | **GSM8K Test-1,319**（旧 → 修复） | Test Δ vs Initial / DPO (`p`) | **MATH-500**（旧 → 修复） | MATH Δ vs Initial (`p`) | 训练耗时 / 截断（Val / Test / MATH） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| [**DAPO v2**](reports/final_runs/gsm8k_test/dapo_v2.yaml) | 66.6% → **67.2%** (336) | 54.44% → **52.54%** (693) | `+3.94 pp` (`0.0068*`) / `+2.73 pp` (`0.051`) | 33.00% → **35.00%** (175, #3) | `+4.00 pp` (`0.077`) | 3.92 h / `4 / 11 / 54` |
| [**DAPO-KL v2**](reports/final_runs/gsm8k_test/dapo_kl_v2.yaml) | 70.0% → **70.6%** (353) | 53.90% → **54.21%** (715) | **`+5.61 pp`** (`4.7e-5*`) / **`+4.40 pp`** (`6.9e-4*`) | 36.20% → **36.00%** (180, #2*) | **`+5.00 pp`** (`0.0144*`) | 4.65 h / `4 / 28 / 54` |

- **跨版本复现结论**：修复 `old_logprobs` 队列快照后，**`DAPO-KL v2`** 在三套基准上精准复现旧版表现——`GSM8K Test` **`54.21%`**（vs 旧版 `+0.30 pp, p=0.865`；显著胜 Initial `p=4.7e-5` 与 DPO `p=6.9e-4`；与 GRPO `55.04%` / PPO `54.59%` 统计不可区分 `p=0.57 / 0.82`），跨域 `MATH-500` **`36.00%`**（vs 旧版 `−0.20 pp, p=1.000`；相对 Initial **`+5.00 pp, p=0.0144*`**，与旧版 `DAPO-KL 36.20%` 成为全库唯二在 MATH-500 统计显著超越基模的运行，且截断 `54/500 = 10.8%` 与均长 `497.4 tok` 均为全在线 RL 最低）。**`DAPO v2`**（无 KL）`MATH-500` 升至 **`35.00%`**（`+2.00 pp` vs 旧版 `p=0.382`，L5 达 `14.9%` 并列全场最高），`GSM8K Test` 为 `52.54%`（`−1.90 pp` vs 旧版 `p=0.184` 统计不可区分，均长压紧至 `221.7 tok`、截断仅 `11/1,319 = 0.83%`）。
- **3/3 基准再次复现“温和 KL 压低遗忘翻转（↓）”**：对比 `Initial`，`DAPO v2 → DAPO-KL v2` 的配对翻转为 Val-500 `72↑/45↓ → 78↑/34↓`（救回 `27/45 = 60.0%`）、GSM8K Test `204↑/152↓ → 199↑/125↓`（救回 `86/152 = 56.6%`）、MATH-500 `68↑/48↓ → 61↑/36↓`（救回 `26/48 = 54.2%`）。单种子下 `DAPO-KL v2` 与 `DAPO v2` 的两两直接差值（Val `+3.4 pp p=0.118`、Test `+1.67 pp p=0.233`、MATH `+1.00 pp p=0.691`）均未跨过 `0.05` 阈值。全 13 组跨基准相关性：`Val↔Test` `ρ=0.856 / r=0.956`、`Test↔MATH` `ρ=0.731 / r=0.956`、`Val↔MATH` `ρ=0.919 / r=0.939`。

## 历史三基准成绩单

> 以下排行、训练时间和测试集结论对应首次完成三基准评测的 11 组模型，其中 DAPO 与 DAPO-KL 均为旧版。

- **平时验证集（`GSM8K Val-500`）**：`train` 固定留出 500 题，`bs=1` 贪心，`max_new_tokens=512`，全部调参与消融仅在此完成。
- **同科封存盲测（`GSM8K test`, `--final`）**：官方 1,319 题（与训练/验证集精确及 5-gram `≥0.9` 重叠均为 **0/0**），`bs=32` 左填充贪心，512 tok。
- **跨域零样本盲测（`MATH-500`, `--final`）**：500 道高中竞赛数学（Level 1–5，仅在 GSM8K 上训练），`bs=16` 左填充贪心，1,024 tok，`math-verify==0.9.0` 符号验证。

| 梯队 | 方法 | 生成预算 / 端到端耗时 | GSM8K Val-500 | **GSM8K Test-1,319** | Test Δ vs Initial (`p`) | **Test Δ vs DPO (`p`)** | **MATH-500** | MATH L5 (134) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **第一梯队**<br>（在线 RL） | **GRPO** | 8.84M tok / 5.80h | 69.4% (347) | **55.04% (726, #1)** | **`+6.44 pp`** (`1.5e-6*`) | **`+5.23 pp`** (`7.0e-5*`) | 33.40% (167) | 11.2% |
| | **PPO** | 8.68M tok / 5.79h | **70.4% (352, #1)** | **54.59% (720, #2)** | **`+5.99 pp`** (`4.2e-6*`) | **`+4.78 pp`** (`2.1e-4*`) | 33.60% (168, #3) | 9.7% |
| | **DAPO** (`kl=0`) | 8.43M tok / **4.41h** | 66.6% (333) | **54.44% (718, #3)** | **`+5.84 pp`** (`4.2e-5*`) | **`+4.62 pp`** (`1.1e-3*`) | 33.00% (165) | 10.4% |
| | **DAPO-KL** (`kl=0.01`)‡ | 8.62M tok / **4.68h** | **70.0% (350, #2)** | **53.90% (711, #4)** | **`+5.31 pp`** (`1.0e-4*`) | **`+4.09 pp`** (`2.8e-3*`) | **36.20% (181, #1*)** | 9.0% |
| **第二梯队**<br>（稳健在线 RL） | **Dr.GRPO** | 8.86M tok / 5.87h | 67.0% (335) | **52.99%** (699) | **`+4.40 pp`** (`7.9e-4*`) | **`+3.18 pp`** (`0.017*`) | **34.80% (174, #2)** | **14.9% (20)** |
| | **RLOO** | 8.86M tok / 5.91h | 66.6% (333) | **52.16%** (688) | **`+3.56 pp`** (`5.8e-3*`) | `+2.35 pp` (`0.071`) | 31.60% (158) | 10.4% |
| **第三梯队**<br>（离线 / 起点） | **DPO** | 池 8.52M / 1.62h† | 66.0% (330) | 49.81% (657) | `+1.21 pp` (`0.370`) | 基准 | 32.40% (162) | 9.7% |
| | **RSFT** | 池 8.52M / 1.52h† | 60.8% (304) | 49.66% (655) | `+1.06 pp` (`0.434`) | `−0.15 pp` (`0.954`) | 30.80% (154) | 8.2% |
| | **RSFT-Matched** | 池 8.52M / 1.45h† | 59.6% (298) | 49.05% (647) | `+0.45 pp` (`0.768`) | `−0.76 pp` (`0.612`) | 28.80% (144) | 8.2% |
| | **Initial（起点）** | — | 61.8% (309) | **48.60%** (641) | 基准 (`−13.20 pp`) | `−1.21 pp` (`0.370`) | **31.00%** (155) | 9.7% |
| **崩塌组** | **SFT（官方短解）** | 0 采样 / 0.28h | 48.6% (243) | **35.48%** (468) | **`−13.12 pp`** (`5.8e-19*`) | **`−14.33 pp`** (`9.6e-23*`) | **13.60%** (68) | 5.2% |

- `*` 表示精确双侧 McNemar `p < 0.05`（在原 11 组中 **`DAPO-KL` 是唯一在 `MATH-500` 上统计显著超越 `Initial` 的模型** [`+5.20 pp, p=0.0095*`]；计入 12-17 修复版后，旧版 `DAPO-KL 36.20%` 与 **`DAPO-KL v2 36.00%` [`p=0.0144*`]** 为全库唯二显著超越基模的运行）；`†` 离线方法共享同一个 `6,973×4` 离线采样池（`8.52M` tok，耗时 `1.28h`）；`‡` 主线 10 组于 2026-12-04 首次 `--final` 解封，`DAPO-KL` 为 2026-12-05 假设驱动追加的单变量消融（共享完全相同的协议指纹）。
- **采样潜能（`Val-500`, `n=8, T=1.0, top_k=0`）**：`Initial` `Pass@1 = 41.18%` / `Pass@8 = 81.40%` → `GRPO` **`Pass@1 = 61.10% (+19.92 pp)`** / **`Pass@8 = 88.20% (+6.80 pp, p = 5.85e-5)`**。
- **跨基准排名一致性（`n=11`）**：`Val↔Test` **Spearman ρ = 0.897**（`r = 0.957`；去 SFT `n=10`: `ρ = 0.863`）；`Test↔MATH-500` **ρ = 0.818**（`r = 0.958`；`n=10`: `0.758`）；`Val↔MATH-500` **ρ = 0.939**（`n=10`: `0.918`）。

```mermaid
flowchart LR
    Init["Initial 基线\nVal 61.8% | Test 48.6% | MATH 31.0%"]
    SFT["SFT (官方短解)\nTest 35.5% | MATH 13.6%"]
    Pool["共享离线池\n6,973×4 (8.52M tok)"]
    RSFT["RSFT / RSFT-Matched\nTest 49.7% / 49.1%"]
    DPO["DPO (3,697 正负对)\nVal 66.0% → Test 49.8%"]
    GRPO["GRPO\nTest 55.0% (#1) | MATH 33.4%"]
    DrGRPO["Dr.GRPO\nTest 53.0% | MATH 34.8% (#2)"]
    RLOO["RLOO\nTest 52.2% | MATH 31.6%"]
    DAPO["DAPO (kl=0, 省时 24%)\nVal 66.6% | Test 54.4% | MATH 33.0%"]
    DAPOKL["DAPO-KL (kl=0.01, 省时 19%)\nVal 70.0% | Test 53.9% | MATH 36.2% (#1*)"]
    PPO["PPO (ValueHead+GAE)\nVal 70.4% (#1) | Test 54.6% (#2)"]

    Init --> SFT
    Init --> Pool
    Pool --> RSFT
    Pool --> DPO
    Init --> GRPO
    GRPO --> DrGRPO
    GRPO --> RLOO
    GRPO --> DAPO
    DAPO -->|"+kl=0.01"| DAPOKL
    Init --> PPO
```

---

## 历史三基准实验的观察与假设

1. **外部短参考解 `SFT` 导致域内掉点与跨域双峰崩塌**：`Initial` 原有分步 CoT 约 290 tok，官方短解含 `<<算式=结果>>`（`SFT` 在 `GSM8K test` 上 `98.3%` 复刻该格式，仅得 `35.48%`）；迁移至 `MATH-500` 后仍有 `21.2%` 泄漏标注，非截断均长压扁至 `162 tok` 且截断率翻倍至 **`28.8%`（144/500）**，准确率暴跌 `−17.40 pp`。同分布纯正样本 `RSFT` 可修复格式冲突，但全程停留在 `Initial` 水平。
2. **负样本在验证集有效，但在未见测试集上在线 RL 显著拉开与离线 DPO 的泛化差距**：同题同 `chosen` 对照（`RSFT-Matched 59.6%` vs `DPO 66.0%`, `+6.4 pp, p=0.0052`）证实负样本价值；但在 0/0 重叠的 **`GSM8K test`** 上，`DPO` 遭遇全榜最大掉幅（`−16.19 pp`），仅领先 `Initial` `+1.21 pp (p=0.370)`，而 **6 种等预算在线 RL 全部显著领先 `Initial`（`+3.56 ~ +6.44 pp, p < 0.006`），其中 5/6 统计显著击败 DPO**（`p ≤ 0.017`）。
3. **在线 RL 机制拆解与 `DAPO-KL` 三基准闭环**：
   - `GRPO / RLOO / Dr.GRPO` 三角消融在固定 `kl_beta=0.02` 下实证 `1/σ` 是域内难题领先的主因（`GSM8K test` 上 `GRPO` 显著胜过 `RLOO` `+2.88 pp, p=0.0226`）。
   - `PPO` 采用**共享主干 + FP32 L2 归一化零初始化 `ValueHead`（+897 参数）+ `γ=1.0, λ=1.0`**，以与 GRPO 持平的显存/耗时（`10.71 GiB / 5.79h`）盘活 `38.1%` 零方差组，Critic `EV → +0.233`，`Val-500` 第 1、`GSM8K test` 第 2。
   - `DAPO`（Clip-Higher `[0.8, 1.28]` + `token_mean` + `kl_beta=0` + 等预算动态过滤 `40.2%` 零方差组）将耗时压低 **24%（`4.41h`）**，`GSM8K test` 达 `54.44%` 且截断 **`27/1,319 (2.0%)` 全榜最低**；但在三套基准上均呈最高双向翻转（Val `80↑/56↓`、Test `212↑/135↓`、MATH `59↑/49↓`）。
   - **`DAPO-KL` 单变量消融（仅改 `kl_beta=0.01`，三基准全部完成）**：仅增 `16.2 min`（`4.68h`，仍比 `GRPO`/`PPO` 快 **`19.2%`**），**在全部 3/3 基准上一致压低 `↓` 遗忘翻转**（Val `56↓→38↓`、Test `135↓→124↓`、MATH `49↓→34↓`，救回 `57%–68%` 的 DAPO 退步题！）：`Val-500` 飙升至 **`70.0%`**（无 Critic 第 1）；`GSM8K test` 达 **`53.90%`**（与 `GRPO`/`PPO`/`DAPO` 统计打平 `p ≥ 0.417`，显著胜 DPO `+4.09 pp, p=0.0028`）；**跨域 `MATH-500` 一举冲上全榜第 1 `36.20%`（`+5.20 pp vs Initial, p=0.0095*`，截断 `59/500 = 11.8%` 全榜最低，均长 `504.9 tok` 非 SFT 最短）**！
4. **跨域 `MATH-500`：负反馈 7/7 正向迁移，`DAPO-KL` 与 `Dr.GRPO` 领跑**：全部 **7 种带负反馈方法**高于 `Initial (31.00%)`，3 种纯正向/SFT 方法低于 `Initial`；`DAPO-KL` 凭借 `Level 2` **`61.1%`（`+12.2 pp`）**、最低截断（`59` 题）夺得总分第 1（**唯一相对 `Initial` 达 `p<0.01`**），而最低 KL（`0.023`）的 `Dr.GRPO`（`34.80%`）稳守最难 `Level 5` 第 1（`14.9%`, 20/134）。
5. **真实 `−13.2 pp` `Val → Test` 偏移**：`Initial` 由 `61.8% → 48.60%`（吻合公开 `Qwen2.5-0.5B-Instruct` 官方 GSM8K test ~49%）；在 `Val-500` 前 64 题实测 `bs=1` 与 `bs=32` 贪心均为 **`38/64 (59.4%)`**，排除批推理偏差。*待验证假设*：`Val-500` 切分自 `GSM8K train`，基模官方预训练/微调可能接触过 `train` 分布，凸显测试集封存与 `--final` 盲测的必要性。

---

## 关键工程规范与实测坑点

- **Padding 方向分离 & EOS 截除**：teacher-forcing 算 logprob 用 Right Padding，批量自回归 Rollout 用 Left Padding；逐条截取至首个合法 EOS，避免把末尾 PAD 计入 `|o_i|`。
- **EOS / PAD 同 ID 保护**：Qwen2.5 中二者同 ID，监督 mask 严格基于 `prompt_lengths` 位置索引与 `attention_mask`，不按 `labels == pad_token_id` 屏蔽。
- **采样与训练分布一致**：温度采样显式设 `top_k=0, top_p=1.0`，消除 HF `GenerationConfig` 默认 `top_k=50` 导致的隐性重要性采样偏差。
- **混合精度与零假 KL 对齐**：FP32 主权重 + bf16 autocast 防止小 `lr` 下溢；在线 RL 卸载至 CPU 的 `ref_model` 保持同口径 FP32 权重并统一 `micro_batch_size=1`，避免 cuBLAS GEMM 分块差引发假 KL（首步精确 `kl=0.0, ratio=1.0`）。
- **动态凑批旧策略快照修复 & TRL 数值对齐**：DAPO 混合组在入队前即以当轮权重保存 CPU FP32 `old_logprobs`，消除跨优化步样本出队重算分母的隐性偏移（配跨批/尾批双回归）；新增 [test_trl_alignment.py](tests/test_trl_alignment.py) 与 `trl==1.20.0` 逐梯度核对 DPO 与 GRPO 损失及输出层梯度，并接入 GitHub Actions 离线 CI（[ci.yml](.github/workflows/ci.yml)）。
- **PPO 冷启动爆炸修复**：Qwen2.5 末层 `RMSNorm` 隐态 L2 范数高达数百，朴素线性头首步 `grad_norm=153–194` 会饿死 Actor；改为入口 FP32 L2 归一化 + 零初始化权重 + `init_bias=0.5` + Actor/Critic 独立裁剪后，首步 `value_loss` 从 `3.88 → 0.124`、`critic_grad_norm` 从 `153 → 0.056`。
- **原子写盘 & 确定性校验**：E6 结果与注册表均采用 `tmp + fsync + os.replace` 原子写盘；重启中断重跑的 `RSFT-Matched` 与中断前 `samples.jsonl` 精确命中相同 `647/1,319` 与 `395,400` token。
- **E8 单卡 WSL `verl + vLLM + Ray` 排障**：① WSL CUDA IPC 权重同步出现无效句柄，通过 [verl_shm.py](src/rollout/verl_shm.py) 切换主机共享内存分桶（576 MiB 覆盖完整 FP32 词嵌入）；② Adam 状态卸载主存触发 Ray OOM 回收，改为状态驻留 GPU + bf16 参考模型 + vLLM 显存比 `0.17`；③ Ray GCS 网卡地址漂移超时，关闭多机模式强制绑定 `127.0.0.1` / `lo`；④ 通过 [verl_optimizer.py](src/algos/verl_optimizer.py) 后置钩子实测全部 1,850 次 AdamW 调用。

---

## 仓库结构

```text
rl-posttraining-lab/
├── .github/workflows/ci.yml # 离线 CPU CI（Ruff、pytest、登记表导出与核心计划干跑）
├── configs/                 # E0–E8 配置 YAML 及 verl 隔离环境锁定（verl-requirements.txt）
├── data/
│   ├── prepare_gsm8k.py     # GSM8K train/val 固定划分与 5-gram 去重审计
│   ├── prepare_final_tests.py # --final 封存测试集准备（GSM8K test + MATH-500）
│   └── manifests/           # 锁定 commit 与 SHA-256 校验清单（版本化入 Git）
├── src/
│   ├── rewards/             # verifier.py、math_verifier.py（math-verify）与 verl_math.py（E8 适配）
│   ├── rollout/             # hf_backend.py、pool.py、checkpoints.py 与 verl_shm.py（WSL 共享内存同步）
│   ├── algos/               # sft / rsft / dpo / grpo (含 Dr.GRPO, RLOO, DAPO, DAPO-KL) / ppo / reward_model / verl_optimizer
│   ├── eval/                # gsm8k.py、sampling.py & pass_at_k.py、final_test.py、reranking.py & reward_scoring.py
│   └── monitor/             # forge.py、experiments.py、plots.py、final_plots.py、case_review.py
├── scripts/                 # 薄封装 CLI（含 E7 train_reward/evaluate_reranking、E8 train_verl、run_ci/run_core、notify_on_exit）
├── tests/                   # 487 条离线 CPU 单测（含 TRL 对齐、E7 排序、E8 预算回归）+ 5 个 --run-gpu 集成测试
└── reports/
    ├── runs/                # 13 条 Val-500 登记（原 11 组 + 2 组快照修复重跑）
    ├── sampling_runs/       # Initial & GRPO Pass@k 采样评测注册 YAML
    ├── final_runs/          # 26 条 E6 --final 盲测注册 YAML (13 gsm8k_test + 13 math500_test，含 v2 修复版)
    └── notes/               # 各阶段笔记 YAML（含 E6 v2、E7、E8 预检与 925 轮正式记录）与 learning_notes.md
```

*(下载的数据集、模型权重、checkpoint、日志与生成图表位于 `data/processed/`、`outputs/` 等目录，已按规则从 Git 排除。)*

---

## 快速开始与复现命令

### 干净仓库验收

Linux x86-64 和 Python 3.12。首次安装会下载锁定依赖，包含 CUDA 版 PyTorch。下列检查可在 CPU 上运行，使用合成数据和随机初始化的小模型。DPO、GRPO 对照 `trl==1.20.0` 的 Trainer 检查损失和输出层梯度。

```bash
bash scripts/run_ci.sh
```

该入口执行 `uv sync --locked --dev`，随后离线运行 Ruff、pytest（默认跳过 5 个 GPU 集成测试）、历史成绩导出和核心命令预览。单独查看已登记的历史成绩可运行以下命令。

```bash
uv run --locked python scripts/make_report.py --registry-only
uv run --locked python scripts/make_final_report.py --registry-only
```

`outputs/reports/validation_registry.csv` 包含 13 次贪心与 2 次采样评测，`final_registry.csv` 包含 26 次终评（原 11 组 + 2 组快照修复版 v2）。两张表按原始比例列出准确率和 Pass@k。干净仓库缺少全部逐题文件时，默认也导出登记表。完整的哈希复核、配对统计和绘图需要本机原始记录。部分文件缺失时，可显式用 `--registry-only` 读取 YAML 摘要。

### 单卡实验

正式训练使用 16 GB CUDA 显卡。准备好 Initial 和 GSM8K 训练划分后，可通过串行入口执行全部训练及验证，输出按次隔离在 `outputs/core/`。可用 `--pool-summary PATH` 复用已完成的采样池。项目成员默认使用配置好的私有 Forge，独立复现可加 `--no-track`。

```bash
uv run --locked python scripts/download_initial.py
uv run --locked python data/prepare_gsm8k.py --config configs/gsm8k.yaml
bash scripts/run_core.sh --dry-run --no-track  # 只打印命令计划
bash scripts/run_core.sh --no-track            # 启动单卡实验
```

逐项运行时，将 `POOL_SUMMARY` 设为采样池输出的 `pool_summary.json` 路径，`CKPT_DIR` 设为目标 checkpoint 目录。

```bash
# 可选：显式启用真实本地 GPU 集成测试
# uv run pytest --run-gpu tests/integration/ -v

# 离线共享采样池与训练入口（训练脚本支持 --dry-run）
uv run python scripts/train_sft.py  --config configs/sft_gsm8k_seed42.yaml
uv run python scripts/build_rollout_pool.py --config configs/rollout_pool_gsm8k_seed42.yaml
uv run python scripts/train_rsft.py --config configs/rsft_gsm8k_seed42.yaml --pool-summary "${POOL_SUMMARY:?}"
uv run python scripts/train_rsft.py --config configs/rsft_matched_gsm8k_seed42.yaml --pool-summary "${POOL_SUMMARY:?}"
uv run python scripts/train_dpo.py  --config configs/dpo_gsm8k_seed42.yaml --pool-summary "${POOL_SUMMARY:?}"

# 在线 RL 训练（GRPO / Dr.GRPO / RLOO / DAPO / DAPO-KL 共用 train_grpo.py，YAML 驱动消融）
uv run python scripts/train_grpo.py --config configs/grpo_gsm8k_seed42.yaml
uv run python scripts/train_grpo.py --config configs/dr_grpo_gsm8k_seed42.yaml
uv run python scripts/train_grpo.py --config configs/rloo_gsm8k_seed42.yaml
uv run python scripts/train_grpo.py --config configs/dapo_gsm8k_seed42.yaml
uv run python scripts/train_grpo.py --config configs/dapo_kl_gsm8k_seed42.yaml --output-dir outputs/dapo_kl
uv run python scripts/train_ppo.py  --config configs/ppo_gsm8k_seed42.yaml

# 验证集评测（贪心 & Pass@k）与 8 张验证集高清图
uv run python scripts/evaluate.py --config configs/eval_gsm8k.yaml --checkpoint "${CKPT_DIR:?}"
uv run python scripts/evaluate_sampling.py --config configs/eval_gsm8k_sampling.yaml --checkpoint "${CKPT_DIR:?}"
uv run python scripts/make_report.py

# E6 封存最终盲测（必须显式传 --final）与 4 张终评高清图
uv run python data/prepare_final_tests.py --final --config configs/final_tests.yaml
uv run python scripts/evaluate_final.py --final --config configs/eval_gsm8k_final.yaml --all-registered --skip-existing
uv run python scripts/evaluate_final.py --final --config configs/eval_math500_final.yaml --all-registered --skip-existing
uv run python scripts/make_final_report.py          # 加 --sync-forge 可补传私有 Forge
```

*(如在非交互式后台长跑训练/评测，建议导出 `TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1` 以防 PTY 断开触发 `Errno 5`；使用 Forge 跟踪前需先通过 `wandb login --host https://api.forge.coreweave.com` 或 `WANDB_API_KEY` 登录，切勿将密钥写入仓库文件。)*

---

### 复现 E7

先用 `uv sync --locked --dev` 安装包含 TRL 的环境。训练需要已完成的共享池。排序还需要 DPO checkpoint 和两份采样记录的本地原始文件，登记 ID 在 [排序配置](configs/rerank_gsm8k_seed42.yaml) 中。将两个训练命令分别打印的目录填入 `MIXED_RUN`、`NUMERIC_RUN`。独立复现可为每条命令追加 `--no-track`。

```bash
uv run --locked python scripts/train_reward.py --variant mixed --pool-summary "${POOL_SUMMARY:?}"
uv run --locked python scripts/train_reward.py --variant numeric --pool-summary "${POOL_SUMMARY:?}"
uv run --locked python scripts/evaluate_reranking.py --mixed-run "${MIXED_RUN:?}" --numeric-run "${NUMERIC_RUN:?}"
```

### 复现 E8

主环境先按上文准备 Initial 和 GSM8K 训练划分。E8 从主环境启动，Ray、verl 和 vLLM 安装到单独的 Python 3.12 环境，以隔离两套 PyTorch / Transformers 版本。[环境锁定](configs/verl-requirements.txt) · [训练配置](configs/verl_grpo_gsm8k_seed42.yaml)

```bash
uv venv --python 3.12.15 outputs/env-verl
uv pip install --python outputs/env-verl/bin/python -r configs/verl-requirements.txt
uv pip check --python outputs/env-verl/bin/python
uv run --locked python scripts/train_verl.py --max-steps 2 --no-track
uv run --locked python scripts/train_verl.py --no-track         # 32 轮预检
uv run --locked python scripts/train_verl.py --full --no-track  # 925 轮正式实验
```

三条训练命令按需选择。两轮预检含 8 题验证。32 轮预检与 925 轮正式实验均从 Initial 开始，训练前后各验证 500 题，保存到独立的 `outputs/e8/grpo-*/`。有权限使用私有 Forge 时可移除 `--no-track`。按 `metrics.jsonl` 查看逐轮损失与耗时，按 `optimizer.jsonl` 查看实际 AdamW 更新及学习率，按 `samples.jsonl` 核验生成和截断成本。正式实验每 150 轮导出一次权重，末轮在 `checkpoints/global_step_925/actor/huggingface/`。

## 已知局限与后续可选扩展

- **单随机种子（`seed=42`）**：E0–E8 全部训练均为单种子，未量化跨种子方差；可优先为 `GRPO / PPO / DAPO v2 / DAPO-KL v2 / DPO` 补跑 `seed=43, 44`。
- **单模型规模（`0.5B` 全参）**：未覆盖更大容量下的 `kl_beta=0` 缩放行为；可选扩展 `Qwen2.5-1.5B-Instruct` LoRA。
- **批量贪心与跨后端解码差异**：E6 使用 HF `bs=32` / `bs=16` 左填充贪心（64 题实测相对 `bs=1` 均值无偏 `38/64 = 38/64`，单题存在 bf16 GEMM 舍入分叉）；E8 使用独立 `vLLM` 贪心协议（三次运行起点 `Initial` 分别为 `62.4% / 63.8% / 62.8%`），暂未对 E8 末轮 checkpoint 执行 HF 协议 `Val-500` 或 E6 `--final` 盲测。
- **未跑可选扩展**：E8 末轮 checkpoint 补跑 HF 协议与 E6 `--final`（彻底剥离推理后端差异）、多 seed（`43, 44`）方差估计、仅正/仅负样本梯度消融（H6）、跨容量教师 On-Policy Distillation（OPD）。
- **追加消融、修复复跑与扩展阶段时序说明**：主线 10 组于 2026-12-04 首次 `--final` 解封；`DAPO-KL` 于 2026-12-05 追加训练并经 `--final` 复核（[e6_dapo_kl_final.yaml](reports/notes/e6_dapo_kl_final.yaml)）；`DAPO v2` / `DAPO-KL v2` 于 2026-12-12 完成快照修复重跑、2026-12-17 补齐 `--final` 双盲评测（[e6_dapo_v2_final.yaml](reports/notes/e6_dapo_v2_final.yaml)）；2026-12-18 完成 E7（TRL 奖励模型 + Best-of-N，[e7_reward_reranking.yaml](reports/notes/e7_reward_reranking.yaml)）与 E8（单卡 `verl + vLLM` 32 轮预检与 925 轮正式 GRPO，[e8_verl_grpo_full.yaml](reports/notes/e8_verl_grpo_full.yaml)）。

---

## 文档导航

- [reports/notes/learning_notes.md](reports/notes/learning_notes.md) — 核心实验学习笔记与面试手册（全阶段对比表、Mermaid 图、成本账本、错例/排障复盘、STAR 叙述与 39 道高频 Q&A）
- [reports/notes/e6_final_eval.yaml](reports/notes/e6_final_eval.yaml) — E6 主线 10 组首次终评结构化阶段笔记（2026-12-04，严格区分 `observations` 与 `hypotheses_pending_verification`）
- [reports/notes/e6_dapo_kl_final.yaml](reports/notes/e6_dapo_kl_final.yaml) — E6 `DAPO-KL` 单变量消融追加盲测阶段笔记（2026-12-05，11×2 = 22/22 齐平）
- [reports/notes/e6_dapo_v2_final.yaml](reports/notes/e6_dapo_v2_final.yaml) — E6 `DAPO v2` / `DAPO-KL v2` 快照修复版双盲补评阶段笔记（2026-12-17，13×2 = 26/26 齐平）
- [reports/notes/e7_reward_reranking.yaml](reports/notes/e7_reward_reranking.yaml) — E7 TRL RewardTrainer 奖励建模与固定候选 Best-of-N 排序阶段笔记（2026-12-18）
- [reports/notes/e8_verl_grpo.yaml](reports/notes/e8_verl_grpo.yaml) — E8 单卡 `verl + vLLM` GRPO 32 轮流程预检与 WSL 排障记录（2026-12-18）
- [reports/notes/e8_verl_grpo_full.yaml](reports/notes/e8_verl_grpo_full.yaml) — E8 单卡 `verl + vLLM` GRPO 925 轮同预算正式实验与 Val-500 验收记录（2026-12-18）
- [PROJECT_PLAN.md](PROJECT_PLAN.md) — 研究问题、可证伪假设 H0–H8、公式规格与 E0–E8 路线图
- [PROGRESS.md](PROGRESS.md) — 按日期记录的完整实验里程碑、中断成本与验收日志
- [AGENTS.md](AGENTS.md) — 仓库规范、测试纪律与协作约定
