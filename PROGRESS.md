# 项目进度

更新日期：2026-12-24（Asia/Shanghai）

目标：在单张 RTX 5070 Ti 上，完成数学推理模型后训练方法比较。以《单卡数学推理后训练方法比较：项目计划书》为规划依据，最新完善版（v2，2026-11-18）见 [PROJECT_PLAN.md](PROJECT_PLAN.md)。

## 上下文恢复入口

1. 阅读 [AGENTS.md](AGENTS.md)，恢复仓库规范与“先记录、再指导”的协作要求。
2. 阅读 [PROJECT_PLAN.md](PROJECT_PLAN.md)，恢复研究问题、H0–H8、E0–E8、评测协议、里程碑与 AI 白盒带读协作模式。
3. 阅读本文件的“当前任务与阶段”和最近完成记录，确认实际产物、验证结果及下一步。
4. 原计划保留为 v1 输入；后续用户决定和计划调整记录在本文件，以用户最新明确指示为准。原计划中的任务安排不代表已经执行，也不自动授权启动全部实验。
5. 实施前检查实际文件；GPU 占用等动态信息需重新查询，不能把旧快照当作当前状态。

## 记录与协作规则

- 2026-12-24 起按日常实习项目的目标安排实验。默认单种子、同题对照，优先解释典型改对与退化案例、实际收益和成本。仅在有具体决策需要时考虑额外随机种子或统计检验。

- 2026-12-18 起，Codex 长任务使用 [退出通知](scripts/notify_on_exit.py)。按 [AGENTS.md](AGENTS.md) 确认启动后结束当前回合，退出时唤醒发起对话做验收。中途按需查询，日志留在本地。

- 开始工作前读取本文件，接着当前任务推进。
- 每完成一个完整、可验收的部分，先更新进度，再指导下一步。按用户 2026-10-22 的最新反馈，以完整小里程碑推进，基础设施实现与必要检查集中完成，不把单条命令或报告字段拆成反复交互；只汇报有意义的阶段结果与真正的阻塞项。
- 每条记录包含：完成内容、相关文件或命令、验证结果、未解决事项、下一步及验收条件。
- 用户补充（2026-10-24，已写入长期记忆）：每个环节完成后，简述目标、主要实现流程、关键文件与建议阅读顺序、产物和验证状态，让用户理解整体；将说明并入阶段交付，不只给命令，也不增加逐字段确认轮次。
- 用户确认更新（2026-10-24，已同步长期记忆与 AGENTS.md）：代码用简短中文注释解释约束与设计原因，文件按职责命名；正式实现共用，仅缩小规模用参数或配置，加载/生成/反传等多阶段诊断独立为可复用集成测试，真实 GPU 测试必须显式启用，不复制业务实现。
- 区分“待开始”“进行中”“待验证”“已完成”“等待资源”；只编写了文件、安装了依赖或启动了任务，不等于实验已通过。
- 保留已有里程碑和真实测量结果；修正错误时注明原因。
- 代码实现与协作定位（2026-11-18 起切换，2026-11-24 明确固化）：本仓库的基础设施与核心后训练算法（验证器、SFT、RSFT、DPO、GRPO/Dr.GRPO/RLOO、DAPO、PPO 等）均由 AI 助手以原生 PyTorch 白盒方式编写实现（“带读模式”：高可读中文注释 + 单元测试先行 + 逐行拆解公式映射与工程坑点），**并非用户手写代码**，后续会话切勿误判核心算法为用户手写；用户负责把控研究问题、跨方法公平预算对齐、验证器人工核对及实验决策。真实测量、统一评测协议与测试集封存要求不变。
- 用户补充（2026-10-21，已写入长期记忆）：助手创建且仅用一次的临时测试或诊断脚本，在验证结束后删除；可复用的正式脚本与回归测试保留，不擅自删除用户文件。
- 用户补充（2026-11-19，已写入 `AGENTS.md`）：项目全程使用 Git 进行版本管理并同步上传至 GitHub 远程仓库（`origin`）；每个可验收里程碑执行检查后做聚焦提交并推送，严禁提交密钥、数据集、模型权重及本地大体积输出目录。
- 用户补充（2026-11-19，**P0 高优先级规则**，已写入 `AGENTS.md`）：把 [reports/notes/learning_notes.md](reports/notes/learning_notes.md) 记笔记提升为每个里程碑的**最高优先级必交付项**——每次实验/算法验收后，必须第一时间更新文首全局多方法对比看板、可视化图表（总准确率、难度分层、训练动态等）、完整成本与显存账本、代码工程坑点、STAR 叙述及面试追问，与 `PROGRESS.md` 同步提交推送，不再遗漏图表或把核心对比表埋在深处。

## 当前任务与阶段

**2026-12-24　路线 B 按定性验证目标收尾**　采用完整的 seed 42 同题结果，E11 自蒸馏暂缓，额外种子队列已按用户要求停止。B、C、D 的同协议温度采样 Pass@1 分别为 60.80%、61.30%、54.25%，Pass@8 分别为 88.8%、88.4%、88.0%。[逐组记录](reports/notes/e12_recovery_sampling.yaml)

**2026-12-24　E10 三组训练及贪心评测已验收**　贪心负例 DPO 比采样负例 DPO 多答对 5 题（349 比 344）。潜能题多答对 19 题，原对题少保留 18 题。[E10 记录](reports/notes/e10_recovery.yaml) · [路线 B 计划](PROJECT_PLAN.md#路线-b从多次采样到单次答对)

**2026-12-18　E8 正式实验验收通过**　单卡 verl + vLLM GRPO 从共同 Initial 完成 925 轮，29,600 条训练回答、1,850 次 AdamW 调用。同次运行的 GSM8K Val-500 贪心 **62.8% → 68.8%**，76 题转对、46 题转错，双侧精确 McNemar p=0.00838。[正式记录](reports/notes/e8_verl_grpo_full.yaml) · [私有 Forge](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/39uvtqt4)

**2026-12-18　E7 与 E8 短程预检**　[E7](reports/notes/e7_reward_reranking.yaml) 两个 TRL 奖励模型完成训练及 N=1/2/4/8 排序。GRPO 八选一的投票为 76.8%，原配对 RM 为 73.8%。[E8](reports/notes/e8_verl_grpo.yaml) 完成单卡 verl + vLLM GRPO 32 轮、64 次 AdamW 调用，训练前后 vLLM Val-500 贪心为 62.4% → 62.6%。数据和统计口径独立于 E6。

**2026-12-17 历史三基准矩阵**　已补齐快照修复版 `DAPO v2` 与 `DAPO-KL v2` 的 E6 `--final` 双盲评测（`GSM8K Test-1,319` + 跨域 `MATH-500`）并全部同步私有 Forge，全库达成 **13×3 三基准齐平（13 条 Val-500 + 2 条 Pass@k + 26 条 `--final` 终评，协议指纹 13/13 一致）**。`DAPO v2`：Val `67.2%` / Test **`52.54%`**（693/1,319，`p=0.0068* vs Init`，截断仅 `11`）/ MATH **`35.00%`**（175/500，L5 `14.9%` 并列 #1）；`DAPO-KL v2`：Val **`70.6%`** / Test **`54.21%`**（715/1,319，`p=4.66e-5* vs Init`，`p=6.92e-4* vs DPO`）/ MATH **`36.00%`**（180/500，`p=0.0144* vs Init`，与旧版 `DAPO-KL 36.20%` 几乎精确复现并再次 3/3 基准压低 `↓` 遗忘翻转）。

**历史实验进度**　原 11 组模型已完成 `GSM8K Val-500` 和 22 次 `--final` 终评（另有 2 组 `Pass@k`），历史 `dapo.yaml` / `dapo_kl.yaml` 原样封存未覆盖；新增 4 次 v2 终评以 `display_label` 独立登记为 `dapo_v2.yaml` / `dapo_kl_v2.yaml`。所有运行仍为单一训练种子（seed=42），跨种子方差待后续多 seed 扩展。

| 部分 | 状态 | 验收依据或待完成事项 |
| --- | --- | --- |
| 项目计划阅读、贡献指南 | 已完成 | 已阅读计划书；`AGENTS.md` 已建立 |
| 项目计划书归档与 v2 全链路完善 | 已完成 | 按用户 2026-11-18 指示升级 `PROJECT_PLAN.md` 至 v2（补齐 E0.5 Pass@k、共享采样池、PPO+GAE 核心对照与底层工程规范） |
| 进度记录机制 | 已完成 | 本文件及 `AGENTS.md` 中的 Progress Tracking 规则 |
| E0.1a 本机环境盘点 | 已完成 | 下方列出已执行命令和实际输出 |
| E0.1b GPU 资源准备 | 暂缓，非当前阻塞项 | 按用户最新指示，准备启动训练时再检查显存与资源；此前快照不作为当前配置的前置条件 |
| E0.2 独立 Python 环境、PyTorch CUDA 检查 | 已完成 | 依赖已锁定，RTX 5070 Ti 上 bf16 加载、生成及内建 loss 反传真实运行通过 |
| E0.3 Qwen2.5-0.5B-Instruct 冒烟测试 | 已完成 | 完整 GPU 报告 status=passed：128 个新增 token 正常 EOS，loss 有限，290 个梯度张量均有限且非零，未更新权重；范围为基础 HF 环境链路 |
| E0.4 数据划分、验证器、贪心评测与 Initial 基线 | 已完成 | 500 题完整验证评测完成：309/500（61.8%），人工核对记录 60 条、验证器 122 项测试通过；最终测试集未访问 |
| E0 补充：随机采样、Pass@k 与难度分组 | 已完成 | 500 题×8 次（T=1.0, top_k=0）完成：Pass@1/2/4/8 为 41.18%/57.28%/70.90%/81.40%，mixed 有效组 76.2%，固定难度分层已落盘并同步 Forge |
| 阶段记录与 Forge 实验跟踪 | 已完成（Initial、SFT、采样池、RSFT、DPO） | 全部训练、采样池与同协议评测均已同步私有 Forge 并生成对比总表 `experiments.csv` |
| E1 SFT 训练、监控与同协议验证 | 已完成（单seed配置） | seed42/1epoch/872步与完整500题评测均完成；SFT48.6% vs Initial61.8%，下降13.2个百分点，参考loss下降但任务表现变差，机制待诊断 |
| E1 共享离线采样池与 RSFT 训练验证 | 已完成（单seed配置） | 6,973×4 采样池（8.52M token）与 5,346 题 RSFT（669 步）完成；验证贪心 60.8%（较同超参 SFT +12.2 pp，Easy 回升 +18.85 pp，格式失败归零） |
| E1 DPO 训练、监控与同协议验证 | 已完成（单seed配置） | 复用 3,697 混合组对（`beta=0.1, lr=5e-7, 463步`），验证贪心 **66.0%**（超 Initial **+4.2 pp**、超 RSFT **+5.2 pp**，Hard 难题 **+7.69 pp**，无长度膨胀） |
| E2 RSFT-Matched 同题池严格对照 | 已完成（单seed配置） | 同 3,697 混合题、同 `chosen`（1,089,194 tok）、同 463 步，验证贪心 **59.6%**（298/500）；同题池下 DPO 净胜 **`+6.40 pp`**（McNemar `p=0.00516`，Hard `+10.41 pp`） |
| E1 GRPO 在线 RL 训练与同协议验证 | 已完成（925 轮等预算正式版） | 等生成预算 925 轮正式版（3,700 题 / 8.84M tok / 1,850 步）达 **`69.4%`**（+7.60 pp vs Initial, `p=0.0011`；+3.40 pp 反超 DPO；Hard 45.70% 暴涨 +14.93 pp；0 格式/解析失败、截断降至 8）；早期 150 轮试跑已从正式对比库退役 |
| E1–E6 方法比较、消融与最终盲测 | 已完成（13×3 全矩阵齐平：13 `Val-500` + 26 `--final` + 12 PNG） | 原 11 组 + 2026-12-12/17 快照修复版 `DAPO v2` / `DAPO-KL v2` 均已完成三基准同协议评测并 26/26 同步私有 Forge；`DAPO-KL` / `DAPO-KL v2` 跨域 `MATH-500` 分别达 **`36.20%` (`p=0.0095*`) / `36.00%` (`p=0.0144*`)**、`GSM8K test` **`53.90%` / `54.21%`** |
| P0 数值复核、快照修复与离线 CI | 已完成 | 入队保存 DAPO CPU FP32 `old_logprobs` 快照并补双跨批回归；新增 `tests/test_trl_alignment.py` 与 `trl==1.20.0` 对齐 DPO/GRPO 损失与梯度；上线 `.github/workflows/ci.yml` + `scripts/run_ci.sh`（487 passed, 5 skipped） |
| E7 奖励建模与固定候选 Best-of-N | 已完成（单 seed=42） | TRL 1.20.0 训练原配对 RM 与数值错解优先 RM（各 3,697 对 / 463 步）；冻结 Val-500 `500×8` 候选排序：GRPO `N=8` 投票 **`76.8%`** > 原配对 RM `73.8%` > 数值优先 RM `71.6%` > DPO 隐式奖励 `63.2%`（[E7 记录](reports/notes/e7_reward_reranking.yaml)） |
| E8 单卡 verl + vLLM GRPO | 已完成（32 轮预检 + 925 轮正式，单 seed=42） | 隔离环境 `verl 0.10.0 + vLLM 0.34.0 + Ray 2.61.0` 解决 WSL CUDA IPC/内存/GCS 回环后跑满 925 轮（29,600 回答 / 8.28M tok / 1,850 次 AdamW / `5.88h`）；同次 vLLM Val-500 贪心 **`62.8% → 68.8%`**（`76↑/46↓, p=0.00838`，Hard `+20` 题，[正式记录](reports/notes/e8_verl_grpo_full.yaml)） |

## 已完成记录

### 2026-10-21：项目约定与进度记录

- 阅读完整实验计划，确认共同 Initial、统一评测、完整成本口径及手写/协作分工。
- 创建 `AGENTS.md`，规定目录规划、命令、编码测试、提交及实验规范。
- 创建 `PROGRESS.md`，并将“先记录进度、再指导下一步”加入仓库约定。
- 验证结果：两份文档的 UTF-8 编码、标题和进度条款检查通过；`AGENTS.md` 为 399 词，当前任务及验收条件已核对。
- 实验状态：尚未安装项目依赖、下载模型或数据、启动训练或访问测试集。

### 2026-10-21：E0.1a 本机环境盘点

| 检查 | 实际结果 | 解释 |
| --- | --- | --- |
| 系统内核 | `6.18.40.1-microsoft-standard-WSL2` | 当前在 WSL2 中工作 |
| `uv --version` | `uv 0.12.23` | 环境管理工具已安装 |
| `python3 --version` | `Python 3.14.4` | 系统 Python；尚未绑定项目解释器 |
| `uv python list --only-installed` | 已有 Python 3.12.15、3.11.17 和 3.14.4 | 后续计划选用独立的 Python 3.12 环境 |
| `git --version` | `git version 2.53.0` | Git 可用，项目尚未初始化 Git 仓库 |
| GPU 查询 | `NVIDIA GeForce RTX 5070 Ti`；总显存 `16303 MiB`；驱动 `610.88` | WSL 可识别 GPU；PyTorch CUDA 计算尚未验证 |
| 显存与任务快照 | 查询时剩余 `904 MiB`；随后完整状态显示已用 `15383 MiB`、GPU 利用率 `48%` | 两次采样时刻不同；已有 GPU 工作负载 |
| 进程快照 | `nvidia-smi` 报告 PID `10335`，名称 `/python3.12` | 尚未确认任务来源，未停止任何进程 |
| 系统 Python 中的 PyTorch | 模块检查未发现 `torch` | 不代表其他环境均未安装；项目 CUDA 检查仍待执行 |

GPU 检查实际使用：

```bash
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader
/usr/lib/wsl/lib/nvidia-smi
```

当前 shell 的 PATH 中没有 `nvidia-smi`，上述绝对路径可执行。这也是 [NVIDIA WSL 文档](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)提供的路径。

以上均为本次检查快照，后续运行模型前重新确认资源状态。

### 2026-10-21：保存完整计划并建立恢复入口

- 将用户提供的计划书 v1 原文保存为 `PROJECT_PLAN.md`，保留全部 15 节，包括假设、方法公式、实验安排、验收标准和分工。
- 原始附件名：`单卡数学推理后训练方法比较：项目计划书.md`；原文版本日期为 2026-10-21。
- 验证结果：归档文件与原始附件逐字节一致，共 19,495 字节、302 行，UTF-8 解码成功。
- SHA-256：`065f404302071b98f7bf3e025b31f18223a70442ccac87596fb287feea59c2c8`。
- 更新 `AGENTS.md`：每次开始工作或恢复压缩后的上下文，先读取计划与进度；本文件新增恢复顺序。
- 当前实验阶段仍为 E0.1b GPU 资源准备；此次归档未启动环境安装或实验。下一步及验收条件见下节。

### 2026-10-21：环境准备顺序复核（仅检查，未安装）

- 完整重读 `PROJECT_PLAN.md`、`PROGRESS.md` 与 `AGENTS.md`，核对 E0 顺序和基础设施分工。
- 实际文件检查：项目目前只有上述三份文档，尚无 `pyproject.toml`、`uv.lock` 或项目 `.venv`。
- 重新执行 `uv --version`、`uv python list --only-installed` 和 `python3 --version`：uv 为 0.12.23，已有 Python 3.12.15、3.11.17；系统默认仍为 Python 3.14.4。项目应使用独立的 Python 3.12，而非向系统 Python 安装依赖。
- GPU 重新查询：RTX 5070 Ti，驱动 610.88，总显存 16303 MiB、已用 15519 MiB、空闲 477 MiB、利用率 50%。这些是本次查询的动态快照，各字段不保证同一时刻采样。
- 计算任务查询仍报告 PID 10335，但进程名为 `[Not Found]`、显存为 `[N/A]`，无法据此确定任务用途；未停止任何进程。
- 状态：E0.1b 仍等待资源；E0.2 仍未开始。此次未创建环境、安装依赖、下载模型或数据，也未运行 CUDA 或模型测试。
- 下一步：可先推进 E0.2 的非 GPU 部分，建立 uv 项目配置、选择 Python 3.12、安装支持 Blackwell 的 CUDA 版 PyTorch，以及 pytest、Ruff，并生成锁文件；Transformers 等在模型冒烟测试前补齐，vLLM 暂不作为第一步。
- 验收条件：项目 `.venv` 使用 Python 3.12，依赖可由 `pyproject.toml` 与 `uv.lock` 重建，PyTorch 可导入；GPU 资源允许后另验收 CUDA 张量计算，再进入 E0.3 的一次生成与一次反向传播。CUDA 可用标志本身不等于计算或训练已验证。

### 2026-10-21：E0.2 虚拟环境已创建，排查 pip3 不存在

- 用户创建 `.venv` 后执行 `pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132`，终端报告找不到 `pip3`，安装未启动。
- 实际检查：`.venv/bin/python` 为 Python 3.12.15，`sys.prefix != sys.base_prefix` 为真；pip 与 torch 模块均不存在，`uv pip list --python .venv/bin/python` 成功且无已安装包。
- 原因：uv 默认创建不包含 pip 的虚拟环境；uv 自带包安装能力，不需要为此安装系统 `python3-pip`。
- 下载源检查：对用户提供的 `cu132/torch/` 索引执行 HTTP HEAD 请求，返回 200；仅确认可访问，未解析依赖或验证 wheel、驱动与 GPU 的运行兼容性。
- 状态：独立 Python 环境已验证；PyTorch 尚未安装，项目依赖配置与锁文件仍待建立；未下载模型、访问数据或运行 GPU 计算。
- 下一步：用户使用 `uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu132` 安装，并检查 PyTorch 导入和版本；该直接安装步骤本身不生成项目锁文件。
- 验收条件：安装命令成功，项目解释器可导入 torch 并报告版本；随后补齐项目依赖管理，并在 GPU 资源允许时单独验证 CUDA 张量计算。

### 2026-10-21：E0.2 PyTorch 安装与编译架构检查通过，计算测试等待资源

- 用户报告已安装 PyTorch；使用 `.venv/bin/python -I` 实际核实：Python 3.12.15，独立虚拟环境，torch 2.14.1+cu132，CUDA runtime 13.2。
- `torch.cuda.get_arch_list()` 返回 `sm_75`、`sm_80`、`sm_86`、`sm_90`、`sm_100`、`sm_120`；编译支持包含 Blackwell 所需的 sm_120，但这不等于实际 GPU 计算验证通过。
- GPU 最新查询：RTX 5070 Ti，驱动 610.88，总显存 16303 MiB、已用 15680 MiB、空闲 316 MiB、利用率 39%；各字段为动态快照，不保证同一时刻采样。
- 计算任务查询仍报告 PID 10335，进程名 `[Not Found]`，占用显存 `[N/A]`；无法据此确定任务用途，未停止任何进程。
- 文件检查：尚无 `pyproject.toml` 与 `uv.lock`。此次仅检查安装、编译架构与 GPU 状态，未分配 CUDA 张量、运行反向传播、下载模型或访问数据。
- 状态：PyTorch 导入与版本检查已通过；E0.2 仍进行中，CUDA 计算和项目依赖锁定尚未验收。
- 下一步与验收：先确认现存 GPU 任务用途及可用时段，再在资源允许时测试小规模 CUDA 张量计算与反向传播，检查计算结果、有限 loss 和梯度；项目依赖另需纳入配置与锁文件。

### 2026-10-21：用户调整推进顺序，显存不作为环境准备的阻塞项

- 用户明确要求：当前尚未开启训练，先不处理显存大小，准备启动训练时再检查；此要求覆盖此前先确认 GPU 任务的操作安排。
- 当前改为推进 E0.2 的项目依赖配置与锁定，不再要求用户先暂停现有 GPU 任务。
- 保留已验证事实：Python 3.12.15 与 torch 2.14.1+cu132 可导入；CUDA 张量计算仍未验证，不因顺序调整标记为通过。
- 此次仅更新进度与协作偏好，未重新查询 GPU、停止任务、修改依赖、下载模型或启动训练。
- 下一步：建立 `pyproject.toml`，记录已安装的 PyTorch 版本和 CUDA 下载源，声明 pytest、Ruff 开发依赖并生成 `uv.lock`。
- 验收条件：项目配置与锁文件一致，`uv sync --dev --locked` 可重建环境，PyTorch 版本及 CUDA 构建保持预期；GPU 与模型计算另行验收。

### 2026-10-21：E0.2 uv 项目初始化已确认，依赖登记待执行

- 实际读取 `pyproject.toml`：项目名 `rl-posttraining-lab`、版本 0.1.0、`requires-python = ">=3.12"`、依赖列表为空；uv 项目配置已生成。
- `uv pip show --python .venv/bin/python torch torchvision` 确认已安装 torch 2.14.1+cu132 与 torchvision 0.29.1+cu132；当前目录尚无 `uv.lock`。
- 状态：初始化完成；依赖登记与锁定仍待执行。此次未修改依赖、安装包、检查显存或启动 GPU 工作负载。
- 下一步：固定项目解释器为 Python 3.12.15，使用命名的 PyTorch cu132 下载源登记上述精确版本，再添加 pytest、Ruff 开发依赖并验证锁定同步。
- 验收条件：配置包含预期版本、命名下载源与开发依赖，生成 `uv.lock`，`uv sync --dev --locked` 成功；命令尚未执行，不标记为已验收。

### 2026-10-21：E0.2 依赖配置、锁文件与开发工具验收

- 实际读取 `.python-version` 为 3.12.15；`pyproject.toml` 已登记 torch 2.14.1+cu132、torchvision 0.29.1+cu132 和命名的 PyTorch cu132 下载源，dev 组包含 pytest、Ruff；`uv.lock` 已生成。
- 实际执行 `uv lock --check` 成功，解析 40 个包；`uv pip check --python .venv/bin/python` 检查 38 个已安装包，报告依赖兼容。
- 项目解释器通过包元数据确认：Python 3.12.15、torch 2.14.1+cu132、torchvision 0.29.1+cu132、pytest 9.1.1、Ruff 0.17.1。
- `.venv/bin/python -m pytest --version` 与 `.venv/bin/ruff --version` 均成功。尚无项目测试用例；工具可启动不代表测试套件已通过。
- 状态：环境配置、锁文件检查和开发工具可用性已验收；CUDA 实际计算仍待验证。此次未同步或更换包、检查显存、下载模型或运行 GPU。
- 下一步：将 PyTorch 下载源设为仅供显式指定的包使用，再登记 Transformers，为 E0.3 的模型加载准备依赖；用户执行前不将依赖安装标记为完成。
- 下一部分验收条件：Transformers 纳入配置与锁文件，版本和 AutoTokenizer、AutoModelForCausalLM 可在不加载模型、不启动 GPU 计算的情况下导入。

### 2026-10-21：Transformers 依赖与模型加载接口导入验收

- 实际读取 `pyproject.toml`：已登记 Transformers，PyTorch 命名下载源已设置 `explicit = true`；torch、torchvision 仍显式绑定该源。
- `uv lock --check` 成功，解析 62 个包；`uv pip check --python .venv/bin/python` 检查 59 个已安装包，报告依赖兼容。
- 使用项目解释器实际导入 Transformers 5.20.2、AutoTokenizer 与 AutoModelForCausalLM，均成功。
- 状态：模型加载依赖准备已验收；此次未调用模型加载、下载权重或数据、检查显存、启动 GPU 计算。CUDA 计算与 E0.3 的生成、反向传播仍未验证。
- 下一步：通过 Hugging Face 元数据获取 Qwen/Qwen2.5-0.5B-Instruct 的确切 revision，再按该 revision 下载模型和分词器文件；文件放在项目外的新建空缓存目录，不下载或运行仓库 Python 代码。
- 下一部分验收条件：下载成功，固定 revision 与实际本地路径写回本文件，关键模型配置、safetensors 权重和分词器文件齐全；下载成功不代表模型计算已验证。

### 2026-10-21：下载代码落入规划目录，离线测试通过

- 用户明确允许创建合适的项目文件，要求遵循计划书的目录组织；可复用基础设施代码改为文件与简短运行命令，不再要求用户粘贴长终端代码块。
- 新建 [scripts/download_initial.py](scripts/download_initial.py) 与 [tests/test_download_initial.py](tests/test_download_initial.py)，只创建当前需要的脚本、测试目录，没有增加无实现的训练入口或代写核心算法。
- 下载脚本将模型 revision 先解析为确切 commit，再将必要文件下载至项目外的新建空缓存目录；检查关键文件存在后，生成本机 [data/initial_model.json](data/initial_model.json)，记录模型 ID、revision 和本地路径，拒绝覆盖已有 Initial 记录。
- 新建 [.gitignore](.gitignore)，排除虚拟环境、工具缓存、本机模型 manifest 及常见下载或生成物目录；模型权重默认不进入仓库。
- 将已安装的 huggingface-hub 声明为直接依赖，使用 `uv add --offline 'huggingface-hub>=2.2.0'` 更新 [pyproject.toml](pyproject.toml) 与 [uv.lock](uv.lock)，并配置 pytest 的测试目录与导入路径。
- 实际验证：`uv run --locked --offline pytest` 为 12 passed；覆盖 revision 固定、已有 manifest 防覆盖、缺失 commit、下载失败、缺失关键文件、专用空目录和 CLI 输出，Hugging Face API 与下载均使用本地替身。
- `uv run --locked --offline ruff check .`、`uv run --locked --offline ruff format --check .`、脚本 `--help`、`uv lock --check --offline`、`uv pip check --python .venv/bin/python` 和 `git diff --check` 均通过；依赖兼容性检查为 59 个已安装包。
- 状态：下载脚本与离线检查已完成；真实网络下载、模型加载、GPU 计算、生成与反向传播均未执行，尚无真实 Initial revision 或下载路径可记录。此次未检查显存、访问实验数据或提交 Git。
- 下一步：运行下载脚本，下载成功后核对真实生成的本机 manifest 与关键文件，再记录共同 Initial 的 revision 和路径。
- 验收条件：真实下载成功，manifest 保存确切 commit 与有效本地路径，所需配置、分词器和 safetensors 文件齐全；这不代表 E0.3 模型计算已通过。

### 2026-10-22：共同 Initial 下载记录与关键文件验收

- 实际读取 [data/initial_model.json](data/initial_model.json)：模型为 `Qwen/Qwen2.5-0.5B-Instruct`，revision 为 `7ae557604adf67be50417f59c2c2f167def9a775`，本地目录为 `/home/solost/.cache/rl-posttraining-lab/qwen-initial-06vypir3`；后续各方法沿用此共同 Initial。
- 使用项目解释器的隔离模式只读核查：`config.json`、`generation_config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json` 均存在。
- 权重文件为 988,097,824 字节，以上 5 个关键文件合计 995,137,675 字节；这里只确认文件存在与大小，不等同于权重加载、数值正确性或 GPU 计算验证。
- 状态：真实模型下载记录与关键文件核对已完成；E0.3 模型加载、生成与反向传播仍未执行。此次未检查显存、启动 GPU、访问实验数据或创建一次性测试脚本。
- 下一步建议：准备可复用的最小模型冒烟入口，从本机 manifest 指向的 Initial 加载，使用自构造小样本完成一次生成及一次框架内建 loss 的反向传播，不执行优化器更新、不修改原始权重、不代写用户负责的 SFT 等核心损失。
- 下一部分验收条件：GPU 上 bf16 加载、生成与反向传播实际成功，生成输出可检查，loss 和梯度有限，记录峰值显存及实际运行信息；此条件尚未执行或通过。

### 2026-10-22：E0.3 第 1 步本地加载入口搭建与离线测试

- 用户要求逐步引导搭建模型冒烟过程；本轮只实现并指导“本地加载”这一部分，生成和反向传播待本部分实际验收后再添加。
- 新建 [scripts/smoke_model.py](scripts/smoke_model.py)：读取已固定的本机 manifest，要求本地目录存在和 CUDA/bf16 可用；使用 `local_files_only=True`、`trust_remote_code=False` 与 safetensors 加载，采用 PyTorch SDPA，不安装额外生成后端。
- 加载过程使用 `dtype=torch.bfloat16` 和 `.to("cuda")`，进入 `eval()` 后同步 CUDA；不执行生成、前向、反向传播、优化器更新或权重保存。
- 成功后将 `stage=load`、模型 revision、运行库版本、设备、dtype、参数量和本进程的峰值 allocated/reserved 显存写入 `outputs/smoke_model/load-<UTC 时间>.json`；该目录已被 Git 忽略，记录不代表 GPU 总显存占用。
- 新建 [tests/test_smoke_model.py](tests/test_smoke_model.py) 的 6 项正式回归测试，覆盖本地 safetensors/bf16/SDPA 加载参数、原始记录不变、缺失目录、CUDA 不可用、bf16 不可用、失败不写报告及 CLI 加载阶段报告；模型加载器与 CUDA 接口均使用替身，不加载真实权重、不分配 GPU。
- 实际验证：`uv run --locked --offline pytest` 为 18 passed（原下载测试 12 项、新加载测试 6 项）；Ruff 检查、格式检查、加载入口 `--help`、离线锁文件检查和 `git diff --check` 均通过。
- 状态：加载入口和离线回归已验证，实际 CUDA 加载尚未执行；未查询显存、下载数据、访问测试集、编写核心算法或创建一次性测试脚本。
- 下一步：用户运行本地加载入口，将输出或报错交回；只在加载成功后继续搭建一次生成，不提前执行整个 GPU 冒烟链路。
- 验收条件：实际输出 `stage=load`、CUDA 设备和 `dtype=torch.bfloat16`，revision 与共同 Initial 一致，报告文件成功生成；生成、有限 loss/梯度与反向传播仍需后续单独验收。

### 2026-10-22：E0.3 第 1 步实际 CUDA/bf16 加载验收

- 实际读取用户生成的 [load-20261022T025827.031734Z.json](outputs/smoke_model/load-20261022T025827.031734Z.json)：`stage=load`，设备 `cuda:0`、RTX 5070 Ti，dtype 为 `torch.bfloat16`，参数量 494,032,768。
- 模型 ID、本地路径及 revision `7ae557604adf67be50417f59c2c2f167def9a775` 与共同 Initial 一致；运行版本为 torch 2.14.1+cu132、Transformers 5.20.2、CUDA runtime 13.2。
- 报告的本进程峰值 allocated 显存为 996,322,304 字节，reserved 为 1,040,187,392 字节；这些是此次加载运行的实测结果，不代表当前 GPU 总占用或后续训练峰值。
- 状态：第 1 步真实加载已通过；该报告不包含生成、前向损失或反向传播结果，不能视为整个 E0.3 完成。

### 2026-10-22：E0.3 第 2 步一次生成入口与离线验证

- 扩展 [scripts/smoke_model.py](scripts/smoke_model.py)，增加 `--stage generate`；默认仍为只加载，默认新增 token 上限为 64，非正数在模型加载前拒绝。
- 使用人工构造的 `2 + 3` 题目，依次执行模型 chat template、分词与 attention mask、GPU 输入传输、`torch.inference_mode()` 下的一次贪心生成，只解码并统计新增 token，不把 prompt 计作回答或生成成本。
- 贪心配置显式固定为不采样、单 beam、单回答、重复惩罚 1.0，保留 Initial 的 BOS/EOS/PAD；显式中和原模型采样默认值，避免 Transformers 回填采样参数。仅创建运行配置，不修改原始 checkpoint 配置；本提示和设置不是已冻结的正式评测协议。
- 生成报告使用 `stage=generate`，记录 prompt、回答、输入/新增 token 数、生成耗时、吞吐、EOS 和截断标记；新增 token 数包含 EOS，最后一个 token 恰好为 EOS 时不误记为长度截断。
- `generation_seconds` 是 CUDA 同步包围 `model.generate` 的墙钟耗时，不包含模型加载、分词或文本解码；显存峰值覆盖该进程的加载与生成阶段。
- [tests/test_smoke_model.py](tests/test_smoke_model.py) 增加 8 项回归用例，覆盖聊天模板、贪心与 inference mode、新增 token 与成本、单/多 EOS、长度上限、CLI 报告与失败不写报告；生成输出是测试替身，不是 Initial 的真实回答。
- 实际验证：全套 `uv run --locked --offline pytest` 为 26 passed；Ruff 检查、格式检查、CLI `--help`、离线锁文件检查及 `git diff --check` 均通过。
- 另用真实本地分词器执行一次 CPU 检查：chat template 产生 50 个输入 token，包含 `input_ids` 和 `attention_mask`，张量设备为 CPU；未调用真实模型生成。
- 状态：生成代码、离线回归和 CPU 模板检查已完成；真实 GPU 生成尚未执行，尚无真实回答或吞吐结果。未新增依赖、检查空闲显存、访问实验测试集、执行反向传播或修改权重；未创建一次性测试脚本。
- 下一步：用户运行一次生成入口，交回生成报告或报错，只在此部分验收后搭建反向传播。
- 验收条件：真实生成调用成功，报告包含新增 token、可检查的回答、EOS/截断及实际耗时，模型版本仍为共同 Initial；不能据一道人造题推断数据集准确率或算法收益。

### 2026-10-22：实际生成报告核对，改按完整环境冒烟里程碑推进

- 实际读取用户生成的 [generate-20261022T042950.451296Z.json](outputs/smoke_model/generate-20261022T042950.451296Z.json)：CUDA/bf16、共同 Initial revision 均符合预期，输入 50 个 token，新增 64 个 token。
- 该次生成 `ended_with_eos=false`、`truncated=true`，回答在推理中途被 64-token 上限截断，没有完整最终答案；这证明生成调用能执行，不表示数学回答或完整模型冒烟已验收。
- 本次报告的生成耗时为 1.688490434000414 秒，吞吐为 37.90367935243174 token/秒，本进程峰值 allocated/reserved 显存分别为 1,032,804,352 / 1,075,838,976 字节；仅为这一自构造样本的测量，不外推为数据集性能或训练预算。
- 状态：实际生成前向已核对；有限 loss、梯度与反向传播仍未实现或验证。此次只读核对并更新进度，没有重新执行 GPU、访问实验数据或更换模型。
- 按用户关于交互粒度的反馈，下一部分不再拆成模板、token、字段等多轮小步骤，而是集中完成整个环境冒烟的剩余实现与必要测试，交付一个运行入口。
- 下一里程碑建议：提高冒烟生成上限至 512、加入一次框架内建 loss 的反向传播、核对有限且非零的梯度，提供单一运行入口；不执行优化器更新，不代写正式 SFT/GRPO 等核心损失。

### 2026-10-22：完整环境冒烟入口集中补齐与验证

- 扩展 [scripts/smoke_model.py](scripts/smoke_model.py)，增加 `--stage full`，一次执行本地 bf16 加载、贪心生成与框架内建 loss 的反向传播；默认新增 token 上限由 64 改为 512，旧运行报告原样保留。
- 反传使用新构造的短聊天样本及已知人工答案，不复用 inference-mode 生成张量；采用全 token 的框架内建 loss，仅作 autograd 环境检查，不是项目正式 SFT 的损失或 mask 实现。
- 检查有限 loss、每个可训练参数的梯度存在且有限，并要求至少一个梯度张量非零；记录 loss、梯度张量数、反传输入 token 数及前向/反传/检查的总墙钟耗时。未创建优化器、不执行更新、不保存或修改 Initial 权重。
- 新建 [scripts/run_smoke.sh](scripts/run_smoke.sh) 作为统一环境入口，可定位项目根目录并转发参数；当前覆盖模型环境冒烟，不代表数据、验证器和训练等项目全流程已实现。
- 成功运行生成 `full-<UTC 时间>.json`，标记 `status=passed`；若反传失败则保存已完成的生成成本和失败信息，再抛出原异常，不把失败记为通过，也不伪造未测得的反传峰值。
- [tests/test_smoke_model.py](tests/test_smoke_model.py) 增加真实小型 Qwen 的 CPU 生成后反传测试，验证梯度及权重完全不变，并覆盖非有限 loss/梯度、缺失/全零梯度、完整 CLI 和失败成本保留。
- 集中验证：`uv run --locked --offline pytest` 为 35 passed；Ruff 检查/格式、Bash 语法、统一入口 `--help`、离线锁文件及 `git diff --check` 均通过，无新增依赖。
- 状态：完整入口实现与 CPU/离线验证已完成，目标 Initial 的真实 GPU 完整生成和反传尚未运行；未检查空闲显存、启动正式训练、访问实验测试集或创建一次性测试脚本。E0.3 仍待实际 GPU 验收，不能标记完成。
- 下一步：用户只运行一次统一入口；助手直接读取新报告并集中验收，不再要求逐字段贴输出。成功后转入 GSM8K 训练/验证划分及用户负责的奖励验证器。

### 2026-10-24：按功能职责组织模型代码，smoke 改为参数模式

- 用户要求代码加入便于理解的注释、规范文件位置与命名，并以参数测试正式功能，不另建一套 smoke 实现；已将约定写入长期记忆及 [AGENTS.md](AGENTS.md)。
- 原 `scripts/smoke_model.py` 的模型加载与生成移至正式后端 [src/rollout/hf_backend.py](src/rollout/hf_backend.py)，生成接口接收任意 prompt，不再硬编码自构造题；固定 Initial、本地 safetensors、CUDA/bf16 和生成成本口径保持不变。
- 运行入口重命名为 [scripts/run_model.py](scripts/run_model.py)：`--prompt` 执行正常贪心推理，`--smoke` 使用同一个后端并追加小样本反传自检，两种模式互斥；没有增加正式训练器或代写用户负责的损失算法。
- 保留 [scripts/run_smoke.sh](scripts/run_smoke.sh) 作为原计划要求的薄包装，仅调用正式入口的 `--smoke` 参数，不保存另一套功能实现；不保留旧 Python 入口的兼容副本。
- 在关键约束处加入简短中文注释：固定模型来源、SDPA 选择、eval 与 autograd 的区别、CUDA 异步计时、仅计新增 token、EOS 边界、反传样本重新分词及全 token loss 仅作环境检查。
- 配置项目为标准 src 布局的可编辑安装，构建工具固定为 setuptools 78.1.1，避免依靠 sys.path 补丁，使 `python -I` 可直接导入正式后端；更新 [pyproject.toml](pyproject.toml)、[uv.lock](uv.lock) 及构建产物忽略规则。`uv sync --locked --dev` 仅新增本地项目安装，未更换模型依赖版本。
- 回归文件重命名为 [tests/test_run_model.py](tests/test_run_model.py)，保留原检查并增加参数模式互斥、正常推理不反传与后端共用检查；真实小型 Qwen 的 CPU 反传和权重不变检查仍保留。
- 集中验证：37 passed；Ruff 检查/格式、正式入口及薄包装 `--help`、Bash 语法、离线锁文件、已安装依赖兼容性及 `git diff --check` 均通过；活动源码和测试中无旧入口引用。
- 新报告写入 `outputs/model_runs/`，文件前缀为 `generate-` 或 `smoke-`，使用 `mode` 区分运行模式；历史 `outputs/smoke_model/` 报告原样保留，历史记录中的旧命名反映当时的真实实现。
- 状态：结构、注释和参数模式已实现并经 CPU/离线回归验证；本轮未运行真实 GPU 推理或反传，未访问实验数据、修改 Initial 权重或创建一次性测试脚本。GPU 全链路仍需实际报告验收。
- 阅读顺序：先看 [scripts/run_model.py 的 main](scripts/run_model.py#L88) 了解模式编排，再看 [HF 后端](src/rollout/hf_backend.py) 的加载与生成；反传自检仅位于入口的 `check_backward`，不属于正式训练目标。

### 2026-10-24：完整 GPU 环境报告验收，结束 E0.2/E0.3

- 集中读取用户此前运行生成的 [full-20261024T071823.921596Z.json](outputs/smoke_model/full-20261024T071823.921596Z.json)，`status=passed`，共同 Initial revision、RTX 5070 Ti、CUDA/bf16 与锁定运行库版本均符合预期。
- 自构造题输入 50 个 token，新增 128 个 token 后正常 EOS，`truncated=false`，回答包含 `boxed{5}`；生成耗时 2.7144779679947533 秒、吞吐 47.15455476492834 token/秒，仅为此环境样本，不是数据集准确率或正式吞吐基准。
- 框架内建全 token loss 为 4.257654190063477，反传输入 57 个 token，290 个梯度张量均有限且非零，`optimizer_steps=0`；前向/反传及检查耗时 0.31172669999068603 秒。
- 本进程峰值 allocated/reserved 显存分别为 3,286,892,544 / 3,976,200,192 字节；未包含正式优化器状态，不外推为后续训练所需峰值。
- 该真实报告来自目录调整前的同一核心链路；新入口与正式后端已有 37 项回归支持，本轮未重复执行 GPU。不因功能重组继续阻塞数据工作，也不声称新版入口已另行完成 GPU 复跑。
- 状态：E0.2/E0.3 的基础 HF/CUDA 加载、生成、反传验收完成；不代表 vLLM、正式训练循环、优化器显存或实验数据评测已验证。
- 下一里程碑建议：仅使用 GSM8K train，固定训练/验证划分（留出 500 题验证）、数据版本、manifest 与 hash，并准备训练/验证去重检查；最终 test 保持封存。基础设施由助手处理，奖励验证器的答案提取、规范化和正确性判断按分工由用户实现。
- 下一部分验收条件：训练/验证划分可复现、互斥、可审计；验证器规则经过充分测试和人工核对后，再测 Initial 的验证集基线。上述数据与验证器工作均尚未执行。

### 2026-10-24：GSM8K 数据准备实际完成，验证器核心接口交付用户

- 按用户明确分工，数据基础设施、验证器流程与测试支架由助手实现；答案解析、规范化和比较仅定义接口，不代写核心逻辑。
- 新建 [data/prepare_gsm8k.py](data/prepare_gsm8k.py) 与 [configs/gsm8k.yaml](configs/gsm8k.yaml)，通过同一完整流程支持全量准备和 `--smoke` 小规模准备，固定种子 42、验证集 500；禁止配置指向 test 或浮动 revision。
- 训练数据固定为 `openai/gsm8k` 的 `main` 配置、commit `740312add88f781978c0658806c59bc2815b9866`、文件 `main/train-00000-of-00001.parquet`；只精确下载该训练文件到项目外新建空缓存目录，以隔离模式运行读取代码，没有整库下载或 test 内容访问。
- 使用 Hugging Face Hub 与 PyArrow 直接读取训练 parquet，避免整库准备连带获取 test；新增直接依赖 PyArrow 26.0.0，并声明已有 PyYAML 6.0.3 为直接依赖，更新锁文件，原模型依赖版本保持不变。
- 实际执行 `uv run --locked python -I data/prepare_gsm8k.py`：源数据 7,473 题，训练 6,973 题、验证 500 题。先对问题做 NFKC/casefold/空白规范化的精确去重，再只从训练侧移除与固定验证集的 5-gram Jaccard 相似度至少 0.9 的样本；本次两类删除数均为 0。
- [数据 manifest](data/manifests/gsm8k-740312add88f-seed42.json) 保存确切版本、原始训练文件 SHA-256、配置、划分成员 ID 及文件 hash；[去重报告](data/manifests/gsm8k-740312add88f-seed42.dedup.json) 保存规则与计数。原始训练文件 SHA-256 为 `ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d`。
- 数据正文保存在被 Git 忽略的 `data/processed/gsm8k-740312add88f-seed42/`，保留官方 question/answer 全文，不代替用户提取参考答案；metadata 与数据正文分开。数据实际 hash、成员列表、500 题验证规模及集合互斥性均已核验。
- 去重结论仅限本次训练/验证划分和当前规则；train/test 去重未执行并明确记录 `not_performed_test_sealed`，不能把测试集封存期间的检查记作已通过。
- 新建 [src/rewards/verifier.py](src/rewards/verifier.py) 和 [configs/verifier.yaml](configs/verifier.yaml)：配置读取、结果结构、失败分类、奖励记账与流程拼接已实现；绝对容差固定为 0.000001，不使用相对误差或隐式单位/百分比换算。
- 用户实现区仅为 `extract_boxed_answer`、`extract_reference_answer`、`normalize_answer`、`answers_equal`，均具备类型与简短契约说明，当前抛出 `NotImplementedError`，不会把未实现逻辑默认为奖励 0。
- [tests/test_verifier.py](tests/test_verifier.py) 提供各函数合同测试、端到端测试和流程记账测试；[60 条合成用例](tests/fixtures/verifier_cases.json) 均标明不是实际模型输出，`manually_checked` 全部为 false，当前人工核对数为 0，不声称达到至少 20 条人工核对要求。
- 未实现接口仅在测试中明确跳过，错误返回值与其他异常仍会失败；用户填好逻辑后自动执行相应用例，人工核对要求单独保留为待完成项，不使用伪通过或兜底奖励。
- 新建 [tests/test_prepare_gsm8k.py](tests/test_prepare_gsm8k.py)，覆盖确定性、互斥性、精确/近重复、train-only 下载、新建空目录、冻结数据防覆盖、字节/hash 复现和全量/smoke 共用流程；补充 Unicode 分隔符的 JSONL 物理行读取与原文保留检查。
- 集中验证：149 项用例中 66 passed、83 skipped（82 项等待核心函数实现、1 项等待至少 20 条人工核对）；Ruff 检查/格式、数据入口帮助、锁文件、依赖兼容性及 `git diff --check` 通过。跳过项不是验证器已验收的证据。
- 状态：数据准备、基础设施与接口已完成并验证；验证器核心逻辑、人工核对、Initial 验证集评测仍待完成。本轮未启动 GPU、训练或访问最终测试集，也未创建一次性测试脚本。

### 2026-10-24：纯推理入口与 GPU 集成检查分离

- 按用户确认的组合方式调整组织：共享正式实现，单纯缩小规模仍用参数，多阶段诊断独立为可复用集成测试；同步 [AGENTS.md](AGENTS.md) 与长期协作偏好。
- [scripts/run_model.py](scripts/run_model.py) 现在只负责正常 `--prompt` 推理和报告，不再接收 `--smoke`，不包含自构造题、训练模式或反传分支；[正式 HF 后端](src/rollout/hf_backend.py) 未改动。
- 新建 [tests/integration/test_gpu_model.py](tests/integration/test_gpu_model.py)，独立编排加载、一次生成、内建 loss 反传和有限/非零梯度断言，加载与生成仍调用正式后端；报告构造与保存也复用正常入口的公共函数，没有复制模型功能。
- 新建 [tests/conftest.py](tests/conftest.py)，注册 `gpu` marker 的显式 `--run-gpu` 开关及本机模型、报告目录、生成上限选项；普通 pytest 默认跳过真实 GPU 检查，显式启用但环境不满足时实际失败，不自动回退 CPU 或伪通过。
- 共用的加载器替身仅在普通回归显式请求时注入，真实 GPU 集成测试不会请求它们；新增测试包初始化以明确导入和职责边界。
- 原反传与失败成本检查移至 [tests/test_model_pipeline.py](tests/test_model_pipeline.py)，保留真实小型 Qwen CPU autograd、权重不变、非有限/缺失/全零梯度和失败记录覆盖，并增加 GPU 选择开关回归。
- [scripts/run_smoke.sh](scripts/run_smoke.sh) 仅调用上述 pytest 集成测试并显式开启 GPU；新运行报告默认写入 `outputs/integration/`，原有模型报告不改动。
- [data/prepare_gsm8k.py](data/prepare_gsm8k.py) 的 `--smoke` 保留，因为它只缩小数据规模、共用相同处理流程；未修改准备好的数据、manifest、验证器核心函数或人工核对标记。
- 集中验证：152 项用例中 68 passed、84 skipped（原验证器待实现/人工核对 83 项，另有默认未启用的 GPU 集成 1 项）；Ruff 检查/格式、推理入口帮助、Bash 语法、离线锁文件及 `git diff --check` 通过。
- 通过 `bash scripts/run_smoke.sh --collect-only` 实际确认薄入口只收集目标 GPU 测试；本轮没有执行真实 GPU 模型加载、生成或反传，历史 E0.2/E0.3 已验收记录保留，不因结构调整要求重复运行。
- 当前主线不变：继续由用户实现验证器四个核心函数并完成至少 20 条人工核对；以后变更环境或需要复测时再使用持久的 GPU 集成入口，不将此整理变成新的阻塞步骤。

### 2026-10-24：按明确授权完成验证器四个核心函数

- 用户明确要求助手直接实现此前留下的四个空函数并进入下一阶段；本次委托覆盖验证器，不代表其余训练算法自动改为助手代写。
- [src/rewards/verifier.py](src/rewards/verifier.py) 已实现最后 boxed 的转义/嵌套括号解析、最后 #### 参考答案提取、严格数值语法到 Fraction 的规范化，以及固定绝对容差比较；不使用 eval 或相对误差。
- 支持当前约定的整数、小数、科学计数、普通/LaTex 分数、货币及白名单单位装饰，百分号不自动缩放；歧义列表、非有限值、零分母、任意表达式及超大数字/指数会拒绝解析。仍不是 MATH 通用符号验证器。
- [tests/test_verifier.py](tests/test_verifier.py) 移除“未实现则跳过”的包装，核心实现若回归为 NotImplementedError 将真正失败；补充转义、损坏末尾 boxed、数值装饰、表达式与资源边界用例。
- 实际验证器回归为 121 passed、1 skipped；唯一剩余跳过项是至少 20 条真人核对要求，现有 manually_checked 标记未修改，不能称已完成人工验收。
- 仅用 CPU 实际核对固定验证集：文件 hash 正确，500 条官方参考解均可提取并规范化；没有生成模型回答或报告基线准确率。
- 将报告构造与保存移至正式共享模块 [src/monitor/reporting.py](src/monitor/reporting.py)，正常推理和集成检查复用，为验证集评测共用运行信息与报告格式；未更改模型加载/生成后端。
- 下一阶段：正在搭建固定 validation 的贪心评测入口及 CPU 测试；正式全量评测保留至少 20 条人工核对门槛，少量样本只作带 provisional 标记的工程联通验证，不读取最终 test 或启动正式训练。

### 2026-10-24：验证集评测入口完成，真实五题工程联通验证

- 新建 [src/eval/gsm8k.py](src/eval/gsm8k.py)、[scripts/evaluate.py](scripts/evaluate.py)、[configs/eval_gsm8k.yaml](configs/eval_gsm8k.yaml) 与 [tests/test_evaluation.py](tests/test_evaluation.py)，仅支持固定 GSM8K validation 贪心评测，不实现 Pass@k、正式训练或最终测试入口。
- 在加载 GPU 前核验 full 数据 manifest、训练来源 commit、validation.jsonl 的 SHA-256、成员/规模/唯一性及与 train 元数据互斥；按物理行读取 JSONL，代码不读取 train/test 正文。
- 正式全量评测必须至少 20 条 manually_checked=true，门槛未达时在加载模型前拒绝；`--limit` 小于验证总数只作 provisional 子集联通，明确记录审核数量，不当作正式基线。真实人工核对仍为 0，未改动任何标记。
- 评测复用正式加载/生成后端与同一个验证器，模型仅加载一次，逐题记录回答、参考答案、验证结果及全部已返回生成的 token/耗时；失败也保留已完成成本，失败生成中的未知成本声明未知，不伪造为零或忽略被丢弃回答。
- 每次运行独立目录，汇总 outcome、正确率、平均生成长度、完整已知成本及模型/数据/配置/实现指纹；报告代码位于共用的 [src/monitor/reporting.py](src/monitor/reporting.py)。
- 实际执行 `uv run --locked --offline python -I scripts/evaluate.py --limit 5`：完成验证集前 5 题，GPU/bf16，4 correct、1 incorrect，format_failure/parse_failure/truncated 均为 0；这是工程联通结果，不能外推为完整 GSM8K 准确率或算法收益。
- 本次真实生成总计 1,381 个 token，生成调用墙钟合计 21.359271428984357 秒，总运行 22.999940772017 秒；成本完整，模型 revision 与共同 Initial 一致，未执行优化器或训练。
- 原始 [五题汇总](outputs/evaluation/gsm8k-validation-ug0fb7iq/validation_subset-20261024T153844.001677Z.json) 和 [逐题记录](outputs/evaluation/gsm8k-validation-ug0fb7iq/samples.jsonl) 已保存并核对，`provisional=true`、`manual_review_count=0`、逐题 token/正确数与汇总一致。
- 实测后修正报告中模型参数量与评测参数字典的同名覆盖：今后用 `evaluation_parameters` 独立保存 seed/长度/提示/容差，并增加两者同时保留的回归断言；上述原始测量日志保留不重写，也未仅为元数据修正重复 GPU 测量。
- 最终集中验证：206 项用例中 204 passed、2 skipped（未启用 GPU 集成 1 项、人工核对未达标 1 项），含评测入口的 27 项 CPU 用例；Ruff 检查/格式、CLI 帮助、锁文件与 `git diff --check` 通过。
- 状态：代码与真实小规模联通已完成；20 条真人核对、500 题正式验证基线仍待完成。最终 test/MATH-500 未访问，未启动 E1 训练，不能把此临时 4/5 结果写成正式基线。

### 2026-10-25：Initial 完整贪心验证基线验收

- 用户报告运行完成，实际读取 [validation-20261025T023031.448066Z.json](outputs/evaluation/gsm8k-validation-ptfesh87/validation-20261025T023031.448066Z.json) 与逐题记录：`mode=validation`、`status=completed`、`provisional=false`，完成 500/500，人工核对记录为 60 条。
- 正式验证集贪心准确率为 309/500，即 61.8%；其他结果为 incorrect 167、format_failure 7（1.4%）、parse_failure 2（0.4%）、truncated 15（3.0%）。这不是最终测试集成绩，也不是训练收益。
- 实际生成 145,272 个 token，生成调用墙钟合计 2,099.7027443445986 秒，总运行 2,101.778700257011 秒（约 35.0 分钟）；全部 500 次生成成功返回，`cost_incomplete=false`，没有未知生成成本。
- 模型为同一个 Qwen2.5-0.5B-Instruct Initial，revision `7ae557604adf67be50417f59c2c2f167def9a775`，验证数据版本/成员 hash 与冻结划分一致；seed42、512 新增 token 上限、固定 boxed 提示及绝对容差 0.000001，bf16/CUDA。
- 逐题 JSONL 数量、正确数、各 outcome 和 token 总数已与汇总相互核对；抽查 2 个解析失败样本分别为多答案描述和含变量表达式，7 个格式失败没有最终 boxed，未为提高数字而改变现有奖励规则。
- 实际运行 `uv run --locked --offline pytest tests/test_verifier.py` 为 122 passed，人工核对门槛不再跳过；未修改用户填写的核对标记。
- 状态：数据准备、验证器及完整 Initial 贪心验证基线已验收；随机采样、Pass@k、难度分组尚未实现，不把这部分 E0 诊断误记为通过，也不据贪心准确率推断 RL 组内方差。
- 下一里程碑建议：优先建立无离线生成依赖的 SFT 对照组，加载同一 Initial、使用已冻结训练题及官方参考解；统一最终 boxed 格式以避免混淆格式失败与训练效果，验证协议保持一致。采样诊断可在后续 RSFT 共享生成池阶段衔接。
- 本轮仅验收已有运行结果、更新进度并提出下一部分建议，没有创建训练代码、启动训练、访问最终测试集或修改已保存报告。

### 2026-10-26：阶段记录体系与私有 Forge 项目完成接入

- 用户要求详细、直观地记录各阶段结果，并指定 Forge 为统一查看入口；采用“不可变本地 JSON/JSONL＋版本化阶段登记/观察＋Forge 可视化”的组合，不另建重复维护的独立前端，也不强制部署额外 MLflow/TensorBoard 服务。
- 新建 [src/monitor/experiments.py](src/monitor/experiments.py)，从原始逐题记录复算 outcome、正确率、长度分位数、成本分布及单次 Wilson 区间，核验原汇总一致；比较仅在完整验证集、题目成员、提示/生成预算及奖励协议匹配时输出配对提升/退步，Initial 无前序提升记为 N/A。
- 阶段事实登记在 [reports/runs/import-111e5770ff7fb0b7.yaml](reports/runs/import-111e5770ff7fb0b7.yaml)，观察、局限、待验证解释、后续验证和空的 owner_causal_conclusions 分别记录于 [阶段笔记](reports/notes/import-111e5770ff7fb0b7.yaml)；未把相关性写为因果，也未代写研究结论。
- 新建 [src/monitor/forge.py](src/monitor/forge.py) 与 [configs/forge.yaml](configs/forge.yaml)，使用锁定的 wandb 0.31.0 SDK；API base 为 `https://api.forge.coreweave.com`，与浏览器 UI 地址区分。配置仅保存项目和公开连接信息，不保存密钥。
- 使用本机已有的有效 SDK 登录完成认证，账号 `solost475`，默认实体 `solost475-harbin-institute-of-technology`；用户明确允许 SDK 本机持久登录。聊天明文密钥未复制到仓库或新增凭据文件，标准凭据文件权限实际为 0600，项目文件明文 Forge 密钥扫描未发现泄漏；建议用户自行轮换聊天中贴过的密钥。
- 已建立并服务端确认项目为 PRIVATE：[rl-posttraining-lab](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/workspace)。上传前每次校验目标项目私有，固定允许的 Forge API 域名，避免误发到其他主机；代码和笔记上传前也拒绝可识别凭据。
- 命名采用 `阶段-算法-任务-数据范围-ts训练种子-es评测种子-可选类型`，只保留适用种子；group 为阶段，job_type 区分 train/eval，详细设置放 config/tag，唯一 ID 与可读名称分离。训练步数必须是真实 optimizer step，评测进度按已评题数计。
- 通过 [scripts/sync_forge.py](scripts/sync_forge.py) 将已有完整 Initial 基线真实补录，名称 `E0.4-Initial-eval-gsm8k-val500-es42-import`、ID `import-111e5770ff7fb0b7`；未重新运行模型、评测或训练。
- 实际 [Forge 基线运行](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/import-111e5770ff7fb0b7) 已 finished，服务端读回确认 accuracy=0.618、correct=309、tokens=145272、原执行耗时 2101.778700257011 秒、import_complete=true；逐题表 500 行、重建评测历史 500 点，accuracy/correct_rate 每点一致。
- 历史补录明确标记 historical_import 并关闭当前上传进程的系统/机器遥测，不把上传时间和硬件状态伪装为原运行；原始逐题记录、清除本机绝对目录的汇总、详细统计、结果分类图及长度直方图已作为原生表格/产物上传。
- 首条详细记录包括 61.8% 准确率、描述性 95% Wilson 区间约 57.47%–65.95%、正确/数值错误回答平均长度约 266.2/312.1 token、15 个截断回答合计 7680 token（约 5.29% token 成本）及真实失败样本证据；全部解释保留为待验证假设，不宣称增加长度或某种算法一定改善。
- [scripts/make_report.py](scripts/make_report.py) 已生成 `outputs/reports/experiments.json` 与 `experiments.csv`，支持后续同协议比较与显式选择 Initial 参照；规模/协议不符不自动算提升。版本化登记只保存小型元数据和笔记，数据正文、SDK 日志和生成报告继续被 Git 忽略。
- 后续 [scripts/evaluate.py](scripts/evaluate.py) 已按 [eval 配置](configs/eval_gsm8k.yaml) 默认接入实时 Forge：模型加载前确认登录/私有项目，逐题上报进度和成本，结束上传结果并登记本地阶段；跟踪初始化失败会在模型加载前报错，原始本地记录优先保留，跟踪开销/时间口径有单独说明。
- 已有 live 记录不会再作为独立历史实验重复导入；重复补录当前来源实际返回 already_imported=true，不创建新 run。阶段笔记仅在显式 `--update-notes` 时更新，已实际同步观察与调研来源，未重记历史曲线或改动测量值。
- 提供通用 ForgeRun.log_metrics/close 给未来训练器复用，测试验证 train/optimizer_step 真实步数轴；目前 SFT 训练器尚未实现，因此没有上传或伪造任何训练 loss/奖励/梯度曲线，也未自动上传原 Initial 的大模型权重。
- 最终集中验证：229 项用例中 228 passed、1 skipped（默认未启用的真实 GPU 集成）；Ruff、格式、锁文件、依赖兼容及 git diff 检查通过。回读确认私有项目、500 行表、关键测量和含官方来源的阶段笔记均已保存；无新 GPU 实验或最终测试集访问。
- 当前阶段可在 Forge 直接查看，不需要用户再复制数据或重跑基线；下一实际研究里程碑仍为 SFT 训练闭环，核心训练损失/掩码及科学结论维持原计划分工，另有明确委托时再调整。

### 2026-10-26：SFT 训练基础设施与 CPU 数据预检完成，训练核心保留给用户

- 用户确认开始搭建上一条建议的 SFT 基础设施；本轮没有扩大核心算法委托范围，仍将回答 mask/labels 与 causal SFT loss 留给用户，未启动真实 GPU 训练或访问最终 test。
- 新建 [src/algos/sft_data.py](src/algos/sft_data.py)：复用冻结验证协议检查 GSM8K main/train 来源、哈希、成员及 train/validation 互斥；只返回训练题。保留官方推理正文，将最后的 `####` 数值行改成 boxed，使用与评测相同的 prompt 和模型 chat template；JSONL 按物理行读取。
- 按真实 token 前缀确定回答边界，保留 assistant 结尾 token；超长样本整条排除而非截断答案，并逐条保存纳入/排除原因和 token 数。训练使用右 padding，attention mask 按实际长度生成，不把真实 EOS 当成 padding。
- 新建 [src/algos/sft.py](src/algos/sft.py)：仅定义 `build_response_labels(input_ids, attention_mask, prompt_lengths)` 和 `compute_sft_loss(logits, labels)` 的形状/对齐/归约契约，函数体明确抛出 NotImplementedError；`require_sft_core` 在模型、分词器及 Forge 初始化前执行 CPU 接口预检，禁止用框架全 token loss 绕过用户实现。
- 新建 [src/algos/sft_training.py](src/algos/sft_training.py)、[configs/sft_gsm8k_seed42.yaml](configs/sft_gsm8k_seed42.yaml)、[scripts/train_sft.py](scripts/train_sft.py)。正式配置为 seed42、lr=1e-5、1 epoch、microbatch=1、累积=8、max sequence=1024，配置与命令行有效参数均留档；小集通过 `--limit/--epochs/--max-steps` 复用同一实现并标记 provisional，没有单独 smoke 训练分支。
- 训练循环含固定种子的 shuffle、AdamW、warmup/linear scheduler、梯度裁剪、可选非重入 gradient checkpointing；使用 FP32 主权重配合 bf16 autocast，避免小步更新被 bf16 参数舍入吞掉，训练时关闭 KV cache。窗口按有效回答目标 token 数加权累积，包含尾部不足一个完整窗口的更新；仅在优化器操作同步成功后计入已完成步数。
- 每次使用独立目录，逐步写入并 flush `metrics.jsonl`，保存前向输入/监督 token、样本曝光、实际优化步、loss、学习率、梯度范数、吞吐、计算计时及 CUDA 峰值；失败运行保留已返回前向的成本，未提交的累积窗口不计成 optimizer step，未知/不完整成本有标记，不伪造零成本。
- checkpoint 保存 safetensors、tokenizer 及带文件 SHA-256 的 `checkpoint.json`，清单最后写入，拒绝覆盖已有目录，不写回 Initial。本阶段保存的是推理 checkpoint，明确 `resume_supported=false`，尚未实现优化器状态断点续训。
- [src/monitor/forge.py](src/monitor/forge.py) 增加训练专用产物归档与 memory 真实步数轴，训练复用既有私有项目校验及 `log_metrics`；默认只上传 checkpoint 清单/指纹，完整权重需显式开启。最终云同步失败不删除已成功的本地结果；同步、关闭异常不遮住原始训练异常。当前训练接入只经过 mock 测试，没有在线创建伪造训练 run。
- [src/rollout/hf_backend.py](src/rollout/hf_backend.py) 抽出可在 CPU 调用的 `read_initial_manifest`，训练与加载共用本地 Initial 身份/commit/目录检查，正常推理和既有 smoke 仍保持原入口行为。
- 新增 [tests/test_sft.py](tests/test_sft.py) 的 7 项手算核心契约，覆盖 prompt/padding/EOS、首次回答目标、单次 shift、按 token 归约、空监督目标与梯度；只把 NotImplementedError 标为预期失败，其他缺陷仍正常失败。核心完成后会显示 XPASS，届时可移除占位 xfail 标记。
- 新增 [tests/test_sft_data.py](tests/test_sft_data.py)、[tests/test_sft_training.py](tests/test_sft_training.py)，补充 conftest 及 Forge 回归。CPU 随机微型 Qwen 配合明确标注的平方目标替身，仅验证优化器/参数更新/保存/日志接线，不将该目标冒充正式 SFT loss；另有不等长 token 加权、部分失败成本、checkpoint/云同步失败及梯度检查点覆盖。
- 新增 [tests/integration/test_gpu_sft.py](tests/integration/test_gpu_sft.py)，通过 `gpu` 标记和 `--run-gpu` 显式启用。该测试复用正式训练器做两次优化，检查保存后的权重确有变化且原 Initial 不变；它不等于约 16 题过拟合或方法收益验收，本轮未执行。
- 实际 CLI 验证：`uv run --locked --offline python -I scripts/train_sft.py --help` 与完整 `--dry-run` 成功。发现并修复当前 Transformers 默认返回 BatchEncoding 的兼容问题，两处 chat tokenization 均显式设置 `return_dict=False`；没有依赖过时的 mock 默认行为。
- 最新完整数据预检产物：[preparation.json](outputs/sft/sft-prepare-sm02jyxt/preparation.json) 与同目录 `examples.jsonl`。6,973 题全部保留、排除 0，最长完整序列 583 token；单轮输入 1,595,151 token、回答 878,996 token，仅为数据准备计数，**不是已经消耗的训练成本**；真实模型 optimizer steps=0，生成 token=0，未认证/上传新 run。
- 集中回归：`uv run --locked --offline pytest -q` 为 **290 passed、2 skipped、7 xfailed**；2 项 skip 是显式启用的真实 GPU 测试，7 项 xfail 是尚待用户实现的 SFT 核心契约。Ruff、格式、锁文件和依赖兼容检查通过；未修改原计划、人工核对标记、Initial 原权重或历史评测结果。
- 状态：本次“基础设施＋留空核心接口”小里程碑完成；完整 SFT 训练闭环尚未验收。当前评测入口仍面向 Initial，训练 checkpoint 的正式评测来源接入留待训练核心/小集验证通过后完成，不用改写原 Initial manifest 冒充新模型评测。

### 2026-10-26：按用户追加委托实现 SFT 回答 mask 与 loss

- 用户要求助手完成需要手写的 SFT 部分，并指出实现位置供其阅读；本轮仅完成两个核心及验证，没有启动真实 GPU 训练、扩大到其他算法或代写科学结论。
- 实现 [build_response_labels](src/algos/sft.py#L9)：根据每行 prompt token 数与 attention mask 广播构造回答区间，复制输入后将 prompt/padding 置为 -100；不提前 shift，不按 token ID 删去与 padding 同 ID 的真实 EOS。检查形状、整数位置、设备、二值 mask、右 padding 和非空可预测回答，异常输入明确报错。
- 实现 [compute_sft_loss](src/algos/sft.py#L52)：将 logits 的位置 t 与 labels 的 t+1 对齐且仅 shift 一次，在 FP32 中对非 -100 回答目标计算 token-mean cross entropy，保留 autograd。空有效目标或越界 token 明确报错，不静默产生 NaN；与训练器按整个累积窗口监督 token 数加权的口径一致。
- [tests/test_sft.py](tests/test_sft.py) 移除占位 xfail，扩充为 29 项正常回归：手算概率、prompt/pad/EOS、首次回答、单次 shift、token 而非序列均值、无目标、异常边界/类型/设备、FP16/BF16 输入的 FP32 归约与梯度、非连续张量及启动预检。
- [tests/test_sft_training.py](tests/test_sft_training.py) 复用 CPU 微型 Qwen fixture，新增不替换 mask/loss 的真实核心检查：与锁定 Transformers 的内建 loss 及所有参数梯度对齐；用正式训练循环在人工数据上完成 3 个 CPU 优化步，确认参数更新、计数和 safetensors 保存。该随机微型模型不是共同 Initial，不是实际 GSM8K 后训练或过拟合验收。
- 验证：核心与训练相关测试 72 passed；完整 `uv run --locked --offline pytest -q` 为 **321 passed、2 skipped**，已无 xfail。2 项 skip 仍为必须显式启用的 GPU 集成测试；Ruff、格式和 git diff 检查通过。
- 状态：两个 SFT 核心实现与 CPU 数值验收完成。原 Initial、历史评测与测试集保持不动，没有新增真实训练 run 或宣称准确率提升；GPU 两步接线、约 16 题过拟合、训练 checkpoint 同协议评测及正式 seed42 实验仍待执行。

### 2026-11-16：核对 SFT 训练数据来源与质量边界

- 用户在继续 SFT 前询问高质量监督数据如何获得；本轮先核对现有官方数据与目标构造，没有下载增强数据、调用教师模型或启动 GPU 训练。
- 当前 SFT 对照的数据并非 Initial 生成答案，而是已冻结的 `openai/gsm8k` main 原始训练文件（revision `740312add88f781978c0658806c59bc2815b9866`）自带的人工参考解；7,473 题中固定留出 500 题验证，6,973 题训练，最终 test 不访问。
- 查阅 [GSM8K 原论文](https://arxiv.org/abs/2110.14168) 和 [固定 revision 的数据卡](https://huggingface.co/datasets/openai/gsm8k/raw/740312add88f781978c0658806c59bc2815b9866/README.md)。数据卡说明题目/解答由承包标注人员编写，并有其他人员重做、纠错或移除争议样本的流程；这是数据来源的质量依据，不等于本项目已独立逐题复核所有推理。
- 使用正式 `load_training_split`、`format_reference`、`verify_response` 对全部训练题做 CPU 一致性核对：6,973 个格式化目标均可按当前协议解析，最终数值与来源参考字段一致。**目标与参考来自同一个标注，所以此结果只证明转换/格式/标签一致性，不是 6,973 道题推理已被独立证明正确。**
- 查看真实训练样本 `gsm8k-train-00000`：训练输入使用固定题目提示，目标保留官方 `48/2=24`、`48+24=72` 推理及计算器标记，只将最后 `#### 72` 换成 boxed。当前不擅自改写推理、删除计算标记或根据 Initial 的表现筛掉难题，避免悄悄改变 SFT 对照定义。
- 已有来源/成员/哈希、去重、格式和长度检查；尚未做全量独立数学正确性复核，也未构造教师增强/人工精校数据集。若以后使用 MetaMathQA 或教师生成解，应单独登记增强 SFT，保留额外生成/过滤成本及来源；仅限制为原 GSM8K train 仍不够，必须排除本项目 500 道留出验证题及其可追溯改写，不能混入当前对照。
- 状态：确认目前已有可追溯的“官方人工参考解 SFT 对照”数据，不需要为了该对照先额外合成新数据；不能宣称这是本项目全量人工精校的增强集。未改动数据、模型或代码，未重跑完整测试，未新增 Forge 训练 run；后续仍是显式 GPU 接线与小集训练验收。

### 2026-11-16：开始真实 GPU SFT，先执行接线与小集检查

- 用户明确要求启动 SFT；按原配置先做两步真实 GPU 接线及约 16 题小集检查，再执行 6,973 题/seed42/1 epoch 正式训练，不覆盖 Initial、不访问最终 test、不预设准确率提升。
- 启动前实查：RTX 5070 Ti 总显存 16,303 MiB，已有约 3,723 MiB 占用、GPU 利用率约 6%；WSL nvidia-smi 未列出可归属的进程，未终止任何任务。项目磁盘剩余约 845 GiB。
- 默认 CPU 回归再次通过：321 passed、2 skipped；使用现有 SDK 登录并确认配置的 Forge 项目 PRIVATE，未复制或输出密钥。
- 显式运行 `uv run --locked --offline python -I -m pytest tests/integration/test_gpu_sft.py --run-gpu -q -s`：**1 passed in 7.06s**。真实执行两次优化，保存 safetensors 后的 embedding 切片与 Initial 有差异，重新读取 Initial 切片保持不变，梯度范数非零、CUDA 峰值已记录；这不是全量权重逐字节审计或小集过拟合验收。
- 该 GPU 接线原始报告：[training.json](outputs/integration/sft/sft-train-0rncdqow/training.json)，同目录保留逐步指标及独立 checkpoint；此集成测试按设计不上传 Forge。
- 已启动正式 CLI 小集检查：`uv run --locked --offline python -I scripts/train_sft.py --limit 16 --epochs 50 --max-steps 100`。复用正式训练实现，按 provisional 标记并启用 Forge；当前进度为运行中，结果、曲线与训练报告须待退出后验收，不能提前记为成功。
- 下一动作：读取小集退出状态与全部实测指标；若数值稳定且 loss 实际显著下降，再启动未缩小规模的正式 SFT 配置。若失败或没有学习，先修复/诊断并保留已花费成本，不跳过失败直接跑全量。

### 2026-11-16：16 题 SFT 拟合检查完成，转入正式训练

- 用户询问训练是否结束；实际读取后台退出日志，任务 exit code=0。完成的是 provisional 的 16 题小集 run `2g933raq`，不是全量 SFT；不得把该运行记为 6,973 题正式训练结果。
- 原始记录：[training.json](outputs/sft/sft-train-uikxryw3/training.json)、同目录 `metrics.jsonl` 和 `tracking.json`。100 个 step 连续为 1–100，所有记录数值有限；16 题重复 50 epoch，共 800 次样本前向、190,100 输入 token、105,700 监督 token，无不完整成本标记。
- 首步训练 loss=0.7185151874481126、末步=0.000022607294261935205；前 10 步均值约 0.3821708786、后 10 步约 0.00002191679。该结果说明在这批训练样本上能拟合参考目标，不是验证准确率或泛化提升的证据。
- 总 elapsed=106.561653765 秒、已完成计算窗口=99.186569591 秒；峰值 allocated=9,984,872,448 bytes、reserved=11,534,336,000 bytes。使用仍有已有占用的 GPU，未终止其他任务。
- 独立 checkpoint 位于 `outputs/sft/sft-train-uikxryw3/checkpoints/step-000100`，已逐文件复算清单中的 SHA-256；`tracking.json` 显示 synced，SDK 日志确认上传结束。[Forge 小集运行](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/2g933raq) 保留真实训练曲线。
- 对照 `outputs/sft/initial-integrity-before-20261116T070709.652147Z.json`，Initial 根目录 7 个模型/tokenizer 文件哈希全部一致；该快照在小集运行期间生成，不将其夸大为训练前官方文件的独立来源认证。
- 已满足进入正式训练的工程前置：后续执行原正式 YAML，不加 limit/max-steps/epochs 覆盖，重新从原始 Initial 加载；预计 6,973 个样本/1 epoch、microbatch=1、累积=8，共 872 个 optimizer step。此处是执行计划，启动/完成和云同步仍须由实际产物核实，不能提前记为完成。

### 2026-11-16：正式 seed42 SFT 已启动

- 在 16 题小集检查验收通过后，已实际启动 `uv run --locked --offline python -I scripts/train_sft.py`，未使用任何缩小规模或 epoch 覆盖参数。
- 正式运行 [Forge bbr8h2uf](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/bbr8h2uf) 已创建，名称按正式配置为 `E1-SFT-train-gsm8k-train6973-ts42`。该运行与小集 `2g933raq` 分离，不把小集权重或其结果当成正式起点。
- 当前状态为运行中；计划 6,973 样本、1 epoch、872 optimizer step，真实完成数量、成本、checkpoint 及最终云同步尚须等待退出后核验，当前无新验证准确率。

### 2026-11-16：训练监控指标调研，未改动当前运行

- 用户要求联网调研训练时应监控哪些参数。搜索工具接口返回 Unsupported parameter，转为直接读取 Hugging Face TRL/Transformers 与 PyTorch 官方文档；W&B 系统指标链接重定向后为访问门页，未将该页面当成已核验的系统采样说明，也未尝试绕过访问限制。
- 官方依据：[TRL SFTTrainer logged metrics](https://huggingface.co/docs/trl/sft_trainer)、[Transformers Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)、[PyTorch 2.14 clip_grad_norm_](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.clip_grad_norm_.html)、[PyTorch 2.14 CUDA notes](https://docs.pytorch.org/docs/2.14/notes/cuda.html)。参考较新的 TRL 文档仅用于指标设计，不代表本仓库安装或改用了 SFTTrainer。
- 监控分四类：学习质量（回答 token 的 train/eval loss、最终生成数学准确率与格式/截断分项）、数值稳定（学习率、裁剪前梯度范数、非有限值、裁剪频率）、进度与开销（真实 optimizer step/epoch、输入/监督 token、吞吐、端到端与计算/评测时间分开）、资源（当前与峰值 allocated/reserved、GPU 利用率、CPU/RAM/磁盘及 checkpoint/sync 状态）。配置与指标分开，模型/数据版本、seed、有效 batch、精度、优化器、scheduler 等需完整登记。
- 已有自写训练日志：train/loss、learning_rate、裁剪前 gradient_norm、optimizer_step/epoch、输入/监督 token 与计算秒数、两类 tokens/s、累计峰值 allocated/reserved；非有限 loss 和 gradient 已有硬错误检查。Forge SDK 已启用 live 系统统计，但 WSL 的具体硬件字段本轮未线上逐一验证，不能宣称都能采到。
- 当前缺口：定期 eval loss、有效回答 token accuracy、固定验证样本生成、训练后新 checkpoint 的同协议任务评测、裁剪占比、当前显存及端到端 step/data/IO 时间。token accuracy 是 teacher-forced 的逐 token 匹配，不能写成整题数学正确率；entropy 对 SFT 可选，只作诊断，下降不必然表示坏的模式坍塌。
- PyTorch clip_grad_norm_ 返回的是裁剪前总范数，因此 max_grad_norm=1.0 时日志 norm>1 不表示裁剪失效；长期高裁剪比例应结合自身历史与 loss/学习率诊断，不设通用的“超过某个数就爆炸”规则。reserved 含缓存，nvidia-smi 也包含其他进程及额外占用，不能把它等同于当前模型 tensor allocated。
- 后续建议频率（不是已实施配置）：轻量优化指标每步或每 5–10 步；资源采样按平台支持约每 10–30 秒；固定验证子集 teacher-forced loss 每 100–200 optimizer step；最终完整 500 题贪心评测及固定案例低频运行，并记录额外生成成本。频率按实际开销调整，不在每几十步重复完整 500 题生成。
- 本轮正式训练配置仅最终保存 checkpoint，不能在训练后伪造中间验证曲线；优先保持当前实验不变，完成后评估最终模型，下轮再实现周期验证。训练曲线按真实 optimizer step，跨方法效率比较另看完整时间/token 成本；SFT 不强行加本来不存在的 PPO clip ratio 或 RL reward。
- 状态：调研与当前实现对照已完成，只更新进度记录，未修改运行中的训练代码/超参、未重启模型、未新增未经验证的告警阈值或科学结论。

### 2026-11-16：正式 SFT 完成并验收，尚未进行新模型验证

- 自动后台通知报告正式训练进程 exit code=0；本轮仅完成原 SFT 任务的结果验收与记录，没有将通知视为用户对新增监控或下一轮实验的批准，也未额外启动 GPU 生成评测。
- 原始不可变记录：[training.json](outputs/sft/sft-train-_a3n3xhz/training.json)、同目录 `preparation.json`、`metrics.jsonl`、`tracking.json`。正式 run 非 provisional：seed42、6,973 题全部纳入、排除 0、1 epoch、872 个连续 optimizer step，共 6,973 次样本前向。
- 输入 token=1,595,151，监督 token=878,996，与完整数据预检每 epoch 计数一致；全部逐步记录有限，cost_incomplete=false。872 个 step 已与本地指标和 Forge 服务端 summary 相互核对。
- 训练路径按监督 token 加权平均 loss=0.4221529656；首/末步 loss=0.6868071856/0.4561493081；前/后 50 步算术均值约 0.4983802/0.3860339。这些值来自随训练更新的参数和不同 batch，不是最终冻结模型的独立训练/验证 loss，不能从中计算解题准确率或提升。
- 本地执行 elapsed=838.286607844 秒（约 13 分 58 秒，最终云同步另计），完成计算窗口=826.009259311 秒；峰值 allocated=9,986,985,984 bytes、reserved=11,733,565,440 bytes。训练输入与监督 token 是两个统计口径，不能相加当作总训练 token。
- 补充已存在测量的裁剪统计：872/872 步的裁剪前梯度范数超过 max_grad_norm=1.0，即裁剪比例 100%；没有 NaN/Inf。此事实已写入笔记，不直接归因为训练失败或泛化受损，是否需要梯度设置消融须结合后续任务评测。
- 最终 checkpoint：[step-000872](outputs/sft/sft-train-_a3n3xhz/checkpoints/step-000872/)。6 个保存文件逐个 SHA-256 与清单一致；在 CPU 独立重新加载 tokenizer 与 494,032,768 参数模型，人工 token 输入前向 logits 形状 [1,2,151936] 且全部有限；没有生成回答，generated tokens=0。其 embedding 采样切片与 Initial 不同，证明并非仅复制初始权重。
- 对照此前 Initial 快照，7 个模型/tokenizer 文件哈希仍全部一致。未覆盖 Initial、未访问最终 test，也未继承小集 checkpoint 作为正式起点。
- [Forge 正式 run bbr8h2uf](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/bbr8h2uf) 服务端读回 state=finished、execution_status=completed、steps=872、输入/监督 token 与本地一致，原始产物同步成功。
- 新增来源可复算的 [analysis.json](outputs/sft/sft-train-_a3n3xhz/analysis.json) 与版本化 [阶段笔记](reports/notes/bbr8h2uf.yaml)，保留目标/事实/待验证假设/局限/下一步及空的 owner_causal_conclusions；原始训练 JSON/JSONL 未改写。已更新同一个 Forge run 的 notes 和派生 analysis summary，没有重记历史、伪造周期验证曲线或重跑训练。
- 状态：正式 SFT 训练及保存/同步验收完成；尚无固定 500 题的新模型生成结果。默认评测入口仍指向 Initial，下一步必须增加经过 checkpoint 身份/哈希校验的模型来源，不能改写原 Initial manifest 冒充同一起点或误把重测 Initial 当成 SFT 评测。

### 2026-11-16：SFT 监控闭环实现并通过真实 GPU 验收，准备独立重跑

- 用户明确要求接入验证 loss 与实际生成准确率，并允许为缺失的周期监控重跑实验；先完成 SFT 重要指标，GRPO 仅调研并保留后续接入清单，不擅自实现 GRPO 核心或填造 RL 指标。
- 直接查阅 TRL SFT/GRPO、Transformers Trainer 与 PyTorch CUDA 官方文档，版本化口径见 [monitoring-methods.yaml](reports/notes/monitoring-methods.yaml)。普通 SFT 不记录不存在的 PPO ratio clip/MoE aux loss；token accuracy 与整题准确率、梯度裁剪与策略裁剪、teacher-forced 熵与自由生成多样性均分开命名。
- 新增 [monitor/sft_metrics.py](src/monitor/sft_metrics.py)：仅有效回答目标的 token accuracy、PPL、分块/确定性位置采样熵（nats）；只读验证按全体监督 token 加权归约。验证/生成保存并恢复 Python/Torch/CUDA RNG 与各模块 training 状态，不改参数或已有梯度；CPU 测试确认开启监控不改变优化轨迹。
- 新增 [monitor/sft_monitor.py](src/monitor/sft_monitor.py)：固定验证成员、周期 teacher-forced loss/PPL/token accuracy、固定样例生成、明确 provisional 与 FP32 主权重/bf16 autocast 诊断精度；记录真实样例文本、失败分类、长度和所有已返回生成/前向成本。失败保留已有输出，不把未返回调用的未知成本伪装为完整零成本。
- 训练每步增加 token accuracy、PPL、裁剪标记与累计比例、有效样本/token 数、长度/padding、非有限值计数、数据/计算/工作段/累计端到端时间与吞吐。低频增加采样熵、首个可训练参数确定性位置的相对更新量、当前与峰值 GPU 显存、进程 RSS/CPU 秒数及磁盘余量；整卡 GPU 利用率仍依赖 SDK/驱动，未保证 WSL 全字段可用。
- 验证指标与训练指标合并在同一真实 optimizer step 一次上报，防止 W&B 丢弃已提交步数的后到验证记录；step0 仅表示训练前评估，不伪造一次参数更新。验证与诊断原始记录分开写入 `validation.jsonl`、`diagnostic_samples.jsonl` 并作为训练产物上传。
- 新增 [rollout/checkpoints.py](src/rollout/checkpoints.py)：仅显式读取 completed SFT checkpoint，检查共同 Initial ancestry、训练 seed、全文件清单/哈希及路径边界；独立 checkpoint SHA-256 为模型 revision，原始 revision 作为 ancestry 保留，禁止把新权重冒充 Initial。
- [evaluate.py](scripts/evaluate.py) 增加 `--checkpoint` 与 `--validation-loss`；最终评测同时计算完整验证参考损失/token 指标和同协议真实生成准确率/失败/长度/成本，权重使用匹配 Initial 的 bf16/SDPA 贪心后端，训练 seed 与评测 seed 都记录。仍无读取最终 test 的入口。
- [train_sft.py](scripts/train_sft.py) 根据监控配置在正式训练后自动加载准确的最终 checkpoint，执行完整评测并写 `evaluation_receipt.json`，链接训练/评测 Forge run。训练已成功但评测失败时单独记失败收据，可只补评测而不重复训练；provisional 小规模训练不自动触发昂贵的完整生成。
- 正式 [配置](configs/sft_gsm8k_seed42.yaml)：训练前、每 200 optimizer step、最终做完整 500 题 teacher-forced 验证与固定 4 题生成诊断；每 20 步采样诊断；保存 200/400/600/800/最终 checkpoint；训练后自动完整 500 题生成评测。学习率、数据、seed、1 epoch 等原设定保持，周期数据不能追填到旧 run。
- 启动前 GPU 实查已有约 4,969 MiB 其他占用，未终止任何进程；显式使用 `optimizer_foreach=false` 降低 AdamW 临时峰值，作为本次重跑的实现路径变更完整登记。不能把新旧耗时/显存差异全部归因于监控开销，也不据此作算法改进结论。
- 首次新 GPU 集成发现大 embedding 诊断索引越界：float32 linspace 的末端舍入导致越界。失败记录保留在 `outputs/integration/sft/sft-train-4k5k76sk`（本地 elapsed≈8.887 秒，已返回诊断生成 281 token 等成本保留，cost_incomplete=true）；修为 int64 等距索引并增加大尺寸回归，不删除失败或将它记作成功。
- 修复后显式 GPU 集成 **1 passed in 32.85s**：同一正式训练器完成两步优化、step0/1/2 固定小集验证、生成诊断、保存新权重，随后通过显式 checkpoint 路径做 bf16 验证损失和两题生成联通。成功训练记录在 `outputs/integration/sft/sft-train-u3_wec04`：验证前向 12 次/3,171 输入 token、诊断生成 617 token、本地 elapsed≈19.343 秒、峰值 allocated=9,080,378,880 bytes、reserved=9,978,249,216 bytes。
- GPU 联通评测记录在 `outputs/integration/sft-evaluation/gsm8k-validation-100l1a0u`，2 题 generated tokens=641、generation_seconds≈10.211，参考 loss≈0.692845；这些是 provisional 工程联通，不能与 500 题基线作方法比较。
- 默认完整 CPU 回归 **353 passed、2 skipped**；Ruff、格式、锁文件和依赖兼容检查通过，GPU 检查单独显式执行。真实 500 题 CPU 分词预检最长序列 460 token，全部适配；Initial 7 文件快照哈希一致，Forge PRIVATE 登录检查通过。
- 状态：功能接入与验收完成，用户已授权的监控版正式重跑待启动；旧 `bbr8h2uf` 的原始训练 JSON/JSONL、权重与曲线全部保留，不伪造历史验证。新实验名称附加 `monitor-v1`，完成后再依据真实 500 题结果报告性能，GRPO 尚无实测。

### 2026-11-16：监控版正式重跑已启动（自动衔接最终评测）

- 实际启动 `uv run --locked --offline python -I scripts/train_sft.py`，后台任务 b9p6glul9；新 [Forge 训练 run 8otoo49m](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/8otoo49m) 已创建，名称附加 monitor-v1，与旧 bbr8h2uf 分离。
- 运行计划：同一 Initial、6,973 题、seed42、lr=1e-5、1 epoch/872步；完整验证参考 loss 与4题诊断在 step0、200、400、600、800及最后一步执行，最后自动对独立 bf16 checkpoint 完整生成评测500题。只有完成后的实际记录才能作为最终结果。
- 该任务涵盖训练和后续生成评测，训练结束并不表示整个任务已完成；若评测失败，应从已完成 checkpoint 补评测而不是重跑训练。当前没有新验证准确率，禁止提前报告提升。
- 最后代码冻结检查：353 passed/2 skipped，Ruff/45文件格式检查与 git diff 检查通过；真实 GPU 联通已单独通过。此后仅更新进度，不在运行中改写训练/评测实现或配置。

### 2026-11-16：监控闭环与完整500题评测完成，观测到SFT退步

- 后台整个训练＋评测任务 exit code=0；核对本地原始记录、自动评测收据与服务端，两次 run 均 finished。没有将系统通知当作用户对新训练/调参/GRPO的授权，本轮只完成既有任务验收、比较与记录。
- 训练：[8otoo49m](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/8otoo49m)，源目录 `outputs/sft/sft-train-ug8ot4a1`；非provisional、6,973题/1epoch/872连续优化步，输入1,595,151 token、监督878,996 token；所有数值有限，非有限事件0，872步均触发配置的梯度裁剪。
- 真实周期验证 step=[0,200,400,600,800,872]，每次完整500题。loss=[0.708779,0.440184,0.420728,0.409036,0.396760,0.395836]，同精度监控token accuracy从83.80%升到88.57%。已从Forge history逐点读回，不是事后补曲线；24条固定4题诊断样本与3626个已生成token全部保留，不能用4题正确率选择完整验证成绩。
- 周期验证共3,000题次、输入671,940 token、监督366,342 token，完成参考前向约69.458秒；诊断生成约78.997秒，监控总计约148.500秒。训练计算窗口824.294秒，本地训练过程995.877秒，最终云同步另计；当前峰值allocated=9,934,368,256 bytes、reserved=11,171,528,704 bytes，不能把与旧run的差异只归因于监控。
- 最终评测：[7ijf6lry](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/7ijf6lry)，原始目录 `outputs/sft/evaluation/gsm8k-validation-_771pn8l`；500题、seed42、原prompt、512新token上限、bf16/SDPA贪心、原verifier，加载的是step872新checkpoint，training seed=42、source_training_run_id=8otoo49m、checkpoint SHA与清单一致。
- 最终独立bf16参考loss=0.3957891259、PPL=1.4855560192、teacher-forced token accuracy=0.8858771312，500题参考前向输入111,990/监督61,057 token，用时约8.634秒；该精度与训练中FP32主权重autocast诊断分开记录。
- 真实生成正确243/500=48.6%，数值错误249、格式失败0、解析失败0、截断8。生成61,893 token，generation_seconds=974.067912882，本地评测elapsed=988.014149321（最终云同步另计）。平均回答123.786 token，Initial为290.544；只记共变，不将变短直接归因为退步原因。
- 使用正式 `comparable_evaluations` 检查完整成员、prompt/reference、解码参数与奖励身份，结果comparable=true；Initial309/500=61.8%，本次下降13.2个百分点。51题从错变对、117题从对变错、332题奖励不变；这是单次配对描述，不是因果结论或跨seed统计。
- 五个checkpoint（200/400/600/800/872）全部文件哈希核验通过；Initial七文件与既有快照一致，旧bbr8h2uf训练原始source哈希仍一致。最终500行表与训练/评测双向链接已服务端核实，原始JSON/JSONL与历史曲线没有改写。
- 新增本地 `analysis.json` 与最终评测 `comparison.json`，保存源SHA、六点曲线、派生成本和匹配比较；[训练笔记](reports/notes/8otoo49m.yaml)、[评测笔记](reports/notes/7ijf6lry.yaml) 分开记录事实/待验证假设/局限/下一步，owner_causal_conclusions保留为空。两次Forge run的notes与配对summary已更新，不重记历史。
- [make_report.py](scripts/make_report.py) 补充验证loss/PPL/token accuracy及源训练run列，历史Initial缺失的参考指标留空，不从不同精度step0回填历史；已生成两条真实评测的JSON/CSV总表。补两项缺失值回归后默认测试 **355 passed、2 skipped**，Ruff/格式检查通过；未新增训练或最终test访问。
- 结果边界：本次同时出现“参考文本验证指标改善”和“自由生成数学准确率下降”；可证实的是这套seed42/1epoch设置下的观测，不是所有SFT必然退步，也未证实风格、长度、学习率或裁剪的机制解释。GRPO等仍仅为监控设计，未实现/运行。

### 2026-11-16：配对案例复核方法与转移类型核对

- 用户询问如何复核退步/改善案例；本轮只读取已有两份500题逐题结果，重新确认比较协议一致，没有训练、生成或修改评分，也未将助手读样当作真人复核。
- 自动转移计数：117道退步=correct→incorrect 115、correct→truncated 2；51道改善=incorrect→correct 43、format_failure→correct 3、parse_failure→correct 1、truncated→correct 4。稳定组为correct→correct 192、两次reward均0共140。改善不必然等于推理变强，退步也需区分数学错误和预算失败。
- 为说明复核方法，取每种指定转移中ID字典序最前的一例（非随机代表样本，不用来估计全量原因比例）：`gsm8k-train-00027`（两份JSONL第1行）、`gsm8k-train-00085`（第7行）、`gsm8k-train-02892`（第196行）。
- 助手初读的可核实证据：00027正确累计应为240+160=400，SFT把不同轮次的240相减得到0，算式本身算术无误但量的含义/累计关系不对；02892两份正文都得到15，Initial缺boxed导致失败，SFT属于协议格式改善；00085最终5匹配参考，但SFT把Jolyn相对Therese、Leon相对Aivo的文字关系写错，应单列“最终值正确但部分推理叙述错误”，不能自动记为高质量推理。
- 建议先固定seed抽约40题试标：20退步、12改善、4稳定正确、4稳定错误，各层覆盖稀少格式/解析/截断转移。名单应先冻结，不根据故事是否支持H1更换；若要统计全量数学原因比例，需覆盖168道变化或说明抽样/加权口径，不能拿少量说明性案例当总体结论。
- 每题先独立列正确关系式，再核对抽取/截断协议，引用第一处可验证错误，分别标注最终数值与推理叙述质量；记录主错误类型、辅助标签、置信度、复核人/状态。争议保留为未定，原始reward/参考/输出保持冻结；发现疑似参考或验证器问题另记勘误，不为SFT单方面改分。
- 状态：方法说明与自动转移账本已核对，示例仅为助手说明性检查；尚未生成40题试标集、未完成正式人工全量复核，owner_causal_conclusions不变。两组回答长度不同只作观测，不能据此推断“变短导致退步”；本轮无代码修改或测试重跑。

### 2026-11-17：SFT train / validation 曲线逐项解读核验

- 用户请求解释训练 run `8otoo49m` 的 train 与 validation 图。本轮只读既有记录和指标实现，通过 Forge SDK 读取实际 history；没有启动训练、模型生成或额外评测。
- 服务端 873 条 history 包含 step0 和 872 个训练点；全部 `train/*` 字段与本地 `outputs/sft/sft-train-ug8ot4a1/metrics.jsonl` 一致，6 个非空验证点的 loss/PPL/token accuracy/采样熵与 `validation.jsonl` 一致。SDK history 也返回验证字段为空的训练行，核对时按非空验证值筛选。
- 已核对 20 个 train 与 9 个 validation 指标的实现口径。前/后50步 train loss 算术均值为0.498506/0.386596，token accuracy为86.33%/88.95%，裁剪前梯度范数均值为11.9089/6.9177；验证loss为0.708779→0.395836，token accuracy为83.80%→88.57%。这些是拟合指标，不替代完整生成准确率。
- 解读重点：梯度范数记录裁剪前数值，872步均裁剪；参考回答长度不等于自由生成长度；PPL是exp(loss)；teacher-forced采样熵不等于生成多样性；验证只有6次实测，连线不增加测量点。现有验证loss未出现后期反弹，仍不能由此排除任务准确率退步。
- 状态：证据与逐图口径核验完成，解释在本次答复交付；代码、配置和不可变实验记录未修改。文件变更仅本进度记录。未运行测试，因为没有代码变更；未发现解读所需证据缺口。
- 下一步仍为既定的退步/改善案例复核，不自动新增实验。验收标准：按图中指标名说明统计对象、单位/方向、真实趋势与可支持判断，明确最终500题生成评测为另一个run，48.6%与Initial61.8%的差异不能从token accuracy推算。

### 2026-11-17：生成并排配对复核页与空白标注工作表

- 用户要求生成并排的配对复核表；新增可复用的 [monitor/case_review.py](src/monitor/case_review.py)、[make_case_review.py](scripts/make_case_review.py)、[case_review.yaml](configs/case_review.yaml) 和离线 HTML 模板，未重跑模型或改动原始评分。
- 从登记的 Initial `import-111e5770ff7fb0b7` 与 SFT `7ijf6lry` 读取真实完整评测，先核对摘要/逐题 source SHA 和可比协议，再按唯一ID配对，保留原始行号、题目、参考解、两侧完整回答、抽取值、评分、长度和截断标记。
- 固定复核抽样seed42：20退步（全部2条截断转移＋18条数值转移）、12改善（全部8条格式/解析/截断转移＋4条数值转移）、4稳定正确、4稳定失败。选择只用结果分层与排序ID，不根据回答内容挑选；清单保存40个ID、各层总体/抽中数量与纳入概率，不能直接按试标比例作总体原因结论。
- 已实际运行 CLI，最终交付目录为 `outputs/case_review/paired-review-0fa10d93`：`review.html` 为离线只读双栏页，默认40题，可切换全部168条变化或500条、分组和搜索，支持上一/下一及方向键；参考解默认折叠，原文不截断，不另发到新网站。
- 工作表为 [review_sample.csv](outputs/case_review/paired-review-0fa10d93/review_sample.csv) 40行、[changed_pairs.csv](outputs/case_review/paired-review-0fa10d93/changed_pairs.csv) 168行、[all_pairs.csv](outputs/case_review/paired-review-0fa10d93/all_pairs.csv) 500行，另有保留原文的 `all_pairs.jsonl`、`manifest.json`、`review_instructions.txt`。包括复核状态在内的15个人工字段全部留空，未把助手建议自动写成正式人工结论。
- 明确页面只读、不保存标注或自动读取已编辑CSV；请只填写CSV中“人工_”列。每次导出新建独立目录，测试确认不会覆盖已经填写的工作表，原始评测/训练文件保持不变。
- CSV 对潜在公式前缀作文本保护，原文仍在JSONL/HTML；嵌入JSON转义HTML结束标签及Unicode分隔符，动态内容用textContent而非innerHTML，不依赖外部脚本、网络、浏览器持久存储或新服务。模板以包数据登记，普通隔离模式 CLI 可复用。
- 新增14项导出回归：匹配协议与源完整性、真实分组、固定抽样/稀少转移/纳入概率、空白人工列、CSV/JSONL往返、Unicode、公式/HTML注入保护、重复导出保护。默认全套 **369 passed、2 skipped**；Ruff、48文件格式、锁文件/87个已安装依赖兼容检查通过。生成的实际HTML约1.56MB，脚本通过node语法检查；环境无浏览器，未做截图或浏览器渲染验收。
- 状态：复核材料生成完成，可直接阅读与填写；没有宣称40题已人工复核，也没有新增科学原因结论或改写reward，GPU生成/训练成本新增为零。先前少量说明性读样与本次正式抽样分开，未强行加入指定示例支持H1。

### 2026-11-17：中文辅助阅读功能接入，本地批量翻译运行中

- 用户说明英语阅读困难，要求把并排复核页译成中文；范围为题目、官方参考解和两侧原始回答，而不仅是已有中文界面。英文原文、评分、长度、样本名单及所有CSV（含可能已填的人工作业）保持不变。
- 新增 [review_translation.py](src/monitor/review_translation.py)、[translate_case_review.py](scripts/translate_case_review.py)、固定翻译配置与下载入口；网页增加中文辅助/英文原文/中英对照切换及中文搜索，译文与原文分开存储。中文不进入验证器、不重新评分，不主动修正原回答的错误数值或算式。
- 辅助翻译在本机执行，不将实验文本发给第三方翻译服务。专用模型为 Helsinki-NLP/opus-mt-en-zh，固定 revision=408d9bc410a388e1d9aef112a2daba955b945255，数据卡标注Apache-2.0与简体普通话目标码 >>cmn_Hans<<；模型文件仅下载到项目外隔离缓存，以weights_only=True读取tensor，禁用远程代码。新增并锁定sentencepiece 0.2.3，训练框架版本未改。
- 首次HF Xet下载在权重处没有进展（其余7个文件已完成、权重incomplete为0字节），已停止自有任务bgnzbbo30，保留已下载文件，改用HF支持的普通HTTP路径续传。不是权限绕过，也未索取/上传额外凭据。
- 为评估已缓存Initial能否代用，做过4条短句辅助翻译探针；均原文英文回显，未用于交付。该次探针未采集精确token/时间，辅助生成成本不完整，不能记为零，也不混入已冻结的SFT实验成本；未训练/修改Initial。
- 专用本地模型随后已准备成功，真实中文探针输出“这是一个翻译测试。保持数字5不变”。后台任务 **b0kvmaj9o** 正在执行下载完成后的500题批量翻译与页面更新，只有完成后才能声明全页中文已交付。
- 文本按段落分块，数学区块/boxed/计算标记/显式算式保留，原有数字不得消失；数字不匹配时分片保护回退，无法可靠翻译的片段保留原文并标记。译文为机器辅助而非人工审校，语义仍可能误译，疑点需展开英文核对，不能把译文标成已完成人工复核。
- 翻译缓存按模型/参数/实现指纹分目录，可恢复；成功后先备份当前HTML再原子更新同一路径，未完成时不覆盖旧页。原始JSONL、来源清单和CSV不重建；已保存 `translation-preservation-20261117T042555.871894Z.json` 的原始/标注文件哈希快照用于完工核对。
- 新增5项辅助翻译回归：空白/公式原样保留、数字保护及回退缓存、恢复和CSV/原文/旧页备份保护，双语数据安全嵌入。默认完整测试 **374 passed、2 skipped**；Ruff/52文件格式、锁文件90包与已安装88包兼容检查通过。新版页面脚本通过node语法检查，环境无浏览器未做截图。
- 当前状态：代码与本地模型探针已通过，实际500题译文仍在后台生成，页面尚不能提前宣称全部翻译完。SFT模型、验证结果和人工标注不改；完成通知后需核对全部字段覆盖、数字保护、中文模式和保存文件哈希，再交付同一review.html链接。

### 2026-11-17：项目定位调整，SFT 复核改为少量样例，建立学习笔记

- 用户明确：本项目用于熟悉后训练全链路（基模→SFT→GRPO/PPO 等）以找实习；不再做 40 题人工复核，只看几道题得出结论与解决思路；要求把实验现象、结论和面试问题记入笔记。
- 只读 6 道退步题 + 2 道改善题，并统计全量 500 题：SFT 回答 495/500 含 GSM8K 参考解的 `<<算式=结果>>` 标注（Initial 0/500），退步组平均长度 288→121 token；退步样例多为漏条件（“每个”“两倍”）、单位换算错误。SFT 格式失败 7→0、截断 15→8。
- 初步结论（助手解读，基于少量样例，未做对照实验）：SFT 主要学到参考解的简短写法而非推理能力，与模型原思维链风格冲突导致漏步骤；teacher-forced loss 下降不代表生成准确率提升。解决思路：RSFT（用模型自己答对的回答）、清洗参考解标注、降低 lr/early stopping 按准确率、直接 RL。
- 新建 [reports/notes/learning_notes.md](reports/notes/learning_notes.md)：E0/SFT 现象、结论、解决方法、面试叙述和 16 个面试问题要点；后续每个阶段持续追加。
- 未修改代码、配置或实验记录，未运行 GPU；40 题工作表保留但不再作为阻塞项。

### 2026-11-18：对齐“带读模式”与全链路推进路线

- 用户重申项目目标：熟悉基模评测 → SFT → RSFT/DPO → GRPO → PPO 全流程链路、涨跌效果与算法工程细节，服务后训练算法实习准备。
- 明确后续两项约定：
  1. **代码带读模式**：后续核心算法（Pass@k、RSFT/DPO 数据筛选与损失、GRPO/RLOO 组内优势与损失、PPO Value Head 与 GAE 等）由助手先完成高可读性、带中文注释的正式实现与单元测试，再逐行带用户拆解公式对应关系与工程坑点；实验结论仍严格基于真实测量。
  2. **实验演进主线**：按 `采样 Pass@k → RSFT → DPO → GRPO → PPO` 推进；一次训练集离线采样池同时供给 RSFT（正样本）和 DPO（正负偏好对），并将原计划作为扩展项的 PPO 纳入主线与 GRPO 对照。
- 本次仅完成项目盘点与路线登记，未改动业务代码、配置或实验数据，未启动 GPU 任务。

### 2026-11-18：E0 补充实现、离线回归与 2 题真实 GPU 联通通过

- 用户确认采用方案 B（踏实走完各环节，不跳过采样 Pass@k），并要求在 `reports/notes/learning_notes.md` 持续记录关键实验现象、工程细节与面试问答。
- 扩展 [src/rollout/hf_backend.py](src/rollout/hf_backend.py) 新增 `generate_grouped`：支持多题并行与每题多条采样，严格按 token ID 构造左侧 padding（区别于 SFT 训练的右侧 padding），显式暴露 `top_k`（默认 `0` 关闭截断以对齐纯温度分布），并截除同批提前结束样本首个 EOS 后的 `pad_token_id` 填充。
- 新建 [src/eval/pass_at_k.py](src/eval/pass_at_k.py)：实现基于精确整数约分的无偏 `Pass@k`（`1 - C(n-c, k)/C(n, k)`）、组内方差分类（`all_correct / all_wrong / mixed`）、初始难度分层（`n=8` 时 `0-2 hard, 3-5 medium, 6-8 easy`）及跨题汇总。
- 新建 [src/eval/sampling.py](src/eval/sampling.py)、[configs/eval_gsm8k_sampling.yaml](configs/eval_gsm8k_sampling.yaml) 与 [scripts/evaluate_sampling.py](scripts/evaluate_sampling.py)，并在 [src/monitor/forge.py](src/monitor/forge.py) 与 [scripts/sync_forge.py](scripts/sync_forge.py) 接入多样本采样实时记录与本地补录；保持原贪心评测 `src/eval/gsm8k.py` 协议指纹完全不变。
- 新建 [tests/test_pass_at_k.py](tests/test_pass_at_k.py) 与 [tests/test_sampling_evaluation.py](tests/test_sampling_evaluation.py)（新增 32 项测试）：全套离线测试 **406 passed、2 skipped**，`ruff check` 与 `ruff format --check` 全部通过。
- 真实 GPU 2 题联通（`--limit 2 --batch-size 2 --no-track`，见 `outputs/integration/sampling/gsm8k-sampling-enwe7rzv`）：16 条回答共生成 5,250 token，墙钟耗时 10.077 秒（吞吐约 521 token/s），峰值 allocated 约 1.14 GiB，`status=completed`、`provisional=true`。
- 扩充 [reports/notes/learning_notes.md](reports/notes/learning_notes.md)：补充 SFT 混合精度 FP32 主权重、EOS/PAD 同 ID 屏蔽陷阱、梯度裁剪口径，以及批量采样 Left Padding、首个 EOS 后填充截除、无偏 Pass@k Jensen 不等式证明等面试要点；完整 500 题实测数值待跑完回填。

### 2026-11-18：E0 补充完整 500×8 温度采样验收与 Forge 同步完成

- 首次在线启动因当时到 `api.forge.coreweave.com` 网络连接超时在 `tracking_setup` 阶段按设计提前终止（`attempted_generations=0`，失败报告保留在 `outputs/evaluation/gsm8k-sampling-236optzx`）；随后以 `--no-track` 完成本地完整 GPU 采样，并在网络恢复后通过 `scripts/sync_forge.py` 一键补录至私有 Forge 项目，未重复执行 GPU。
- 权威本地记录：`outputs/evaluation/gsm8k-sampling-eb0dq0w0/validation_sampling-20261118T033345.749437Z.json`、同目录 `groups.jsonl`（500 行，共 4,000 条完整回答与评分）及 `difficulty_groups.json`；版本化登记位于 [reports/sampling_runs/import-af1798897ce6d95f.yaml](reports/sampling_runs/import-af1798897ce6d95f.yaml) 与 [reports/notes/import-af1798897ce6d95f.yaml](reports/notes/import-af1798897ce6d95f.yaml)。
- Forge 运行：[E0.5-Initial-eval-gsm8k-val500-n8-es42-import](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/import-af1798897ce6d95f)（ID `import-af1798897ce6d95f`，finished，500 行组表、直方图与 10 个产物文件已上传）。
- 实测核心指标（`seed=42, n=8, batch_size=8, T=1.0, top_p=1.0, top_k=0`）：
  - **成本与吞吐**：4,000 条生成全部返回（`cost_incomplete=false`），总生成 1,255,675 token，生成调用墙钟 658.77 秒（约 **1,906 token/s**，较单条贪心提速约 27 倍），总耗时 660.68 秒；峰值 allocated=1,820,750,336 bytes（约 1.70 GiB）、reserved=4,171,235,328 bytes。
  - **无偏 Pass@k**：`Pass@1 = 41.18%`（1,647/4,000）、`Pass@2 = 57.28%`、`Pass@4 = 70.90%`、`Pass@8 = 81.40%`（比同题贪心 `61.8%` 高出 **19.60 个百分点**）。4,000 条回答中数值错误 37.45%、格式失败 11.73%、解析失败 1.30%、截断 8.35%，平均长度 313.92 token。
  - **RL 与偏好学习信号诊断**：`mixed` 混合组 **381/500 = 76.2%**（组内奖励标准差均值 0.3237），`all_wrong` 93 题（18.6%），`all_correct` 26 题（5.2%），零方差组占比 23.8%；正样本覆盖率（`c >= 1`）为 **407/500 = 81.4%**。证明当前模型与 GSM8K 难度匹配处于 RL/DPO 黄金区间。
  - **固定难度分层与既有结果回看**：`easy` 122 题（24.4%）、`medium` 157 题（31.4%）、`hard` 221 题（44.2%）；Initial 贪心 vs 官方参考解 SFT 贪心在三层上分别为 `96.72% → 75.41%`（−21.31 pp）、`78.34% → 62.42%`（−15.92 pp）、`30.77% → 23.98%`（−6.79 pp）。
- 已将全部真实数值、难度分层交叉表与 STAR 面试叙述写入 [reports/notes/learning_notes.md](reports/notes/learning_notes.md)；复跑 `make_report.py`、`pytest -q`（**406 passed, 2 skipped**）、`ruff check .` 与 `ruff format --check .` 全部通过。未解决阻塞项：无。

### 2026-11-18：升级 PROJECT_PLAN.md v2，完成共享采样池与 RSFT 实现并启动全量采样

- 按用户明确指示将 [PROJECT_PLAN.md](PROJECT_PLAN.md) 升级至 **v2**：在保留 v1 全部评测纪律与核心假设基础上，正式纳入 `E0.5` 无偏 `Pass@k` 与固定难度分层、共享离线采样池（同时支撑 RSFT / DPO / RSFT-Matched）、将 `PPO（Value Head + GAE）` 升级为核心在线 RL 对照线，并整理后训练底层工程五条铁律。
- 新建 [src/rollout/pool.py](src/rollout/pool.py)、[configs/rollout_pool_gsm8k_seed42.yaml](configs/rollout_pool_gsm8k_seed42.yaml) 与 [scripts/build_rollout_pool.py](scripts/build_rollout_pool.py)：支持 `6,973` 题 × `G=4`（`T=0.8, top_p=1.0, top_k=0, batch_size=16`）批量采样、物理行级断点续采（`--resume-dir`，自动清理中断残行并累计已完成成本）及实时 Forge 进度记录。
- 新建 [src/algos/rsft.py](src/algos/rsft.py)、[configs/rsft_gsm8k_seed42.yaml](configs/rsft_gsm8k_seed42.yaml) 与 [scripts/train_rsft.py](scripts/train_rsft.py)，并扩展 [src/algos/sft_training.py](src/algos/sft_training.py) 与 [src/rollout/checkpoints.py](src/rollout/checkpoints.py)：
  - RSFT 与官方参考解 SFT 严格共用同一套优化器、FP32 主权重、学习率（`1e-5`）、1 epoch、梯度累积（`1×8`）、周期验证监控与自动最终 500 题贪心评测，唯一受控变量为“监督目标由外部人工短参考解改为模型自身分布的正确 CoT”；
  - 完整记录 `pool_generated_tokens_total`、`rsft_selected_response_tokens` 与被筛除丢弃的 `rsft_discarded_response_tokens`；同时预置 `matched_only` 开关供后续 E2 `RSFT-Matched` 直接复用。
- 新建 [tests/test_rollout_pool_and_rsft.py](tests/test_rollout_pool_and_rsft.py)：全套离线测试升至 **410 passed、2 skipped**，`ruff check .` 与 `ruff format --check .` 全部通过。
- 真实 GPU 4 题联通与 RSFT 数据预检通过（`outputs/integration/rollout_pool/gsm8k-rollout-pool-59vqgj6g` 与 `outputs/integration/rsft/rsft-prepare-e4_gk31c`）：`T=0.8` 下 16 条样本正确率 62.5%、4 题全部筛出正确轨迹、丢弃成本完整入账。
- 启动全量 `6,973 × 4 = 27,892` 条共享训练采样池生成，完成后立即衔接正式 RSFT 训练与 500 题同协议验证集评测。

### 2026-11-18：全量共享训练采样池验收完成，已启动正式 E1 RSFT 训练与评测

- 全量共享采样池 [E1-Initial-rollout-gsm8k-train6973-n4-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/e1g5zq9u)（ID `e1g5zq9u`，本地目录 `outputs/rollout_pool/gsm8k-rollout-pool-b67vq74k`）已完成并同步 Forge：
  - 完成 6,973/6,973 题 × 4 条 = **27,892 条生成**（`cost_incomplete=false`），共生成 **8,521,186 token**，生成调用墙钟 4,592.81 秒（持续吞吐约 **1,855 token/s**），峰值 allocated 约 1.80 GiB。
  - `T=0.8, G=4` 下单次正确率 **50.71%**（14,144/27,892），`Pass@2 = 65.44%`、`Pass@4 = 76.67%`；格式失败率 6.59%，截断率 5.46%。
  - **RSFT 正样本覆盖题数：5,346/6,973 = 76.67%**（`c >= 1`）；**DPO/RSFT-Matched 混合组题数：3,697/6,973 = 53.02%**（`1 <= c <= 3`）；全对组 1,649 题（23.65%），全错组 1,627 题（23.33%）。
- 正式 RSFT 数据预检通过：5,346 题全部纳入（超长排除 0，最长序列 661 token），单轮回答目标 **1,512,676 token**（平均约 283 token/题，保持 Initial 原生分步推理长度），采样池中选中 `1,507,403` token、丢弃 `7,013,783` token 完整入账。
- 已启动正式训练与自动完整 500 题贪心评测任务：[E1-RSFT-train-gsm8k-train5346-ts42-monitor-v1](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/yymm5olh)（ID `yymm5olh`），当前后台运行中（669 个优化器步 + 周期验证 + 最终 500 题同协议贪心评测）。

### 2026-11-18：E1 RSFT 训练与完整 500 题同协议评测完成（较官方 SFT 回升 +12.2 pp）

- 后台训练＋自动最终评测任务 `exit code = 0`，两条 Forge 运行均 `finished`：
  - **训练 Run**：[E1-RSFT-train-gsm8k-train5346-ts42-monitor-v1](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/yymm5olh)（ID `yymm5olh`，本地目录 `outputs/rsft/rsft-train-xold1_st`）。完成 5,346 题、1 epoch、669 连续优化器步（输入 2,040,541 token、监督回答 1,512,676 token、计算窗口 669.40 秒、总耗时 855.97 秒，峰值 allocated 约 9.38 GiB）；关联采样池总成本（8,521,186 token）与筛除丢弃成本（7,013,783 token）均已同步至 Forge summary。前/后 50 步训练 loss 均值分别为 `0.160551 / 0.149637`（远低于官方 SFT 的 `0.498506`），保存了 `200/400/600/669` 四个完整校验 checkpoint。
  - **评测 Run**：[E1-RSFT-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/642xtd8x)（ID `642xtd8x`，本地目录 `outputs/rsft/evaluation/gsm8k-validation-6p3jtdrt`，登记文件 [reports/runs/642xtd8x.yaml](reports/runs/642xtd8x.yaml)）。
- **核心验证结果（严格同协议 500 题贪心）**：
  - 正确 **304/500 = 60.8%**，数值错误 178（35.6%），**格式失败 0（0.0%，Initial 为 7）**，解析失败 2（0.4%），截断 16（3.2%）；生成 143,171 token，平均回答长度 **286.34 token**，含 `<<...>>` 标记 **0/500**（官方 SFT 为 495/500）。
  - **单变量受控对照（与官方 SFT 完全相同超参）**：准确率从官方 SFT 的 `48.6%` 大幅回升至 **`60.8%`（+12.2 个百分点）**；固定难度分层上 Easy `75.41% → 94.26%`（+18.85 pp）、Medium `62.42% → 77.71%`（+15.29 pp）、Hard `23.98% → 30.32%`（+6.34 pp）。
  - **与共同 Initial（61.8%）配对比较**：`comparable=true`，55 题错→对、60 题对→错、385 题不变（差值 −1.0 pp 处于单次评测统计噪声内），同时体现出已指令微调模型上无负样本、无 ref 约束的纯正样本模仿上限。
- 已运行 `scripts/make_report.py` 更新三方法对比总表 `outputs/reports/experiments.csv`，并完成版本化阶段笔记 [642xtd8x.yaml](reports/notes/642xtd8x.yaml)、[yymm5olh.yaml](reports/notes/yymm5olh.yaml)、[e1g5zq9u.yaml](reports/notes/e1g5zq9u.yaml) 及 [learning_notes.md](reports/notes/learning_notes.md) 的现象与面试问答整理。未解决阻塞项：无。

### 2026-11-18：项目进度盘点与本地复核

- 核对三次正式贪心评测的登记 SHA-256，摘要与逐题文件全部匹配。逐题 ID 集合相同，Initial、SFT、RSFT 分别答对 309、243、304 题。RSFT 对比 Initial 有 55 题改善、60 题退步。三者为单 seed 结果；监督数据的题目覆盖、训练步数与回答长度也有变化，风格冲突仍属机制解释。
- 从共享池逐组计数确认 6,973 题、27,892 条回答、3,697 道混合题。DPO 与 RSFT-Matched 的数据来源已具备，正式对照待实施；该阶段验收见下节。计划书第 9 节的 RSFT 状态早于已完成的训练和评测。
- 本次默认回归 410 passed、2 skipped，Ruff 检查及 63 个文件格式检查通过。验证范围为本地结果与离线回归，未新增 GPU 实验。仓库尚无首次提交，且 Git 的 `runs/` 忽略规则也匹配本地 `reports/runs/` 评测登记。

### 2026-11-18：本机 Codex WebSocket 配置

- 在用户级 `~/.codex/config.toml` 的 `[model_providers.custom]` 段启用 `supports_websockets = true`。使用 Codex CLI 0.170.0 运行 `codex --strict-config doctor --network-only --summary`，配置加载与 WebSocket 握手均通过（`HTTP 101 Switching Protocols`）。本机配置已验收，无阻塞。重新启动 Codex 后使用该配置。
- 按用户要求重启 WSL 的 Codex app-server。首次后台启动命令因服务环境缺少 Node 路径退出，补齐路径后守护进程重启成功。重启后 `codex doctor` 四项检查通过，WebSocket 握手再次返回 `HTTP 101 Switching Protocols`。

### 2026-11-19：E1 DPO 实现、参考数值对齐验收与正式训练启动

- 同步更新 [PROJECT_PLAN.md](PROJECT_PLAN.md) 中 H2 与第 9 节路线状态（RSFT 标为已完成，当前阶段切至 `E1-DPO & E2`）。
- 新建 DPO 核心与数据/训练模块：
  - [src/algos/dpo.py](src/algos/dpo.py)：实现基于 `-F.cross_entropy(..., reduction="none")` 求和的序列回答对数概率 `compute_sequence_logprobs`、数值稳定的 Bradley-Terry 损失 `compute_dpo_loss`（输出隐式奖励 `chosen_rewards`/`rejected_rewards`/`reward_margins`/`reward_accuracies` 及 `logratios`）与 `require_dpo_core` 启动预检。
  - [src/algos/dpo_data.py](src/algos/dpo_data.py)：从已完成共享采样池 `gsm8k-rollout-pool-b67vq74k` 的 `3,697` 道 `mixed` 混合组题中按与 `RSFT-Matched` 完全相同的确定性种子抽取 `chosen` 回答，按独立种子抽取 `rejected` 回答（统计正负长度差 `chosen 295.60 vs rejected 312.44`，差值 `-16.84` token，完整入账 `6,280,788` 丢弃 token 成本）。
  - [src/algos/dpo_training.py](src/algos/dpo_training.py)、[configs/dpo_gsm8k_seed42.yaml](configs/dpo_gsm8k_seed42.yaml)、[configs/rsft_matched_gsm8k_seed42.yaml](configs/rsft_matched_gsm8k_seed42.yaml) 与 [scripts/train_dpo.py](scripts/train_dpo.py)：采用单卡显存优化方案——先用同一份 FP32 主权重 + bf16 autocast 模型以 `ref_precompute_batch_size=1` 预计算全部 `ref_logps`（既避免单卡双模型显存爆炸，又消除不同 batch padding 带来的 bf16 舍入漂移，使第 1 步 `logratio=0.0`、初始损失精确为 `ln(2)=0.693147`）。
- 新增 [tests/test_dpo.py](tests/test_dpo.py) 与可选 GPU 集成测试 [tests/integration/test_gpu_dpo.py](tests/integration/test_gpu_dpo.py)：覆盖与 TRL 参照公式（`log_softmax + gather` 与 `-logsigmoid`）数值对齐、解析梯度验证、`RSFT-Matched` 逐题 `chosen` 一致性及 CPU 端到端训练；全套离线测试 **416 passed、3 skipped**，`ruff check` 与 `ruff format --check` 全部通过。
- 真实 RTX 5070 Ti 两步 GPU 集成检查通过（`outputs/integration/dpo/dpo-train-12b21sj_`，`1 passed in 8.67s`）：调优 `ref_precompute_batch_size` 从 8 降至 1 后，峰值 reserved 显存由 14.47 GiB 降至 11.21 GiB（allocated 9.84 GiB），首步 loss 精确为 `0.69314718`、`logratio=0.0`，保存的 `DPO` checkpoint 通过血统与哈希校验。
- 首次正式启动 `pekq87cs` 完成全部 3,697 对参考 logp 预计算（耗时 173.52 秒，输入 2,997,326 token，峰值 allocated 2.87 GiB）后，在 `monitoring_start` 阶段因调用 `SFTMonitor.run` 多传了关键字参数抛出 `TypeError` 退出（失败报告与预计算成本保留在 `outputs/dpo/dpo-train-mm84suwu/training.json` 并已同步 Forge `pekq87cs`）。修复为匹配 `SFTMonitor.run(model, step=..., final=...)` 并在 `tests/test_dpo.py` 补齐 `evaluate_on_start=True` 与周期验证回归测试（416 passed）后，重跑 `ar9ggh5z`（推进至第 199 步时被用户误触停止，前 199 步记录保留在 `outputs/dpo/dpo-train-xbu90l9z`，实测 loss 由 0.688 稳步降至 0.575、隐式奖励边距增至 +0.524、峰值 allocated 10.33 GiB）。现已按用户要求重新完整启动正式 E1 DPO 运行：[Forge 运行 yb7jnxxk](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/yb7jnxxk)，当前后台运行中。

### 2026-11-19：制定 Git 版本管理与 GitHub 同步规范并修正 `.gitignore`

- 按用户明确要求，在 [AGENTS.md](AGENTS.md) 中新增完整的 `Git & GitHub Workflow` 规范并在 `Project Structure & Module Organization` 中补齐 `reports/` 说明：明确默认主分支 `main`、Git 身份与 GitHub `origin` 绑定及可见性确认、严禁提交密钥与大体积产物、按里程碑使用 Conventional Commits 提交与推送、提交前质量检查（Ruff / CPU pytest / `git diff --check` / `git status` 核对）及禁止未经批准强推重写已发布历史。
- 修正 [.gitignore](.gitignore)：将根级运行产物目录锚定为 `/models/`、`/checkpoints/`、`/logs/`、`/runs/`、`/outputs/`、`/plots/`、`/data/raw/`、`/data/processed/`，避免 `runs/` 误忽略需版本化的 `reports/runs/*.yaml`；补充 `.env` / `.env.*` 与 `*.safetensors` / `*.pt` / `*.pth` / `*.bin` / `*.ckpt` 兜底忽略规则。
- 验证结果：`git check-ignore -v` 确认 `reports/runs/642xtd8x.yaml` 不再被忽略，同时 `data/initial_model.json`、`data/processed/` 与 `outputs/` 仍正常忽略；`git status --untracked-files=all` 确认所有待跟踪文件均符合规范，无大体积权重、数据集或凭证混入。
- 已完成远端创建与首次推送：通过本机 GitHub CLI（`gh 2.105.0`）登录账号 `Solost475`，配置 Git 身份（`Solost475` / `88924683+Solost475@users.noreply.github.com`）与 `gh auth setup-git` 凭据；提交前检查全部通过（`ruff check`、`ruff format --check`、`pytest` 416 passed / 3 skipped、文件体积与密钥扫描无异常），已完成首次提交 `4712035`（103 个文件），创建 **Private** 仓库 `https://github.com/Solost475/rl-posttraining-lab` 并推送到 `origin/main`（`gh repo view` 核验 `isPrivate=true`）。后续每个验收里程碑按规范提交并推送。

### 2026-11-19：E1 DPO 正式训练与完整 500 题同协议评测验收通过（跃升至 66.0%）

- 后台训练＋自动最终评测任务 `exit code = 0`，两条 Forge 运行均 `finished`：
  - **训练 Run**：[E1-DPO-train-gsm8k-pairs3697-ts42-monitor-v1](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/yb7jnxxk)（ID `yb7jnxxk`，本地目录 `outputs/dpo/dpo-train-jtu8w_f7`）。完成 3,697 对偏好样本预计算（166.96 秒）与 463 连续优化器步（总输入 5,994,652 token、监督 2,247,926 token、计算窗口 906.61 秒、本地耗时 1,242.37 秒，峰值 allocated 10.33 GiB / reserved 11.44 GiB，0 非有限事件），保存 `200/400/463` 三个校验 checkpoint。
  - **训练曲线健康**：step 1 精确为 `loss=0.693147, margin=0.0`；前 50 步至末 50 步均值 `loss: 0.6895 → 0.5263`、`rewards_accuracy: 51.5% → 67.0%`、`rewards_margin: +0.0082 → +0.8499`（观测到 `r_chosen: +0.010 → -0.323`、`r_rejected: +0.001 → -1.173`，rejected 下降快 3.6 倍）；周期验证采样熵高度稳定（`0.3766 → 0.3746`，仅降 0.5%，对比 RSFT 降至 `0.2998`）。
  - **评测 Run**：[E1-DPO-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/kwkfd54g)（ID `kwkfd54g`，本地目录 `outputs/dpo/evaluation/gsm8k-validation-dg8wvqkb`，登记文件 [reports/runs/kwkfd54g.yaml](reports/runs/kwkfd54g.yaml)）。
- **核心验证结果（严格同协议 500 题贪心）**：
  - 正确 **330/500 = 66.0%**，数值错误 154（30.8%），**格式失败 0（0.0%）**，解析失败 2（0.4%），截断 14（2.8%）；总生成 142,038 token，平均回答长度 **284.08 token**（较 Initial `290.54` 略短，无长度膨胀）。
  - **四方法配对对比（全部 `comparable=true`）**：
    - 对比 Initial（`61.8%`）：**+4.2 pp**（66 题错→对、45 题对→错，精确双侧 McNemar `p = 0.05716`）；
    - 对比 RSFT（`60.8%`）：**+5.2 pp**（74 题错→对、48 题对→错，精确双侧 McNemar `p = 0.02322`）；
    - 对比官方 SFT（`48.6%`）：**+17.4 pp**（131 题错→对、44 题对→错，`p < 1e-10`）。
  - **固定难度分层收益来源**：Easy `96.72% → 95.08%`（守住基本盘），Medium `78.34% → 82.17%`（**+3.83 pp**），Hard `30.77% → 38.46%`（**+7.69 pp** vs Initial，**+8.14 pp** vs RSFT）。
- 已运行 `scripts/make_report.py` 更新四方法对比总表 `outputs/reports/experiments.csv`，写入阶段笔记 [yb7jnxxk.yaml](reports/notes/yb7jnxxk.yaml) 与 [kwkfd54g.yaml](reports/notes/kwkfd54g.yaml) 并同步 Forge，更新 [PROJECT_PLAN.md](PROJECT_PLAN.md) 与 [reports/notes/learning_notes.md](reports/notes/learning_notes.md)（新增 4 道 DPO 面试高频题）。全套离线测试 **416 passed、3 skipped**，Ruff 检查与格式通过。未解决阻塞项：无。

### 2026-11-19：提升记笔记为 P0 优先级并补齐四方法可视化图表与总览看板

- 响应用户反馈（四方法同协议图表未加入笔记，要求调高记笔记优先级），将 [reports/notes/learning_notes.md](reports/notes/learning_notes.md) 的持续维护升级为 **P0 高优先级里程碑必交付项**，并同步固化进 [AGENTS.md](AGENTS.md) 与本文件。
- 升级 [reports/notes/learning_notes.md](reports/notes/learning_notes.md)：
  - 文首新增**全链路实验总览与可视化对比**板块，补齐 **5 张 Mermaid 可视化图表**（图 1：四方法同协议贪心准确率 vs Initial `Pass@8` 潜能上限柱折图；图 2：按 Initial 固定难度分层 Easy/Medium/Hard 的四方法折线对比图；图 3：后训练主线方法演进分叉流程图；图 4：E0.5 Initial 无偏 `Pass@k` 潜能曲线；图 5：E1 DPO 463 步 `rewards_margin` 与 `chosen/rejected` 同步下移 Squeeze 曲线）。
  - 文首置顶**主线方法同协议核心对比总表（表 1，含终态验证采样熵与后续方法占位）**与**完整计算成本、丢弃样本与单卡显存账本（表 2）**。
  - 在 E1 DPO 章节补齐“代码带读与单卡工程必须记住的 3 个硬细节”，清理 SFT 章节多余空行并修正面试题重复编号（整理为 `1–23` 题）。
- 本次仅修改文档与笔记，未修改业务代码、模型权重或实验记录；`git diff --check` 检查通过后提交并推送至私有 `origin/main`。未解决阻塞项：无。

### 2026-11-19：扩展 `scripts/make_report.py` 自动导出 5 张高清 PNG 图表

- 按用户路线安排（先 1 → 再 3 → 再 2），新增并锁定 `matplotlib==3.11.2`（`uv add matplotlib`，96 个依赖兼容检查通过），新建 [src/monitor/plots.py](src/monitor/plots.py) 与单元测试 [tests/test_plots.py](tests/test_plots.py)，并扩展 [scripts/make_report.py](scripts/make_report.py)。
- `uv run python scripts/make_report.py` 现可自动校验已登记评测与 E0.5 `difficulty_groups.json` 的 SHA-256，在 `experiments.csv` 中新增 `easy_pct/medium_pct/hard_pct` 三列，并自动输出 5 张 200-DPI 无头渲染高清 PNG 到 `outputs/plots/`（排除在 Git 外）：`overall_accuracy_vs_passk.png`、`difficulty_stratified_accuracy.png`、`outcomes_and_length.png`、`initial_pass_at_k.png`、`dpo_training_dynamics.png`。
- 验证结果：Ruff 检查与 71 文件格式通过，离线测试 **419 passed、3 skipped、0 warnings**，实际生成的 PNG 经人工视觉复核确认布局清晰无遮挡。已同步更新 [learning_notes.md](reports/notes/learning_notes.md) 说明并推送至 `origin/main`。下一步按序推进 E2 `RSFT-Matched`。

### 2026-11-19：E2 `RSFT-Matched` 严格同题池对照验收通过（DPO 净胜 +6.40 pp, p=0.0052）

- 使用 [configs/rsft_matched_gsm8k_seed42.yaml](configs/rsft_matched_gsm8k_seed42.yaml) 从共享采样池 `e1g5zq9u` 严格筛选与 DPO 100% 相同的 `3,697` 道混合组题及逐字一致的 `chosen` 回答（选中 `1,089,194` token，与 DPO `dpo_selected_chosen_tokens` 相等；池中丢弃 `7,431,992` token 完整入账），完成 463 步全参数训练与自动 500 题同协议验证评测（`exit code = 0`）：
  - **训练 Run**：[E2-RSFT-Matched-train-gsm8k-train3697-ts42-monitor-v1](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/5wuvvflr)（ID `5wuvvflr`，本地 `outputs/rsft_matched/rsft_matched-train-k6hqi9ri`）。输入 1,467,536 token、监督 1,092,836 token、计算 449.61s / 端到端 599.69s，峰值 allocated 9.38 GiB / reserved 10.60 GiB，0 非有限事件；周期验证采样熵从 `0.3766` 收缩至 `0.2965`（−21.3%，对比 DPO `0.3746`）。
  - **评测 Run**：[E2-RSFT-Matched-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/tjslep9g)（ID `tjslep9g`，本地 `outputs/rsft_matched/evaluation/gsm8k-validation-5rkoknfm`，登记文件 [reports/runs/tjslep9g.yaml](reports/runs/tjslep9g.yaml)）。
- **核心验证与配对统计结果（全部 `comparable=true`）**：
  - 正确 **298/500 = 59.6%**，数值错误 186、**格式失败 0**、解析失败 1、截断 15，平均长度 289.63 token（144,813 token / 2,317.81s）。
  - **DPO（66.0%）vs RSFT-Matched（59.6%）**：同题池、同 `chosen`、同 463 步下 DPO 净胜 **`+6.40 pp`**（78 题错→对、46 题对→错，精确双侧 McNemar **`p = 0.00516 < 0.01`**）；
  - 分层表现：Easy **`97.54%`**（五方法最高）、Medium `74.52%`（DPO `82.17%`，+7.65 pp）、Hard `28.05%`（DPO `38.46%`，**+10.41 pp**）。彻底排除“DPO 涨点来自剔除简单题”的混淆解释。
- 已写入阶段笔记 [5wuvvflr.yaml](reports/notes/5wuvvflr.yaml) 与 [tjslep9g.yaml](reports/notes/tjslep9g.yaml) 并同步 Forge；重跑 `scripts/make_report.py` 生成 5 方法 `experiments.csv` 与 5 张高清 PNG（视觉复核通过）；按 P0 优先级同步更新 [learning_notes.md](reports/notes/learning_notes.md)（升级五方法总表/流程图/成本账本、新增 E2 章节与面试题 25）及 [PROJECT_PLAN.md](PROJECT_PLAN.md)。未解决阻塞项：无。

### 2026-11-19：第 4 站 E1 GRPO / RLOO 实现、GPU 精度校准、16 题预检通过与正式训练启动

- 新建在线 RL 核心与训练模块（已推送 `24610ee` 与 `63e4e30`）：
  - [src/algos/grpo.py](src/algos/grpo.py)：纯 PyTorch 实现组内相对优势 `compute_group_advantages`（统一支持 `group_mean` / `leave_one_out` [RLOO]、`use_std_norm`、`positive_only` / `negative_only` 与零方差组显式置零）、温度对齐逐 token 对数概率与精确 Shannon 熵 `compute_per_token_logprobs`、Schulman k3 逐 token KL `compute_kl_k3` 及支持 `per_sequence / constant [Dr.GRPO] / token_mean [DAPO]` 三种长度归一化的 PPO-Clip 损失 `compute_grpo_loss`。
  - [src/algos/grpo_training.py](src/algos/grpo_training.py)、[configs/grpo_gsm8k_seed42.yaml](configs/grpo_gsm8k_seed42.yaml)、[configs/rloo_gsm8k_seed42.yaml](configs/rloo_gsm8k_seed42.yaml) 与 [scripts/train_grpo.py](scripts/train_grpo.py)：实现单卡 16GB 优化闭环（Rollout 期临时关闭 gradient checkpointing 并启用 KV Cache + bf16；`micro_batch_size=1` 消除 padding 舍入漂移；冻结 `FP32 权重 + bf16 autocast` 参考模型 CPU 卸载，反传期零额外显存占用）。
  - [tests/test_grpo.py](tests/test_grpo.py) & [tests/integration/test_gpu_grpo.py](tests/integration/test_gpu_grpo.py)：全套离线测试 **430 passed、4 skipped、0 warnings**，Ruff 检查与 76 文件格式全部通过。
- **GPU 集成测试与精度修复**：首次真实 GPU 测试（`grpo-train-laxzeaut`）发现纯 `bf16` 参考模型与 `FP32+autocast` 策略模型在首步存在 `0.109` 单 token logp 偏差与 `0.00096` 假 KL；改为同口径 `FP32 权重 + bf16 autocast` CPU 卸载后复测（`grpo-train-hxr3qrsy`，`1 passed in 20.68s`），首步精确对齐 **`kl=0.000000`、`ratio=[1.000000, 1.000000]`**，峰值 allocated `9.76 GiB` / reserved `10.37 GiB`，保存的 `GRPO` checkpoint 通过血统与哈希校验。
- **16 题小集过拟合预检通过**（`outputs/integration/grpo_overfit/grpo-train-tfigto4s`，16 步 = 4 轮复刷，共 512 条生成 / 161,536 token，耗时 555.8s，0 非有限事件）：4 轮奖励单调稳步上升 **`0.4297 → 0.4375 → 0.4453 → 0.4531`**，KL `0.00050 → 0.00269`，`clip_fraction 0.0002–0.0004`，`grad_norm 1.51–2.08`，熵稳定在 `0.291–0.308`。针对预检观测到的 reserved 碎片（`15.03 GiB` vs allocated `10.39 GiB`），新增显式 `del logits`、`empty_cache()` 阶段清理与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- 首次正式启动 `k5n2rr6t`（本地 `outputs/grpo/grpo-train-mrl2a0d9`）在 `monitoring_start` 阶段（0 rollout）因调用 `ForgeRun.log`（应为 `log_metrics`）及缺少 `completed_compute_seconds` 键退出（失败报告已保留）。修复并同步扩充 `ForgeRun.finish_training` 在线 rollout 成本字段（430 passed，提交 `8820ae6`）后，已重新启动正式 **E1 GRPO 在线训练 + 自动 500 题同协议验证评测**：[E1-GRPO-train-gsm8k-online-s150x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/1ywve116)（ID `1ywve116`，本地 `outputs/grpo/grpo-train-bwjx0nb3`，150 rollout steps × 4 题 × 8 条 = 4,800 在线生成 × 2 迭代 = 300 优化器步，`lr=2e-6, kl_beta=0.02, clip_eps=0.2`），当前后台运行中。

### 2026-11-19：E1 GRPO 150 步在线训练与完整 500 题同协议评测验收通过（63.2%，并复现 H5 长度偏差）

- **训练 Run 完成**：[E1-GRPO-train-gsm8k-online-s150x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/1ywve116)（ID `1ywve116`，本地 `outputs/grpo/grpo-train-bwjx0nb3`）。完成 150 rollout steps（600 道唯一题、4,800 条在线生成、1,359,917 token，零方差组 421,572 token = 31.0% 完整入账）与 300 优化器步，总计算 `3,310.5s`（端到端 `3,478.1s`），峰值显存仅 **`10.26 GiB` allocated / `10.72 GiB` reserved**（0 非有限事件）。在线 `T=1.0` 奖励五段均值 `46.25% → 49.58% → 58.13% → 62.40% → 56.56%`，KL 稳定于 `0.056–0.062`，`clip_fraction 0.04%–0.15%`，格式失败率降至 `0.1%–0.4%`。末尾 Forge artifact 阶段曾因重复加入 `training.json` 报错，已修复并补齐 checkpoint `prompt_template` 血统字段（提交 `5ba7490`，3 个 checkpoint 均通过 SHA-256 校验）。
- **500 题同协议评测 Run 完成**：[E1-GRPO-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/gllenwu6)（ID `gllenwu6`，本地 `outputs/grpo/evaluation/gsm8k-validation-fz521kh3`，登记文件 [reports/runs/gllenwu6.yaml](reports/runs/gllenwu6.yaml)）：
  - 正确 **316/500 = 63.2%**（较 Initial `+1.40 pp`、较 RSFT `+2.40 pp`、较 RSFT-Matched `+3.60 pp`、较官方 SFT `+14.60 pp`，暂低于 3,697 题离线 DPO `66.0%` 差 `−2.80 pp`）。
  - 固定难度分层：Easy `93.44%`（−3.28 pp）、Medium **`80.89%`**（+2.55 pp）、Hard **`33.94%`**（+3.17 pp）。
  - **实测复现 Dr.GRPO（H5）`1/|o_i|` 长度剪刀差**：正确回答均长压短至 `251.15 tok`（Initial `266.23`、DPO `266.57`），而错误回答均长 `309.56 tok`（差值 `58.4 tok` 为六方法最大）、P95 拉长至 `494.2 tok`（DPO `454.1`）、截断升至六方法最高的 `20` 题（Initial `15`、DPO `14`），格式失败归零（`0/500`）。
- 已写入阶段笔记 [1ywve116.yaml](reports/notes/1ywve116.yaml) 与 [gllenwu6.yaml](reports/notes/gllenwu6.yaml) 并同步 Forge（含 `final_eval` 汇总回写 `1ywve116`）；重跑 `scripts/make_report.py` 生成六方法 `experiments.csv` 与 6 张 200-DPI 高清 PNG；按 P0 优先级同步更新 [learning_notes.md](reports/notes/learning_notes.md)（升级六方法总表/分层表/成本账本、新增 E1 GRPO 章节与 Mermaid 图 6、4 条工程硬细节及面试题 26–27）与 [PROJECT_PLAN.md](PROJECT_PLAN.md)。全套离线测试 **430 passed、4 skipped**，Ruff 检查与格式通过。未解决阻塞项：无。

### 2026-11-20：重写 GRPO 学习笔记，并按严格等生成预算口径启动 925 轮正式 E1 GRPO

- **学习笔记统一与可读性重写**：响应用户反馈，按前文 DPO / RSFT / RSFT-Matched 统一风格重写 [reports/notes/learning_notes.md](reports/notes/learning_notes.md) 的 E1 GRPO 章节：补齐“为什么从 DPO 走到 GRPO & 怎么工作”通俗引入、用 150 轮分段动态纯 Markdown 表替换突兀跳号的 Mermaid 图 6、补齐 500 题验证现象三栏解读表与具体数字示例拆解 Dr.GRPO 长度偏差，并将 4 条工程细节改为清晰问答体例。
- **按严格实验对比逻辑放开 GRPO 预算（`925` 轮 / `3,700` 题 / `~8.4M` 生成 token）**：
  - 用户明确指出：不限制单卡运行时间，优先保证各方法之间的严格实验可比性；150 轮（600 题 / 1.36M token）仅验证链路与长度偏差，不足以与 3,697 题 / 8.52M 采样池的 DPO 做正面主对比。
  - 更新 [configs/grpo_gsm8k_seed42.yaml](configs/grpo_gsm8k_seed42.yaml) 与 [configs/rloo_gsm8k_seed42.yaml](configs/rloo_gsm8k_seed42.yaml) 同步建立统一在线 RL 标准预算：`rollout_steps = 925`、`prompts_per_step = 4`、`group_size = 8`、`num_iterations = 2`（`3,700` 道未筛选随机训练题、`29,600` 条在线生成 ≈ `8.2M–8.5M` token、`1,850` 个优化器步，`lr = 1e-6`, `kl_beta = 0.02`, `clip_eps = 0.2`, `checkpoint_every_steps = 150`, `validation/generation_every_steps = 100`）。不提前按离线池预筛混合组，避免数据泄漏并保留在线 RL 攻克全错难题的能力。
  - 启动前检查全部通过：`ruff check .`、`ruff format --check .`、`pytest tests/test_grpo.py`（11 passed）、`train_grpo.py --dry-run` 均通过；确认 `1ywve116` 历史运行无显存/内存泄漏、Forge 重复 `training.json` 修复已合入、磁盘剩余 `791 GiB`、GPU 空闲显存 `12.7 GiB`。
- **已启动正式运行（后台执行中）**：[E1-GRPO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/i6wum5gg)（ID `i6wum5gg`，本地目录 `outputs/grpo/grpo-train-820ehmnd`，开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），已正常完成 290/290 权重加载并进入运行；训练完成后将自动执行完整 500 题同协议贪心评测并回写 Forge。历史 150 轮试跑 `1ywve116`（63.2%）保持原样不覆盖。未解决阻塞项：无。

### 2026-11-20：925 轮等生成预算正式 E1 GRPO 验收通过（69.4% 刷新全链路新高，Hard 暴涨 +14.9 pp）

- **训练 Run 完成**：[E1-GRPO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/i6wum5gg)（ID `i6wum5gg`，本地 `outputs/grpo/grpo-train-820ehmnd`，`exit code = 0`）：
  - 完成全部 `925` rollout steps（`3,700` 道未筛选唯一训练题 × `8` = `29,600` 条在线生成、**`8,843,115` 生成 token**，与离线共享采样池 `8,521,186` token 严格 1:1 等预算；零方差组消耗 `2,945,690` token = `33.3%` 完整入账）与 `1,850` 连续优化器步（`lr=1e-6, kl_beta=0.02, clip_eps=0.2, num_iterations=2`）。
  - 计算耗时 `20,472.3s`（5.69 小时：rollout `10,899.6s` + old/ref `2,035.9s` + policy_update `7,536.8s`），端到端 `20,864.3s`（5.80 小时）；全程峰值显存 **`10.31 GiB` allocated / `10.71 GiB` reserved**（`0` 次非有限 loss/梯度事件），`7` 个 checkpoint（`step-000300` 至 `step-001850`）全部落盘并通过校验。
  - 在线 `T=1.0` 奖励跨 6 段稳步攀升 `52.52% → 56.38% → 59.21% → 59.52% → 57.75% → 61.66%`；全对组升至 `26.1%`，格式失败率压至 `0.02%`，Schulman k3 KL 受控于 `0.038–0.050`，策略熵稳在 `0.22–0.27 nats` 无塌缩。
- **自动 500 题同协议验证评测 Run 完成**：[E1-GRPO-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/h4q6xteu)（ID `h4q6xteu`，本地 `outputs/grpo/evaluation/gsm8k-validation-w03dzp4a`，登记文件 [reports/runs/h4q6xteu.yaml](reports/runs/h4q6xteu.yaml)）：
  - 正确 **`347/500 = 69.4%`**（95% Wilson CI `[65.2%, 73.3%]`），`format_failure = 0`、`parse_failure = 0`、`truncated = 8`（非 SFT 全部方法最低！），总均长 `287.9 tok`、`P95 = 453.0 tok`。
  - **全部配对检验（`comparable=true`，精确双侧 McNemar）**：
    - vs Initial（`61.8%`）：**`+7.60 pp`**（84↑ / 46↓，**`p = 0.00109`**）；
    - vs DPO（`66.0%`，同 3,700 vs 3,697 题、同 ~8.5M 生成预算）：**`+3.40 pp`**（70↑ / 53↓，`p = 0.149`）；
    - vs GRPO-150 试跑（`63.2%`，600 题）：**`+6.20 pp`**（79↑ / 48↓，**`p = 0.00752 < 0.01`**）；
    - vs RSFT（`60.8%`）：**`+8.60 pp`**（85↑ / 42↓，**`p = 0.00017`**）；
    - vs RSFT-Matched（`59.6%`）：**`+9.80 pp`**（85↑ / 36↓，**`p = 9.8e-6`**）；
    - vs SFT（`48.6%`）：**`+20.80 pp`**（137↑ / 33↓，**`p = 2.9e-16`**）。
  - **固定难度分层爆发**：Easy **`96.72%`**（118/122，完全恢复基模水平）、Medium **`81.53%`**（128/157，+3.18 pp）、**Hard `45.70%`**（101/221，较 Initial **+14.93 pp** [`55↑/22↓, p=0.00022`]、较 RSFT-Matched **+17.65 pp** [`p=5.3e-6`]、较 DPO **+7.24 pp** [`46↑/30↓, p=0.085`]）。
  - **H5 长度偏差的精妙新观测**：温和学习率 `1e-6` + 925 轮长程训练稳住了正确回答长度（`268.6 tok` vs Initial `266.2` / DPO `266.6`）并把截断压至 `8` 题，但**错误回答均长仍上升至 `321.7 tok`**（错−对差 `+53.1 tok`，仍明显大于 DPO 的 `+32.3 tok` / 错解 `298.9 tok`），为同 925 轮预算的 E3 Dr.GRPO 消融留下极其清晰的对照指标。
- **报表、图表与 P0 笔记闭环**：扩展 [src/monitor/plots.py](src/monitor/plots.py) 支持 `display_label` 区分同算法不同预算运行（`GRPO-150` vs `GRPO`）及动态读取 GRPO 训练动态标题/平滑窗口；写入阶段笔记 [i6wum5gg.yaml](reports/notes/i6wum5gg.yaml) 与 [h4q6xteu.yaml](reports/notes/h4q6xteu.yaml) 并同步 Forge；重跑 `scripts/make_report.py` 生成 7 条记录 `experiments.csv` 与 6 张 200-DPI 高清 PNG；同步更新 [PROJECT_PLAN.md](PROJECT_PLAN.md) 与 P0 级 [learning_notes.md](reports/notes/learning_notes.md)。离线检查、Ruff、全套 CPU 回归测试与 `git diff --check` 验收见下文。

### 2026-11-21：第 1 步 GRPO-925 `500×8` `Pass@k` 验收通过（Pass@1 61.1%、Pass@8 88.2%），第 2 步 Dr.GRPO 925 轮已启动，第 3 步 PPO 代码就绪

- **第 1 步验收完成（`GRPO-925` `500×8` 采样 `Pass@k`）**：[E1-GRPO-eval-gsm8k-val500-n8-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/v3iwjzhk)（ID `v3iwjzhk`，本地 `outputs/grpo/evaluation/gsm8k-sampling-6vpyec2k`，登记文件 [reports/sampling_runs/v3iwjzhk.yaml](reports/sampling_runs/v3iwjzhk.yaml)）：
  - 完成 500 题 × 8 次 = 4,000 条生成（`1,184,002` token，耗时 `607.2s ≈ 1,950 tok/s`，峰值 `1.70 / 3.88 GiB`）。
  - 对比 E0.5 Initial：`Pass@1` `41.18% → 61.10%`（**`+19.92 pp`**）、`Pass@2` `57.28% → 73.56%`、`Pass@4` `70.90% → 82.30%`（4 次已反超 Initial 8 次 `81.40%`）、**`Pass@8` `81.40% → 88.20%`（`+6.80 pp`，52↑/18↓，McNemar `p = 5.85e-5`）**。
  - 全对组翻 5.15 倍（`5.2% → 26.8%`），全错组降 `36.6%`（`18.6% → 11.8%`），`T=1.0` 格式失败率从 `11.73%` 压到 **`0.125%`（5/4,000）**；Hard 难题层 `Pass@1` 翻 3 倍（`10.35% → 30.77%`）、`Pass@8` 暴涨 `+16.29 pp`（`57.92% → 74.21%`）。
  - 已写入阶段笔记 [v3iwjzhk.yaml](reports/notes/v3iwjzhk.yaml) 并同步更新 [learning_notes.md](reports/notes/learning_notes.md) 与 [PROJECT_PLAN.md](PROJECT_PLAN.md)。
- **第 2 & 3 步基础设施提前就绪（已提交推送 `e322a91`）**：
  - 扩展 `grpo_training.py` 与 `checkpoints.py` 支持 `Dr.GRPO`，新建 925 轮单变量消融配置 [configs/dr_grpo_gsm8k_seed42.yaml](configs/dr_grpo_gsm8k_seed42.yaml) 并对齐 [configs/rloo_gsm8k_seed42.yaml](configs/rloo_gsm8k_seed42.yaml)；
  - 从零实现共享主干 Value Head + 逐 token GAE（$\gamma=1.0, \lambda=0.95$）+ Clipped Value Loss 的 PPO 模块（[src/algos/ppo.py](src/algos/ppo.py)、[src/algos/ppo_training.py](src/algos/ppo_training.py)、[scripts/train_ppo.py](scripts/train_ppo.py)、[configs/ppo_gsm8k_seed42.yaml](configs/ppo_gsm8k_seed42.yaml)、[tests/test_ppo.py](tests/test_ppo.py)、[tests/integration/test_gpu_ppo.py](tests/integration/test_gpu_ppo.py)），436 passed / 5 skipped 与全部 3 个 `--dry-run` 通过；
  - 另在 `grpo_training.py` 与 `ppo_training.py` 的 `optimizer.step()` 后立即补入 `optimizer.zero_grad(set_to_none=True)`，及时释放 ~2 GiB 梯度张量以压低 Rollout 与 `ref_model` 搬上 GPU 时的峰值显存。
- **第 2a 步 `E3 Dr.GRPO` 已启动（后台运行中）**：[E3-Dr.GRPO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/12v2e9bw)（ID `12v2e9bw`，本地 `outputs/dr_grpo/dr_grpo-train-0qvpj6a9`，严格同 925 轮 / 3,700 题 × 8 / 1,850 步，`use_std_norm=false, length_norm=constant`），完成后自动衔接 500 题贪心验证评测；随后依次运行 `E3 RLOO`（925 轮）与 `E4 PPO`（2 步 GPU 集成自检 → 925 轮正式训练）。

### 2026-11-21：第 2a 步 E3 Dr.GRPO（925 轮全量）验收通过（67.0%，Easy 98.4% / Medium 86.6% 双冠），第 2b 步 E3 RLOO 925 轮已启动

- **Dr.GRPO 训练 Run 完成**：[E3-Dr.GRPO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/12v2e9bw)（ID `12v2e9bw`，本地 `outputs/dr_grpo/dr_grpo-train-0qvpj6a9`，`exit code = 0`）：
  - 完成全部 `925` 轮 / `3,700` 题 × `8` = `29,600` 生成（`8,860,357` token，零方差组 `2,975,569` token = `33.6%` 完整入账）与 `1,850` 优化器步；总计算 `20,717.0s`（5.75h）、端到端 `21,127.3s`（5.87h）；峰值显存 `9.95 GiB` allocated / `10.73 GiB` reserved（稳态仅 `5.58 GiB`），`0` 非有限事件，`gradient_clipped_steps = 0/1,850`（均范数 `0.464`），`KL = 0.023`（约为 GRPO `0.039` 的一半），在线奖励 6 段 `52.65% → 59.18%`，7 个 checkpoint 全部落盘校验。
- **自动 500 题验证评测 Run 完成**：[E3-Dr.GRPO-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/z7ebrimg)（ID `z7ebrimg`，本地 `outputs/dr_grpo/evaluation/gsm8k-validation-fqr1w6h1`，登记文件 [reports/runs/z7ebrimg.yaml](reports/runs/z7ebrimg.yaml)）：
  - 正确 **`335/500 = 67.0%`**（vs Initial **`+5.20 pp, p=0.0157`**；vs RSFT `+6.20 pp, p=0.0057`；vs RSFT-Matched `+7.40 pp, p=0.00039`；vs DPO `+1.00 pp, p=0.709`；vs GRPO-925 `-2.40 pp, p=0.299`）。
  - **极具洞察的难度分层反转**：Easy **`98.36%`**（120/122，全链路最高）、Medium **`86.62%`**（136/157，全链路最高，vs Initial `+8.28 pp, p=0.0351`、vs GRPO `+5.10 pp`）、Hard `35.75%`（79/221，vs GRPO `45.70%` 低 `-9.95 pp, p=0.0128`）——直接实证了 `1/σ` 对小方差难题组（`σ=0.33`）与大方差中等题组（`σ=0.50`）的差异化加权，以及固定 `kl_beta=0.02` 下 PG/KL 有效比例收缩约 `2.2×` 的机制。
  - 长度分布：`format_failure = 0`、`parse_failure = 1`、`truncated = 20`，正确均长 `268.9 tok`，错误均长 `316.1 tok`（较 GRPO `321.7` 下降 `-5.6 tok`）。
- 已写入阶段笔记 [12v2e9bw.yaml](reports/notes/12v2e9bw.yaml) 与 [z7ebrimg.yaml](reports/notes/z7ebrimg.yaml) 并同步 Forge，更新 `experiments.csv`、6 张高清 PNG（视觉复核通过）、`PROJECT_PLAN.md` 与 P0 [learning_notes.md](reports/notes/learning_notes.md)。
- **第 2b 步 `E3 RLOO` 已启动（后台运行中）**：[E3-RLOO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/lsmxaarv)（ID `lsmxaarv`，本地 `outputs/rloo/rloo-train-dqncfifl`，严格同 925 轮 / 3,700 题 × 8 / 1,850 步，`leave_one_out + use_std_norm=false + length_norm=per_sequence`），完成后自动衔接 500 题验证评测并接力第 3 步 `E4 PPO`。

### 2026-11-21：第 2b 步 E3 RLOO（925 轮全量）验收通过（66.6%），修复 PPO ValueHead 冷启动爆炸并启动第 3 步 E4 PPO 925 轮

- **RLOO 训练 Run 完成**：[E3-RLOO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/lsmxaarv)（ID `lsmxaarv`，本地 `outputs/rloo/rloo-train-dqncfifl`，`exit code = 0`）：
  - 完成全部 `925` 轮 / `3,700` 题 × `8` = `29,600` 生成（`8,861,332` token，零方差组 `2,913,874` token = `32.9%` 完整入账）与 `1,850` 优化器步；总计算 `20,886.4s`（5.80h）、端到端 `21,282.2s`（5.91h）；稳态显存 `5.58 GiB`，峰值 `9.95 GiB` allocated / `10.71 GiB` reserved，`0` 非有限事件，`gradient_clipped_steps = 795/1,850`（均范数 `0.942`，精准介于 GRPO `~2.2` 与 Dr.GRPO `0.464` 之间），平均 KL `0.0252`，验证采样熵 `0.3766 → 0.3061`（验证 loss `0.7164`），7 个校验 checkpoint 全部落盘。
- **自动 500 题验证评测 Run 完成**：[E3-RLOO-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/9kbz21ry)（ID `9kbz21ry`，本地 `outputs/rloo/evaluation/gsm8k-validation-tx1qjsek`，登记文件 [reports/runs/9kbz21ry.yaml](reports/runs/9kbz21ry.yaml)）：
  - 正确 **`333/500 = 66.6%`**（95% Wilson CI `[62.4%, 70.6%]`；vs Initial **`+4.80 pp, p=0.0369`**；vs RSFT `+5.80 pp, p=0.00874`；vs RSFT-Matched `+7.00 pp, p=0.00115`；vs DPO `+0.60 pp, p=0.848`；vs Dr.GRPO `-0.40 pp, p=0.919`；vs GRPO-925 `-2.80 pp, p=0.227`）。
  - **三足消融拆解到位**：Easy **`98.36%`**（120/122，与 Dr.GRPO 并列全榜第 1）、Medium `81.53%`（128/157，与 GRPO 持平）、Hard `38.46%`（85/221，与 DPO 持平，较 GRPO 低 `-7.24 pp`）；格式/解析失败双清零（`0/0`），截断 `16` 题，**P95 仅 `429.3 tok`（非 SFT 全榜最紧凑！）**，正确均长 `264.8 tok`、错误均长 `301.3 tok`（错−对差仅 `+36.5 tok`）。
  - 已同步 Forge 阶段笔记 [lsmxaarv.yaml](reports/notes/lsmxaarv.yaml) 与 [9kbz21ry.yaml](reports/notes/9kbz21ry.yaml)，重跑 `scripts/make_report.py` 生成 9 条记录 `experiments.csv` 与 6 张高清 PNG（视觉复核无遮挡），同步更新 `PROJECT_PLAN.md` 与 P0 [learning_notes.md](reports/notes/learning_notes.md)。
- **第 3 步 `E4 PPO` 2 步 GPU 自检暴露并修复重大工程坑**：
  - 首次 2 步 GPU 自检（`outputs/integration/ppo/ppo-train-abvd4hvr`）发现：Qwen2.5 末层 `RMSNorm` 隐状态 L2 范数高达数百，导致标准 `std=0.01` 线性 `ValueHead` 冷启动输出 `V_0 = -3.23 ± 2.55`、`value_loss = 3.88`、`explained_variance = -5.57`、`gradient_norm = 153–194`，在全局 `clip_grad_norm_(all_params, 1.0)` 下会把所有 Actor 策略梯度饿死近 200 倍！同时发现 280-token 长 CoT 稀疏结果奖励下 `gae_lambda = 0.95` 会使前段推理信用衰减至 `0.95^280 ≈ 5.8e-7`。
  - 修复方案（[src/algos/ppo.py](src/algos/ppo.py)、[src/algos/ppo_training.py](src/algos/ppo_training.py)、[configs/ppo_gsm8k_seed42.yaml](configs/ppo_gsm8k_seed42.yaml)、[tests/test_ppo.py](tests/test_ppo.py)、[tests/integration/test_gpu_ppo.py](tests/integration/test_gpu_ppo.py)）：① `ValueHead` 增加 FP32 L2 单位归一化 + 权重零初始化 + `init_bias = 0.5`（首步 `V_0 ≡ 0.5`、`∂L_vf/∂hidden ≡ 0` 零噪声冲击主干）；② Actor 与 Critic 参数组分别执行 `clip_grad_norm_` 并分项记录 `actor_grad_norm / critic_grad_norm`；③ 配置设为 `vf_coef = 0.1`、`critic_learning_rate = 5e-4`、Open-Reasoner-Zero 长 CoT 标准 `gamma = 1.0, gae_lambda = 1.0`（其余 925 轮 / 3,700 题 × 8 / `lr=1e-6` / `kl_beta=0.02` 与 GRPO/Dr.GRPO/RLOO 100% 严格对齐）。
  - 复跑 `pytest --run-gpu tests/integration/test_gpu_ppo.py -v` 通过（`1 passed in 19.62s`）：首步精确 `value_mean = 0.5000`、`value_loss = 0.1244`（降 31 倍）、`kl_mean = 0.0000`、`critic_grad_norm = 0.0564`（降 2,700 倍）、`actor_grad_norm = 0.0008`，峰值显存 `8.44 / 8.87 GiB`。
- **第 3 步 `E4 PPO` 925 轮正式训练已启动（后台运行中）**：[E4-PPO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/h89ssmfp)（ID `h89ssmfp`，本地 `outputs/ppo/ppo-train-8a_wz19u`），完成后将自动执行 500 题同协议验证评测并回写 Forge。

### 2026-11-22：第 3 步 E4 PPO（925 轮全量）验收通过（70.4% 突破 70% 大关登顶全榜第 1！），`1 → 2 → 3` 全量对比圆满收官

- **前序中断记录如实保留**：`h89ssmfp`（`outputs/ppo/ppo-train-8a_wz19u`）在跑完 `300/925` 轮（`2.90M` token / `6,874.9s`）写盘时，因早先服务端重启遗留的伪终端（PTY）句柄挂起，在 `transformers` 打印 `tqdm` 进度条时触发 `OSError: [Errno 5] Input/output error`（前 300 轮 `explained_variance` 已单调升至 `0.120`、`0` 非有限事件；本地目录原样保留入账）。随后加上 `TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1` 并将标准输出重定向至磁盘日志文件，保证与 GRPO/Dr.GRPO/RLOO 100% 一致的单次连续 AdamW 动量与随机种子轨迹（`1 → 925` 轮不中断）。
- **正式训练 Run 完成**：[E4-PPO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/hwbw4ib1)（ID `hwbw4ib1`，本地 `outputs/ppo/ppo-train-img_7nlx`，`exit code = 0`）：
  - 完成全部 `925` 轮 / `3,700` 道未筛选唯一训练题 × `8` = `29,600` 条在线生成（`8,682,630` token；零方差组占 `3,305,828` token = `38.1%`，PPO 不将其置零而继续产生状态依赖优势 `R_i - V_φ(s_t)` 与价值回归信号）与 `1,850` 连续优化器步。
  - **单卡耗时与显存与 GRPO 完全同级（正面修正 H8）**：总计算 `20,420.7s`（`5.67h`：rollout `10,810.5s` + old_lp/val `772.3s` + ref_lp `1,255.7s` + policy_update `7,582.2s`），端到端 `20,841.5s`（`5.79h`，GRPO 为 `5.80h`）；全程峰值显存 **`9.96 GiB` allocated / `10.71 GiB` reserved**（GRPO 为 `10.31 / 10.71 GiB`），`0` 次非有限事件，7 个 checkpoint 与 `value_heads/*.pt` 全部落盘校验。
  - **Critic Value Head 稳健收敛**：跨 6 段 150 轮，`explained_variance` 从 `0.0343 → 0.1130 → 0.1792 → 0.1532 → 0.2137 → 0.2328` 单调攀升，`value_loss` 从 `0.1186` 单调降至 `0.0874`，`value_std` 从 `0.0333` 扩至 `0.2135`；在线 `T=1.0` 奖励升至 `61.61%–61.81%`（全对组飙升至 `31.7%`），平均 KL `0.0505`，策略熵稳在 `0.24–0.28 nats`。
- **自动 500 题同协议验证评测 Run 完成**：[E4-PPO-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/h688dbb3)（ID `h688dbb3`，本地 `outputs/ppo/evaluation/gsm8k-validation-mgxjw9eb`，登记文件 [reports/runs/h688dbb3.yaml](reports/runs/h688dbb3.yaml)）：
  - 正确 **`352/500 = 70.4%`**（95% Wilson CI `[66.3%, 74.2%]`），**突破 70% 大关并刷新全项目 10 次评测最高纪录！**
  - **配对统计检验（全部 `comparable=true`，精确双侧 McNemar）**：
    - vs Initial（`61.8%`）：**`+8.60 pp`**（80↑ / 37↓，**`p = 8.72e-5 < 0.0001`**，Medium `p=0.0051` 与 Hard `p=0.0095` 双显著）；
    - vs DPO（`66.0%`，等预算）：**`+4.40 pp`**（57↑ / 35↓，**`p = 0.0280 < 0.05`**，首个单 seed 统计显著超越等预算离线 DPO 的在线 RL 方法！）；
    - vs RSFT（`60.8%`）：**`+9.60 pp`**（`p = 1.39e-5`）；vs RSFT-Matched（`59.6%`）：**`+10.80 pp`**（`p = 6.90e-7`）；
    - vs RLOO（`66.6%`）：**`+3.80 pp`**（66↑ / 47↓，`p = 0.090`，Medium `+8.28 pp, p = 0.0295`）；
    - vs Dr.GRPO（`67.0%`）：**`+3.40 pp`**（57↑ / 40↓，`p = 0.104`）；
    - vs GRPO-925（`69.4%`）：**`+1.00 pp`**（60↑ / 55↓，`p = 0.709`；Medium 层 PPO 净胜 **`+8.28 pp`** [`25↑/12↓, p = 0.0470`]，Hard 层 GRPO `45.70%` vs PPO `41.18%` [`p = 0.295`]）。
  - **难度分层与长度控制**：Easy **`98.36%`**（120/122，并列全榜第 1）、Medium **`89.81%`**（141/157，全榜第 1！较 Initial `+11.46 pp`）、Hard **`41.18%`**（91/221，全榜第 2，较 Initial `+10.41 pp`）；`format_failure = 0`、`parse_failure = 1`、`truncated = 10`；总均长 `275.7 tok`、**P95 `421.5 tok`（非 SFT 全榜最紧凑！）**，正确均长 `257.4 tok`、错误均长 `303.9 tok`。
- **图表与 P0 笔记收官**：扩展 [src/monitor/plots.py](src/monitor/plots.py) 与 [scripts/make_report.py](scripts/make_report.py) 新增第 7 张高清图表 `ppo_training_dynamics.png`（Critic 解释方差 EV 与价值损失演化）；同步 Forge 阶段笔记 [hwbw4ib1.yaml](reports/notes/hwbw4ib1.yaml) 与 [h688dbb3.yaml](reports/notes/h688dbb3.yaml)；全面更新 `PROJECT_PLAN.md` 与 P0 级 [learning_notes.md](reports/notes/learning_notes.md)。

## 当前任务的操作与验收

**`1 → 2 → 3` 全量 925 轮实验队列已 100% 完成验收：**
1. ✅ `GRPO-925` `500×8` `Pass@k` 采样评测（`v3iwjzhk`，`Pass@1 = 61.1%`、`Pass@8 = 88.2%`）。
2. ✅ `E3 Dr.GRPO`（`67.0%`）与 `E3 RLOO`（`66.6%`）双 925 轮单变量消融完成。
3. ✅ `E4 PPO`（L2 归一化 Value Head + GAE `γ=1.0, λ=1.0`）925 轮正式训练 + 500 题验证评测完成（**`70.4%` 全链路第 1**）。

**下一步可选阶段（待用户决策）：** 方案冻结后是否推进 E5–E6（关键优胜方法如 PPO / GRPO / DPO 补种子检验，或加 `--final` 解封 GSM8K `test` 1,319 题与 `MATH-500` 执行唯一一次最终盲测）。最终 test 集在用户明确指示前继续严格封存。

### 2026-11-22：扩展实现等生成预算 `E4 DAPO`（Clip-Higher + Token-Mean + 去KL + 动态采样凑批）并启动正式训练

- 按用户选择新增 GRPO 家族工业界核心进阶算法 **DAPO**：
  - [src/algos/grpo.py](src/algos/grpo.py)：扩展 `compute_grpo_loss` 支持非对称 `clip_eps_high`（Clip-Higher `[1 - ε_low, 1 + ε_high]`）与分项 `clip_low_fraction / clip_high_fraction` 监控；
  - [src/algos/grpo_training.py](src/algos/grpo_training.py)、[src/rollout/checkpoints.py](src/rollout/checkpoints.py)、[src/monitor/plots.py](src/monitor/plots.py)、[configs/dapo_gsm8k_seed42.yaml](configs/dapo_gsm8k_seed42.yaml)：注册 `DAPO` 算法，实现**严格等生成预算动态采样缓冲凑批**（`dynamic_sampling=true`：锁死与 GRPO/PPO 完全相同的 `925` 轮 × `4` 题 × `8` 条 = `3,700` 道同顺序训练题、`29,600` 条在线生成总预算，丢弃零方差组但 100% 记入生成成本，每攒满 `4` 个有效混合组执行 `num_iterations=2` 更新，并按生成预算消耗比例同步余弦学习率衰减，同时 `kl_beta=0.0` 免加载 `ref_model`）；
  - [tests/test_grpo.py](tests/test_grpo.py)：新增 Clip-Higher 非对称梯度裁剪测试与端到端等预算动态采样测试，全套离线测试 **437 passed、5 skipped**，Ruff 检查与 `--dry-run` 全部通过。
- 立即启动正式 **E4 DAPO（29,600 条等生成预算）训练 + 自动 500 题同协议验证评测**。

### 2026-11-22：等生成预算 `E4 DAPO` 验收通过（66.6%，耗时大省 24%、`T=1.0` 冲顶 63.8%，揭示 0.5B 模型无 KL 遗忘边界）

- **训练 Run 完成**：[E4-DAPO-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/nmfasw6q)（ID `nmfasw6q`，本地 `outputs/dapo/dapo-train-4barsccl`，`exit code = 0`）：
  - 完成全部 `925` 轮采样（`3,700` 道同顺序训练题 × `8` = `29,600` 条在线生成、`8,425,759` token；其中 `1,489/3,700 = 40.2%` 的零方差组共 `3,215,925` token 完整入账但跳过反向传播），攒满 `553` 个纯混合组 batch × `2` = `1,106` 优化器步。
  - **正面验证 H7 提速收益**：总计算 `15,474.8s`（`4.30h`）、端到端 **`15,888.0s`（`4.41h`）**，在严格相同 `29,600` 生成预算下较 GRPO（`5.80h`）和 PPO（`5.79h`）**节省 `1.39 小时`（提速 `24.0%`）**；峰值显存 `9.95 / 10.73 GiB`，`0` 非有限事件，7 个校验 checkpoint 落盘。
  - **在线 `T=1.0` 正确率创全榜最高**：6 段攀升 `54.56% → 58.83% → 61.71% → 62.27% → 61.33% → 63.79%`（全对组 `33.1%`、全错组压至最低 `8.7%`、截断压至 `1.89%`）；但因 `0.5B` 小模型上 `kl_beta=0.0` 无参考锚定，在线策略熵从 `0.2189` 腰斩至 `0.1076 nats`，验证采样熵从 `0.3766` 降至 `0.1813`（`-51.9%`），验证参考 loss 升至 `1.1346`。
- **自动 500 题验证评测 Run 完成**：[E4-DAPO-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/pmkw1wkv)（ID `pmkw1wkv`，本地 `outputs/dapo/evaluation/gsm8k-validation-uckgs48d`，登记文件 [reports/runs/pmkw1wkv.yaml](reports/runs/pmkw1wkv.yaml)）：
  - 正确 **`333/500 = 66.6%`**（vs Initial **`+4.80 pp, p=0.0482 < 0.05`** [`80↑/56↓`——注意**错→对新解锁数 `80↑` 与全榜第 1 的 PPO `80↑/37↓` 完全持平**！仅因 `kl_beta=0` 多出 `19` 道对→错遗忘翻转]；vs RSFT `+5.80 pp, p=0.0156`；vs RSFT-Matched `+7.00 pp, p=0.0030`；vs DPO `+0.60 pp`；vs GRPO `-2.80 pp, p=0.250`；vs PPO `-3.80 pp, p=0.099`）。
  - 分层与长度：Easy `97.54%`、Medium `82.17%`、Hard `38.46%`；`format_failure = 0`、`truncated = 11`，**错误回答均长压至全非 SFT 最低的 `289.2 tok`**（较 GRPO `321.7 tok` 大降 `-32.5 tok`，直接实锤 `token_mean` 消除了 `1/|o_i|` 错解膨胀），正解均长压短至 `238.0 tok`。
- 已同步 Forge 阶段笔记 [nmfasw6q.yaml](reports/notes/nmfasw6q.yaml) 与 [pmkw1wkv.yaml](reports/notes/pmkw1wkv.yaml)，扩展 `src/monitor/plots.py` 生成第 8 张高清 PNG `dapo_training_dynamics.png`，并更新 `PROJECT_PLAN.md` 与 P0 [learning_notes.md](reports/notes/learning_notes.md)。

### 2026-11-22：按用户要求剔除早期作废试跑记录 `GRPO-150`，收敛为 10 组严格可比正式实验

- **完成内容**：早期 600 题 / 150 轮试跑 `GRPO-150`（评测 `gllenwu6` / 训练 `1ywve116`）因预算仅为正式离线采样池与在线 RL 的 1/6，不满足跨方法严格等预算对比原则，按用户指示从版本化评测注册表与汇报体系中正式退役：
  - 移除 [reports/runs/gllenwu6.yaml](reports/runs/gllenwu6.yaml)、`reports/notes/gllenwu6.yaml`、`reports/notes/1ywve116.yaml`（本地被 Git 忽略的原始试跑目录 `outputs/grpo/grpo-train-bwjx0nb3` 原样保留于磁盘不删）；
  - 清理 [src/monitor/plots.py](src/monitor/plots.py)、[tests/test_plots.py](tests/test_plots.py)、阶段笔记（[h4q6xteu.yaml](reports/notes/h4q6xteu.yaml)、[i6wum5gg.yaml](reports/notes/i6wum5gg.yaml)、[h688dbb3.yaml](reports/notes/h688dbb3.yaml)）及 P0 [learning_notes.md](reports/notes/learning_notes.md) 中的 `GRPO-150` 条目与试跑列；
  - 重跑 `scripts/make_report.py`，重新导出 **10 条正式评测总表** `outputs/reports/experiments.csv`（`Initial`、`SFT`、`RSFT`、`RSFT-Matched`、`DPO`、`GRPO`、`Dr.GRPO`、`RLOO`、`DAPO`、`PPO`）与全部 **8 张 200-DPI 高清 PNG** 并完成视觉复核。

### 2026-11-24：统一修正顶层规则与计划文档中的“用户手写核心算法”旧表述

- **完成内容**：按用户提醒，移除早期 v1 阶段遗留在顶层指南与计划摘要中的“owner-written / 亲手手写核心算法”表述，防止后续新会话在缺少历史上下文时误以为核心算法代码由用户手写：
  - 更新 [AGENTS.md](AGENTS.md)（`Experiment Integrity & Collaboration`）、[PROJECT_PLAN.md](PROJECT_PLAN.md)（项目概述与第 4 节协作模式）及本文件顶部“上下文恢复入口 / 记录与协作规则”，明确基础设施与核心算法均由 AI 助手按原生 PyTorch 白盒“带读模式”编写实现，用户负责研究设计、严格等预算对比原则、验证器人工核对与实验决策（下方历史里程碑原始记录保持不动以忠实保留演进过程）。

### 2026-12-04：E6 封存最终盲测（`GSM8K test` 1,319 题 + 跨域 `MATH-500` 500 题）20/20 全部完成、同步私有 Forge 并收口

- **完成内容（方案冻结后按用户明确授权显式 `--final` 唯一解封）**：
  - **基础设施与封存 Manifest（提交 `55d6ec8`）**：锁定 `math-verify==0.9.0`；冻结 `GSM8K test`（`openai/gsm8k` commit `740312add88f...`，1,319 题，[gsm8k-test-740312add88f.json](data/manifests/gsm8k-test-740312add88f.json)，去重污染审计 **`0/0` 精确及 5-gram(≥0.9) 重叠**）与 `MATH-500`（`HuggingFaceH4/MATH-500` commit `6e4ed1a2a79a...`，500 题，[math500-test-6e4ed1a2a79a.json](data/manifests/math500-test-6e4ed1a2a79a.json)）；实现 [src/rewards/math_verifier.py](src/rewards/math_verifier.py)（500/500 参考答案自检通过，2s 超时、无 `eval()`、防纯文本交换律误判）、[src/eval/final_test.py](src/eval/final_test.py)、[scripts/evaluate_final.py](scripts/evaluate_final.py)（省略 `--final` 强制拒绝）、[src/monitor/final_plots.py](src/monitor/final_plots.py)、[scripts/make_final_report.py](scripts/make_final_report.py) 及 [tests/test_final_eval.py](tests/test_final_eval.py)。
  - **批大小贪心一致性核验**：在冻结 `GSM8K Val-500` 前 64 题上用 `Initial` 实测 `bs=1` vs `bs=32` 左填充贪心：`19/32 vs 18/32`（前 32 题，逐字一致 `13/32`）+ `19/32 vs 20/32`（后 32 题）= **`38/64 (59.4%) vs 38/64 (59.4%)`**，确认批量贪心统计无偏。
  - **工程健壮性修复**：
    1. 13:55 首次 `GSM8K test` 队列在服务端重启时打断了 `RSFT-Matched` JSON 写盘（留下 0 字节 `rsft_matched.yaml` 与 `gsm8k_test-rsft_matched-0wnb7fcp`）。随即将 [src/eval/final_test.py](src/eval/final_test.py) 升级为 `tmp + fsync + os.replace` 原子写盘并用 `--skip-existing` 续跑；事后比对被中断的 `0wnb7fcp`（1,319 条 `samples.jsonl` 已落盘）与重跑 `7uf_3nw0`，**双双精确命中 `647/1,319` 与 `395,400` token**（100% 确定性复现；中断成本 `+395,400` tok / `+340.6s` 已如实入账）。
    2. 修复 WSL2 下 `wandb 0.31.0` 在 `run.log(wandb.Table)` 内部懒加载新建 `public.Api` 触发 `service process is busy` 10s 超时问题（[src/monitor/forge.py](src/monitor/forge.py) 复用 `assert_private_project` 已校验的 `wandb.Api` 实例），并在 `upload_final_eval_to_forge` 显式传入 `historical=True` 与 `evaluation_seed`。
    3. 视觉复核 4 张 PNG 后，优化 [src/monitor/final_plots.py](src/monitor/final_plots.py) 中 `final_generalization_scatter.png` 密集点标签偏移与引导线，并新增动态 `y = x − 13.2 pp` Initial 偏移参考线。
  - **`GSM8K test`（1,319 题，`bs=32`，512 tok，共享指纹 `8d3ba573f678ae52...`，`reports/final_runs/gsm8k_test/*.yaml`）**：
    - **GRPO `55.04%`** (726, **`+6.44 pp`** `p=1.53e-6`, vs DPO **`+5.23 pp`** `p=7.01e-5`) | **PPO `54.59%`** (720, `+5.99 pp` `p=4.24e-6`, vs DPO **`+4.78 pp`** `p=2.05e-4`) | **DAPO `54.44%`** (718, `+5.84 pp` [`212↑/135↓`] `p=4.21e-5`, vs DPO **`+4.62 pp`** `p=1.05e-3`, **全榜最低截断 27 题 & 最短非 SFT 错解 286.5 tok**) | **Dr.GRPO `52.99%`** (699, `+4.40 pp` `p=7.88e-4`, vs DPO **`+3.18 pp`** `p=0.0174`) | **RLOO `52.16%`** (688, `+3.56 pp` `p=5.79e-3`, vs DPO `+2.35 pp` `p=0.0713`) | DPO `49.81%` (657, `+1.21 pp` `p=0.370`, **Val→Test 落差 `−16.19 pp` 最大**) | RSFT `49.66%` (655) | RSFT-Matched `49.05%` (647) | Initial `48.60%` (641, `−13.20 pp`) | SFT `35.48%` (468, **`−13.12 pp`** `p=5.76e-19`, `98.3%` 含 `<<...>>`)。
    - 前三名（GRPO / PPO / DAPO）统计打平（`p = 0.691–0.956`）；GRPO 显著高于 RLOO（`+2.88 pp, p=0.0226`）。
  - **跨域 `MATH-500`（500 题，`bs=16`，1,024 tok，共享指纹 `e0bb54ac72c7662d...`，`reports/final_runs/math500_test/*.yaml`）**：
    - **Dr.GRPO `34.80%`** (174, `+3.80 pp` `p=0.0586`, vs RSFT-M **`+6.00 pp`** `p=0.0035`, **L5 最高 `20/134=14.9%`**) | **PPO `33.60%`** (168, `+2.60 pp`, vs RSFT-M **`+4.80 pp`** `p=0.0323`, **L3 最高 `44.8%`**) | **GRPO `33.40%`** (167, `+2.40 pp`, vs RSFT-M **`+4.60 pp`** `p=0.0265`, **L4 最高 `28.9%`**) | **DAPO `33.00%`** (165, `+2.00 pp` [`59↑/49↓`], 在线 RL 最低截断 68 题) | DPO `32.40%` (162, `+1.40 pp`) | RLOO `31.60%` (158, `+0.60 pp`) | Initial `31.00%` (155) | RSFT `30.80%` (154) | RSFT-Matched `28.80%` (144) | SFT **`13.60%`** (68, **`−17.40 pp`** `p=1.02e-13`, 截断翻倍至 **`144/500=28.8%`**, `21.2%` 含 `<<...>>`)。
    - 全部 5,000 条预测审计：`parse_failure=0`、`format_failure=1`（仅 Initial）、0 条清洗后近同串误判；随机抽检 `Dr.GRPO` 20 道 `incorrect` 确认 `20/20` 为真实数学错误。
  - **跨基准排名一致性**：`Val↔Test` `ρ=0.930 / r=0.959`（去 SFT `n=9`: `0.904 / 0.879`）；`Test↔MATH-500` `ρ=0.867 / r=0.960`（去 SFT `n=9`: `0.817 / 0.767`）；`Val↔MATH-500` `ρ=0.942 / r=0.930`（去 SFT `n=9`: `0.921 / 0.855`）。
  - **完整 E6 生成成本**：正式 20 次终评 **`6,387,218` token / `8,750.8s`（`2.43h`）**（`GSM8K test` `3.675M tok / 0.94h` + `MATH-500` `2.712M tok / 1.49h`）；含中断重跑 `rsft_matched-0wnb7fcp`（`395,400 tok / 340.6s`）合计 **`6,782,618` token / `9,091.4s`（`2.53h`）**。
- **产物与验证结果**：
  - 20 条不可变注册文件 [reports/final_runs/](reports/final_runs/)（10 `gsm8k_test` + 10 `math500_test`）全部通过 SHA-256 与协议指纹校验，并 20/20 同步至私有 Forge 项目（`final-<sha16>`，`historical=True`）；原冻结验证集 `reports/runs/*.yaml` 与 `src/eval/gsm8k.py` 保持零修改。
  - 本地汇总 `outputs/reports/final_summary.csv` / `.json` 及 4 张 200-DPI 高清 PNG（`final_gsm8k_val_vs_test.png`、`final_math500_accuracy.png`、`final_math500_by_level.png`、`final_generalization_scatter.png`）均已生成并视觉复核无遮挡。
  - 已写入阶段笔记 [reports/notes/e6_final_eval.yaml](reports/notes/e6_final_eval.yaml)，同步更新 [PROJECT_PLAN.md](PROJECT_PLAN.md) 与 P0 [reports/notes/learning_notes.md](reports/notes/learning_notes.md)（含三基准总榜、Mermaid `xychart-beta`、Level/学科矩阵、五大终局发现、STAR 叙述与 OPD/偏移面试问答）。
  - 离线检查：`uv run ruff check .` 与 `uv run ruff format --check .`（88 文件）全绿，`uv run pytest -q` → **473 passed, 5 skipped**（0 GPU 模型加载）。
- **未解决事项 / 下一步可选**：主线 E0–E6 已全部收口；后续如需扩展，可优先考虑 ① 为 `GRPO / PPO / DAPO / DPO` 补跑多 seed（`43, 44`）量化跨种子方差；② 跑 `DAPO + kl_beta=0.01` 单变量消融验证“保住高解锁、压低遗忘翻转”；③ 跨容量 `1.5B LoRA` 或独立立项对比 `7B` 教师 OPD 蒸馏。

### 2026-12-05：补齐根目录门面文档 `README.md`

- **完成内容**：新增 [README.md](README.md)，汇总全项目三基准成绩单（`GSM8K Val-500` + `GSM8K test 1,319` + 跨域 `MATH-500`）、Mermaid 方法演进图、5 条核心发现（事实与待验证假设分离）、底层工程规范与实测坑点、核验过的目录结构与复现 CLI 命令、已知局限及文档导航，并如实注明 AI 白盒编写 + 带读协作模式。
- **验证结果**：核对全部脚本文件名与命令行参数、`git diff --check` 无空白错误、零密钥泄漏。

### 2026-12-05：完成 `E4 DAPO-KL`（`kl_beta=0.01`）单变量消融训练与 `Val-500` 验收（**`70.0%`**，遗忘直降 18 题！）

- **目标与单变量设计**：按用户指示补跑 `DAPO + kl_beta=0.01` 消融，检验在 `0.5B` 小模型上保留 DAPO 的 `Clip-Higher [0.8, 1.28]` + `token_mean` + 等生成预算动态采样凑批（`925` 轮 × `4` 题 × `8` 条 = `29,600` 条在线生成、`seed=42`、`lr=1e-6`）并仅加回温和 k3 KL 锚定（`kl_beta: 0.0 -> 0.01`），能否在维持高新题解锁与提速的同时压低熵收缩（`−51.9%`）与“原对变错”遗忘翻转。
- **代码与配置改动（提交 `840135a`）**：
  - 新增 [configs/dapo_kl_gsm8k_seed42.yaml](configs/dapo_kl_gsm8k_seed42.yaml)（相对 `dapo_gsm8k_seed42.yaml` 仅改 `algorithm: DAPO-KL` 与 `kl_beta: 0.01`）；
  - 更新 [src/algos/grpo_training.py](src/algos/grpo_training.py)、[src/rollout/checkpoints.py](src/rollout/checkpoints.py)、[src/monitor/plots.py](src/monitor/plots.py) 注册 `DAPO-KL`；
  - 新增回归测试 `test_dapo_kl_single_variable_ablation_and_dynamic_ref_kl` 于 [tests/test_grpo.py](tests/test_grpo.py)；离线检查 `ruff` 零告警、`pytest` **`474 passed, 5 skipped`**。
- **训练 Run 完成（`exit code = 0`）**：[E4-DAPO-KL-train-gsm8k-online-s925x4x8-ts42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/utstcs1p)（ID `utstcs1p`，本地 `outputs/dapo_kl/dapo_kl-train-l5sjpuv1`）：
  - 完成全部 `925` 轮采样（`29,600` 条在线生成、`8,618,353` tok；动态过滤 `1,439/3,700 = 38.9%` 零方差组共 `3,173,537` tok = `36.8%`，100% 计入生成成本并跳过 `old/ref/反传`），攒满 `566` 个纯混合组有效 batch × `2` = **`1,132` 优化器步**（`360` 个采样步仅缓冲跳过）。
  - **仅多 16.2 分钟，保住 `19.2%` 提速**：`ref_logprobs` 仅作用于有效混合批，耗时 `774.5s`（`12.9 min`）；总计算 `16,476.8s`（`4.58h`）、端到端 **`16,859.1s`（`4.68h`）**，比 `DAPO`（`4.41h`）仅慢 `16.2 min`，仍比 `GRPO`（`5.80h`）/`PPO`（`5.79h`）快 `1.11–1.12h`（**`-19.2%`**）；稳态 `5.58 GiB`、峰值 **`9.93 GiB allocated / 10.71 GiB reserved`**，`0` 非有限事件，7 个校验 checkpoint（`step-000208` 至 `step-001132`）全部落盘；Step 1 精确 `kl_mean == approx_kl_old_new == 0.00019320748627957982`。
  - **在线 `T=1.0` 创全榜新高 + 精准止住熵腰斩**：6 段在线奖励 `54.04% → 58.65% → 61.60% → 62.50% → 61.40% →` **`64.11%`**（超越 `DAPO 63.79%` / `GRPO 61.66%` / `PPO 61.61%`）；k3 KL 平稳收敛至 **`0.0665`**（全期均 `0.0530`）；在线末段熵稳在 **`0.2079 nats`**（近 `DAPO 0.1076` 的两倍），固定验证 4,000-tok 熵 `0.3766 →` **`0.2427`（`-35.5%`，vs `DAPO 0.1813 / -51.9%`）**，参考 loss 稳锁在 **`0.8332`**（vs `DAPO 1.1346`）。
- **自动 `GSM8K Val-500` 评测完成**：[E4-DAPO-KL-eval-gsm8k-val500-ts42-es42](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/zz3jd9o8)（ID `zz3jd9o8`，登记 [reports/runs/zz3jd9o8.yaml](reports/runs/zz3jd9o8.yaml)）：
  - 贪心 **`350/500 = 70.0%`**（95% Wilson CI `[65.84%, 73.85%]`），突破 70% 大关成为**无 Critic 在线 RL 验证集第 1**（全榜第 2，仅次于 PPO `70.4%` 2 题）！
  - **精确配对 McNemar 检验**：vs Initial **`+8.20 pp`（`79↑/38↓, p=1.89e-4`）**（Medium `p=0.0135` / Hard `p=0.0097` 双显著）；vs SFT `+21.40 pp` (`1.1e-16`)；vs RSFT `+9.20 pp` (`2.8e-5`)；vs RSFT-Matched `+10.40 pp` (`5.6e-7`)；vs DPO `+4.00 pp` (`66↑/46↓, p=0.072`)；vs DAPO **`+3.40 pp`（`74↑/57↓, p=0.162`）**；vs GRPO `+0.60 pp` (`p=0.852`)；vs PPO `−0.40 pp` (`49↑/51↓, p=0.920`)。
  - **直击假设的翻转拆解**：对比 Initial，`DAPO` 为 `80↑/56↓`，`DAPO-KL` 为 **`79↑/38↓`**（新解锁仅差 1 题，**遗忘翻转直降 18 题，几乎精确复刻 PPO `80↑/37↓`**）；此前 `29` 道“Initial=GRPO=PPO 全对、唯独 DAPO 错”的题中 **`DAPO-KL` 救回 `23/29 (79.3%)`**（如 `gsm8k-train-00457` 补回 `162×2=324`），`DAPO` 相对 Initial 退步的 56 题中救回 **`38/56 (67.9%)`**（注：`gsm8k-train-00060` 仍因算术错答 `128` 而未答对）。
  - **难度分层与长度**：Easy **`98.36%`**（120/122，并列第 1）、Medium **`87.90%`**（138/157，第 2，vs DAPO `+5.73 pp`）、Hard **`41.63%`**（92/221，第 2，vs DAPO `+3.17 pp`、微超 PPO `41.18%`）；`format_failure=0`、`parse_failure=0`、`truncated=15`；均长 `269.7 tok`（P95 `441.1`），正解从 `238.0` 恢复至 **`247.1 tok`**，错解 **`301.3 tok`**（仍较 GRPO `321.7` 短 `20.4 tok`）；独立终评 loss `0.8320`（8,000-tok 熵 `0.2893`）。
- **产物与下一步**：已写入并同步 Forge 阶段笔记 [utstcs1p.yaml](reports/notes/utstcs1p.yaml) 与 [zz3jd9o8.yaml](reports/notes/zz3jd9o8.yaml)，重跑 `scripts/make_report.py` 导出 11 组 `experiments.csv` 与 8 张高清 PNG（视觉复核通过，无遮挡），同步更新 [PROJECT_PLAN.md](PROJECT_PLAN.md)、[README.md](README.md) 与 P0 [learning_notes.md](reports/notes/learning_notes.md)。**封存测试集 `--final`（`GSM8K test` + `MATH-500`）暂未运行，待用户明确确认是否对 `DAPO-KL` 单独追加**。

### 2026-12-05：全仓库文档与记录一致性校准

- **完成内容**：核验 `HEAD == origin/main`（`b45d54a`）及全部 `reports/runs/`（11 条）、`reports/sampling_runs/`（2 条）、`reports/final_runs/`（20 条）与 12 张 PNG 后，补齐 [README.md](README.md)（首段 11 组口径、Mermaid `DAPO-KL` 节点、`runs/` 11 条注释）、[PROJECT_PLAN.md](PROJECT_PLAN.md)（封存测试集状态注记与第 11 节仓库结构树）、[reports/notes/learning_notes.md](reports/notes/learning_notes.md)（表 2 成本口径提醒、DAPO/终局 STAR 叙述与 Q32 补入 `DAPO-KL` 闭环）及本文件尾部验收条件中的细节口径差。
- **验证结果**：`git diff --cached --check` 无空白错误、所有本地 Markdown 链接存在、零密钥泄漏。

### 2026-12-05：补齐 `E6 DAPO-KL`（`kl_beta=0.01`）`--final` 双盲测（`GSM8K test 53.90%` / **跨域 `MATH-500 36.20%` 登顶全榜第 1！**），11×3 全矩阵 100% 齐平收官

- **授权与时序说明**：按用户明确授权执行 `--final` 盲测（仅评测新增 `DAPO-KL` `step-001132`，跳过其余 10 个既有模型）；主线 10 组于 2026-12-04 首次解封，本次为 2026-12-05 追加的假设驱动单变量复核（协议指纹完全一致：`gsm8k_test` `8d3ba573f678ae52...`、`math500_test` `e0bb54ac72c7662d...`）。
- **`GSM8K test`（1,319 题，`bs=32`，512 tok）**：Forge `final-3d119d6445ef1cde`，登记 [reports/final_runs/gsm8k_test/dapo_kl.yaml](reports/final_runs/gsm8k_test/dapo_kl.yaml)：
  - **`711/1,319 = 53.90%`**（95% Wilson CI `[51.21%, 56.58%]`，`fmt=0, parse=5, trunc=45, mean=281.0 tok` [正解 `252.9` / 错解 `297.8`]，耗时 `369.7s` / `370,668 tok`）。
  - 精确双侧 McNemar：vs Initial **`+5.31 pp`（`194↑/124↓, p=1.03e-4*`）**；vs DPO **`+4.09 pp`（`185↑/131↓, p=0.00281*`）**（至此 **5/6 在线 RL 显著胜 DPO**）；vs `DAPO` `−0.53 pp (p=0.743)`、vs `PPO` `−0.68 pp (p=0.639)`、vs `GRPO` `−1.14 pp (p=0.417)`（前四名统计打平）。
- **跨域 `MATH-500`（500 题，`bs=16`，1,024 tok）**：Forge `final-e5e82a3fb737ef15`，登记 [reports/final_runs/math500_test/dapo_kl.yaml](reports/final_runs/math500_test/dapo_kl.yaml)：
  - **`181/500 = 36.20%`（全 11 组第 1！）**（95% Wilson CI `[32.11%, 40.50%]`，`fmt=0, parse=0`，**截断 `59/500 = 11.8%` 全榜最低**，**均长 `504.9 tok` 非 SFT 最短** [正解 `350.4` / 错解 `494.7`]，耗时 `559.3s` / `252,468 tok`）。
  - 精确双侧 McNemar：vs Initial **`+5.20 pp`（`60↑/34↓, p=0.00955* < 0.01`，全项目唯一在 `MATH-500` 上统计显著超越 `Initial` 的模型！）**；vs RSFT `+5.40 pp (p=0.0086*)`；vs RSFT-Matched `+7.40 pp (p=4.45e-4*)`；vs RLOO `+4.60 pp (p=0.0250*)`；vs DPO `+3.80 pp (p=0.0503)`；vs DAPO `+3.20 pp (p=0.149)`。
  - 分层与抽检：`Level 2` **`61.1%`（55/90，较 Initial `+12.2 pp`）**、`Level 3` `44.8%`（并列 #1）、`Prealgebra 48.8% (#1)`、`Interm. Alg. 22.7% (#1)`、`Geometry 36.6%` & `Counting & Prob. 31.6%` 并列 #1；`0` 近同串误判，随机抽检 15 道胜出题 **15/15 真确匹配**（含 `math500-test-0179` 等价平面方程）。
- **三基准一致验证“压低遗忘翻转（`↓`）”**：`DAPO (kl=0) → DAPO-KL (kl=0.01)` 相对 `Initial` 翻转：Val `80↑/56↓ → 79↑/38↓`（救回 `38/56=67.9%`）、Test `212↑/135↓ → 194↑/124↓`（救回 `80/135=59.3%`）、MATH `59↑/49↓ → 60↑/34↓`（救回 `28/49=57.1%`）。
- **成本与产物验证**：本次追加 `623,136 tok / 928.9s (15.5 min)`；累计 22 条正式 E6 盲测 **`7,010,354 tok / 9,679.7s (2.69h)`**（含 12-04 中断 `0wnb7fcp` 总计 `7,405,754 tok / 2.78h`）。优化 [src/monitor/final_plots.py](src/monitor/final_plots.py) 中 `DAPO-KL` 散点标签偏移并重绘 4 张 11 模型高清 PNG（视觉复核零重叠）；`ruff check` / `ruff format --check`（89 文件）全绿，`pytest -q` → **474 passed, 5 skipped**；新增阶段笔记 [e6_dapo_kl_final.yaml](reports/notes/e6_dapo_kl_final.yaml)，同步更新 `README.md`、`PROJECT_PLAN.md`、`learning_notes.md` 与本文件。

### 2026-12-07：校准学习笔记与计划书中的 E6 11×3 残留旧口径

- **完成内容**：纯文档一致性修订（零代码与实验改动），清理 `DAPO-KL` 追加 `--final` 盲测（`1aec660`）后残留的 10 组 / 20 次旧口径：
  - [reports/notes/learning_notes.md](reports/notes/learning_notes.md)：同步 L10 统一协议、L37 总览导语（`5/6` 在线 RL 显著胜 DPO、域内四强统计打平、`DAPO-KL` `MATH-500 36.20% #1*` 与三基准 `↓` 遗忘下降）、L50 Mermaid `Dr.GRPO` 节点（`#1 → #2`、L5 最高）、表 B（L588）与 `DAPO-KL` 补跑段（L611）中已完成的 `--final` 状态、DAPO STAR（L640）、E6 标题/协议表/Forge 同步计数（L644–661，`11` 条共享指纹、`5,500` 条 `MATH-500` 预测、`22` 条 E6 记录）、发现 1–2（L738–742，全 `11` 组 / `6` 种在线 RL / `5/6` 胜 DPO）以及面试 Q31–Q34（L834–841）。
  - [PROJECT_PLAN.md](PROJECT_PLAN.md)：更新 `H5`（`Dr.GRPO` 居 `MATH-500` 第 2 且稳守 L5 `14.9%` 第 1）与 `H8`（`PPO` 居 `MATH-500` 第 3、L3 与 `Counting & Probability` 均与 `DAPO-KL` 并列）。
  - [README.md](README.md)：多 seed 扩展列表补入 `DAPO-KL`，文档导航补挂 [e6_dapo_kl_final.yaml](reports/notes/e6_dapo_kl_final.yaml)。
  - 保留 2026-12-04 历史首评阶段笔记 [e6_final_eval.yaml](reports/notes/e6_final_eval.yaml) 原貌不改。
- **验证结果**：`grep` 复扫 0 处残留旧口径、`git diff --check` 无空白错误、零密钥泄漏；离线测试沿用最近全绿记录（`474 passed, 5 skipped`，本次未改 Python 代码）。

**验收条件：** 全项目 E0–E6 **11×3 全矩阵（11 组 `Val-500` + 2 组 `Pass@k` + 22 条 `--final` 盲测）** 100% 落盘校验、同步私有 Forge、视觉复核 12 张高清 PNG、全套文档一致更新、离线测试 **`474 passed, 5 skipped`** 并推送至 `origin/main`。

### 2026-12-12　日常实习项目审查

- **范围**　基于 `6511052` 审查代码、复现流程和结论。核对 11 组验证集摘要与逐题文件、2 组采样摘要与逐题和难度文件的 SHA-256，全部匹配。终评仅查阅已有登记和阶段笔记。GPU 集成测试按约定跳过。
- **可复核的结果**　按 [同协议配对逻辑](src/monitor/experiments.py) 重算 Initial 到 GRPO 的 Val-500 贪心翻转，84 题转对、46 题转错。两边答案均可解析且未截断的翻转中，74 题从数值错误转对、43 题反向变化，占总净增 38 题中的 31 题。同协议 500×8 采样中，52 题从 0/8 变为至少一次答对，18 题反向变化。
- **训练实现待修**　[动态缓冲区](src/algos/grpo_training.py) 只缓存序列和优势，出队才用当时的模型重算 `old_logprobs`。用 CPU 微型模型在 3 轮中依次送入 1、2、1 个混合组（每批 2 组），复现跨更新样本的概率分母与生成时不同。核对训练指纹与 `a95122d`、`840135a` 后，按两份 `rollout_summary.jsonl` 顺序回放队列并逐轮核对 `metrics.jsonl` 优化步。DAPO 有 506/2,211 组、DAPO-KL 有 537/2,261 组在出队前经历了两次优化器更新。这些比例衡量跨版本的组数，得分影响未知。[DAPO 论文算法 1](https://arxiv.org/html/2503.14476v1)
- **复现待修**　本机默认 pytest 为 474 passed、5 skipped，Ruff 检查与格式检查通过。用相同依赖在临时目录解包 `git archive HEAD`，4 个 GRPO/PPO 测试依赖本机划分文件而失败。再设置 `CUDA_VISIBLE_DEVICES=''` 后共 6 项失败，另两项为 DPO、RSFT 的 CPU 优化器受 [loaders](tests/conftest.py) 中 CUDA 模拟影响。在临时副本里仅恢复这两项训练时的 CUDA 可用性为假，均通过。干净副本中两个报表入口即使加 `--no-plots` 也需要 `outputs/` 下的历史文件。
- **对外说明待修**　[README](README.md) 宜注明在线方法固定 29,600 条生成、实际 8.43–8.86M token，离线池 27,892 条、8.52M token。DPO 与 RSFT-Matched 对齐题目和正例，但目标函数、学习率和预热比例均有变化。GRPO 与 Dr.GRPO 同时改变标准差缩放和长度分母，难度收益的机制仍待单变量验证。
- **下一步与验收**　优先在首次更新前保存各混合组的旧策略逐 token 对数概率，加入上述跨更新回归用例，逐条核验分母和生成成本。后续用合成数据隔离离线测试，在隐藏 CUDA 的干净副本上跑通默认套件，并用版本化 YAML 提供可独立复核的成绩摘要。

### 2026-12-12　P0 动态凑批快照修复

- [训练循环](src/algos/grpo_training.py) 在本轮首次更新前计算每条保留轨迹的行为策略概率，连同序列和优势一起缓存。按发生轮次记录 old 前向耗时和输入 token，KL 参考模型仍在出队时计算。末轮同时有整批和尾批时共用采样时的权重。
- [GRPO 测试](tests/test_grpo.py) 改用合成题和临时模型清单。新增两项跨策略回归，旧实现分别有 12/48、24/60 个有效 token 超出绝对误差 1e-6，修复后全部通过。隐藏 CUDA 运行该文件共 15 项通过，核对了丢弃成本、优化步数、前向 token 和多轮概率复用。
- [学习笔记](reports/notes/learning_notes.md) 和 [README](README.md) 标明原始成绩对应的实现。GPU 训练、验证和终评得分待实测。本阶段验收范围为 CPU 数值正确性。下一阶段验收要求为隔离本地数据与 CUDA 后默认测试通过、能从 Git 登记查看结果。

### 2026-12-12　P0 清洁环境复现与 TRL 数值对齐

- [测试夹具](tests/conftest.py) 将模型加载所需的 CUDA 模拟与 CPU 优化器隔离。GRPO、PPO 端到端测试使用合成数据和临时清单。[数值对齐测试](tests/test_trl_alignment.py) 在 CPU 上直接调用开发依赖 `trl==1.20.0` 的 DPOTrainer 与 GRPOTrainer，核对 sigmoid DPO、逐序列 GRPO 的损失与输出层权重梯度。GRPO 同步关闭 TRL 的额外 KL 重要性比加权，匹配当前 k3 目标。
- [核心实验入口](scripts/run_core.sh) 串行复用正式 CLI，独立复现使用 `--no-track`。通过 `--dry-run` 和模拟子进程验证同一次运行内共享采样池、GRPO checkpoint 传递、验证集隔离。正式单卡训练待实测。
- [两种报表](src/monitor/experiments.py) 可从 Git 内 YAML 独立导出登记分数。仅凭登记导出的 CSV 单独命名并标注原始文件未验证。原始记录部分缺失时，默认严格校验仍会报错。
- 在临时目录用 Git 索引重新检出、按锁文件新建虚拟环境，运行 [本地 CI](scripts/run_ci.sh)。隐藏 CUDA、模型下载和跟踪均关闭时，Ruff 与格式检查通过，481 项通过、5 项 GPU 集成测试跳过。两个报表入口用 `--registry-only` 及默认 `--no-plots` 分别导出 13 行验证及采样登记和 22 行终评登记。下一步目标为推送与拉取请求自动执行相同检查。

### 2026-12-12　P0 持续集成

- [GitHub Actions](.github/workflows/ci.yml) 对主分支推送及拉取请求运行 `bash scripts/run_ci.sh`，使用只读仓库权限、固定版本的 checkout 和 uv。`actionlint 1.7.12` 校验通过。核心计划的 14 次调用均通过对应 CLI 的参数解析及配置路径检查。
- GitHub 已接收 `cabcf66` 与 `6d552fb`。首次推送工作流时 WSL 端 GitHub CLI 缺少 `workflow` 权限。仓库所有者在 Windows 端完成授权后，使用同一账号的 Windows GitHub CLI 凭据助手单次推送 `0ef09e0` 成功。
- [CPU checks 首次运行](https://github.com/Solost475/rl-posttraining-lab/actions/runs/48925440305) 成功。Ubuntu 24.04 的 `offline` 作业耗时 1 分 34 秒，Ruff 和 92 个文件的格式检查通过，pytest 为 481 passed、5 个 GPU 集成测试跳过。登记表导出 13 行验证及采样结果和 22 行终评结果，核心命令预览成功。P0 持续集成验收完成，后续由推送与拉取请求自动触发。

### 2026-12-12　启动修复后的 E4 DAPO 与 DAPO-KL 正式队列

- **范围与预检**　使用 `8be0b26` 的 [训练入口](scripts/train_grpo.py)、[DAPO 配置](configs/dapo_gsm8k_seed42.yaml) 和 [DAPO-KL 配置](configs/dapo_kl_gsm8k_seed42.yaml)。两次 CPU 预检均通过，各自相对历史训练的输入指纹仅 `grpo_training` 变化。共同 Initial 为 `7ae55760`，训练 6,973 题与验证 500 题的 SHA-256 已核对。两组 seed 均为 42，各采样 925 轮 × 4 题 × 8 条，含过滤组各 29,600 条。已核实 Forge 项目为 PRIVATE。
- **运行状态**　独立 tmux 会话 `dapo-fix-20261212` 串行运行两组，每组使用独立输出及日志，队列事件写入 `outputs/dapo-fix-20261212-hkr5x147/queue.jsonl`。第一组 DAPO（`kl_beta=0`）为 `outputs/dapo/dapo-train-2u63xqr0`，Forge `sb1v273x` 已确认 running。初始 500 题参考 loss 为 0.708779，与历史起点一致。
- **启动检查**　11:39 已完成 4 轮，6 次优化器更新，生成 128 条共 40,011 token，含零方差组 8,909 token。已核对前 16 道训练题的顺序和累计成本。第 2 轮只缓冲 3 组并已计入 old 前向耗时，第 3 轮再加入 2 组并更新，第 4 轮使用跨更新的余组。损失和梯度非有限事件均为 0。以上仅为启动快照。
- **下一步**　DAPO 完成后自动评测完整 Val-500，核对训练状态、生成条数及验证登记后再启动 DAPO-KL（`kl_beta=0.01`）。队列遇错停止，保留已消耗成本。验收时核对两份训练摘要、checkpoint、验证回执、协议和逐题文件哈希、私有 Forge 同步情况，按版本补记学习笔记。此次范围为训练和验证集评测。

### 2026-12-12　修正在线训练的 Forge 优化步横轴

- 核对 `sb1v273x` 的 Forge 历史与本地 `metrics.jsonl` 时发现，第 7 轮已完成 10 次优化，Forge 将采样轮号 7 覆盖到了 `train/optimizer_step`。运行中的此进程使用启动版本，已在私有 Forge 备注中标明横轴含义并回读确认。此运行逐轮真实步数以本地记录为准。
- [跟踪器](src/monitor/forge.py) 使用采样轮号控制日志顺序，保留训练器提供的优化步。已排队的 DAPO-KL 启动时将加载修复。训练公式与参数由原配置控制。[横轴回归](tests/test_experiment_tracking.py) 在旧版复现覆盖问题，修复后覆盖了多次更新和仅缓冲两种情形。Ruff、格式及 CPU 测试通过（481 passed，5 skipped）。待 DAPO-KL 启动后按同一采样轮核对本地与云端优化步。

### 2026-12-12　E4 DAPO 与 DAPO-KL 修复版训练及验证验收

- **执行状态**　北京时间 11:37:10 至 21:04:34，两组均正常退出，队列事件为 `queue_completed`，总历时 9 小时 27 分 24 秒。每组 925 轮，3,700 道唯一训练题的顺序与旧版一致，29,600 条生成。输入指纹与各自旧版的差异为 `grpo_training`。逐轮复核优化步、过滤成本，损失和梯度均为有限值。
- **DAPO**　[训练 sb1v273x](reports/notes/sb1v273x.yaml) 位于 `outputs/dapo/dapo-train-2u63xqr0`，1,082 步、7,024,216 token（含过滤 2,715,361）、3.92 h。末步 [验证 3d2iojeb](reports/notes/3d2iojeb.yaml) 从旧版的 333 题变为 336 题（65↑/62↓，p=0.859），平均长度 260.0 → 212.5 token。
- **DAPO-KL**　[训练 mcs3k0e5](reports/notes/mcs3k0e5.yaml) 位于 `outputs/dapo_kl/dapo_kl-train-f2nef2_z`，1,182 步、7,975,366 token（含过滤 2,743,125）、4.65 h。末步 [验证 3jzqji2z](reports/notes/3jzqji2z.yaml) 从旧版的 350 题变为 353 题（46↑/43↓，p=0.832），平均长度 269.7 → 247.4 token。
- **同题比较**　KL 组较无 KL 组多保留 11 道 Initial 已答对的题，多解出 6 道 Initial 原答错的题，合计净增 17 题（61↑/44↓，p=0.118）。较 PPO 多 1 题（44↑/43↓，p=1.000）。均为 seed 42，使用精确双侧 McNemar，p 值未校正。KL 组多生成 951,150 token，训练多用 43.4 分钟。
- **验收**　核验每组 7 个 checkpoint 的 SHA-256、Initial 血统、末步与验证回执关联、同题同协议、摘要与逐题文件哈希。Forge 项目为 PRIVATE，四条记录均为 finished，阶段笔记已写入并回读。DAPO 的云端横轴按采样轮解释。DAPO-KL 云端 925/925 个优化步累计值与本地逐行一致。
- **产物与边界**　[学习笔记](reports/notes/learning_notes.md) 已更新对照表、Mermaid、成本与显存、代码复盘和面试问答。运行 `uv run --locked python scripts/make_report.py` 导出 13 条验证记录和 8 张图。历史 22 条 E6 终评均属于原三基准矩阵。当前验收条件已满足，跨种子与新 checkpoint 的终评留作后续独立决定。
- **回归检查**　Ruff 检查与 92 个文件的格式通过，CPU 测试 481 通过、5 项 GPU 集成测试按约定跳过。验证登记摘要共 15 行（13 次贪心、2 次采样），新增图例用 v2 区分快照修复版。已按渲染边界检查横轴标签，校验新增文档链接和总览表中的计数、均长及准确率。

### 2026-12-17　补齐快照修复版 `DAPO v2` 与 `DAPO-KL v2` 的 E6 `--final` 双盲测（13×2 = 26/26 全同步 Forge）

- **代码与不可变注册保护**　在 [src/eval/final_test.py](src/eval/final_test.py)、[scripts/evaluate_final.py](scripts/evaluate_final.py)、[scripts/make_final_report.py](scripts/make_final_report.py)、[src/monitor/experiments.py](src/monitor/experiments.py) 与 [src/monitor/plots.py](src/monitor/plots.py) / [src/monitor/final_plots.py](src/monitor/final_plots.py) 中补充 `display_label` 独立登记与 13 方法绘图支持（[tests/test_final_eval.py](tests/test_final_eval.py) 增加不覆盖历史注册文件的回归断言），确保 2026-12-04/05 的历史 `dapo.yaml` / `dapo_kl.yaml` 保持不可变，同时修复 `make_final_report.py` 验证表按 `display_label` 索引避免同名覆盖。
- **GPU 双盲执行（RTX 5070 Ti，总耗时 27m33s，`exit code = 0`）**　按用户授权执行 4 组 `--final` 评测，随后 `scripts/make_final_report.py --sync-forge` 一次性将全部 4 条运行无损同步至私有 Forge，协议指纹 13/13 完全一致（`gsm8k_test`: `8d3ba573f678ae52...`；`math500_test`: `e0bb54ac72c7662d...`）：
  - **`DAPO v2`（`step-001082`，训练 `sb1v273x` / 验证 `3d2iojeb`）**：
    - `GSM8K Test`（[dapo_v2.yaml](reports/final_runs/gsm8k_test/dapo_v2.yaml)，Forge `final-102ef35fb760b1cf`）：**`693/1,319 = 52.54%`**（CI `[49.84%, 55.22%]`；vs Initial `+3.94 pp, p=0.00679*`；vs DPO `+2.73 pp, p=0.0510`；vs 旧版 `−1.90 pp, p=0.184`；均长 **`221.7 tok`**、截断仅 **`11/1,319 = 0.83%`** 全场最低；`292,393 tok / 292.4s`）。
    - `MATH-500`（[dapo_v2.yaml](reports/final_runs/math500_test/dapo_v2.yaml)，Forge `final-3ce86cad416b160a`）：**`175/500 = 35.00%`**（CI `[30.95%, 39.28%]`，全 13 组第 3；vs Initial `+4.00 pp, p=0.0773`；vs 旧版 `+2.00 pp, p=0.382`；截断 **`54/500 = 10.8%`** 并列最低，均长 `499.7 tok`，L5 达 **`14.9%`** 并列全场第 1；`249,850 tok / 507.5s`）。
  - **`DAPO-KL v2`（`step-001182`，训练 `mcs3k0e5` / 验证 `3jzqji2z`）**：
    - `GSM8K Test`（[dapo_kl_v2.yaml](reports/final_runs/gsm8k_test/dapo_kl_v2.yaml)，Forge `final-3c266e0fc717b0d0`）：**`715/1,319 = 54.21%`**（CI `[51.51%, 56.88%]`；vs Initial **`+5.61 pp, p=4.66e-5*`**；vs DPO **`+4.40 pp, p=6.92e-4*`**；vs 旧版 `+0.30 pp, p=0.865`；vs GRPO `−0.83 pp, p=0.570`；vs PPO `−0.38 pp, p=0.817`；均长 `257.0 tok`、截断 `28`；`338,997 tok / 324.1s`）。
    - `MATH-500`（[dapo_kl_v2.yaml](reports/final_runs/math500_test/dapo_kl_v2.yaml)，Forge `final-277a1c2dd945f0a4`）：**`180/500 = 36.00%`**（CI `[31.91%, 40.30%]`；vs Initial **`+5.00 pp, p=0.0144*`**；vs 旧版 `−0.20 pp, p=1.000`；vs RLOO `+4.40 pp, p=0.0298*`；截断 **`54/500 = 10.8%`** 并列最低、均长 **`497.4 tok`** 非 SFT 最短；Algebra `62.9%` / Counting & Prob. `34.2%` / Precalculus `21.4%` 均居全场第 1；`248,699 tok / 499.0s`）。
- **核心验证与诚实边界**　修复版再次在 3/3 基准上一致复现“温和 `kl_beta=0.01` 压低相对 Initial 的 `↓` 遗忘翻转”：`Val 45↓→34↓`（救回 `60.0%`）、`Test 152↓→125↓`（救回 `56.6%`）、`MATH 48↓→36↓`（救回 `54.2%`），排除了历史 `DAPO-KL` 领跑 `MATH-500` 由队列隐式重算 bug 造成的担忧。单种子下 `DAPO-KL v2` vs `DAPO v2` 两两差值（Val `p=0.118`、Test `p=0.233`、MATH `p=0.691`）及修复版相对各自旧版差值（`p ≥ 0.184`）均未跨过 `0.05` 阈值。全 13 组相关性：`Val↔Test ρ=0.856 / r=0.956`、`Test↔MATH ρ=0.731 / r=0.956`、`Val↔MATH ρ=0.919 / r=0.939`。
- **成本与验收**　本次 4 次评测耗时 `1,623.0s`（27.1 min）、生成 `1,129,939 tok`；累计 26 条正式 E6 终评 `8,140,293 tok / 11,302.7s (3.14h)`。新增阶段笔记 [e6_dapo_v2_final.yaml](reports/notes/e6_dapo_v2_final.yaml)，同步更新 `README.md`、`PROJECT_PLAN.md`、`reports/notes/learning_notes.md` 与本文件；重绘 4 张 13 方法终评高清 PNG；执行 `bash scripts/run_ci.sh` 全套离线 CI 验收。

### 2026-12-18　E7 奖励建模与固定候选 Best-of-N

- **已完成**　[训练入口](scripts/train_reward.py) 在 RTX 5070 Ti 使用 TRL 1.20.0、FP32 主权重与 bf16 自动混合精度，seed 42，各训练一轮 3,697 对、463 步。原配对 `5cmb4qia` 与原有 DPO 审计逐条一致；数值错解优先 `9y9azewo` 仅替换 390 个负例。两次训练耗时 274.4 和 270.7 秒，另有 2 步本地预检 6.1 秒。原配对首次汇总遗漏 cost_incomplete，补齐字段后复用同一运行补传，原始本地摘要和 checkpoint 保留。两次训练逐步损失均与私有 Forge 匹配 463/463。
- **已核验**　[排序入口](scripts/evaluate_reranking.py) 复用 Initial 和 GRPO 各 500×8 条同协议验证候选，逐条核对来源、题号、题文、解析与计分。N=8 时投票 66.2% / 76.8%，混合负例 RM 66.4% / 73.8%，数值优先 RM 63.6% / 71.6%，DPO 隐式奖励 51.8% / 63.2%。E7 未新增生成，排序耗时 278.4 秒。训练和排序三条记录均已同步；详见 [E7 记录](reports/notes/e7_reward_reranking.yaml)。
- **范围**　训练与验证题号交集为零。单一训练种子，正确性依据答案级规则。N=2、4、8 使用相同候选索引子集，未将重叠子集当作独立题目。下一步验收 E8 的真实生成、策略更新、权重传输、保存和独立验证。

### 2026-12-18　E8 单卡 verl + vLLM GRPO 32 轮流程预检

- **准备**　[隔离环境](configs/verl-requirements.txt) 为 Python 3.12.15、verl 0.10.0、vLLM 0.34.0、Ray 2.61.0、torch 2.14.0+cu130、Transformers 5.18.0。主库依赖由原 uv.lock 管理。独立环境 249 个包通过依赖检查。[入口](scripts/train_verl.py) 调用官方 `verl.trainer.main_ppo`，沿用共同 Initial、原始提示和 [数值判分](src/rewards/verl_math.py)。
- **预检成本**　WSL 上 CUDA IPC 首次传递权重失败（180.3 秒，0 条已评分）。改用 [主机共享内存](src/rollout/verl_shm.py) 后，Ray 因主存压力回收工作进程（172.4 秒，已评分 32 条共 8,851 token）。将 Adam 状态留在 GPU、参考模型使用 bf16、减小 vLLM 显存比例后两轮预检通过（145.8 秒，64 条训练与 8 条验证，共 24,020 token）。以上成本独立于后续 32 轮流程预检。
- **执行**　[配置](configs/verl_grpo_gsm8k_seed42.yaml) 为 seed 42，128 题 × 8 条，32 轮，每轮 2 次优化。运行 `outputs/e8/grpo-y7elog20` 正常退出，共 1,024 条训练生成、321,908 token，含 35 个零方差组。实测 64 次 AdamW 调用（62 次非零学习率），32 轮用时 758.7 秒，含初始化、训练前后验证等共 1,042.3 秒。单卡 FSDP 为 NO_SHARD。Actor 峰值 allocated / reserved 为 9.36 / 11.73 GiB。
- **验证**　同后端 vLLM 贪心评测从 312/500 到 313/500，44↑ / 43↓，双侧 McNemar p=1.000。重新计分 2,024 条训练与验证输出，核对题号、逐轮预算和两次完整验证。末轮 Hugging Face checkpoint 通过哈希核查和 CPU 回载，237/290 个 BF16 张量与 Initial 有字节差异。[私有 Forge](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/1d07uj45) 的 32 轮聚合损失与累计优化步均匹配。真实更新记录见 [优化器钩子](src/algos/verl_optimizer.py)。
- **结论边界**　此时完成 E7 和 E8 的 32 轮流程预检。E8 正式实验要求重新从 Initial 完成 925 轮和前后两次同后端验证。Ruff、格式与 CPU 套件通过（486 passed、5 个 GPU 集成测试按约定跳过）；GPU 实测使用 E7、E8 正式入口，详见 [学习笔记](reports/notes/learning_notes.md)。

### 2026-12-18　启动 E8 同预算 925 轮训练

- **口径更正**　此前 32 轮只覆盖主线生成预算的 3.46%，保留为短程预检。正式运行从原始 Initial 重新初始化，保留完整学习率调度。指定 `--full` 时，[启动器](scripts/train_verl.py) 从 [原生 GRPO 配置](configs/grpo_gsm8k_seed42.yaml) 读取总轮数和保存间隔，核对训练种子、组大小、每轮题数、回答上限和更新次数。仅用 `--max-steps` 时使用 8 题预检范围。
- **执行**　北京时间 10:47:41，`uv run --locked --offline python scripts/train_verl.py --full`，tmux 会话 `e8full`，队列 `outputs/e8full-zwzjs0w2/events.jsonl`，实验目录 `outputs/e8/grpo-full-q_gvt5_h`，私有 Forge `2fj60rxu`。已核对 3,700 题及顺序、500 题验证划分与模型版本，配置实读 925 轮、46 轮预热，保存间隔 150 轮。
- **验收条件**　完成 925 轮、29,600 个训练回答、1,850 次真实 AdamW 调用。核对每轮生成和计分、累计优化器步、非有限值、首末 Val-500 配对结果、权重文件及云端历史。按实际日志记录成本，另计预检。新增预算回归后本地 487 项测试通过、5 个可选 GPU 测试跳过，Ruff 和格式检查通过。
- **起点评测**　本次训练前 vLLM 贪心答对 319/500（63.8%），与 32 轮预检的初始 312/500 相比有 25 题转对、18 题转错。已核对模型版本、种子、题目与顺序、模板和验证器指纹。跨运行存在波动，每次运行使用自己的训练前评测作为基线。

### 2026-12-18　E8 单机 Ray 通信修复

- **中断与成本**　[首次运行](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/2fj60rxu) 的 GCS 日志记录所选网卡地址发生心跳超时，进程于 11:00:47 退出。本地有 18 轮完整指标，第 19 轮已生成且调用优化器。共计 608 条训练回答、197,817 token，500 条验证回答、146,197 token，38 次 AdamW 调用，耗时 731.8 秒。Forge 已核对 18 行聚合记录和摘要哈希。
- **修复与复核**　[训练子进程](scripts/train_verl.py) 使用本机回环通信。独立 Ray 启动检查确认 GCS 和 worker 均使用 `127.0.0.1`。Ruff 与格式检查通过，CPU 套件 487 项通过、5 项可选 GPU 测试跳过。重新执行 `--full`，按上述完整预算和本次第 0 轮验证验收。
- **重启**　一次 Forge 握手超时发生在启动训练之前，生成量为 0。延长 SDK 启动和请求超时后，11:09:04 从 Initial 重新执行，私有 Forge `39uvtqt4`，队列 `outputs/e8local-vkyhmkz_/events.jsonl`，实验目录 `outputs/e8/grpo-full-o230av1g`。已核对正式进程 GCS 回环地址。训练和验证两份 Parquet 与首次正式尝试逐字节相同，3,700 道训练题与历史 GRPO 全程题序一致。

### 2026-12-18　Codex 长任务退出通知

- **已接入**　原训练对话已停止轮询。独立 tmux 会话 `notify-e8local` 通过 Linux pidfd 等待 E8 队列管理进程退出，已核对绑定的 PID。退出后读取队列末条记录，通过 `codex queue --resume` 向原对话投递一次状态和目录，投递记录见 `outputs/e8local-vkyhmkz_/notification.log`。
- **验证**　用临时进程和模拟投递端验证了命令和已有队列两种模式，覆盖成功、失败、缺失或损坏的退出记录、重复启动和日志隔离。Ruff 与格式通过，CPU 测试 487 项通过，5 项 GPU 测试跳过。
- **实测**　原对话收到一次退出通知。队列先写 `returncode=0`，再写 `complete=true`，通知脚本仅读末行，显示退出码未知。核对 `events.jsonl`、`training.json` 和原始记录后确认任务成功。

### 2026-12-18　E8 正式 925 轮与两次 Val-500 验收通过

- **完成**　北京时间 17:02:54，队列 `outputs/e8local-vkyhmkz_` 成功退出。`outputs/e8/grpo-full-o230av1g` 的 3,700 道题与 E1 GRPO 顺序完全一致，训练和验证题号交集为空。925 轮中每轮 4 题 × 8 条、两次 AdamW 调用，1,850 次调用中 1,848 次学习率为正。连续轮号、各轮题号、分数、token 数与优化器序号均已核对，逐轮数值指标全部有限。
- **验证**　用[原验证器](src/rewards/verifier.py)重算全部 30,600 个回答，逐条匹配 verl 的生成、标准答案和评分记录。vLLM 贪心从 314/500 到 344/500，净增 30 题，其中 Easy +1、Medium +9、Hard +20。格式失败 8 → 0，截断 17 → 12。使用本次第 0 轮为基线，32 轮预检与中断尝试的初始分数单列。[完整统计及指纹](reports/notes/e8_verl_grpo_full.yaml)
- **成本**　训练生成 8,277,051 token，含 1,417 个零方差组的 3,029,375 token。两次验证共 275,231 token。925 轮耗时 20,831.9 秒，含框架启动、验证及退出共 21,169.4 秒。Actor 峰值 allocated / reserved 为 9.36 / 12.62 GiB。首次中断与预检另计。[学习笔记与成本账本](reports/notes/learning_notes.md)
- **产物**　第 150、300、450、600、750、900、925 轮权重已核对索引、形状和大小。末轮 CPU 回载 290 个 BF16 张量，249 个与 Initial 字节不同，前向 logits 有限。vLLM 在退出清理阶段记录引擎退出警告，末次 500 条输出及其指标均已核实。私有 Forge `39uvtqt4` 为 finished，925 行损失与累计步数、两次验证、生成成本及摘要 SHA-256 均匹配。E8 的正式训练和 Val-500 验收项已全部满足。
- **检查**　[正式记录](reports/notes/e8_verl_grpo_full.yaml) 的 25 个来源路径及 SHA-256 全部通过复核，含 7 份不同的权重文件。已更新 [README](README.md)、[计划](PROJECT_PLAN.md) 与学习笔记。Ruff、格式和差异检查通过，CPU 套件 487 项通过，5 项可选 GPU 集成测试按约定跳过。GPU 实测来自本次 `--full` 任务。

### 2026-12-18　全仓库文档与学习笔记总校准（对齐 P0 / E6 v2 / E7 / E8）

- **完成内容**：全面核验 `6511052..b84af11` 全部新增实验与工程改动后，补齐四份核心文档中残留的旧口径与目录/Q&A 缺口（纯 Markdown 修订，零代码/实验改动）：
  - [PROJECT_PLAN.md](PROJECT_PLAN.md)：同步一句话描述与最终成果（纳入 E7 TRL RM、E8 `verl + vLLM`、TRL 数值对齐与 CI）、更新 `H5` / `H8` 至 13 模型排名口径、更新平台与依赖栈表格（不再将 `vLLM` / `TRL` 标为可选或仅作对照）、补齐 E8 完成徽章与监控项、同步完整 E0–E8 仓库目录树。
  - [README.md](README.md)：校准历史三基准表脚注（`DAPO-KL` 与 `DAPO-KL v2` 为全库唯二 MATH-500 显著胜基模运行）、在工程坑点段补齐 DAPO 快照修复 / TRL 数值对齐 / GitHub Actions CI 及 E8 单卡 WSL `verl + vLLM + Ray` 四项系统排障、更新仓库结构树、局限与时序说明及文档导航（补挂 [e7_reward_reranking.yaml](reports/notes/e7_reward_reranking.yaml)、[e8_verl_grpo.yaml](reports/notes/e8_verl_grpo.yaml)、[e8_verl_grpo_full.yaml](reports/notes/e8_verl_grpo_full.yaml)，同步 39 道高频 Q&A）。
  - [reports/notes/learning_notes.md](reports/notes/learning_notes.md)：统一文首 E0–E8 协议说明；将总览 Mermaid 流程图升级覆盖 13×3（含 v2 修复版）+ E7 + E8；对齐 E6 正文计数（13 条共享指纹 / 26 条 E6 记录 / 6,500 条 MATH-500 预测与 5,500 条近同串审计范围）；补入 `v2` 与 E0–E8 全链路 STAR 串联；更新面试 Q31–Q34 并新增 **Q35–Q39**（DAPO 队列快照回归、`trl==1.20.0` 梯度对齐、E7 RM vs 投票与 DPO 隐式奖励、E8 WSL 排障与单卡 5.88h 分阶段耗时拆解——实证 vLLM 将生成砍掉 47% 但非生成环节抵消加速）；同步文末“后续可选扩展”。
  - [PROGRESS.md](PROGRESS.md)：更新顶部恢复入口至 E0–E8，在“当前任务与阶段”总表补齐 P0（快照修复/TRL 对齐/CI）、E7、E8 三行状态记录，并追加本次总校准日志。
- **验证结果**：`README.md` / `PROJECT_PLAN.md` / `learning_notes.md` 全部本地 Markdown 链接校验通过，旧口径复扫 0 命中、密钥扫描 0 命中、`git diff --check` 通过；离线运行 `uv run --locked ruff check .`、`ruff format --check .`（104 文件全绿）、`pytest -q` → **`487 passed, 5 skipped`**。

### 2026-12-18　按“人话带读风格”重构 `learning_notes.md` 新补章节（DAPO v2 / E7 / E8）

- **完成内容**：按用户反馈重构 [reports/notes/learning_notes.md](reports/notes/learning_notes.md) 的结构与行文风格（零数据删减、全部真实指标/链接/Mermaid 图完整保留）：
  - 恢复清爽文首：移除挤在 `表 0a` 前面的约 200 行审计体文本，文首只保留总览表（`表 0a` / `表 0b` + 4 条一句话速览）、全项目演进图、`表 1` 与按 E0→E8 时间顺排的 `表 2` 成本账本。
  - 顺好正文顺序并统一“先讲动机→打比方讲原理→表格带人话解读→故事式排障→STAR 复盘”带读风格：在 DAPO 章节新增独立的 **`kl_beta = 0` vs `kl_beta = 0.01` 直观正面对决**（含旧版/修复版 `v2` 双代 1v1 总表及三基准准确率/遗忘翻转双 Mermaid 图）；将“拼车算账”快照 Bug 修复 + TRL 对答案 + `v2` 三基准复核顺回 E4 DAPO 章节尾部；在 E6 后新增独立 `## E7`（阅卷老师 RM vs 多数投票）与 `## E8`（单卡 WSL2 `verl + vLLM + Ray` 四大系统坑 + 原生 HF vs vLLM 分阶段耗时对比表）；同步润色面试 Q35–Q39。
- **验证结果**：`learning_notes.md` 全部本地 Markdown 链接与 Mermaid 语法复核通过、`git diff --check` 通过、零密钥泄漏；离线测试沿用当日全绿记录（`487 passed, 5 skipped`，本次纯 Markdown 修订未改动代码）。

**验收条件：** 全项目 **E0–E6 13×3 全矩阵（13 `Val-500` + 2 `Pass@k` + 26 `--final` 盲测 + 12 PNG）** + **P0 快照修复 / TRL 数值对齐 / GitHub Actions CI** + **E7 奖励建模与 Best-of-N** + **E8 单卡 `verl + vLLM` 925 轮正式 GRPO** 全部验收同步私有 Forge，全套文档口径一致、离线检查 **`487 passed, 5 skipped`** 并推送至 `origin/main`。

### 2026-12-24　路线 B 起点核查与 E9 设计

- **起点**　已核验 `i6wum5gg` 正式 GRPO 的第 1,850 步文件与模型指纹，和贪心 `h4q6xteu`、采样 `v3iwjzhk` 一致。训练题与留出验证题无交集。旧离线池来自 Initial，E8 是更新中的策略，E9 需用冻结权重新采样。
- **只读诊断**　复核 500 题与 4,500 条历史回答。贪心答错 153 题，其中 103 题有正确采样，98 题是贪心数值错解，93 题还有采样数值错解，81 题有不同数值的采样错解。以上仅描述验证集，训练集产量待实测。
- **下一步**　实现 [E9 采样与对照协议](PROJECT_PLAN.md#路线-b从多次采样到单次答对)。先导与扩展题号互斥，逐题复核三元组、答案、长度及全部生成开销，验收后再决定扩样范围。

### 2026-12-24　E9 采样入口与分片检查通过

- **起点选择**　用同一批 500 题的历史记录对齐，Initial 和 GRPO-925 分别有 109 与 103 道贪心失败但采样命中的题，仅 35 道重合。主实验沿用 GRPO-925，后续如验证方法对起点的依赖，可以直接加载 Initial 做平行对照。[学习笔记](reports/notes/learning_notes.md#e9从多次采样到单次答对)
- **实现**　[命令](scripts/build_recovery_pool.py) 按[配置](configs/recovery_gsm8k_seed42.yaml)调用[采样模块](src/rollout/recovery.py)核验模型和题序指纹。先以批量 32 贪心解码，再对失败题以 T=1、每题 8 条采样。[筛选模块](src/algos/recovery_data.py)记录同题正例、两类错解的索引及排除原因。原始记录按独立运行目录保存，成本包含未选中的生成。
- **复核**　两次 `--dry-run` 已核验 3,700 + 512 + 2,761 题互斥并覆盖训练集，均与验证集零交集。先导题号顺序的紧凑 JSON 数组 SHA-256 为 `48b07b28c5228dbd101b5d03f0f3b3a13f63516d7d0be85b1eece2f3d6a164f6`。新增[回归测试](tests/test_recovery_pool.py)覆盖分片、指纹、错题追加采样、数值去重、长度筛选和中断成本。Ruff、格式和差异检查通过，离线 CPU 套件 490 项通过，5 项可选 GPU 测试跳过。
- **先导验收**　计划执行 `uv run --locked --offline python -I -u scripts/build_recovery_pool.py --part pilot`，任务目录 `outputs/e9/e9pilot-fd41a0e138/`。收到退出通知后，按 `512 + 8 × 贪心失败题数` 核对生成量、筛选理由、真实 token、耗时、峰值显存及私有 Forge 记录。先导只测数据产量，E10 效果另行验收。

### 2026-12-24　E9 先导验收及扩样决定

- **实测**　[先导](reports/notes/e9_recovery_pilot.yaml) 退出码 0。贪心 348/512 题答对，164 道错题各追加 8 条。115 题采样命中，80 题入选（15.625%）。共 1,824 条回答、610,202 个生成 token、365.1 秒，峰值显存 1.68 / 2.45 GiB。排除成本见[学习笔记](reports/notes/learning_notes.md#e9从多次采样到单次答对)。
- **核验**　题号、模型、原始文件指纹、逐条判分、长度及筛选索引均匹配。240 条入选回答的完整编码最长 618 token。私有 [Forge](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/qzxtj0jo) 已完成，37 批累计生成量和成本逐行一致，摘要 SHA-256 匹配。采样入口提交 `f2c987f` 的 CI 通过。
- **扩样**　按先导比例估算全量约 511 组。保持筛选条件，复用首批产物，用 `--part remainder` 采集另 2,761 题。题序和选样种子均为 42，扩展分片生成种子为 554。已复核三个分片无重叠，扩展题序紧凑 JSON 数组 SHA-256 为 `338a563e91ad903fab040fc9b1a373488798af85f817e5c6b762274f3988274f`。任务目录 `outputs/e9/e9rest-1bc533b927/`。下一次核验两片的完整性、成本和同题编码，随后冻结 E10 清单。

### 2026-12-24　E9 全量采样与三元组冻结

- **扩展**　退出码 0，2,761 题中 868 题追加采样，571 题命中，437 题入选。9,705 条回答、3,193,247 token、1,892.9 秒。私有 [Forge](https://forge.coreweave.com/wandb/solost475-harbin-institute-of-technology/rl-posttraining-lab/runs/15vkwbmh) 为 finished，196 批的逐批累计成本和摘要 SHA-256 匹配。
- **复核**　两片共 11,529 条回答逐条判分、复核题号及筛选。合计 3,803,449 token、2,258.0 秒。517 组三元组的 1,551 条回答均可编码，最长 665 token。固定 [E9 清单](reports/notes/e9_recovery_full.yaml) 中两个分片的摘要、题号及样本索引和正例文本哈希，成本及排除分解见[学习笔记](reports/notes/learning_notes.md#e9从多次采样到单次答对)。
- **下一步**　E10 让 B、C、D 独立加载同一 GRPO-925，核对 517 道题、顺序及正例，比较 C、D 的负例选择效果。主指标为 HF Val-500 同题贪心准确率，另查 103 道潜能题及 347 道原对题的表现。

### 2026-12-24　E10 受控训练与评测入口

- **实现**　[数据读取](src/algos/recovery_dataset.py)逐分片核对来源、训练集覆盖、选择索引、模板和长度，复用现有 SFT、DPO 训练循环与 HF 贪心评测。三组从同一 GRPO-925 重新载入，DPO 在更新前用该权重预计算参考概率。按 [E10 配置](configs/recovery_training_gsm8k_seed42.yaml)统一 seed 42、1 epoch、每步 8 题、学习率 5e-7，DPO β=0.1。评测登记放在 `reports/recovery/`，与 E6 分开。
- **检查**　[入口](scripts/train_recovery.py) `--dry-run --no-track` 实读同一批 517 题，逐题正例索引、顺序、编码哈希 `98525594253acd41c021fdb94803ada8ddd30d6309e4595cd974f97a0fe1ef65` 一致。两种 DPO 训练参数除名称外相同。[合成端到端测试](tests/test_recovery_pool.py)覆盖分片合并、三组优化和导出、两种负例、首步 DPO 损失及指纹篡改拒绝。Ruff、格式通过，491 项 CPU 测试通过，5 项可选 GPU 测试跳过。
- **执行与验收**　任务目录 `outputs/e10/e10-292a7ad844/`。依次执行 `rsft`、`sampled`、`greedy`，可用 `--arm` 指定单组。验收每组 65 次优化、完整末轮权重、500 份贪心回答及私有 Forge 记录。对齐原始 GRPO `h4q6xteu` 及采样 `v3iwjzhk`，报告各组转化、退化与主比较 D 对 C。E11 根据结果决定。

### 2026-12-24　E10 训练与 HF Val-500 验收

- **核查**　队列正常退出。三组同一 GRPO-925 及 517 题，训练顺序及正例编码一致，均 65 步，所有指标有限，所有步骤触发梯度裁剪。两组 DPO 的 517 对参考概率各自来自起始权重，首步损失 ln(2)、奖励间距为零。3 份 checkpoint 的权重文件哈希各异。私有 Forge 的 6 个运行均 finished，195 行训练损失、验证成本与评测指纹核对通过。`9b19b57` 的 CI 通过。
- **效果**　逐条重判 A/B/C/D 共 2,000 个回答，核对题号与协议。A 原 GRPO 347/500，B 正例微调 341，C 采样负例 344，D 贪心负例 349。主比较 D 对 C 为 42↑ / 37↓（p=0.653）。D 对 A 为 38↑ / 36↓（p=0.908）。[记录及来源](reports/notes/e10_recovery.yaml) · [分组与训练动态](reports/notes/learning_notes.md#e10对比同一模型的两种负例选择)
- **决定**　D 的纠错收益伴随更多原对转错。当前总体差异小，暂缓 E11，优先按 E12 复核 B/C/D 的 500×8 覆盖率与 C/D 的 seed 43、44 训练顺序敏感性。沿用已冻结的三元组与评测种子 42，比较 103、347 和 50 题三个固定分组。

### 2026-12-24　E12 多样本覆盖率与训练种子配置修正

- **完成**　`outputs/e12/e12-245373acd2` 前三项均退出 0。B/C/D 的 12,000 个新回答及 A 的 4,000 个历史回答全部重新判分，验证权重来源、同题同协议、各阶 Pass@k 和生成成本一致。Forge `wpq2q61m`、`47rbyz1x`、`pnp65b1x` 均 finished，摘要指纹、500 行历史长度及末行成本已核对。新增 3,608,542 token、1,808.0 秒。[学习笔记](reports/notes/learning_notes.md#e12多次采样复核)
- **中断**　首个 seed 43 任务在创建训练配置时退出 1。临时配置以 JSON 形式写入 YAML，PyYAML 将 `5e-07` 解析成字符串。此时尚未加载训练模型或生成新回答，新增训练步为 0。
- **恢复**　按原配置用 `yaml.safe_dump` 重新导出种子 43、44 的配置。四次 `--dry-run` 确认学习率为浮点数 5e-7，两组各自与 seed 42 对应的 517 条配对清单逐字节一致。只续跑 C/D 各两个训练种子，目录 `outputs/e12/e12seeds-5b970f2856`。复核各 65 步、Val-500 逐题转化及退化。评测种子固定 42。

### 2026-12-24　按用户要求停止额外种子复验

- **执行**　18:52 主动中断 seed 43 的 D 组验证，外层通知 254 对应队列 `returncode=-2`。已核对队列进程退出、tmux 会话结束、seed 44 未启动。该任务按取消归档，后续退出通知无需重试。
- **留档**　seed 43 的 C、D 两组训练均完成 65 步。C 组[完整验证记录](reports/recovery/runs/rnfqq12d.yaml)已核对，D 组仅有 261/500 题，保留已知成本并排除这组不完整的对照。
- **结论**　以 seed 42 的完整对照讲清负例来源的影响。潜能题纠错和原对题退化同时出现，优先观察两类真实解题过程。[案例与成本](reports/notes/learning_notes.md#e12多次采样复核)

### 2026-12-29　面试演示页

- 完成 [单文件离线演示](reports/interview.html)，七页覆盖方法对比、训练预算、KL、重排与逐题复盘。按 K 查询参数和 13 组结果。
- 核对 26 条终评答对数。Chromium 在 1366×768 与 390×768 下通过翻页、全屏和速查检查。Ruff 通过，CPU 491 项通过，5 项可选 GPU 测试跳过。复用历史实验，演示可直接打开。

### 2026-12-29　面试演示按性能问题重排

- [演示页](reports/interview.html) 从固定难度分组追踪得失，补齐 RLOO、Dr.GRPO 独立对照和 PPO、DAPO 的更新信号分析，工程移至附录。已核对分组和配置，标明多变量变化。
- Chromium 验证 12 页桌面与移动布局及速查。Ruff 通过，491 项 CPU 测试通过，5 项 GPU 测试跳过。可离线展示。

### 2026-12-31　复核面试叙述中的证据与归因

- [离线演示](reports/interview.html) 扩为 18 页，按参考解拟合与实际掉分、正负样本、在线优势估计、KL 与保留原对题、候选选择及再次训练展开。为便于说明价值基线，先讲 PPO 再讲 GRPO，速查保留真实训练顺序。按 K 可查看 13 组准确率及相对 Initial、DPO、GRPO 的百分点差。
- 对照训练记录核验 SFT 六点参考解指标和 DPO 末 50 步隐式奖励。按起点采样难度与题号匹配 Initial、SFT、RSFT 的历史验证输出，122 道简单题中有 27 道从对变错，RSFT 在其中答对 26 道，含 00176 换算题。RSFT 同时改变样本覆盖和长度，单独的风格效应仍待验证。
- 已核对 13 份验证逐题文件哈希及三基准 39 个答对数，复核 E7–E12 的候选范围、潜能题分组和同后端比较。Chromium 七种视口通过翻页、导航、速查差值与全屏检查，桌面页无溢出。Ruff 与格式通过，CPU 测试 491 通过、5 项 GPU 检查按约定跳过。仅复用既有记录，文件可直接离线演示。
