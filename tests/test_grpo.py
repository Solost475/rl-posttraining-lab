"""GRPO / RLOO / Dr.GRPO 离线 CPU 单元测试与参照公式数值对齐。"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from algos import grpo_training
from algos.grpo import (
    compute_group_advantages,
    compute_grpo_loss,
    compute_kl_k3,
    compute_per_token_logprobs,
    require_grpo_core,
)
from algos.grpo_training import load_grpo_config, run_grpo
from algos.sft import build_response_labels
from eval.gsm8k import load_evaluation_config
from monitor.sft_monitor import SFTMonitoringConfig
from rollout.checkpoints import read_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_require_grpo_core_passes() -> None:
    require_grpo_core()


def test_group_advantages_grpo_and_zero_variance_safety() -> None:
    rewards = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],  # 2/4 mixed: mean=0.5, std=0.5 -> +1, -1, +1, -1
            [1.0, 1.0, 1.0, 1.0],  # all correct -> strictly 0
            [0.0, 0.0, 0.0, 0.0],  # all wrong -> strictly 0
            [1.0, 0.0, 0.0, 0.0],  # 1/4 mixed: mean=0.25, std=sqrt(3)/4
        ]
    )
    adv, stats = compute_group_advantages(
        rewards, advantage_mode="group_mean", use_std_norm=True, eps=1e-8
    )
    assert torch.allclose(adv[0], torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-6)
    assert torch.equal(adv[1], torch.zeros(4))
    assert torch.equal(adv[2], torch.zeros(4))
    expected_std = math.sqrt(3.0) / 4.0
    expected_row3 = torch.tensor([0.75, -0.25, -0.25, -0.25]) / (expected_std + 1e-8)
    assert torch.allclose(adv[3], expected_row3, atol=1e-6)

    assert stats["zero_variance_groups"] == 2
    assert stats["effective_groups"] == 2
    assert stats["all_correct_groups"] == 1
    assert stats["all_wrong_groups"] == 1
    assert math.isclose(float(stats["zero_variance_group_fraction"]), 0.5)
    assert math.isclose(float(stats["effective_group_fraction"]), 0.5)


def test_group_advantages_rloo_leave_one_out_identity() -> None:
    rewards = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
    adv, _ = compute_group_advantages(
        rewards, advantage_mode="leave_one_out", use_std_norm=False
    )
    # Row 0: r=[1,0,0,1], LOO baselines = [1/3, 2/3, 2/3, 1/3] -> A = [2/3, -2/3, -2/3, 2/3]
    assert torch.allclose(
        adv[0], torch.tensor([2 / 3, -2 / 3, -2 / 3, 2 / 3]), atol=1e-6
    )
    # Row 1: r=[1,0,0,0], LOO baselines = [0, 1/3, 1/3, 1/3] -> A = [1, -1/3, -1/3, -1/3]
    assert torch.allclose(
        adv[1], torch.tensor([1.0, -1 / 3, -1 / 3, -1 / 3]), atol=1e-6
    )

    # 代数恒等式：RLOO 精确等于 G/(G-1) * (r - mean(r))
    grpo_no_std, _ = compute_group_advantages(
        rewards, advantage_mode="group_mean", use_std_norm=False
    )
    assert torch.allclose(adv, (4.0 / 3.0) * grpo_no_std, atol=1e-6)


def test_group_advantages_update_signs_ablations() -> None:
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    pos, _ = compute_group_advantages(
        rewards,
        advantage_mode="group_mean",
        use_std_norm=True,
        update_signs="positive_only",
    )
    neg, _ = compute_group_advantages(
        rewards,
        advantage_mode="group_mean",
        use_std_norm=True,
        update_signs="negative_only",
    )
    assert torch.allclose(pos, torch.tensor([[1.0, 0.0, 1.0, 0.0]]), atol=1e-6)
    assert torch.allclose(neg, torch.tensor([[0.0, -1.0, 0.0, -1.0]]), atol=1e-6)


def test_per_token_logprobs_and_entropy_match_reference_formula() -> None:
    torch.manual_seed(7)
    # 故意让 EOS(2) 与 PAD(2) 同 ID，验证按位置 mask 保留回答末尾真实 EOS 而屏蔽右侧 PAD。
    input_ids = torch.tensor([[5, 6, 3, 4, 2, 2], [5, 7, 1, 2, 2, 2]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
    prompt_lengths = torch.tensor([2, 2])
    labels = build_response_labels(input_ids, attention_mask, prompt_lengths)

    logits = torch.randn(2, 6, 11, requires_grad=True)
    temperature = 0.8
    logps, valid_mask, entropy = compute_per_token_logprobs(
        logits, labels, temperature=temperature, compute_entropy=True
    )
    assert entropy is not None
    assert valid_mask[0].tolist() == [False, True, True, True, False]
    assert valid_mask[1].tolist() == [False, True, True, False, False]

    # 对照显式 log_softmax(logits / T) + gather
    ref_log_probs = F.log_softmax(logits[:, :-1, :].float() / temperature, dim=-1)
    safe_targets = torch.clamp(labels[:, 1:], min=0)
    gathered = ref_log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(
        -1
    )
    ref_expected = torch.where(valid_mask, gathered, torch.zeros_like(gathered))
    assert torch.allclose(logps, ref_expected, atol=1e-6)

    # 对照显式 Shannon 熵 -Σ p log p
    probs = torch.exp(ref_log_probs)
    ref_entropy = -(probs * ref_log_probs).sum(dim=-1)
    ref_entropy = torch.where(valid_mask, ref_entropy, torch.zeros_like(ref_entropy))
    assert torch.allclose(entropy, ref_entropy, atol=1e-6)


def test_kl_k3_nonnegative_and_exact_gradient() -> None:
    policy_lp = torch.tensor([-2.5, -0.3, -1.0, -4.0], requires_grad=True)
    ref_lp = torch.tensor([-1.5, -0.3, -2.2, -3.1])
    kl = compute_kl_k3(policy_lp, ref_lp)
    assert (kl >= -1e-7).all().item()
    assert abs(float(kl[1].item())) < 1e-7

    kl.sum().backward()
    # d/d(logπ_θ) [exp(logπ_ref - logπ_θ) - (logπ_ref - logπ_θ) - 1] = 1 - exp(logπ_ref - logπ_θ)
    expected_grad = 1.0 - torch.exp(ref_lp - policy_lp.detach())
    assert policy_lp.grad is not None
    assert torch.allclose(policy_lp.grad, expected_grad, atol=1e-6)


@pytest.mark.parametrize("length_norm", ["per_sequence", "constant", "token_mean"])
def test_grpo_loss_numerical_alignment_and_clip_activation(length_norm: str) -> None:
    # 构造 2 条不同长度的序列：seq0 有 2 个 token（A=+1.0），seq1 有 4 个 token（A=-1.0）。
    mask = torch.tensor(
        [
            [True, True, False, False],
            [True, True, True, True],
        ]
    )
    old_lp = torch.tensor(
        [
            [-1.0, -1.0, 0.0, 0.0],
            [-1.0, -1.0, -1.0, -1.0],
        ]
    )
    ref_lp = old_lp - 0.1
    # 故意让 seq0[0] 触发正优势上界裁剪 (ratio = exp(0.5) ≈ 1.6487 > 1.2)，
    # seq0[1] 未触发裁剪 (ratio = exp(-0.4) ≈ 0.6703 < 0.8，但 A>0 时悲观下界取未裁剪的 surr1!)，
    # seq1[0] 触发负优势下界裁剪 (ratio = exp(-0.5) ≈ 0.6065 < 0.8，A<0 时悲观下界取 clipped 0.8!)。
    policy_lp = torch.tensor(
        [
            [-0.5, -1.4, 0.0, 0.0],
            [-1.5, -1.0, -0.9, -1.1],
        ],
        requires_grad=True,
    )
    adv = torch.tensor([1.0, -1.0])
    clip_eps = 0.2
    kl_beta = 0.05
    const_len = 8

    loss, metrics = compute_grpo_loss(
        policy_lp,
        old_lp,
        mask,
        adv,
        ref_logprobs=ref_lp,
        clip_eps=clip_eps,
        kl_beta=kl_beta,
        length_norm=length_norm,  # type: ignore[arg-type]
        constant_norm_length=const_len if length_norm == "constant" else None,
    )

    # 独立参照公式验证
    ratio = torch.exp(policy_lp.detach() - old_lp)
    surr1 = ratio * adv[:, None]
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[:, None]
    pg = -torch.minimum(surr1, surr2)
    kl = torch.exp(ref_lp - policy_lp.detach()) - (ref_lp - policy_lp.detach()) - 1.0
    per_tok = (pg + kl_beta * kl) * mask.float()
    if length_norm == "per_sequence":
        expected = (per_tok.sum(dim=1) / mask.float().sum(dim=1)).mean()
    elif length_norm == "constant":
        expected = (per_tok.sum(dim=1) / float(const_len)).mean()
    else:
        expected = per_tok.sum() / mask.float().sum()

    assert torch.allclose(loss.detach(), expected, atol=1e-6)
    # 总共 6 个有效 token，恰好 2 个（seq0[0] 和 seq1[0]）触发了悲观下界裁剪 -> 2/6
    assert math.isclose(metrics["clip_fraction"], 2.0 / 6.0, rel_tol=1e-6)

    # 验证被裁剪位置（无 KL 时）梯度严格为 0
    policy_lp_nocl = policy_lp.detach().clone().requires_grad_(True)
    loss_nocl, _ = compute_grpo_loss(
        policy_lp_nocl,
        old_lp,
        mask,
        adv,
        clip_eps=clip_eps,
        kl_beta=0.0,
        length_norm=length_norm,  # type: ignore[arg-type]
        constant_norm_length=const_len if length_norm == "constant" else None,
    )
    loss_nocl.backward()
    assert policy_lp_nocl.grad is not None
    assert abs(float(policy_lp_nocl.grad[0, 0].item())) == 0.0  # clipped (A>0, r>1+eps)
    assert float(policy_lp_nocl.grad[0, 1].item()) < 0.0  # NOT clipped (A>0, r<1-eps)
    assert abs(float(policy_lp_nocl.grad[1, 0].item())) == 0.0  # clipped (A<0, r<1-eps)
    assert float(policy_lp_nocl.grad[1, 1].item()) > 0.0  # NOT clipped (A<0, r=1.0)


def test_dr_grpo_constant_length_norm_removes_wrong_length_dilution() -> None:
    """复现 Dr.GRPO 论文核心洞见：per_sequence 稀释长错回答单 token 惩罚，constant 消除该偏差。"""
    mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    old_lp = torch.full((2, 4), -1.0)
    adv = torch.tensor([-1.0, -1.0])

    # per_sequence：2 token 错答 vs 4 token 错答，长错答的单 token 梯度仅为短错答一半
    p1 = old_lp.clone().requires_grad_(True)
    loss_seq, _ = compute_grpo_loss(
        p1, old_lp, mask, adv, kl_beta=0.0, length_norm="per_sequence"
    )
    loss_seq.backward()
    assert p1.grad is not None
    assert math.isclose(
        float(p1.grad[0, 0].item()), 2.0 * float(p1.grad[1, 0].item()), rel_tol=1e-6
    )

    # constant (Dr.GRPO)：无论错答长短，每个 token 承受完全相同的惩罚梯度
    p2 = old_lp.clone().requires_grad_(True)
    loss_const, _ = compute_grpo_loss(
        p2,
        old_lp,
        mask,
        adv,
        kl_beta=0.0,
        length_norm="constant",
        constant_norm_length=8,
    )
    loss_const.backward()
    assert p2.grad is not None
    assert math.isclose(
        float(p2.grad[0, 0].item()), float(p2.grad[1, 0].item()), rel_tol=1e-6
    )


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 32

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        return_dict: bool = False,
    ) -> list[int]:
        del add_generation_prompt, return_dict
        assert tokenize is True
        # 用文本长度构造稳定的非空 token ID 序列（范围 2..30）
        base = [2 + (ord(ch) % 25) for ch in messages[0]["content"][:6]]
        if len(messages) > 1:
            base += [2 + (ord(ch) % 25) for ch in messages[1]["content"][:4]] + [1]
        return base

    def save_pretrained(self, directory: Path) -> None:
        (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _tiny_loader(
    _manifest_path: Path,
) -> tuple[dict[str, Any], Any, Qwen2ForCausalLM]:
    tiny_cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=1,
    )
    model = Qwen2ForCausalLM(tiny_cfg)
    return {}, _TinyTokenizer(), model


def test_run_grpo_cpu_end_to_end_with_monitoring_and_checkpoints(
    tmp_path: Path,
    sft_bundle: dict[str, Path],
) -> None:
    config = load_grpo_config(PROJECT_ROOT / "configs" / "grpo_gsm8k_seed42.yaml")
    config = replace(
        config,
        tracking_config=None,
        evaluation_config=sft_bundle["evaluation"],
        prompts_per_step=2,
        group_size=2,
        rollout_steps=2,
        max_new_tokens=8,
        num_iterations=2,
        kl_beta=0.04,
        filter_zero_variance=True,
        gradient_checkpointing=False,
        ref_model_offload_to_cpu=False,
        checkpoint_every_steps=0,
        monitoring=SFTMonitoringConfig(
            evaluate_on_start=True,
            validation_every_steps=1,
            validation_limit=2,
            generation_every_steps=0,
            final_evaluation=False,
        ),
    )

    # 第 1 步全错（零方差，应跳过更新但完整记账 rollout 成本）；第 2 步混合组（执行 2 次迭代更新）。
    call_counter = {"n": 0}

    # 合成题的参考答案均为 5。
    def _smart_rollout(
        _tok: Any, _model: Any, prompts: list[str], cfg: Any, _device: torch.device
    ) -> list[list[dict[str, Any]]]:
        call_counter["n"] += 1
        step_id = call_counter["n"]
        groups: list[list[dict[str, Any]]] = []
        for _ in prompts:
            if step_id == 1:
                texts = ["\\boxed{-999999}"] * cfg.group_size
            else:
                texts = [r"\boxed{5}", "\\boxed{-999999}"]
            groups.append(
                [
                    {
                        "generated_text": txt,
                        "truncated": False,
                        "completion_token_ids": [5, 6, 7, 1],
                    }
                    for txt in texts
                ]
            )
        return groups

    summary = run_grpo(
        config,
        tmp_path / "grpo_out",
        limit=4,
        max_steps=2,
        model_loader=_tiny_loader,
        rollout_fn=_smart_rollout,
    )
    assert summary["status"] == "completed"
    assert summary["rollout_steps_completed"] == 2
    assert summary["skipped_zero_variance_steps"] == 1
    assert summary["optimizer_steps"] == 2  # 仅第 2 步执行 2 次策略迭代
    assert summary["rollout_generations_total"] == 8
    assert summary["rollout_tokens_total"] == 32
    assert summary["zero_variance_rollout_tokens_total"] == 16  # 零方差成本完整入账
    assert "completed_compute_seconds" in summary
    assert summary["completed_compute_seconds"] >= 0.0

    metrics_lines = [
        json.loads(line)
        for line in (Path(summary["run_directory"]) / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(metrics_lines) == 2
    assert metrics_lines[0]["train/skipped_zero_variance_step"] == 1
    assert metrics_lines[1]["train/skipped_zero_variance_step"] == 0
    assert metrics_lines[1]["train/reward_mean"] == 0.5
    assert "train/policy_entropy" in metrics_lines[1]

    # Checkpoint 血统与 SHA-256 校验必须通过
    ckpt_manifest = (
        Path(summary["run_directory"]) / summary["final_checkpoint"] / "checkpoint.json"
    )
    verified = read_checkpoint(ckpt_manifest, sft_bundle["initial"])
    assert verified["algorithm"] == "GRPO"
    assert verified["optimizer_step"] == 2
    assert (
        verified["provenance"]["prompt_template"]
        == load_evaluation_config(config.evaluation_config).prompt_template
    )


def test_dapo_clip_higher_and_equal_budget_dynamic_sampling(
    tmp_path: Path, sft_bundle: dict[str, Path]
) -> None:
    """验证 DAPO 两大新增机制：① Clip-Higher 非对称裁剪 [0.8, 1.28]；② 等生成预算动态采样凑批。"""
    mask = torch.tensor([[True, True], [True, True]])
    old_lp = torch.zeros((2, 2))
    # seq0 (A=+1): ratio = [1.25, 1.35] -> 在 clip_eps_high=0.28 下，1.25 不被裁剪、1.35 被裁剪！
    # seq1 (A=-1): ratio = [0.75, 0.85] -> 在 clip_eps=0.20 下，0.75 被裁剪、0.85 不被裁剪！
    pol_lp = torch.log(torch.tensor([[1.25, 1.35], [0.75, 0.85]])).requires_grad_(True)
    adv = torch.tensor([1.0, -1.0])

    loss, metrics = compute_grpo_loss(
        pol_lp,
        old_lp,
        mask,
        adv,
        clip_eps=0.2,
        clip_eps_high=0.28,
        kl_beta=0.0,
        length_norm="token_mean",
    )
    loss.backward()
    assert pol_lp.grad is not None
    assert float(pol_lp.grad[0, 0].item()) < 0.0  # ratio=1.25 <= 1.28, 保留正梯度！
    assert abs(float(pol_lp.grad[0, 1].item())) == 0.0  # ratio=1.35 > 1.28, 被裁剪！
    assert abs(float(pol_lp.grad[1, 0].item())) == 0.0  # ratio=0.75 < 0.80, 被裁剪！
    assert float(pol_lp.grad[1, 1].item()) > 0.0  # ratio=0.85 >= 0.80, 保留负梯度！
    assert math.isclose(metrics["clip_high_fraction"], 0.25, rel_tol=1e-6)
    assert math.isclose(metrics["clip_low_fraction"], 0.25, rel_tol=1e-6)
    assert math.isclose(metrics["clip_fraction"], 0.50, rel_tol=1e-6)

    # 端到端检验 DAPO 等预算动态缓冲凑批（prompts_per_step=2, rollout_steps=2, 共 4 题 × 2 条 = 8 生成）：
    # 第 1 步：1 题混合 + 1 题全错 -> 仅缓冲 1 组（不足 2 组，跳过更新）；
    # 第 2 步：1 题混合 + 1 题全对 -> 凑齐 2 个有效混合组，触发 1 批 × 2 次迭代 = 2 个 optimizer_step！
    dapo_cfg = load_grpo_config(PROJECT_ROOT / "configs" / "dapo_gsm8k_seed42.yaml")
    dapo_cfg = replace(
        dapo_cfg,
        tracking_config=None,
        evaluation_config=sft_bundle["evaluation"],
        prompts_per_step=2,
        group_size=2,
        rollout_steps=2,
        max_new_tokens=8,
        num_iterations=2,
        gradient_checkpointing=False,
        checkpoint_every_steps=0,
        monitoring=SFTMonitoringConfig(
            evaluate_on_start=False,
            validation_every_steps=0,
            generation_every_steps=0,
            final_evaluation=False,
        ),
    )

    step_Box = {"s": 0}

    def _dapo_rollout(
        _tok: Any, _model: Any, prompts: list[str], _cfg: Any, _device: torch.device
    ) -> list[list[dict[str, Any]]]:
        step_Box["s"] += 1
        groups: list[list[dict[str, Any]]] = []
        for p_idx in range(len(prompts)):
            if p_idx == 0:
                texts = [r"\boxed{5}", "\\boxed{-999999}"]  # mixed
            elif step_Box["s"] == 1:
                texts = ["\\boxed{-999999}", "\\boxed{-999999}"]  # all wrong
            else:
                texts = [r"\boxed{5}", r"\boxed{5}"]  # all right
            groups.append(
                [
                    {
                        "generated_text": t,
                        "truncated": False,
                        "completion_token_ids": [5, 6, 7, 1],
                    }
                    for t in texts
                ]
            )
        return groups

    summary = run_grpo(
        dapo_cfg,
        tmp_path / "dapo_out",
        limit=4,
        max_steps=2,
        model_loader=_tiny_loader,
        rollout_fn=_dapo_rollout,
    )
    assert summary["status"] == "completed"
    assert summary["algorithm"] == "DAPO"
    assert summary["rollout_generations_total"] == 8  # 全部 8 条生成完整记账
    assert summary["zero_variance_rollout_tokens_total"] == 16  # 2 个零方差组完整入账
    assert summary["discarded_zero_variance_groups"] == 2
    assert summary["dynamic_update_batches"] == 1  # 凑满 2 个混合组触发 1 批更新
    assert summary["optimizer_steps"] == 2  # 1 批 × num_iterations=2
    assert summary["skipped_zero_variance_steps"] == 1  # 第 1 步仅缓冲未更新

    ckpt = read_checkpoint(
        Path(summary["run_directory"])
        / summary["final_checkpoint"]
        / "checkpoint.json",
        sft_bundle["initial"],
    )
    assert ckpt["algorithm"] == "DAPO"


def test_dapo_kl_single_variable_ablation_and_dynamic_ref_kl(
    tmp_path: Path, sft_bundle: dict[str, Path]
) -> None:
    """验证 DAPO-KL 配置相对 DAPO 仅改变 algorithm 与 kl_beta=0.01，且动态采样 + ref KL 端到端正常。"""
    from dataclasses import asdict

    base_cfg = load_grpo_config(PROJECT_ROOT / "configs" / "dapo_gsm8k_seed42.yaml")
    kl_cfg = load_grpo_config(PROJECT_ROOT / "configs" / "dapo_kl_gsm8k_seed42.yaml")
    base_dict = asdict(base_cfg)
    kl_dict = asdict(kl_cfg)
    diffs = {k for k in base_dict if base_dict[k] != kl_dict[k]}
    assert diffs == {"path", "algorithm", "kl_beta"}
    assert kl_cfg.algorithm == "DAPO-KL"
    assert math.isclose(kl_cfg.kl_beta, 0.01, rel_tol=0.0, abs_tol=1e-12)

    tiny_cfg = replace(
        kl_cfg,
        tracking_config=None,
        evaluation_config=sft_bundle["evaluation"],
        prompts_per_step=2,
        group_size=2,
        rollout_steps=2,
        max_new_tokens=8,
        num_iterations=1,
        gradient_checkpointing=False,
        checkpoint_every_steps=0,
        monitoring=SFTMonitoringConfig(
            evaluate_on_start=False,
            validation_every_steps=0,
            generation_every_steps=0,
            final_evaluation=False,
        ),
    )
    state = {"s": 0}

    def _rollout(
        _tok: Any, _model: Any, prompts: list[str], _cfg: Any, _device: torch.device
    ) -> list[list[dict[str, Any]]]:
        state["s"] += 1
        groups: list[list[dict[str, Any]]] = []
        for p_idx in range(len(prompts)):
            if p_idx == 0:
                texts = [r"\boxed{5}", "\\boxed{-999999}"]
            elif state["s"] == 1:
                texts = ["\\boxed{-999999}", "\\boxed{-999999}"]
            else:
                texts = [r"\boxed{5}", r"\boxed{5}"]
            groups.append(
                [
                    {
                        "generated_text": t,
                        "truncated": False,
                        "completion_token_ids": [5, 6, 7, 1],
                    }
                    for t in texts
                ]
            )
        return groups

    summary = run_grpo(
        tiny_cfg,
        tmp_path / "dapo_kl_out",
        limit=4,
        max_steps=2,
        model_loader=_tiny_loader,
        rollout_fn=_rollout,
    )
    assert summary["status"] == "completed"
    assert summary["algorithm"] == "DAPO-KL"
    assert summary["dynamic_update_batches"] == 1
    assert summary["skipped_zero_variance_steps"] == 1
    assert summary["optimizer_steps"] == 1
    assert summary["ref_logprobs_seconds_total"] > 0.0
    # 第 1 步仅缓冲跳过，不应产生 ref 前向；第 2 步首次更新时 policy == old == ref，KL 应精确为 0。
    last_metrics = summary["last_completed_step_metrics"]
    assert abs(last_metrics["train/kl_mean"]) < 1e-6
    assert abs(last_metrics["train/ratio_mean"] - 1.0) < 1e-6
    assert Path(summary["run_directory"]).name.startswith("dapo_kl-train-")

    ckpt = read_checkpoint(
        Path(summary["run_directory"])
        / summary["final_checkpoint"]
        / "checkpoint.json",
        sft_bundle["initial"],
    )
    assert ckpt["algorithm"] == "DAPO-KL"


@pytest.mark.parametrize(("method", "last_mixed"), [("dapo", 1), ("dapo_kl", 2)])
def test_dapo_keeps_generation_logprobs_across_optimizer_steps(
    sft_bundle: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    last_mixed: int,
) -> None:
    # 每批 2 组，前两轮收集 1+2 组。第 3 组必须带着更新前的概率进入下一批。
    config = replace(
        load_grpo_config(PROJECT_ROOT / "configs" / f"{method}_gsm8k_seed42.yaml"),
        evaluation_config=sft_bundle["evaluation"],
        tracking_config=None,
        prompts_per_step=2,
        group_size=2,
        rollout_steps=3,
        learning_rate=0.001,
        max_new_tokens=8,
        gradient_checkpointing=False,
        checkpoint_every_steps=0,
        monitoring=SFTMonitoringConfig(
            evaluate_on_start=False,
            validation_every_steps=0,
            generation_every_steps=0,
            final_evaluation=False,
        ),
    )
    mixed_counts = iter([1, 2, last_mixed])
    expected: list[torch.Tensor] = []
    observed: list[torch.Tensor] = []

    @torch.no_grad()
    def rollout(
        tokenizer: Any, model: Any, prompts: list[str], cfg: Any, device: torch.device
    ) -> list[list[dict[str, Any]]]:
        mixed = next(mixed_counts)
        groups = []
        for i, prompt in enumerate(prompts):
            prefix = grpo_training._encode_prompt_ids(tokenizer, prompt)
            group = []
            for j in range(cfg.group_size):
                completion = [4 + len(expected), 6 + j, 1]
                if i < mixed:
                    # 独立从生成时权重取出回答区每个 token 的概率，包含 EOS。
                    tokens = torch.tensor([prefix + completion], device=device)
                    logits = model(input_ids=tokens).logits[0, len(prefix) - 1 : -1]
                    logp = F.log_softmax(logits.float() / cfg.temperature, dim=-1)
                    expected.append(logp[torch.arange(len(completion)), completion])
                group.append(
                    {
                        "completion_token_ids": completion,
                        "generated_text": r"\boxed{5}"
                        if i < mixed and j == 0
                        else r"\boxed{0}",
                        "truncated": False,
                    }
                )
            groups.append(group)
        return groups

    def capture(
        policy: torch.Tensor,
        old: torch.Tensor,
        mask: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if expected:  # 跳过训练入口的独立公式自检。
            observed.append(old[mask].clone())
        return compute_grpo_loss(policy, old, mask, *args, **kwargs)

    monkeypatch.setattr(grpo_training.grpo, "compute_grpo_loss", capture)
    summary = run_grpo(
        config, sft_bundle["output"], model_loader=_tiny_loader, rollout_fn=rollout
    )
    # 最后一轮可能同时产出完整批和尾批，两批都要用本轮更新前的快照。
    expected_order = []
    for start in range(0, len(expected), 4):
        expected_order.extend(expected[start : start + 4] * config.num_iterations)
    torch.testing.assert_close(
        torch.stack(observed), torch.stack(expected_order), atol=1e-6, rtol=0
    )
    assert summary["optimizer_steps"] == (1 + last_mixed) * config.num_iterations
    assert summary["rollout_generations_total"] == 12
    assert summary["rollout_tokens_total"] == 36
    assert summary["zero_variance_rollout_tokens_total"] == (3 - last_mixed) * 6
    forwards = 1 + int(config.kl_beta > 0) + config.num_iterations
    assert summary["input_tokens_forward"] == len(expected) * 9 * forwards
