"""PPO（Value Head + 逐 token GAE + Clipped Value Loss）离线 CPU 单元测试与数值对齐。"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from algos.ppo import (
    ValueHead,
    build_token_rewards,
    compute_explained_variance,
    compute_gae_advantages,
    compute_ppo_loss,
    forward_actor_critic,
    require_ppo_core,
    whiten_masked_advantages,
)
from algos.ppo_training import load_ppo_config, run_ppo
from monitor.sft_monitor import SFTMonitoringConfig
from rollout.checkpoints import read_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_build_token_rewards_places_outcome_on_last_valid_token() -> None:
    # 两条样本：样本 0 有效区为索引 1..3，样本 1 有效区为索引 2..2（右侧均有 padding）。
    mask = torch.tensor(
        [
            [False, True, True, True, False],
            [False, False, True, False, False],
        ]
    )
    outcome = torch.tensor([1.0, 0.0])
    tok_r = build_token_rewards(outcome, mask)
    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert torch.allclose(tok_r, expected)

    # 启用 KL-in-reward 时，所有有效位叠加 -beta * (old_lp - ref_lp)。
    old_lp = torch.full((2, 5), -1.0)
    ref_lp = torch.full((2, 5), -2.0)
    tok_r_kl = build_token_rewards(
        outcome, mask, old_logprobs=old_lp, ref_logprobs=ref_lp, kl_beta_in_reward=0.1
    )
    expected_kl = torch.tensor(
        [
            [0.0, -0.1, -0.1, 0.9, 0.0],
            [0.0, 0.0, -0.1, 0.0, 0.0],
        ]
    )
    assert torch.allclose(tok_r_kl, expected_kl, atol=1e-6)


def test_compute_gae_advantages_matches_hand_calculated_recursion() -> None:
    """手算 3 步 GAE（γ=1.0, λ=0.5）严格验证反向递推与回报目标 R̂_t = Â_t + V_t。"""
    # 有效索引 1, 2, 3；索引 0 (prompt) 与 4 (padding) 必须严格保持 0 且不传递。
    mask = torch.tensor([[False, True, True, True, False]])
    rewards = torch.tensor([[99.0, 0.0, 0.0, 1.0, -99.0]])
    values = torch.tensor([[5.0, 0.2, 0.4, 0.6, 7.0]])
    adv, ret = compute_gae_advantages(rewards, values, mask, gamma=1.0, lam=0.5)

    # 手算：
    # t=3: δ_3 = 1.0 + 0 - 0.6 = 0.4,          Â_3 = 0.4,                         R̂_3 = 1.0
    # t=2: δ_2 = 0.0 + 0.6 - 0.4 = 0.2,        Â_2 = 0.2 + 0.5 * 0.4 = 0.4,       R̂_2 = 0.8
    # t=1: δ_1 = 0.0 + 0.4 - 0.2 = 0.2,        Â_1 = 0.2 + 0.5 * 0.4 = 0.4,       R̂_1 = 0.6
    expected_adv = torch.tensor([[0.0, 0.4, 0.4, 0.4, 0.0]])
    expected_ret = torch.tensor([[0.0, 0.6, 0.8, 1.0, 0.0]])
    assert torch.allclose(adv, expected_adv, atol=1e-6)
    assert torch.allclose(ret, expected_ret, atol=1e-6)

    # 当 γ=1.0, λ=1.0 时（蒙特卡洛回报），所有有效位回报目标严格等于整条总回报 1.0。
    adv_mc, ret_mc = compute_gae_advantages(rewards, values, mask, gamma=1.0, lam=1.0)
    assert torch.allclose(ret_mc, torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]]), atol=1e-6)
    assert torch.allclose(adv_mc, torch.tensor([[0.0, 0.8, 0.6, 0.4, 0.0]]), atol=1e-6)


def test_whiten_masked_advantages_and_explained_variance() -> None:
    advs = [torch.tensor([999.0, 1.0, 3.0]), torch.tensor([-999.0, 5.0, 7.0])]
    masks = [torch.tensor([False, True, True]), torch.tensor([False, True, True])]
    normed, mean, std = whiten_masked_advantages(advs, masks)
    assert math.isclose(mean, 4.0, abs_tol=1e-6)
    assert math.isclose(std, math.sqrt(5.0), abs_tol=1e-6)
    # 屏蔽位置必须严格保持 0，有效位置均值为 0、标准差为 1。
    assert normed[0][0].item() == 0.0 and normed[1][0].item() == 0.0
    valid = torch.cat([normed[0][1:], normed[1][1:]])
    assert abs(valid.mean().item()) < 1e-6
    assert abs(valid.std(unbiased=False).item() - 1.0) < 1e-5

    # 解释方差校验：完美预测 EV=1，常均值预测 EV=0，反向预测 EV<0。
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    assert math.isclose(compute_explained_variance(y, y), 1.0, abs_tol=1e-6)
    assert math.isclose(
        compute_explained_variance(torch.full_like(y, 0.5), y), 0.0, abs_tol=1e-6
    )
    assert compute_explained_variance(1.0 - y, y) < 0.0


def test_compute_ppo_loss_clipping_and_value_clipping() -> None:
    mask = torch.tensor([[True, True], [True, False]])
    old_lp = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]])
    # 样本 0 概率比 exp(0.5) ≈ 1.649 > 1.2 且正优势 -> 触发 actor clip
    pol_lp = torch.tensor([[-0.5, -1.0], [-1.0, -1.0]], requires_grad=True)
    old_val = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    # 样本 0 pos 0 价值偏移 +0.5 > 0.2 -> 触发 value clip
    val = torch.tensor([[1.0, 0.5], [0.5, 0.5]], requires_grad=True)
    adv = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    ret = torch.tensor([[0.2, 0.5], [0.0, 0.0]])

    loss, metrics = compute_ppo_loss(
        pol_lp,
        old_lp,
        val,
        old_val,
        mask,
        adv,
        ret,
        ref_logprobs=old_lp,
        clip_eps=0.2,
        value_clip_eps=0.2,
        vf_coef=0.5,
        kl_beta=0.02,
    )
    assert torch.isfinite(loss).item()
    assert math.isclose(metrics["clip_fraction"], 1.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(metrics["value_clip_fraction"], 1.0 / 3.0, abs_tol=1e-6)
    loss.backward()
    assert pol_lp.grad is not None and val.grad is not None
    # 被 mask 掉的位置（样本 1, pos 1）梯度必须严格为 0。
    assert pol_lp.grad[1, 1].item() == 0.0
    assert val.grad[1, 1].item() == 0.0


def test_require_ppo_core_and_forward_actor_critic() -> None:
    require_ppo_core()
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
    v_head = ValueHead(16)
    ids = torch.tensor([[2, 3, 4, 5]])
    mask = torch.ones_like(ids)
    logits, values = forward_actor_critic(model, v_head, ids, mask)
    assert logits.shape == (1, 4, 32)
    assert values.shape == (1, 4)
    # 零初始化权重 + bias=0.5 与 L2 归一化：无论隐状态幅值多大，冷启动均严格输出 0.5。
    assert torch.allclose(values, torch.full_like(values, 0.5), atol=1e-6)
    huge_hidden = torch.randn(2, 3, 16) * 500.0
    assert torch.allclose(v_head(huge_hidden), torch.full((2, 3), 0.5), atol=1e-6)


class _TinyTokenizer:
    pad_token_id = 1
    eos_token_id = 1
    vocab_size = 32

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        return_dict: bool = False,
        return_tensors: str | None = None,
    ) -> Any:
        del tokenize, add_generation_prompt, return_dict, return_tensors
        if len(messages) == 1:
            return [2, 3, 4]
        return [2, 3, 4, 5, 6, 1]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del text, add_special_tokens
        return [5, 6, 1]

    def save_pretrained(self, directory: Path) -> None:
        (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def test_run_ppo_cpu_end_to_end_updates_actor_and_critic_and_saves_checkpoint(
    tmp_path: Path,
) -> None:
    config = load_ppo_config(PROJECT_ROOT / "configs" / "ppo_gsm8k_seed42.yaml")
    config = replace(
        config,
        tracking_config=None,
        prompts_per_step=2,
        group_size=2,
        rollout_steps=2,
        max_new_tokens=8,
        num_iterations=2,
        kl_beta=0.02,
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

    from algos.sft_data import load_training_split
    from eval.gsm8k import load_evaluation_config

    eval_cfg = load_evaluation_config(config.evaluation_config)
    _, train_examples = load_training_split(eval_cfg.data_manifest)
    from rewards.verifier import extract_reference_answer

    # 构造一正一负回答，确保奖励有方差且验证器通过。
    ans_map = {
        ex["question"]: extract_reference_answer(ex["answer"])
        for ex in train_examples[:16]
    }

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

    def _fake_rollout(
        _tok: Any, _model: Any, prompts: list[str], cfg: Any, _dev: torch.device
    ) -> list[list[dict[str, Any]]]:
        groups = []
        for prompt in prompts:
            q = prompt.split("\nReason step by step", 1)[0]
            ref = ans_map.get(q, "42")
            items = []
            for s_idx in range(cfg.group_size):
                txt = (
                    f"Step 1. \\boxed{{{ref}}}"
                    if s_idx % 2 == 0
                    else "Wrong \\boxed{-99999}"
                )
                items.append(
                    {
                        "generated_text": txt,
                        "completion_token_ids": [5, 6, 7, 1],
                        "truncated": False,
                    }
                )
            groups.append(items)
        return groups

    summary = run_ppo(
        config,
        tmp_path / "ppo_out",
        limit=8,
        max_steps=2,
        model_loader=_tiny_loader,
        rollout_fn=_fake_rollout,
    )
    assert summary["status"] == "completed"
    assert summary["rollout_steps_completed"] == 2
    assert summary["optimizer_steps"] == 4
    assert summary["rollout_generations_total"] == 8
    assert summary["nonfinite_loss_events"] == 0
    assert summary["nonfinite_gradient_events"] == 0

    run_dir = Path(summary["run_directory"])
    metric_rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metric_rows) == 2
    assert "train/value_loss" in metric_rows[0]
    assert "train/explained_variance" in metric_rows[0]
    assert "train/critic_learning_rate" in metric_rows[0]

    ckpt_json = run_dir / summary["final_checkpoint"] / "checkpoint.json"
    assert ckpt_json.is_file()
    assert (run_dir / "value_heads" / "step-000004.pt").is_file()
    manifest = read_checkpoint(ckpt_json, eval_cfg.model_manifest)
    assert manifest["algorithm"] == "PPO"
