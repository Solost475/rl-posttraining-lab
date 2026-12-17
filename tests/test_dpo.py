"""DPO 核心公式、参考数值对齐、偏好对构造（与 RSFT-Matched 对齐）及 CPU 端到端训练回归。"""

import json
import math
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers import PreTrainedModel

from algos import dpo, dpo_data, dpo_training, rsft, sft
from algos.sft_data import load_training_split
from rollout import checkpoints, pool
from scripts import train_dpo as dpo_cli


def _reference_trl_sequence_logprobs(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """独立参照实现（与 TRL DPOTrainer.get_batch_logps 等价）：log_softmax + gather 求和。"""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != sft.IGNORE_INDEX
    safe_labels = shift_labels.clamp(min=0)
    per_token_logps = torch.gather(
        F.log_softmax(shift_logits, dim=-1), dim=2, index=safe_labels.unsqueeze(2)
    ).squeeze(2)
    return (per_token_logps * loss_mask).sum(dim=-1)


def _reference_trl_dpo_loss(
    pi_chosen: torch.Tensor,
    pi_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """独立参照实现（与 TRL DPOTrainer.dpo_loss 默认 sigmoid 损失逐项一致）。"""
    pi_logratios = pi_chosen.float() - pi_rejected.float()
    ref_logratios = ref_chosen.float() - ref_rejected.float()
    logits = pi_logratios - ref_logratios
    return -F.logsigmoid(beta * logits).mean()


def test_sequence_logprobs_matches_reference_gather_and_preserves_eos_only() -> None:
    torch.manual_seed(7)
    # B=2, T=6, V=11; pad_id=4 与真实 EOS 同 ID，检验不会按 token ID 误删 EOS。
    input_ids = torch.tensor(
        [
            [
                1,
                2,
                3,
                4,
                4,
                4,
            ],  # 有效长度 4，prompt=2 -> 有效回答为索引 [2, 3] (tokens 3, 4)
            [
                5,
                6,
                7,
                8,
                9,
                4,
            ],  # 有效长度 6，prompt=3 -> 有效回答为索引 [3, 4, 5] (tokens 8, 9, 4)
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    prompt_lengths = torch.tensor([2, 3], dtype=torch.long)
    labels = sft.build_response_labels(input_ids, attention_mask, prompt_lengths)

    logits_ours = torch.randn(2, 6, 11, requires_grad=True)
    logits_ref = logits_ours.detach().clone().requires_grad_(True)

    seq_logps, counts = dpo.compute_sequence_logprobs(logits_ours, labels)
    ref_logps = _reference_trl_sequence_logprobs(logits_ref, labels)

    assert counts.tolist() == [2, 3]
    assert torch.allclose(seq_logps, ref_logps, atol=1e-6, rtol=1e-6)

    seq_logps.sum().backward()
    ref_logps.sum().backward()
    assert torch.allclose(logits_ours.grad, logits_ref.grad, atol=1e-6, rtol=1e-6)


def test_dpo_loss_matches_reference_formula_and_analytical_gradients() -> None:
    beta = 0.1
    # 1. policy == ref 时：Δ = 0 -> loss = -log(0.5) = ln(2)，margin = 0，accuracy = 0
    zero_pi_w = torch.tensor([-12.5, -20.0], requires_grad=True)
    zero_pi_l = torch.tensor([-15.0, -18.0], requires_grad=True)
    loss0, stats0 = dpo.compute_dpo_loss(
        zero_pi_w, zero_pi_l, zero_pi_w.detach(), zero_pi_l.detach(), beta=beta
    )
    assert loss0.item() == pytest.approx(math.log(2.0), rel=1e-6)
    assert torch.allclose(stats0["reward_margins"], torch.zeros(2))
    assert stats0["reward_accuracies"].tolist() == [0.0, 0.0]

    # 2. 非零偏好边距：与 TRL 参照实现数值对齐 + 精确解析梯度验证
    pi_w = torch.tensor([-10.0, -30.0, -5.0], requires_grad=True)
    pi_l = torch.tensor([-14.0, -20.0, -6.0], requires_grad=True)
    ref_w = torch.tensor([-12.0, -25.0, -5.5])
    ref_l = torch.tensor([-13.0, -22.0, -5.0])
    # 逐样本计算手算 Δ:
    # i=0: ( -10 - -12 ) - ( -14 - -13 ) = 2 - (-1) = +3.0 -> chosen > rejected (acc=1)
    # i=1: ( -30 - -25 ) - ( -20 - -22 ) = -5 - 2   = -7.0 -> chosen < rejected (acc=0)
    # i=2: (  -5 -  -5.5) - ( -6 - -5.0 ) = 0.5 - (-1) = +1.5 -> chosen > rejected (acc=1)
    loss, stats = dpo.compute_dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=beta)
    ref_loss = _reference_trl_dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=beta)
    assert loss.item() == pytest.approx(ref_loss.item(), rel=1e-6)
    assert stats["reward_margins"].tolist() == pytest.approx([0.3, -0.7, 0.15])
    assert stats["reward_accuracies"].tolist() == [1.0, 0.0, 1.0]

    loss.backward()
    expected_z = torch.tensor([0.3, -0.7, 0.15])
    # ∂(mean L)/∂pi_w_i = -(beta / B) * sigmoid(-z_i)，∂/∂pi_l_i = +(beta / B) * sigmoid(-z_i)
    expected_grad_w = -(beta / 3.0) * torch.sigmoid(-expected_z)
    expected_grad_l = +(beta / 3.0) * torch.sigmoid(-expected_z)
    assert torch.allclose(pi_w.grad, expected_grad_w, atol=1e-6)
    assert torch.allclose(pi_l.grad, expected_grad_l, atol=1e-6)


def test_dpo_core_self_check_and_input_validation() -> None:
    dpo.require_dpo_core()
    a = torch.tensor([-1.0])
    for bad_beta in (0.0, -0.1, float("nan"), True):
        with pytest.raises(ValueError):
            dpo.compute_dpo_loss(a, a, a, a, beta=bad_beta)  # type: ignore[arg-type]


def _make_sample(text: str, idx: int, tokens: int) -> dict[str, object]:
    return {
        "prompt": "p",
        "prompt_tokens": 4,
        "sample_index": idx,
        "generated_text": text,
        "generated_tokens": tokens,
        "max_new_tokens": 64,
        "do_sample": True,
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": 0,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "ended_with_eos": True,
        "truncated": False,
        "generation_seconds": 0.2,
        "batch_generation_seconds": 0.8,
        "tokens_per_second": 60.0,
    }


def _build_test_pool(
    sft_bundle: dict[str, Path],
    pool_loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    pool_yaml = sft_bundle["config"].parent / "pool_for_dpo.yaml"
    pool_yaml.write_text(
        yaml.safe_dump(
            {
                "evaluation_config": sft_bundle["evaluation"].name,
                "tracking_config": None,
                "stage": "E1",
                "seed": 42,
                "num_samples": 4,
                "batch_size": 2,
                "temperature": 0.8,
                "top_p": 1.0,
                "top_k": 0,
                "k_values": [1, 2, 4],
            }
        ),
        encoding="utf-8",
    )
    initial_manifest = json.loads(sft_bundle["initial"].read_text(encoding="utf-8"))
    monkeypatch.setattr(
        pool,
        "load_initial",
        Mock(
            return_value=(
                initial_manifest,
                pool_loaders[0].return_value,
                pool_loaders[1].return_value,
            )
        ),
    )
    groups = [
        [_make_sample(r"\boxed{0}", i, 10) for i in range(4)],  # q0: all_wrong
        [
            _make_sample(r"chA \boxed{5}", 0, 14),
            _make_sample(r"chB \boxed{5}", 1, 16),
            _make_sample(r"rejA \boxed{1}", 2, 20),
            _make_sample(r"rejB no box", 3, 22),
        ],  # q1: mixed
        [
            _make_sample(r"ch2 \boxed{5}", 0, 12),
            _make_sample(r"rej2 \boxed{9}", 1, 18),
            _make_sample(r"rej3 \boxed{8}", 2, 18),
            _make_sample(r"rej4 \boxed{7}", 3, 18),
        ],  # q2: mixed
        [_make_sample(r"all \boxed{5}", i, 12) for i in range(4)],  # q3: all_correct
        [
            _make_sample(r"ch4 \boxed{5}", 0, 15),
            _make_sample(r"ch4b \boxed{5}", 1, 15),
            _make_sample(r"ch4c \boxed{5}", 2, 15),
            _make_sample(r"rej4 \boxed{0}", 3, 25),
        ],  # q4: mixed
    ]
    monkeypatch.setattr(
        pool,
        "generate_grouped",
        Mock(side_effect=[groups[0:2], groups[2:4], groups[4:5]]),
    )
    summary = pool.build_rollout_pool(
        pool.load_rollout_pool_config(pool_yaml), sft_bundle["output"] / "pools"
    )
    return Path(summary["run_directory"]) / "pool_summary.json"


def _distinct_dpo_tokenizer() -> Mock:
    """为 chosen 与 rejected 生成不同 token 序列，便于验证序列对数概率与梯度更新。"""
    tokenizer = Mock(pad_token_id=0, eos_token_id=4)

    def template(
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> list[int]:
        assert return_dict is False
        if add_generation_prompt:
            return [1, 2]
        content = messages[-1]["content"]
        if r"\boxed{5}" in content:
            return [1, 2, 3, 5, 4]
        return [1, 2, 6, 7, 6, 4]

    def save(directory: Path) -> None:
        (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    tokenizer.apply_chat_template.side_effect = template
    tokenizer.save_pretrained.side_effect = save
    return tokenizer


def test_dpo_pairs_match_rsft_matched_chosen_exactly(
    sft_bundle: dict[str, Path],
    pool_loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_summary = _build_test_pool(sft_bundle, pool_loaders, monkeypatch)
    manifest, rows = load_training_split(sft_bundle["manifest"])
    tok = _distinct_dpo_tokenizer()

    pairs, dpo_audit, dpo_prov = dpo_data.select_and_encode_dpo_pairs(
        pool_summary,
        rows,
        tok,
        expected_train_sha256=manifest["splits"]["train"]["sha256"],
        expected_initial_revision="b" * 40,
        prompt_template="{question}\nUse \\boxed{}.",
        max_sequence_length=64,
        selection_seed=42,
    )
    matched_examples, rsft_audit, _ = rsft.select_and_encode_rsft_examples(
        pool_summary,
        rows,
        tok,
        expected_train_sha256=manifest["splits"]["train"]["sha256"],
        expected_initial_revision="b" * 40,
        prompt_template="{question}\nUse \\boxed{}.",
        max_sequence_length=64,
        selection_seed=42,
        selection_strategy="random_correct",
        matched_only=True,
    )

    # 题目集合完全一致（仅 3 道 mixed 题：q1, q2, q4），且每题选出的 chosen sample_index 逐题一致
    assert [p.question_id for p in pairs] == [e.id for e in matched_examples]
    assert [p.chosen_input_ids for p in pairs] == [
        e.input_ids for e in matched_examples
    ]
    dpo_idx = {a["id"]: a["chosen_sample_index"] for a in dpo_audit if a["included"]}
    rsft_idx = {
        a["id"]: a["selected_sample_index"] for a in rsft_audit if a["included"]
    }
    assert dpo_idx == rsft_idx
    assert dpo_prov["dpo_included_pairs"] == 3
    assert dpo_prov["dpo_excluded_all_wrong_questions"] == 1
    assert dpo_prov["dpo_excluded_all_correct_questions"] == 1
    assert dpo_prov["dpo_discarded_response_tokens"] > 0
    assert dpo_prov["mean_length_diff_chosen_minus_rejected"] < 0


def test_numeric_reward_pairs_only_replace_invalid_negatives(
    sft_bundle: dict[str, Path],
    pool_loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_summary = _build_test_pool(sft_bundle, pool_loaders, monkeypatch)
    manifest, rows = load_training_split(sft_bundle["manifest"])

    def selected(numeric: bool) -> list[dpo_data.DPOPair]:
        pairs, _, _ = dpo_data.select_and_encode_dpo_pairs(
            pool_summary,
            rows,
            _distinct_dpo_tokenizer(),
            expected_train_sha256=manifest["splits"]["train"]["sha256"],
            expected_initial_revision="b" * 40,
            prompt_template="{question}\nUse \\boxed{}.",
            max_sequence_length=64,
            selection_seed=2,
            prefer_numeric_errors=numeric,
        )
        return pairs

    mixed = selected(False)
    numeric = selected(True)
    assert mixed[0].rejected_outcome == "format_failure"
    assert numeric[0].rejected_outcome == "incorrect"
    assert numeric[0].chosen_input_ids == mixed[0].chosen_input_ids
    assert numeric[1:] == mixed[1:]


def test_dpo_cpu_end_to_end_training_starts_at_ln2_improves_margin_and_saves_checkpoint(
    sft_bundle: dict[str, Path],
    pool_loaders: tuple[Mock, Mock],
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_summary = _build_test_pool(sft_bundle, pool_loaders, monkeypatch)
    tok = _distinct_dpo_tokenizer()
    monkeypatch.setattr(
        dpo_training.AutoTokenizer, "from_pretrained", Mock(return_value=tok)
    )
    monkeypatch.setattr(
        dpo_training,
        "load_initial",
        Mock(return_value=({}, tok, cpu_model)),
    )

    dpo_yaml = sft_bundle["config"].parent / "dpo.yaml"
    dpo_yaml.write_text(
        yaml.safe_dump(
            {
                "evaluation_config": sft_bundle["evaluation"].name,
                "tracking_config": None,
                "rollout_pool_summary": str(pool_summary),
                "stage": "E1",
                "training_seed": 42,
                "beta": 0.2,
                "learning_rate": 0.05,
                "epochs": 4,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 3,
                "max_sequence_length": 64,
                "ref_precompute_batch_size": 2,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                "warmup_ratio": 0.0,
                "gradient_checkpointing": False,
                "checkpoint_every_steps": 0,
                "upload_checkpoint_weights": False,
                "monitoring": {
                    "evaluate_on_start": True,
                    "validation_every_steps": 2,
                    "generation_every_steps": 0,
                    "diagnostics_every_steps": 2,
                    "final_evaluation": False,
                },
            }
        ),
        encoding="utf-8",
    )

    summary = dpo_training.run_dpo(
        dpo_training.load_dpo_config(dpo_yaml), sft_bundle["output"] / "dpo_runs"
    )
    assert summary["status"] == "completed"
    assert summary["algorithm"] == "DPO"
    assert summary["optimizer_steps"] == 4
    assert summary["ref_precompute_pairs"] == 3

    metrics_path = Path(summary["run_directory"]) / "metrics.jsonl"
    steps = [json.loads(line) for line in metrics_path.read_text("utf-8").splitlines()]
    assert len(steps) == 4
    # 第 1 步更新前 policy == ref，因此初始损失严格等于 ln(2) 且初始 margin == 0
    assert steps[0]["train/loss"] == pytest.approx(math.log(2.0), rel=1e-5)
    assert steps[0]["train/rewards_margin"] == pytest.approx(0.0, abs=1e-5)
    # 经过 4 步优化后，loss 明显下降，隐式奖励边距显著上升为正
    assert steps[-1]["train/loss"] < steps[0]["train/loss"] - 0.1
    assert steps[-1]["train/rewards_margin"] > 0.2
    assert steps[-1]["train/rewards_accuracy"] == pytest.approx(1.0)

    ckpt_path = (
        Path(summary["run_directory"]) / summary["final_checkpoint"] / "checkpoint.json"
    )
    verified = checkpoints.read_checkpoint(ckpt_path, sft_bundle["initial"])
    assert verified["algorithm"] == "DPO"


def test_dpo_cli_forwards_overrides(
    sft_bundle: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    dpo_yaml = sft_bundle["config"].parent / "dpo_cli.yaml"
    dpo_yaml.write_text(
        yaml.safe_dump(
            {
                "evaluation_config": sft_bundle["evaluation"].name,
                "tracking_config": None,
                "rollout_pool_summary": "dummy.json",
                "stage": "E1",
                "training_seed": 42,
                "beta": 0.1,
                "learning_rate": 5e-7,
                "epochs": 1,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 8,
                "max_sequence_length": 1024,
                "weight_decay": 0.01,
                "max_grad_norm": 1.0,
                "warmup_ratio": 0.05,
                "gradient_checkpointing": True,
                "checkpoint_every_steps": 200,
                "upload_checkpoint_weights": False,
            }
        ),
        encoding="utf-8",
    )
    runner = Mock(return_value={"status": "prepared", "provisional": True})
    monkeypatch.setattr(dpo_cli, "run_dpo", runner)
    override_pool = sft_bundle["output"] / "custom_pool.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_dpo.py",
            "--config",
            str(dpo_yaml),
            "--pool-summary",
            str(override_pool),
            "--dry-run",
            "--no-track",
            "--limit",
            "10",
        ],
    )
    dpo_cli.main()
    called_cfg = runner.call_args.args[0]
    assert called_cfg.rollout_pool_summary == override_pool.resolve()
    assert runner.call_args.kwargs["dry_run"] is True
    assert runner.call_args.kwargs["limit"] == 10
