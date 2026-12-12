"""用锁定的 TRL Trainer 直接对照 CPU 微型模型上的损失和策略梯度。"""

from pathlib import Path

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedModel, PreTrainedTokenizerFast
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

from algos.dpo import compute_dpo_loss, compute_sequence_logprobs
from algos.grpo import compute_grpo_loss, compute_per_token_logprobs


@pytest.fixture
def tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        token: i
        for i, token in enumerate(["pad", "eos", "q", "a", "b", "c", "d", "unk"])
    }
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="unk")),
        eos_token="eos",
        pad_token="pad",
    )


def assert_loss_and_gradient(
    model: PreTrainedModel, ours: torch.Tensor, reference: torch.Tensor
) -> None:
    torch.testing.assert_close(ours, reference, rtol=1e-5, atol=1e-6)
    weights = model.get_output_embeddings().weight
    actual = torch.autograd.grad(ours, weights)[0]
    expected = torch.autograd.grad(reference, weights)[0]
    assert expected.abs().max() > 0
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_dpo_matches_trl_sigmoid(
    tmp_path: Path, cpu_model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast
) -> None:
    args = DPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to="none",
        precompute_ref_log_probs=True,
        beta=0.1,
        loss_type="sigmoid",
        gradient_checkpointing=False,
    )
    trainer = DPOTrainer(
        model=cpu_model,
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_dict(
            {"prompt": ["q"], "chosen": ["a"], "rejected": ["b"]}
        ),
    )
    cpu_model.eval()
    ids = torch.tensor([[2, 3, 1, 0], [2, 4, 5, 1]])
    mask = ids.ne(0)
    completion = mask.clone()
    completion[:, 0] = False
    labels = ids.masked_fill(~completion, -100)
    logps, _ = compute_sequence_logprobs(
        cpu_model(ids, attention_mask=mask).logits, labels
    )
    chosen, rejected = logps.chunk(2)
    ref_chosen, ref_rejected = torch.tensor([-4.1]), torch.tensor([-5.7])
    loss, _ = compute_dpo_loss(
        chosen, rejected, ref_chosen, ref_rejected, beta=args.beta
    )
    reference = trainer.compute_loss(
        cpu_model,
        {
            "input_ids": ids,
            "attention_mask": mask,
            "completion_mask": completion,
            "ref_chosen_logps": ref_chosen,
            "ref_rejected_logps": ref_rejected,
        },
    )
    assert_loss_and_gradient(cpu_model, loss, reference)


def test_grpo_matches_trl_clipping_and_kl(
    tmp_path: Path, cpu_model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast
) -> None:
    args = GRPOConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to="none",
        # 本项目直接叠加 k3，关闭 TRL 默认的额外重要性比加权。
        use_bias_correction_kl=False,
        num_generations=2,
        loss_type="grpo",
        temperature=1.0,
        epsilon=0.2,
        beta=0.0,
        gradient_checkpointing=False,
    )
    trainer = GRPOTrainer(
        model=cpu_model,
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_dict({"prompt": ["q"]}),
        reward_funcs=lambda **kwargs: [0.0, 1.0],
    )
    # 初始化时跳过参考权重下载，两个实现使用相同的预计算参考概率。
    trainer.beta = 0.02
    cpu_model.eval()
    ids = torch.tensor([[2, 3, 1, 0], [2, 4, 5, 1]])
    mask = ids.ne(0)
    labels = ids.masked_fill(~mask, -100)
    logps, valid, _ = compute_per_token_logprobs(
        cpu_model(ids, attention_mask=mask).logits, labels
    )
    old = logps.detach() - torch.tensor([[0.4, 0.0, 0.0], [-0.5, 0.1, -0.1]])
    ref = logps.detach() + 0.12
    advantages = torch.tensor([1.0, -1.0])
    loss, _ = compute_grpo_loss(
        logps,
        old,
        valid,
        advantages,
        ref_logprobs=ref,
        kl_beta=trainer.beta,
        clip_eps=args.epsilon,
    )
    reference = trainer.compute_loss(
        cpu_model,
        {
            "prompt_ids": ids[:, :1],
            "prompt_mask": mask[:, :1],
            "completion_ids": ids[:, 1:],
            "completion_mask": mask[:, 1:],
            "advantages": advantages,
            "old_per_token_logps": old,
            "ref_per_token_logps": ref,
        },
    )
    assert_loss_and_gradient(cpu_model, loss, reference)
