import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase

from algos import sft
from eval.gsm8k import load_validation, render_prompt, sha256_file
from rewards.verifier import extract_reference_answer, normalize_answer


@dataclass(frozen=True)
class SFTExample:
    id: str
    input_ids: list[int]
    prompt_length: int


def load_training_split(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # 复用冻结来源与验证成员检查；验证题只用于防泄漏，不返回给训练器。
    manifest, _ = load_validation(path)
    entry = manifest["splits"]["train"]
    if entry["file"] != "train.jsonl":
        raise ValueError("SFT may only read train.jsonl")
    directory = (path.resolve().parent / manifest["artifact_directory"]).resolve()
    train_path = (directory / entry["file"]).resolve()
    if train_path.parent != directory:
        raise ValueError("Training file must remain inside its artifact directory")
    if sha256_file(train_path) != entry["sha256"]:
        raise ValueError("Training file SHA-256 does not match its manifest")
    with train_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    ids = [row["id"] for row in rows]
    if (
        ids != entry["source_ids"]
        or len(rows) != manifest["counts"]["train"]
        or not rows
    ):
        raise ValueError("Training membership or row count does not match manifest")
    for row in rows:
        if not isinstance(row["id"], str) or not re.fullmatch(
            r"gsm8k-train-\d{5}", row["id"]
        ):
            raise ValueError("Only original GSM8K training IDs are allowed")
        if any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("question", "answer")
        ):
            raise ValueError("Training question/reference solution is missing")
    return manifest, rows


def format_reference(answer: str) -> str:
    """保留官方推理正文，只把最后的 #### 答案行换成 boxed。"""
    reference = extract_reference_answer(answer)
    if reference is None or normalize_answer(reference) is None:
        raise ValueError(
            "Training reference must end with a valid numerical #### answer"
        )
    reasoning, _, tail = answer.rpartition("####")
    if not reasoning.strip() or tail.strip() != reference:
        raise ValueError(
            "Training reference must have reasoning and one final answer line"
        )
    return reasoning.rstrip() + "\n" + rf"\boxed{{{reference}}}"


def encode_training_examples(
    rows: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    prompt_template: str,
    max_sequence_length: int,
) -> tuple[list[SFTExample], list[dict[str, Any]]]:
    examples, audit = [], []
    for row in rows:
        messages = [
            {"role": "user", "content": render_prompt(prompt_template, row["question"])}
        ]
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        full_ids = tokenizer.apply_chat_template(
            [
                *messages,
                {"role": "assistant", "content": format_reference(row["answer"])},
            ],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        )
        # 字符串长度不能代替 token 边界；模板若不满足前缀约束必须停下检查。
        if (
            not prompt_ids
            or full_ids[: len(prompt_ids)] != prompt_ids
            or len(full_ids) <= len(prompt_ids)
        ):
            raise ValueError(
                f"Chat template has no stable response boundary: {row['id']}"
            )
        included = len(full_ids) <= max_sequence_length
        audit.append(
            {
                "id": row["id"],
                "included": included,
                "reason": "included" if included else "sequence_too_long",
                "input_tokens": len(full_ids),
                "prompt_tokens": len(prompt_ids),
                "response_tokens": len(full_ids) - len(prompt_ids),
            }
        )
        # 不截掉官方答案或 EOS；超长整条排除且保留审计记录。
        if included:
            examples.append(SFTExample(row["id"], full_ids, len(prompt_ids)))
    if not examples:
        raise ValueError("No training examples fit max_sequence_length")
    return examples, audit


@dataclass(frozen=True)
class SFTCollator:
    pad_token_id: int

    def __call__(self, examples: list[SFTExample]) -> dict[str, torch.Tensor]:
        sequences = [torch.tensor(row.input_ids, dtype=torch.long) for row in examples]
        inputs = pad_sequence(
            sequences, batch_first=True, padding_value=self.pad_token_id
        )
        # attention_mask 由实际长度生成，不能误把与 pad 同 ID 的真实 EOS 屏蔽。
        lengths = torch.tensor([len(sequence) for sequence in sequences])
        attention = (torch.arange(inputs.shape[1])[None, :] < lengths[:, None]).long()
        prompts = torch.tensor([row.prompt_length for row in examples])
        labels = sft.build_response_labels(inputs, attention, prompts)
        if labels.shape != inputs.shape or labels.dtype != torch.long:
            raise ValueError("Invalid response-label shape or dtype")
        return {"input_ids": inputs, "attention_mask": attention, "labels": labels}
