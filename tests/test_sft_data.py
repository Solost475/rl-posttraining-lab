import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from algos import sft
from algos.sft_data import (
    SFTCollator,
    SFTExample,
    encode_training_examples,
    format_reference,
    load_training_split,
)
from rollout.hf_backend import read_initial_manifest


def test_training_split_verifies_hash_membership_and_unicode(
    sft_bundle: dict[str, Path],
) -> None:
    manifest, rows = load_training_split(sft_bundle["manifest"])
    assert len(rows) == 5
    assert " " in rows[0]["question"]
    assert not {row["id"] for row in rows} & set(
        manifest["splits"]["validation"]["source_ids"]
    )


@pytest.mark.parametrize(
    "change", ["hash", "membership", "overlap", "test_source", "test_file", "symlink"]
)
def test_training_rejects_corrupt_or_wrong_source(
    change: str, sft_bundle: dict[str, Path]
) -> None:
    path = sft_bundle["manifest"]
    manifest = json.loads(path.read_text())
    if change == "hash":
        manifest["splits"]["train"]["sha256"] = "x" * 64
    elif change == "membership":
        manifest["splits"]["train"]["source_ids"].reverse()
    elif change == "overlap":
        manifest["splits"]["train"]["source_ids"][0] = "gsm8k-train-00005"
    elif change == "test_source":
        manifest["source"]["file"] = "main/test-00000-of-00001.parquet"
    elif change == "test_file":
        manifest["splits"]["train"]["file"] = "validation.jsonl"
    else:
        train = path.parent / "prepared" / "train.jsonl"
        external = path.parent / "outside.jsonl"
        train.rename(external)
        train.symlink_to(external)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_training_split(path)


def test_format_reference_only_changes_final_answer_marker() -> None:
    assert (
        format_reference("Keep <<2+3=5>>5 apples.\n#### 5")
        == "Keep <<2+3=5>>5 apples.\n\\boxed{5}"
    )
    assert format_reference("Reason.\n#### 1,234") == "Reason.\n\\boxed{1,234}"


@pytest.mark.parametrize(
    "answer", ["No marker", "Reason.\n#### x+1", "#### 5", "Reason.\n#### 5\nmore text"]
)
def test_format_rejects_invalid_reference(answer: str) -> None:
    with pytest.raises(ValueError):
        format_reference(answer)


def test_encoding_uses_same_prompt_and_preserves_assistant_end(
    sft_bundle: dict[str, Path], sft_tokenizer: Mock
) -> None:
    _, rows = load_training_split(sft_bundle["manifest"])
    examples, audit = encode_training_examples(
        rows[:1],
        sft_tokenizer,
        prompt_template="{question}: \\boxed{}",
        max_sequence_length=4,
    )
    assert examples == [SFTExample(rows[0]["id"], [1, 2, 3, 4], 2)]
    assert audit[0]["response_tokens"] == 2
    full_messages = sft_tokenizer.apply_chat_template.call_args_list[1].args[0]
    assert full_messages[0]["content"] == rows[0]["question"] + ": \\boxed{}"
    assert full_messages[1]["content"] == "Reference reasoning.\n\\boxed{5}"


def test_encoding_drops_entire_long_example_and_audits(
    sft_bundle: dict[str, Path], sft_tokenizer: Mock
) -> None:
    _, rows = load_training_split(sft_bundle["manifest"])
    sft_tokenizer.apply_chat_template.side_effect = [
        [1, 2],
        [1, 2, 3, 4, 4],
        [1, 2],
        [1, 2, 3, 4],
    ]
    examples, audit = encode_training_examples(
        rows[:2], sft_tokenizer, prompt_template="{question}", max_sequence_length=4
    )
    assert len(examples) == 1 and examples[0].id == rows[1]["id"]
    assert audit[0] == {
        "id": rows[0]["id"],
        "included": False,
        "reason": "sequence_too_long",
        "input_tokens": 5,
        "prompt_tokens": 2,
        "response_tokens": 3,
    }


@pytest.mark.parametrize("ids", [[9, 2, 3, 4], [1, 2]])
def test_encoding_rejects_unstable_or_empty_response(
    ids: list[int], sft_bundle: dict[str, Path], sft_tokenizer: Mock
) -> None:
    _, rows = load_training_split(sft_bundle["manifest"])
    sft_tokenizer.apply_chat_template.side_effect = [[1, 2], ids]
    with pytest.raises(ValueError, match="boundary"):
        encode_training_examples(
            rows[:1],
            sft_tokenizer,
            prompt_template="{question}",
            max_sequence_length=64,
        )


def test_encoding_refuses_all_dropped_data(
    sft_bundle: dict[str, Path], sft_tokenizer: Mock
) -> None:
    _, rows = load_training_split(sft_bundle["manifest"])
    with pytest.raises(ValueError, match="No training"):
        encode_training_examples(
            rows, sft_tokenizer, prompt_template="{question}", max_sequence_length=3
        )


def test_collator_pads_right_and_delegates_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = torch.tensor([[-100, -100, 3, 4], [-100, -100, 4, -100]])
    core = Mock(return_value=labels)
    monkeypatch.setattr(sft, "build_response_labels", core)
    batch = SFTCollator(4)(
        [SFTExample("a", [1, 2, 3, 4], 2), SFTExample("b", [1, 2, 4], 2)]
    )
    torch.testing.assert_close(
        batch["input_ids"], torch.tensor([[1, 2, 3, 4], [1, 2, 4, 4]])
    )
    torch.testing.assert_close(
        batch["attention_mask"], torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    )
    torch.testing.assert_close(core.call_args.args[2], torch.tensor([2, 2]))
    assert batch["labels"] is labels


@pytest.mark.parametrize("field,value", [("model_id", "other"), ("revision", "main")])
def test_shared_initial_preflight_rejects_wrong_identity(
    field: str, value: str, sft_bundle: dict[str, Path]
) -> None:
    path = sft_bundle["initial"]
    source = json.loads(path.read_text())
    source[field] = value
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        read_initial_manifest(path)
