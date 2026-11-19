import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from transformers import PreTrainedModel

from algos.sft_training import load_sft_config, run_sft, save_checkpoint
from rollout import checkpoints, hf_backend


@pytest.fixture
def checkpoint(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    from algos import sft_training

    monkeypatch.setattr(
        sft_training.AutoTokenizer, "from_pretrained", Mock(return_value=sft_tokenizer)
    )
    prepared = run_sft(
        load_sft_config(sft_bundle["config"]), sft_bundle["output"], dry_run=True
    )
    return save_checkpoint(
        cpu_model,
        sft_tokenizer,
        sft_bundle["output"] / "model",
        step=3,
        provenance=prepared,
    )


def test_checkpoint_has_distinct_identity_ancestry_and_shared_backend(
    checkpoint: Path, sft_bundle: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = checkpoints.read_checkpoint(checkpoint.parent, sft_bundle["initial"])
    assert len(metadata["revision"]) == 64 and metadata["initial_revision"] == "b" * 40
    assert metadata["training_seed"] == 42 and metadata["algorithm"] == "SFT"
    load = Mock(return_value=("metadata", "tokenizer", "model"))
    monkeypatch.setattr(hf_backend, "load_local_model", load)
    checkpoints.load_checkpoint(checkpoint, sft_bundle["initial"])
    assert load.call_args.args[0]["local_path"] == str(checkpoint.parent)


@pytest.mark.parametrize(
    "change", ["status", "algorithm", "revision", "seed", "weights", "extra", "escape"]
)
def test_checkpoint_rejects_unverified_or_inconsistent_files(
    change: str, checkpoint: Path, sft_bundle: dict[str, Path]
) -> None:
    record = json.loads(checkpoint.read_text())
    if change == "status":
        record["status"] = "running"
    elif change == "algorithm":
        record["algorithm"] = "GRPO"
    elif change == "revision":
        record["provenance"]["initial_revision"] = "c" * 40
    elif change == "seed":
        record["provenance"]["training_seed"] = None
    elif change == "weights":
        (checkpoint.parent / "model.safetensors").write_bytes(b"corrupt")
    elif change == "extra":
        (checkpoint.parent / "unrecorded.json").write_text("{}")
    else:
        record["files_sha256"]["../outside"] = "x" * 64
    checkpoint.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        checkpoints.read_checkpoint(checkpoint, sft_bundle["initial"])
