"""已训练 checkpoint 的显式来源，不改写共同 Initial manifest。"""

import json
from pathlib import Path
from typing import Any

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from eval.gsm8k import sha256_file
from rollout import hf_backend

RECOVERY_ALGORITHMS = {
    "rsft": "GRPO-RSFT",
    "sampled": "GRPO-DPO-Sampled",
    "greedy": "GRPO-DPO-Greedy",
}

SUPPORTED_CHECKPOINT_ALGORITHMS = frozenset(
    {
        *RECOVERY_ALGORITHMS.values(),
        "SFT",
        "RSFT",
        "RSFT-Matched",
        "DPO",
        "RLOO",
        "GRPO",
        "Dr.GRPO",
        "DAPO",
        "DAPO-KL",
        "PPO",
    }
)


def read_checkpoint(
    path: Path,
    initial_manifest: Path,
    *,
    allowed_algorithms: frozenset[str] = SUPPORTED_CHECKPOINT_ALGORITHMS,
) -> dict[str, Any]:
    path = path.expanduser().resolve()
    if path.is_dir():
        path = path / "checkpoint.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    initial = hf_backend.read_initial_manifest(initial_manifest)
    source = data["provenance"]
    algorithm = data.get("algorithm")
    # 顶层算法标签必须与 provenance 训练记录严格一致，防止篡改标签冒充其他方法。
    if (
        data.get("status") != "completed"
        or algorithm not in allowed_algorithms
        or algorithm != source.get("algorithm")
        or type(data.get("optimizer_step")) is not int
        or data["optimizer_step"] < 1
    ):
        raise ValueError("A completed checkpoint with verified algorithm is required")
    if (
        source.get("initial_model_id") != initial["model_id"]
        or source.get("initial_revision") != initial["revision"]
    ):
        raise ValueError("Checkpoint does not descend from the shared Initial")
    if type(source.get("training_seed")) is not int:
        raise ValueError("Checkpoint training seed is missing")
    files = data.get("files_sha256", {})
    if "config.json" not in files or not any(
        name.endswith(".safetensors") for name in files
    ):
        raise ValueError("Checkpoint must contain config and safetensors weights")
    actual = {
        str(item.relative_to(path.parent))
        for item in path.parent.rglob("*")
        if item.is_file() and item != path
    }
    if actual != set(files):
        raise ValueError("Checkpoint contains missing or unrecorded files")
    for name, expected in files.items():
        candidate = (path.parent / name).resolve()
        if not candidate.is_relative_to(path.parent) or not candidate.is_file():
            raise ValueError("Checkpoint files must stay inside their directory")
        if sha256_file(candidate) != expected:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {name}")
    return {
        "model_id": initial["model_id"],
        "revision": sha256_file(path),
        "initial_revision": initial["revision"],
        "local_path": str(path.parent),
        "checkpoint_manifest_sha256": sha256_file(path),
        "training_seed": source["training_seed"],
        "algorithm": algorithm,
        "stage": source["stage"],
        "optimizer_step": data["optimizer_step"],
        "provenance": source,
    }


def load_checkpoint(
    path: Path, initial_manifest: Path
) -> tuple[dict[str, Any], PreTrainedTokenizerBase, PreTrainedModel]:
    manifest = read_checkpoint(path, initial_manifest)
    return hf_backend.load_local_model(manifest)
