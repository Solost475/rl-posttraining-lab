"""读取 E9 的两个已验收分片，按冻结的正例和负例索引生成 E10 训练数据。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from algos.dpo_data import DPOPair
from algos.recovery_data import select_triplet
from algos.sft_data import SFTExample
from eval.gsm8k import EvaluationConfig, render_prompt, sha256_file
from rewards.verifier import load_verifier_config
from rollout.checkpoints import RECOVERY_ALGORITHMS as ARMS
from rollout.checkpoints import read_checkpoint

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RecoveryDataset:
    checkpoint: dict
    tokenizer: PreTrainedTokenizerBase
    examples: list[SFTExample]
    pairs: list[DPOPair]
    audit: list[dict]
    provenance: dict


def _digest(rows: list) -> str:
    raw = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _verified_path(entry: dict) -> Path:
    path = ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"E9 source fingerprint mismatch: {path.name}")
    return path


def _read_rows(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate E9 question")
    return by_id


def _matched_rows(
    ledger: dict, evaluation: EvaluationConfig, train: dict[str, dict]
) -> list:
    """只有两片联合且训练题全集核对通过后，才允许使用先导分片。"""
    check = load_verifier_config(evaluation.verifier_config)
    with _verified_path(ledger["source_rollouts"]).open() as stream:
        seen = {json.loads(line)["question_id"] for line in stream}
    remaining = set(train) - seen
    if not seen.issubset(train) or len(remaining) != ledger["total_questions"]:
        raise ValueError("E9 does not match the original training split")
    matched = []
    for part in ("pilot", "remainder"):
        entry = ledger["parts"][part]
        path = _verified_path(entry["summary"])
        data = json.loads(path.read_text())
        if (
            data["status"] != "completed"
            or data["part"] != part
            or data["cost_incomplete"]
            or data["checkpoint_sha256"] != ledger["source_checkpoint"]["sha256"]
            or data["prompt_template"] != evaluation.prompt_template
            or data["train_sha256"] != ledger["train_sha256"]
            or data["validation_sha256"] != ledger["validation_sha256"]
            or data["rollout_sha256"] != ledger["source_rollouts"]["sha256"]
            or data["selection_seed"] != ledger["selection_seed"]
            or data["max_negative_token_gap"] != ledger["max_negative_token_gap"]
        ):
            raise ValueError("E9 shard or protocol mismatch")
        for name in (
            "preparation.json",
            "greedy.jsonl",
            "sampling.jsonl",
            "selection.jsonl",
        ):
            if sha256_file(path.parent / name) != data["files_sha256"][name]:
                raise ValueError(f"Corrupt E9 file: {name}")
        ids = json.loads((path.parent / "preparation.json").read_text())["question_ids"]
        greedy = _read_rows(path.parent / "greedy.jsonl")
        sampled = _read_rows(path.parent / "sampling.jsonl")
        audit = _read_rows(path.parent / "selection.jsonl")
        if list(greedy) != ids or list(audit) != ids or not remaining.issuperset(ids):
            raise ValueError("Unexpected E9 question membership")
        remaining.difference_update(ids)
        errors = [
            q for q in ids if not greedy[q]["samples"][0]["verification"]["reward"]
        ]
        if list(sampled) != errors or any(
            len(row["samples"]) != data["num_samples"] for row in sampled.values()
        ):
            raise ValueError("Incomplete E9 candidate groups")
        for qid in errors:
            (first,) = greedy[qid]["samples"]
            candidates = sampled[qid]["samples"]
            pick = select_triplet(
                qid,
                first,
                candidates,
                seed=data["selection_seed"],
                max_negative_token_gap=data["max_negative_token_gap"],
                verifier=check,
            )
            if pick != audit[qid]:
                raise ValueError("E9 selection differs from the frozen indices")
            if pick["reason"] == "included":
                chosen = candidates[pick["chosen_index"]]["generation"]
                negative = candidates[pick["sampled_rejected_index"]]["generation"]
                matched.append((qid, chosen, negative, first["generation"]))
    indices = [[q, c["sample_index"], n["sample_index"]] for q, c, n, _ in matched]
    positives = [[q, c["generated_text"]] for q, c, _, _ in matched]
    if (
        remaining
        or len(matched) != ledger["included_triplets"]
        or _digest(indices) != ledger["index_sha256"]
        or _digest(positives) != ledger["chosen_sha256"]
    ):
        raise ValueError("E9 index or chosen fingerprint mismatch")
    return matched


def load_recovery_dataset(
    registry: Path,
    evaluation: EvaluationConfig,
    manifest: dict,
    train_rows: list[dict],
    *,
    algorithm: str,
    max_sequence_length: int,
    limit: int | None,
) -> RecoveryDataset:
    ledger = yaml.safe_load(registry.read_text())
    if (
        ledger["status"] != "verified"
        or ledger["stage"] != "E9"
        or algorithm not in ARMS.values()
        or ledger["train_sha256"] != manifest["splits"]["train"]["sha256"]
        or ledger["validation_sha256"] != manifest["splits"]["validation"]["sha256"]
    ):
        raise ValueError("Verified E9 data on the current split is required")
    checkpoint = read_checkpoint(
        _verified_path(ledger["source_checkpoint"]),
        evaluation.model_manifest,
        allowed_algorithms=frozenset({"GRPO"}),
    )
    source = checkpoint["provenance"]
    if (
        source["provisional"]
        or source["train_sha256"] != ledger["train_sha256"]
        or source["validation_sha256"] != ledger["validation_sha256"]
        or source["prompt_template"] != evaluation.prompt_template
        or source["planned_optimizer_steps"] != checkpoint["optimizer_step"]
        or source.get("forge_training_run_id") != ledger["source_training_run_id"]
    ):
        raise ValueError("E10 requires the original full GRPO checkpoint")
    train = {r["id"]: r for r in train_rows}
    matches = _matched_rows(ledger, evaluation, train)
    if limit is not None and limit > len(matches):
        raise ValueError("limit exceeds E9 triplet count")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["local_path"], local_files_only=True, trust_remote_code=False
    )
    examples, pairs, audit = [], [], []
    selected_tokens = 0
    for qid, chosen, random_negative, greedy in matches[:limit]:
        prompt = render_prompt(evaluation.prompt_template, train[qid]["question"])
        messages = [{"role": "user", "content": prompt}]
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        encoded = []
        # 三个组都检查三条轨迹，避免单独过滤超长回答导致组间题号漂移。
        for generation in (chosen, random_negative, greedy):
            ids = tokenizer.apply_chat_template(
                [
                    *messages,
                    {"role": "assistant", "content": generation["generated_text"]},
                ],
                tokenize=True,
                add_generation_prompt=False,
                return_dict=False,
            )
            if (
                generation["prompt"] != prompt
                or not prefix
                or ids[: len(prefix)] != prefix
                or not len(prefix) < len(ids) <= max_sequence_length
            ):
                raise ValueError(
                    f"Invalid E9 prompt, boundary or sequence length: {qid}"
                )
            encoded.append(ids)
        examples.append(SFTExample(qid, encoded[0], len(prefix)))
        selected_tokens += chosen["generated_tokens"]
        item = {
            "id": qid,
            "included": True,
            "input_tokens": len(encoded[0]),
            "chosen_sample_index": chosen["sample_index"],
        }
        if algorithm != ARMS["rsft"]:
            if algorithm == ARMS["sampled"]:
                negative, rejected = random_negative, encoded[1]
            else:
                negative, rejected = greedy, encoded[2]
            pairs.append(
                DPOPair(
                    qid,
                    encoded[0],
                    len(prefix),
                    rejected,
                    len(prefix),
                    "incorrect",
                    chosen["generated_tokens"],
                    negative["generated_tokens"],
                )
            )
            item.update(
                rejected_sample_index=negative["sample_index"],
                rejected_input_tokens=len(rejected),
            )
            selected_tokens += negative["generated_tokens"]
        audit.append(item)
    cost = ledger["costs"]
    discarded_key = (
        "dpo_discarded_response_tokens" if pairs else "rsft_discarded_response_tokens"
    )
    provenance = {
        "pool_summary_sha256": sha256_file(registry),
        "pool_generated_tokens_total": cost["known_generated_tokens_total"],
        "pool_generation_seconds_total": cost["known_generation_seconds_total"],
        discarded_key: cost["known_generated_tokens_total"] - selected_tokens,
        "shared_pool": "E9",
        "parent_checkpoint_sha256": checkpoint["revision"],
        "parent_run": ledger["source_training_run_id"],
        "index_sha256": ledger["index_sha256"],
        "chosen_sha256": ledger["chosen_sha256"],
        "encoded_chosen_sha256": _digest([[x.id, x.input_ids] for x in examples]),
        "selected_generation_tokens": selected_tokens,
        "algorithm": algorithm,
        "dataset_implementation_sha256": sha256_file(Path(__file__)),
    }
    return RecoveryDataset(checkpoint, tokenizer, examples, pairs, audit, provenance)
