"""E9：从冻结的 GRPO 末轮权重采集训练题贪心输出，仅对错题做组采样。"""

import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import yaml

from algos import recovery_data
from algos.sft_data import load_training_split
from eval.gsm8k import render_prompt, sha256_file
from eval.sampling import SamplingEvaluationConfig, load_sampling_config
from monitor.forge import ForgeRun, load_forge_config
from rewards import verifier
from rollout import hf_backend
from rollout.checkpoints import read_checkpoint


def _prepare(
    path: Path, part: str
) -> tuple[SamplingEvaluationConfig, dict, list[dict], dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = load_sampling_config(path.parent / raw["sampling_config"])
    base = cfg.base_evaluation
    manifest, train = load_training_split(base.data_manifest)
    parent = (path.parent / raw["source_run"]).resolve()
    training = json.loads((parent / "training.json").read_text())
    if training["status"] != "completed" or training["provisional"]:
        raise ValueError("E9 requires completed, full GRPO training")
    model = read_checkpoint(
        parent / training["final_checkpoint"],
        base.model_manifest,
        allowed_algorithms=frozenset({"GRPO"}),
    )
    source = model["provenance"]
    if (
        model["revision"] != raw["checkpoint_sha256"]
        or source["provisional"]
        or model["optimizer_step"] != training["optimizer_steps"]
        or model["optimizer_step"] != source["planned_optimizer_steps"]
        or source["train_sha256"] != manifest["splits"]["train"]["sha256"]
        or source["validation_sha256"] != manifest["splits"]["validation"]["sha256"]
        or source["prompt_template"] != base.prompt_template
    ):
        raise ValueError("GRPO checkpoint or training protocol mismatch")

    # 用真实题序核对上一轮的训练覆盖，避免把更新期间的回答混入新样本。
    rollouts = parent / "rollout_summary.jsonl"
    if sha256_file(rollouts) != raw["rollout_sha256"]:
        raise ValueError("GRPO rollout log fingerprint mismatch")
    with rollouts.open(encoding="utf-8") as stream:
        history = [json.loads(line)["question_id"] for line in stream]
    used = set(history)
    expected = (
        source["planned_rollout_steps"]
        * source["training_parameters"]["prompts_per_step"]
    )
    if (
        len(history) != expected
        or len(used) != expected
        or not used.issubset({row["id"] for row in train})
    ):
        raise ValueError("Unexpected GRPO training membership")
    remaining = [row for row in train if row["id"] not in used]
    random.Random(cfg.seed).shuffle(remaining)
    size = raw["pilot_size"]
    if type(size) is not int or not 0 < size < len(remaining):
        raise ValueError("pilot_size must leave a nonempty remainder")
    if part not in ("pilot", "remainder"):
        raise ValueError("Unknown E9 partition")
    pilot = part == "pilot"
    rows = remaining[:size] if pilot else remaining[size:]
    greedy_batch = raw["greedy_batch_size"]
    gap = raw["max_negative_token_gap"]
    if type(greedy_batch) is not int or greedy_batch < 1:
        raise ValueError("greedy_batch_size must be a positive integer")
    if type(gap) is not int or gap < 0:
        raise ValueError("max_negative_token_gap must be a nonnegative integer")
    meta = {
        "stage": "E9",
        "algorithm": "GRPO",
        "part": part,
        "provisional": pilot,
        "source_training_run_id": training.get("forge_run_id"),
        "source_optimizer_step": model["optimizer_step"],
        "training_seed": model["training_seed"],
        "selection_seed": cfg.seed,
        # 两个分片复用同一份洗牌，温度采样分别使用各自的起始偏移。
        "evaluation_seed": cfg.seed if pilot else cfg.seed + size,
        "excluded_questions": len(used),
        "eligible_questions": len(remaining),
        "requested_examples": len(rows),
        "train_sha256": source["train_sha256"],
        "validation_sha256": source["validation_sha256"],
        "initial_revision": model["initial_revision"],
        "checkpoint_sha256": model["revision"],
        "rollout_sha256": raw["rollout_sha256"],
        "prompt_template": base.prompt_template,
        "max_new_tokens": base.max_new_tokens,
        "greedy_batch_size": greedy_batch,
        "batch_size": cfg.batch_size,
        "num_samples": cfg.num_samples,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "top_k": cfg.top_k,
        "max_negative_token_gap": gap,
        "fingerprints": {
            "config": sha256_file(path),
            "sampling_config": sha256_file(cfg.path),
            "evaluation_config": sha256_file(base.path),
            "source_training": sha256_file(parent / "training.json"),
            "verifier_config": sha256_file(base.verifier_config),
            "verifier": sha256_file(Path(verifier.__file__)),
            "backend": sha256_file(Path(hf_backend.__file__)),
            "selection": sha256_file(Path(recovery_data.__file__)),
            "collector": sha256_file(Path(__file__)),
        },
    }
    return cfg, model, rows, meta


def _collect(
    rows: list[dict],
    run: Path,
    tokenizer: Any,
    model: Any,
    *,
    sample: bool,
    meta: dict,
    check: verifier.VerifierConfig,
    costs: Counter,
    tracker: ForgeRun | None,
) -> dict[str, list[dict]]:
    phase = "sampling" if sample else "greedy"
    batch_size = meta["batch_size"] if sample else meta["greedy_batch_size"]
    n = meta["num_samples"] if sample else 1
    results = {}
    with (run / f"{phase}.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            prompts = [
                render_prompt(meta["prompt_template"], row["question"]) for row in batch
            ]
            costs["attempted_generations"] += len(batch) * n
            groups = hf_backend.generate_grouped(
                tokenizer,
                model,
                prompts,
                max_new_tokens=meta["max_new_tokens"],
                num_samples=n,
                do_sample=sample,
                temperature=meta["temperature"],
                top_p=meta["top_p"],
                top_k=meta["top_k"],
            )
            # 判分失败时也要记录本批所有已返回回答的实际成本。
            for group in groups:
                costs["successful_generations"] += len(group)
                costs[f"{phase}_tokens"] += sum(g["generated_tokens"] for g in group)
                costs[f"{phase}_seconds"] += sum(g["generation_seconds"] for g in group)
            for row, group in zip(batch, groups, strict=True):
                if [g["sample_index"] for g in group] != list(range(n)):
                    raise ValueError("Incomplete or unordered candidate group")
                entries = []
                for generation in group:
                    outcome = verifier.verify_response(
                        generation["generated_text"],
                        row["answer"],
                        config=check,
                        truncated=generation["truncated"],
                    )
                    entries.append(
                        {"generation": generation, "verification": asdict(outcome)}
                    )
                    costs[f"{phase}_correct"] += outcome.reward
                results[row["id"]] = entries
                print(
                    json.dumps(
                        {"id": row["id"], "samples": entries}, ensure_ascii=False
                    ),
                    file=stream,
                )
            stream.flush()
            if tracker:
                tracker.log_metrics(
                    {
                        f"rollout/{phase}_questions": len(results),
                        f"rollout/{phase}_accuracy": costs[f"{phase}_correct"]
                        / (len(results) * n),
                        "cost/generated_tokens": costs["greedy_tokens"]
                        + costs["sampling_tokens"],
                        "cost/generation_seconds": costs["greedy_seconds"]
                        + costs["sampling_seconds"],
                    },
                    step=costs["successful_generations"],
                )
    return results


def _write_selection(
    run: Path,
    greedy: dict[str, list[dict]],
    sampled: dict[str, list[dict]],
    meta: dict,
    check: verifier.VerifierConfig,
) -> dict:
    reasons = Counter()
    recoverable = 0
    selected_tokens = 0
    with (run / "selection.jsonl").open("x", encoding="utf-8") as out:
        for qid, (first,) in greedy.items():
            candidates = sampled.get(qid, [])
            audit = recovery_data.select_triplet(
                qid,
                first,
                candidates,
                seed=meta["selection_seed"],
                max_negative_token_gap=meta["max_negative_token_gap"],
                verifier=check,
            )
            print(json.dumps(audit), file=out)
            reasons[audit["reason"]] += 1
            recoverable += int(audit["sampled_correct"] > 0)
            if audit["reason"] == "included":
                chosen = candidates[audit["chosen_index"]]
                rejected = candidates[audit["sampled_rejected_index"]]
                selected_tokens += sum(
                    item["generation"]["generated_tokens"]
                    for item in (first, chosen, rejected)
                )
    return {
        "greedy_errors": len(sampled),
        "recoverable_questions": recoverable,
        "included_triplets": reasons["included"],
        "reason_counts": dict(reasons),
        "selected_tokens": selected_tokens,
    }


def build_recovery_pool(
    config: Path,
    output_root: Path,
    *,
    part: str = "pilot",
    dry_run: bool = False,
    track: bool = True,
) -> dict:
    cfg, checkpoint, rows, meta = _prepare(config.resolve(), part)
    check = verifier.load_verifier_config(cfg.base_evaluation.verifier_config)
    ids = [row["id"] for row in rows]
    if dry_run:
        return {**meta, "status": "prepared", "question_ids": ids}

    output_root.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=f"recovery-{part}-", dir=output_root))
    print("E9 directory", run, flush=True)
    with (run / "preparation.json").open("x") as f:
        json.dump({**meta, "question_ids": ids}, f, indent=2)
    summary = {**meta, "status": "failed"}
    costs = Counter()
    tracker = None
    started = perf_counter()
    try:
        if track and cfg.tracking_config:
            tracker = ForgeRun(
                load_forge_config(cfg.tracking_config),
                stage=meta["stage"],
                algorithm=meta["algorithm"],
                job_type="rollout",
                dataset=f"gsm8k-train-{part}{len(rows)}-greedy-n{cfg.num_samples}",
                run_id=None,
                run_config=meta,
                output_dir=run / "forge",
            )
            summary["forge_run_id"] = tracker.run.id
            print("Forge", tracker.url, flush=True)
        _, tokenizer, model = hf_backend.load_local_model(checkpoint)
        torch.manual_seed(meta["evaluation_seed"])
        greedy = _collect(
            rows,
            run,
            tokenizer,
            model,
            sample=False,
            meta=meta,
            check=check,
            costs=costs,
            tracker=tracker,
        )
        errors = [
            row for row in rows if not greedy[row["id"]][0]["verification"]["reward"]
        ]
        print("Greedy errors", len(errors), "of", len(rows), flush=True)
        sampled = _collect(
            errors,
            run,
            tokenizer,
            model,
            sample=True,
            meta=meta,
            check=check,
            costs=costs,
            tracker=tracker,
        )
        summary.update(_write_selection(run, greedy, sampled, meta, check))
        files = [
            "preparation.json",
            "greedy.jsonl",
            "sampling.jsonl",
            "selection.jsonl",
        ]
        summary.update(
            discarded_tokens=costs["greedy_tokens"]
            + costs["sampling_tokens"]
            - summary["selected_tokens"],
            peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
            files_sha256={name: sha256_file(run / name) for name in files},
        )
        summary["status"] = "completed"
    except BaseException as error:
        summary["error_type"] = type(error).__name__
        raise
    finally:
        complete_cost = (
            costs["successful_generations"] == costs["attempted_generations"]
        )
        summary.update(
            costs=dict(costs),
            cost_incomplete=not complete_cost,
            known_generated_tokens_total=costs["greedy_tokens"]
            + costs["sampling_tokens"],
            known_generation_seconds_total=costs["greedy_seconds"]
            + costs["sampling_seconds"],
            elapsed_seconds=perf_counter() - started,
        )
        target = run / "summary.json"
        temporary = target.with_suffix(".tmp")
        with temporary.open("x") as stream:
            json.dump(summary, stream, indent=2)
        temporary.replace(target)
        print("E9 report", target, flush=True)
        if tracker:
            try:
                tracker.run.summary.update(
                    {
                        "provenance/execution_status": summary["status"],
                        "provenance/source_summary_sha256": sha256_file(target),
                        "rollout/greedy_errors": summary.get("greedy_errors"),
                        "rollout/recoverable_questions": summary.get(
                            "recoverable_questions"
                        ),
                        "rollout/included_triplets": summary.get("included_triplets"),
                        "cost/known_generated_tokens": summary[
                            "known_generated_tokens_total"
                        ],
                        "cost/known_generation_seconds": summary[
                            "known_generation_seconds_total"
                        ],
                        "cost/discarded_tokens": summary.get("discarded_tokens"),
                        "cost/incomplete": summary["cost_incomplete"],
                        "time/elapsed_seconds": summary["elapsed_seconds"],
                        "memory/peak_allocated_bytes": summary.get(
                            "peak_memory_allocated_bytes"
                        ),
                        "memory/peak_reserved_bytes": summary.get(
                            "peak_memory_reserved_bytes"
                        ),
                    }
                )
            finally:
                tracker.close(exit_code=int(summary["status"] != "completed"))
    return summary
