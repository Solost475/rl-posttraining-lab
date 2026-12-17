"""E7：用同源偏好对训练标量奖励模型，复用 TRL 的 Bradley–Terry 损失。"""

import json
import math
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any, TextIO

import torch
import trl
import yaml
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainerCallback,
    set_seed,
)
from trl import RewardConfig, RewardTrainer

from algos.dpo_data import select_and_encode_dpo_pairs
from algos.dpo_training import load_dpo_config
from algos.sft_data import load_training_split
from algos.sft_training import save_checkpoint
from eval.gsm8k import load_evaluation_config, sha256_file
from monitor.forge import ForgeRun, load_forge_config
from rollout.hf_backend import read_initial_manifest


class RewardLog(TrainerCallback):
    """只记录优化器更新的日志。TRL 结束时还会发一次不含 loss 的总表。"""

    def __init__(self, stream: TextIO, tracker: ForgeRun | None):
        self.stream = stream
        self.tracker = tracker
        self.started = perf_counter()
        self.tokens = 0

    def on_log(
        self, args: Any, state: Any, control: Any, logs: dict[str, float], **kwargs: Any
    ) -> None:
        if "loss" not in logs:
            return
        self.tokens = int(logs["num_tokens"])
        metrics = {
            f"train/{k}": float(v)
            for k, v in logs.items()
            if isinstance(v, (int, float))
        }
        metrics.update(
            {
                "train/optimizer_step": state.global_step,
                "cost/input_tokens": self.tokens,
                "time/elapsed_seconds": perf_counter() - self.started,
                "memory/peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "memory/peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        )
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(
                f"Non-finite reward training metrics at {state.global_step}"
            )
        print(json.dumps(metrics), file=self.stream, flush=True)
        if self.tracker:
            self.tracker.log_metrics(metrics, step=state.global_step)


def train_reward(
    config: Path,
    output_dir: Path,
    *,
    variant: str,
    pool_summary: Path | None = None,
    max_steps: int | None = None,
    track: bool = True,
) -> Path:
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    params = yaml.safe_load(config.read_text())
    source = load_dpo_config(config.parent / params["dpo_config"])
    base = load_evaluation_config(source.evaluation_config)
    manifest, rows = load_training_split(base.data_manifest)
    initial = read_initial_manifest(base.model_manifest)
    model_path = initial["local_path"]
    seed = params["training_seed"]
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, padding_side="right"
    )
    pairs, audit, pool = select_and_encode_dpo_pairs(
        pool_summary or source.rollout_pool_summary,
        rows,
        tokenizer,
        expected_train_sha256=manifest["splits"]["train"]["sha256"],
        expected_initial_revision=initial["revision"],
        prompt_template=base.prompt_template,
        max_sequence_length=source.max_sequence_length,
        selection_seed=source.training_seed,
        prefer_numeric_errors=params["variants"][variant],
    )
    dataset = Dataset.from_dict(
        {
            "chosen_ids": [p.chosen_input_ids for p in pairs],
            "rejected_ids": [p.rejected_input_ids for p in pairs],
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=f"rm-{variant}-", dir=output_dir))
    print("Reward training directory", run, flush=True)
    with (run / "pairs.jsonl").open("x") as f:
        for item in audit:
            print(json.dumps(item), file=f)
    batch_pairs = params["micro_batch_pairs"] * params["gradient_accumulation_steps"]
    steps = math.ceil(len(pairs) / batch_pairs) * params["epochs"]
    provenance = {
        "algorithm": f"RM-{variant}",
        "stage": "E7",
        "training_seed": seed,
        "initial_model_id": initial["model_id"],
        "initial_revision": initial["revision"],
        "prompt_template": base.prompt_template,
        "train_sha256": manifest["splits"]["train"]["sha256"],
        "validation_sha256": manifest["splits"]["validation"]["sha256"],
        "rollout_pool_provenance": pool,
        "training_parameters": params,
        "pair_count": len(pairs),
        "pairs_sha256": sha256_file(run / "pairs.jsonl"),
        "trl_version": trl.__version__,
        "training_code_sha256": sha256_file(Path(__file__)),
        "provisional": max_steps is not None,
        "planned_steps": max_steps or steps,
    }
    (run / "preparation.json").write_text(json.dumps(provenance, indent=2))
    tracker = None
    if track:
        tracker = ForgeRun(
            load_forge_config(source.tracking_config),
            stage="E7",
            algorithm=provenance["algorithm"],
            job_type="train",
            dataset=f"gsm8k-pairs{len(pairs)}",
            run_config=provenance,
            run_id=None,
            output_dir=run / "forge",
        )
        provenance["forge_training_run_id"] = tracker.run.id
    start = perf_counter()
    summary = {**provenance, "status": "failed"}
    try:
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            num_labels=1,
            dtype=torch.float32,
            local_files_only=True,
            attn_implementation="sdpa",
        ).to("cuda")
        # 新增打分头从平局开始，避免随机初始化放大末层隐态的尺度差异。
        torch.nn.init.zeros_(model.score.weight)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.base_model.parameters(),
                    "lr": params["learning_rate"],
                },
                {
                    "params": model.score.parameters(),
                    "lr": params["head_learning_rate"],
                },
            ],
            weight_decay=params["weight_decay"],
            foreach=False,
        )
        args = RewardConfig(
            output_dir=str(run / "trainer"),
            seed=seed,
            data_seed=seed,
            num_train_epochs=params["epochs"],
            max_steps=max_steps or -1,
            per_device_train_batch_size=params["micro_batch_pairs"],
            gradient_accumulation_steps=params["gradient_accumulation_steps"],
            learning_rate=params["learning_rate"],
            lr_scheduler_type="cosine",
            warmup_steps=int((max_steps or steps) * params["warmup_ratio"]),
            max_grad_norm=params["max_grad_norm"],
            center_rewards_coefficient=params["center_rewards_coefficient"],
            max_length=source.max_sequence_length,
            pad_to_multiple_of=8,
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1,
            logging_nan_inf_filter=False,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        )
        with (run / "metrics.jsonl").open("x") as stream:
            logger = RewardLog(stream, tracker)
            trainer = RewardTrainer(
                model=model,
                args=args,
                train_dataset=dataset,
                processing_class=tokenizer,
                optimizers=(optimizer, None),
                callbacks=[logger],
            )
            result = trainer.train()
        if result.global_step != (max_steps or steps) or logger.tokens <= 0:
            raise RuntimeError("Incomplete reward training")
        ckpt = save_checkpoint(
            model, tokenizer, run, step=result.global_step, provenance=provenance
        )
        summary.update(
            status="completed",
            cost_incomplete=False,
            optimizer_steps=result.global_step,
            input_tokens_forward=logger.tokens,
            supervised_tokens_forward=None,
            completed_compute_seconds=result.metrics["train_runtime"],
            training_loss=result.training_loss,
            final_checkpoint=str(ckpt.relative_to(run)),
            checkpoint_sha256=sha256_file(ckpt),
        )
    except BaseException as error:
        summary["error_type"] = type(error).__name__
        if tracker:
            tracker.close(exit_code=1)
        raise
    finally:
        summary.update(
            elapsed_seconds=perf_counter() - start,
            peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        with (run / "training.json").open("x") as f:
            json.dump(summary, f, indent=2)
    if tracker:
        tracker.finish_training(
            summary,
            {
                name: run / name
                for name in (
                    "metrics.jsonl",
                    "pairs.jsonl",
                    "preparation.json",
                    summary["final_checkpoint"],
                )
            },
        )
        (run / "tracking.json").write_text(
            json.dumps({"status": "synced", "url": tracker.url})
        )
    return run
