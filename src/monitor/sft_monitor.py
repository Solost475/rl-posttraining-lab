import json
import os
import resource
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from algos.sft_data import encode_training_examples
from eval.gsm8k import EvaluationConfig, load_validation, render_prompt
from monitor.sft_metrics import evaluation_state, teacher_forced_validation
from rewards.verifier import load_verifier_config, verify_response
from rollout.hf_backend import generate_once


@dataclass(frozen=True)
class SFTMonitoringConfig:
    validation_every_steps: int = 0
    validation_limit: int | None = None
    generation_every_steps: int = 0
    generation_examples: int = 4
    diagnostics_every_steps: int = 20
    entropy_tokens_per_batch: int = 8
    evaluate_on_start: bool = False
    final_evaluation: bool = False

    def __post_init__(self) -> None:
        for name in (
            "validation_every_steps",
            "generation_every_steps",
            "diagnostics_every_steps",
            "entropy_tokens_per_batch",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.generation_examples) is not int or self.generation_examples < 1:
            raise ValueError("generation_examples must be positive")
        if self.validation_limit is not None and (
            type(self.validation_limit) is not int or self.validation_limit < 1
        ):
            raise ValueError("validation_limit must be positive or null")
        if (
            type(self.evaluate_on_start) is not bool
            or type(self.final_evaluation) is not bool
        ):
            raise ValueError("Monitoring switches must be literal booleans")


def system_metrics(directory: Path, device: torch.device) -> dict[str, int | float]:
    # resource 是进程统计；GPU 整卡利用率仍由 SDK/驱动采样，缺失不伪造为零。
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = {
        "system/process_peak_rss_bytes": usage.ru_maxrss * 1024,
        "system/process_cpu_seconds": usage.ru_utime + usage.ru_stime,
        "system/disk_free_bytes": shutil.disk_usage(directory).free,
    }
    status = Path("/proc/self/statm")
    if status.is_file():
        result["system/process_rss_bytes"] = int(
            status.read_text().split()[1]
        ) * os.sysconf("SC_PAGE_SIZE")
    if device.type == "cuda":
        result.update(
            {
                "memory/allocated_bytes": torch.cuda.memory_allocated(device),
                "memory/reserved_bytes": torch.cuda.memory_reserved(device),
                "memory/peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "memory/peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
        )
    return result


class SFTMonitor:
    def __init__(
        self,
        settings: SFTMonitoringConfig,
        evaluation: EvaluationConfig,
        tokenizer: Any,
        run_dir: Path,
        *,
        max_sequence_length: int,
        pad_id: int,
    ) -> None:
        self.settings, self.evaluation, self.tokenizer = settings, evaluation, tokenizer
        self.run_dir, self.pad_id = run_dir, pad_id
        self.validation_path = run_dir / "validation.jsonl"
        self.samples_path = run_dir / "diagnostic_samples.jsonl"
        self.validation_path.touch(exist_ok=False)
        self.samples_path.touch(exist_ok=False)
        self.examples, self.rows = [], []
        self.totals = {
            "validation_input_tokens": 0,
            "validation_supervised_tokens": 0,
            "validation_examples_forward": 0,
            "validation_seconds_total": 0.0,
            "diagnostic_generation_attempts": 0,
            "diagnostic_generations_returned": 0,
            "diagnostic_generated_tokens": 0,
            "diagnostic_generation_seconds_total": 0.0,
            "monitoring_seconds_total": 0.0,
            "monitoring_cost_incomplete": False,
        }
        self.last_metrics = {}
        self.verifier = None
        if settings.validation_every_steps or settings.generation_every_steps:
            _, rows = load_validation(evaluation.data_manifest)
            if (
                settings.validation_limit is not None
                and settings.validation_limit > len(rows)
            ):
                raise ValueError("Monitoring validation_limit exceeds validation split")
            self.rows = (
                rows
                if settings.validation_limit is None
                else rows[: settings.validation_limit]
            )
            self.examples, audit = encode_training_examples(
                self.rows,
                tokenizer,
                prompt_template=evaluation.prompt_template,
                max_sequence_length=max_sequence_length,
            )
            if not all(row["included"] for row in audit):
                raise ValueError(
                    "Validation targets cannot be silently filtered for length"
                )
            if settings.generation_every_steps:
                self.verifier = load_verifier_config(evaluation.verifier_config)
        self.validation_steps, self.generation_steps = set(), set()

    def _validation_forward(self, inputs: int, targets: int) -> None:
        self.totals["validation_input_tokens"] += inputs
        self.totals["validation_supervised_tokens"] += targets
        self.totals["validation_examples_forward"] += 1

    def run(
        self, model: Any, step: int, *, final: bool = False
    ) -> dict[str, int | float]:
        started = perf_counter()
        result = {}
        event = {
            "optimizer_step": step,
            "status": "running",
            "scope": "fixed_validation_monitor_not_final_generation_benchmark",
        }
        try:
            if (
                self.settings.validation_every_steps
                and step not in self.validation_steps
                and (
                    final
                    or step == 0
                    or step % self.settings.validation_every_steps == 0
                )
            ):
                metrics = teacher_forced_validation(
                    model,
                    self.examples,
                    self.pad_id,
                    entropy_tokens=self.settings.entropy_tokens_per_batch,
                    on_forward=self._validation_forward,
                )
                self.totals["validation_seconds_total"] += metrics["seconds"]
                result.update(
                    {
                        "validation/" + key: value
                        for key, value in metrics.items()
                        if value is not None
                    }
                )
                self.validation_steps.add(step)
            if (
                self.settings.generation_every_steps
                and step not in self.generation_steps
                and (
                    final
                    or step == 0
                    or step % self.settings.generation_every_steps == 0
                )
            ):
                outcomes, tokens, lengths, seconds = {}, 0, [], 0.0
                with (
                    evaluation_state(model),
                    (self.samples_path).open("a", encoding="utf-8") as stream,
                ):
                    for row in self.rows[: self.settings.generation_examples]:
                        self.totals["diagnostic_generation_attempts"] += 1
                        with torch.autocast(
                            device_type=model.device.type,
                            dtype=torch.bfloat16,
                            enabled=model.device.type == "cuda",
                        ):
                            generation = generate_once(
                                self.tokenizer,
                                model,
                                render_prompt(
                                    self.evaluation.prompt_template, row["question"]
                                ),
                                self.evaluation.max_new_tokens,
                            )
                        self.totals["diagnostic_generations_returned"] += 1
                        self.totals["diagnostic_generated_tokens"] += generation[
                            "generated_tokens"
                        ]
                        self.totals["diagnostic_generation_seconds_total"] += (
                            generation["generation_seconds"]
                        )
                        record = {
                            "optimizer_step": step,
                            "id": row["id"],
                            "question": row["question"],
                            "reference_solution": row["answer"],
                            "generation": generation,
                            "precision": "bf16_autocast_fp32_parameters",
                            "provisional": True,
                        }
                        try:
                            verified = verify_response(
                                generation["generated_text"],
                                row["answer"],
                                config=self.verifier,
                                truncated=generation["truncated"],
                            )
                            record["outcome"] = verified.outcome
                        finally:
                            # 即使评分失败，已返回的回答及其成本仍保留。
                            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stream.flush()
                        outcomes[verified.outcome] = (
                            outcomes.get(verified.outcome, 0) + 1
                        )
                        tokens += generation["generated_tokens"]
                        lengths.append(generation["generated_tokens"])
                        seconds += generation["generation_seconds"]
                count = len(lengths)
                result.update(
                    {
                        "diagnostics/greedy_accuracy": outcomes.get("correct", 0)
                        / count,
                        "diagnostics/examples": count,
                        "diagnostics/mean_response_tokens": tokens / count,
                        "diagnostics/max_response_tokens": max(lengths),
                        "diagnostics/generation_seconds": seconds,
                    }
                )
                for outcome in (
                    "correct",
                    "incorrect",
                    "format_failure",
                    "parse_failure",
                    "truncated",
                ):
                    result["diagnostics/" + outcome + "_rate"] = (
                        outcomes.get(outcome, 0) / count
                    )
                self.generation_steps.add(step)
            event.update(status="completed", metrics=result)
            self.last_metrics.update(result)
            return result
        except BaseException:
            self.totals["monitoring_cost_incomplete"] = True
            event["status"] = "failed"
            raise
        finally:
            self.totals["monitoring_seconds_total"] += perf_counter() - started
            if result or event["status"] == "failed":
                with self.validation_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                    stream.flush()
