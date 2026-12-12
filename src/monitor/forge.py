import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import wandb
import yaml

from monitor.experiments import EvaluationRecord

FORGE_API = "https://api.forge.coreweave.com"
OUTCOMES = ("correct", "incorrect", "format_failure", "parse_failure", "truncated")


@dataclass(frozen=True)
class ForgeConfig:
    enabled: bool
    base_url: str
    entity: str
    project: str

    def __post_init__(self) -> None:
        # 防止把全局登录密钥意外发送到配置中的其他主机。
        if self.base_url.rstrip("/") != FORGE_API:
            raise ValueError("Forge tracking requires the verified CoreWeave API host")
        if type(self.enabled) is not bool or not self.entity or not self.project:
            raise ValueError("Invalid Forge project configuration")


def load_forge_config(path: Path) -> ForgeConfig:
    return ForgeConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def run_name(
    *,
    stage: str,
    algorithm: str,
    job_type: str,
    dataset: str,
    evaluation_seed: int | None = None,
    training_seed: int | None = None,
    suffix: str | None = None,
) -> str:
    seeds = []
    if training_seed is not None:
        seeds.append(f"ts{training_seed}")
    if evaluation_seed is not None:
        seeds.append(f"es{evaluation_seed}")
    parts = (
        [stage, algorithm, job_type, dataset, *seeds]
        if seeds
        else [stage, algorithm, job_type, dataset, "seed-na"]
    )
    if suffix:
        parts.append(suffix)
    return "-".join(parts)


def assert_private_project(config: ForgeConfig) -> wandb.Api:
    if not config.enabled:
        raise ValueError("Forge tracking is disabled in its configuration")
    try:
        logged_in = wandb.login(host=config.base_url, verify=True, prompt=False)
    except Exception as error:
        # WSL 下 wandb-core 守护进程冷启动偶发 10s 超时；回退读取本地登录态后，
        # 仍由下方 60s 超时的服务端 GraphQL 请求强校验凭据有效性与项目 PRIVATE 属性。
        if "did not respond in time" not in str(
            error
        ) and "service process is busy" not in str(error):
            raise
        logged_in = wandb.login(host=config.base_url, verify=False, prompt=False)
    if not logged_in:
        raise RuntimeError("Forge login is required; run wandb login interactively")
    api = wandb.Api(overrides={"base_url": config.base_url}, timeout=60)
    # SDK 默认 Project 查询没有 access，上传前显式确认，避免默认公开。
    query = "query ProjectVisibility($name: String!, $entity: String!) { project(name: $name, entityName: $entity) { name access } }"
    data = api._service_api.execute_graphql(
        query, {"name": config.project, "entity": config.entity}, parse=json.loads
    )
    project = data.get("project")
    if project is None or project.get("access") != "PRIVATE":
        raise RuntimeError(
            "Create or select a verified PRIVATE Forge project before uploading"
        )
    return api


def _assert_no_credentials(text: str, api: wandb.Api) -> None:
    key = api.api_key
    if (isinstance(key, str) and key and key in text) or re.search(
        r"wandb_v1_[A-Za-z0-9_]{60,}", text
    ):
        raise ValueError(
            "Credentials must not appear in experiment notes or configuration"
        )


def update_stage_notes(config: ForgeConfig, run_id: str, notes: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
        raise ValueError("Invalid Forge run ID")
    api = assert_private_project(config)
    _assert_no_credentials(notes, api)
    run = api.run(f"{config.entity}/{config.project}/{run_id}")
    run.notes = notes
    run.update()


class ForgeRun:
    def __init__(
        self,
        config: ForgeConfig,
        *,
        stage: str,
        algorithm: str,
        job_type: str,
        dataset: str,
        run_id: str | None,
        run_config: dict[str, Any],
        output_dir: Path,
        historical: bool = False,
        notes: str = "",
    ) -> None:
        api = assert_private_project(config)
        # 人工编辑的笔记和配置也不能误把登录凭据作为实验内容上传。
        _assert_no_credentials(notes, api)
        _assert_no_credentials(json.dumps(run_config, default=str), api)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.algorithm = algorithm
        self.historical = historical
        self.name = run_name(
            stage=stage,
            algorithm=algorithm,
            job_type=job_type,
            dataset=dataset,
            evaluation_seed=run_config.get("evaluation_seed"),
            training_seed=run_config.get("training_seed"),
            suffix="import" if historical else run_config.get("name_suffix"),
        )
        settings = wandb.Settings(
            base_url=config.base_url,
            disable_code=True,
            disable_git=True,
            console="off",
            # 历史补录不能把当前上传进程的系统遥测伪装成原运行数据。
            x_disable_stats=historical,
            x_disable_meta=historical,
            x_disable_machine_info=historical,
        )
        metadata = {
            **run_config,
            "stage": stage,
            "algorithm": algorithm,
            "job_type": job_type,
            "dataset": dataset,
            "record_type": "historical_import" if historical else "live_execution",
        }
        self.run = wandb.init(
            entity=config.entity,
            project=config.project,
            id=run_id,
            name=self.name,
            group=stage,
            job_type=job_type,
            tags=[
                f"stage:{stage}",
                f"algo:{algorithm}",
                f"job:{job_type}",
                "historical-import" if historical else "live",
                "provisional" if run_config.get("provisional") else "formal",
            ],
            config=metadata,
            notes=notes,
            dir=str(output_dir),
            mode="online",
            resume="allow" if run_id else None,
            save_code=False,
            settings=settings,
        )
        # 复用刚通过 PRIVATE 校验的 Api 客户端，避免 WSL 下 log_artifact 懒加载重复触发 10s 认证超时。
        if (
            hasattr(self.run, "_cached_public_api")
            and self.run._cached_public_api is None
        ):
            self.run._cached_public_api = api
        axis = (
            "train/optimizer_step"
            if job_type == "train"
            else "eval/examples"
            if job_type == "eval"
            else "progress/items"
        )
        self.step_metric = axis
        self.run.define_metric(axis)
        self.run.define_metric(
            "train/*" if job_type == "train" else "eval/*", step_metric=axis
        )
        self.run.define_metric("cost/*", step_metric=axis)
        self.run.define_metric("memory/*", step_metric=axis)
        for namespace in (
            "validation",
            "diagnostics",
            "health",
            "system",
            "time",
            "rollout",
        ):
            self.run.define_metric(namespace + "/*", step_metric=axis)
        self._counts = Counter({name: 0 for name in OUTCOMES})
        self._group_counts = Counter({"all_correct": 0, "all_wrong": 0, "mixed": 0})
        self._tokens = 0
        self._seconds = 0.0
        self._scored = 0
        self._groups_scored = 0
        self._closed = False

    @property
    def url(self) -> str:
        return self.run.url

    def log_metrics(self, metrics: dict[str, int | float], *, step: int) -> None:
        """step 决定日志写入顺序，横轴优先使用训练器传入的实际计数。"""
        # 在线 RL 每轮采样可能更新多次，也可能只缓冲。保留真实优化步。
        self.run.log({self.step_metric: step, **metrics}, step=step)

    def close(self, *, exit_code: int = 0) -> None:
        if not self._closed:
            self.run.finish(exit_code=exit_code)
            self._closed = True

    def finish_training(self, summary: dict[str, Any], files: dict[str, Path]) -> None:
        """训练产物单独归档，不复用评测 finish，也不生成不存在的准确率。"""
        pool_info = summary.get("rollout_pool_provenance") or {}
        extra_pool_cost: dict[str, Any] = (
            {
                "cost/pool_generated_tokens_total": pool_info.get(
                    "pool_generated_tokens_total"
                ),
                "cost/pool_generation_seconds_total": pool_info.get(
                    "pool_generation_seconds_total"
                ),
                "cost/pool_discarded_response_tokens": pool_info.get(
                    "rsft_discarded_response_tokens",
                    pool_info.get("dpo_discarded_response_tokens"),
                ),
            }
            if pool_info
            else {}
        )
        if "ref_precompute_seconds" in summary:
            extra_pool_cost["cost/ref_precompute_seconds"] = summary[
                "ref_precompute_seconds"
            ]
            extra_pool_cost["cost/ref_precompute_input_tokens"] = summary[
                "ref_precompute_input_tokens"
            ]
        if "rollout_generations_total" in summary:
            extra_pool_cost["cost/rollout_generations_total"] = summary[
                "rollout_generations_total"
            ]
            extra_pool_cost["cost/rollout_tokens_total"] = summary[
                "rollout_tokens_total"
            ]
            extra_pool_cost["cost/zero_variance_rollout_tokens_total"] = summary[
                "zero_variance_rollout_tokens_total"
            ]
            extra_pool_cost["cost/rollout_seconds_total"] = summary[
                "rollout_seconds_total"
            ]
        self.run.summary.update(
            {
                "train/optimizer_steps_completed": summary["optimizer_steps"],
                "cost/input_tokens_total": summary["input_tokens_forward"],
                "cost/supervised_tokens_total": summary["supervised_tokens_forward"],
                "cost/compute_seconds_total": summary["completed_compute_seconds"],
                "time/execution_seconds": summary["elapsed_seconds"],
                "memory/peak_allocated_bytes": summary.get(
                    "peak_memory_allocated_bytes"
                ),
                "memory/peak_reserved_bytes": summary.get("peak_memory_reserved_bytes"),
                "provenance/execution_status": summary["status"],
                "provenance/provisional": summary["provisional"],
                "provenance/cost_incomplete": summary["cost_incomplete"],
                **extra_pool_cost,
                **summary.get("last_validation_metrics", {}),
            }
        )
        with TemporaryDirectory(prefix="forge-training-artifacts-") as temp:
            path = Path(temp) / "training.json"
            sanitized = {
                key: value for key, value in summary.items() if key != "run_directory"
            }
            path.write_text(
                json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            artifact = wandb.Artifact(
                f"training-{self.run.id}", type="training-results"
            )
            artifact.add_file(str(path), name="training.json")
            for name, source in files.items():
                if source.is_file():
                    artifact.add_file(str(source), name=name)
            samples = files.get("diagnostic_samples.jsonl")
            if samples is not None and samples.is_file():
                with samples.open(encoding="utf-8") as stream:
                    rows = [json.loads(line) for line in stream]
                if rows:
                    self.run.log(
                        {
                            "samples/training_validation": wandb.Table(
                                columns=[
                                    "optimizer_step",
                                    "id",
                                    "response",
                                    "outcome",
                                    "generated_tokens",
                                ],
                                data=[
                                    [
                                        row["optimizer_step"],
                                        row["id"],
                                        row["generation"]["generated_text"],
                                        row.get("outcome", "unscored"),
                                        row["generation"]["generated_tokens"],
                                    ]
                                    for row in rows
                                ],
                            )
                        }
                    )
            self.run.log_artifact(artifact).wait()
        self.close(exit_code=0 if summary["status"] == "completed" else 1)

    def log_evaluation(self, record: dict[str, Any], *, step: int) -> None:
        generation = record["generation"]
        self._tokens += generation["generated_tokens"]
        self._seconds += generation["generation_seconds"]
        verified = record.get("verification")
        if verified is not None:
            self._counts[verified["outcome"]] += 1
            self._scored += 1
        metrics = {
            "eval/examples": step,
            "cost/generated_tokens": self._tokens,
            "cost/generation_seconds": self._seconds,
            "eval/response_tokens": generation["generated_tokens"],
        }
        if self._scored:
            metrics["eval/accuracy"] = self._counts["correct"] / self._scored
            for outcome in OUTCOMES:
                metrics[f"eval/{outcome}_rate"] = self._counts[outcome] / self._scored
        self.run.log(metrics, step=step)

    def finish(
        self,
        summary: dict[str, Any],
        samples_path: Path | None = None,
        analysis: dict[str, Any] | None = None,
    ) -> None:
        if self._closed:
            return
        metrics = {
            "eval/accuracy": summary.get("greedy_accuracy"),
            "eval/examples_completed": summary.get("completed_examples"),
            "cost/generated_tokens_total": summary.get("generated_tokens_total"),
            "cost/known_generated_tokens_total": summary.get(
                "known_generated_tokens_total"
            ),
            "cost/generation_seconds_total": summary.get("generation_seconds_total"),
            "time/execution_seconds": summary.get("elapsed_seconds"),
            "memory/execution_peak_allocated_bytes": summary.get(
                "peak_memory_allocated_bytes"
            ),
            "memory/execution_peak_reserved_bytes": summary.get(
                "peak_memory_reserved_bytes"
            ),
            "provenance/execution_status": summary["status"],
            "provenance/provisional": summary.get("provisional", False),
            "provenance/cost_incomplete": summary.get("cost_incomplete", False),
        }
        for outcome, count in summary.get("outcome_counts", {}).items():
            metrics[f"eval/{outcome}_count"] = count
        if summary.get("validation_loss"):
            metrics.update(
                {
                    "eval/" + key: value
                    for key, value in summary["validation_loss"].items()
                    if value is not None
                }
            )
        self.run.summary.update(metrics)
        if analysis is not None:
            self.run.summary.update(
                {
                    "analysis/length_median": analysis["length"]["median"],
                    "analysis/length_p95": analysis["length"]["p95"],
                    "analysis/accuracy_ci95_wilson": analysis["accuracy_95pct_wilson"],
                    "comparison/status": "provisional_not_reference"
                    if summary.get("provisional")
                    else "baseline_reference_no_predecessor"
                    if self.algorithm == "Initial"
                    else "requires_matched_reference",
                }
            )
            columns = [
                "outcome",
                "examples",
                "fraction",
                "tokens",
                "mean_tokens",
                "median_tokens",
                "p95_tokens",
                "generation_seconds",
                "token_cost_fraction",
            ]
            rows = [
                [
                    item["outcome"],
                    item["count"],
                    item["fraction"],
                    item["length"]["total"],
                    item["length"]["mean"],
                    item["length"]["median"],
                    item["length"]["p95"],
                    item["generation_seconds"],
                    item["token_cost_fraction"],
                ]
                for item in analysis["outcomes"]
            ]
            table = wandb.Table(columns=columns, data=rows)
            outcome_table = wandb.Table(
                columns=["outcome", "examples"],
                data=[
                    [item["outcome"], item["count"]] for item in analysis["outcomes"]
                ],
            )
            self.run.log(
                {
                    "analysis/outcome_statistics": table,
                    "analysis/outcome_counts": wandb.plot.bar(
                        outcome_table,
                        "outcome",
                        "examples",
                        title="Verification outcomes · examples",
                    ),
                }
            )
            length_bins = analysis["length_bins_64"]
            edges = [item["lower"] for item in length_bins] + [
                length_bins[-1]["upper"] + 1
            ]
            self.run.log(
                {
                    "analysis/response_length": wandb.Histogram(
                        np_histogram=(
                            [
                                item["correct"] + item["not_correct"]
                                for item in length_bins
                            ],
                            edges,
                        )
                    )
                }
            )
        with TemporaryDirectory(prefix="forge-evaluation-artifacts-") as temp:
            root = Path(temp)
            # 本机绝对目录不上传；原始文件的 SHA 另存于 provenance。
            sanitized = {
                key: value
                for key, value in summary.items()
                if key not in {"local_path", "run_directory", "tracking_run_url"}
            }
            (root / "summary.json").write_text(
                json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if analysis is not None:
                (root / "analysis.json").write_text(
                    json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            artifact = wandb.Artifact(
                f"evaluation-{self.run.id}", type="evaluation-results"
            )
            artifact.add_file(str(root / "summary.json"), name="summary.json")
            if analysis is not None:
                artifact.add_file(str(root / "analysis.json"), name="analysis.json")
            if samples_path is not None and samples_path.is_file():
                artifact.add_file(str(samples_path), name="samples.jsonl")
                with samples_path.open(encoding="utf-8") as stream:
                    examples = [json.loads(line) for line in stream]
                table_rows = []
                for example in examples:
                    verification = example.get("verification", {})
                    table_rows.append(
                        [
                            example["id"],
                            example["question"],
                            example["generation"]["generated_text"],
                            verification.get("reference_answer"),
                            verification.get("extracted_answer"),
                            verification.get("outcome", "unscored"),
                            example["generation"]["generated_tokens"],
                            example["generation"]["generation_seconds"],
                            example["generation"]["truncated"],
                        ]
                    )
                self.run.log(
                    {
                        "samples/evaluation": wandb.Table(
                            columns=[
                                "id",
                                "question",
                                "response",
                                "reference",
                                "prediction",
                                "outcome",
                                "generated_tokens",
                                "generation_seconds",
                                "truncated",
                            ],
                            data=table_rows,
                        )
                    }
                )
            self.run.log_artifact(artifact).wait()
        self.close(exit_code=0 if summary["status"] == "completed" else 1)

    def log_sampling_evaluation(
        self, group_record: dict[str, Any], *, step: int
    ) -> None:
        """按已完成的题目步数记录多样本采样进度、累计准确率与混合组比例。"""
        group_summary = group_record["summary"]
        self._tokens += int(group_summary["generated_tokens_total"])
        self._seconds += float(group_summary["generation_seconds_total"])
        for name in OUTCOMES:
            self._counts[name] += int(group_summary["outcome_counts"][name])
        self._scored += int(group_summary["num_samples"])
        self._group_counts[group_summary["group_type"]] += 1
        self._groups_scored += 1

        metrics: dict[str, int | float] = {
            "eval/examples": step,
            "cost/generated_tokens": self._tokens,
            "cost/generation_seconds": self._seconds,
            "eval/group_correct_count": group_summary["correct_count"],
            "eval/group_mean_tokens": group_summary["mean_generated_tokens"],
        }
        if self._scored:
            metrics["eval/sample_accuracy"] = self._counts["correct"] / self._scored
            for outcome in OUTCOMES:
                metrics[f"eval/{outcome}_rate"] = self._counts[outcome] / self._scored
        if self._groups_scored:
            metrics["eval/mixed_group_rate"] = (
                self._group_counts["mixed"] / self._groups_scored
            )
            metrics["eval/all_correct_group_rate"] = (
                self._group_counts["all_correct"] / self._groups_scored
            )
            metrics["eval/all_wrong_group_rate"] = (
                self._group_counts["all_wrong"] / self._groups_scored
            )
        self.run.log(metrics, step=step)

    def finish_sampling(
        self,
        summary: dict[str, Any],
        groups_path: Path | None = None,
        difficulty_path: Path | None = None,
    ) -> None:
        """归档多样本采样评测：分开报告采样 Pass@k、有效组比例与难度分布，不混淆贪心准确率。"""
        if self._closed:
            return
        metrics: dict[str, Any] = {
            "eval/examples_completed": summary.get("completed_examples"),
            "eval/num_samples_per_example": summary.get(
                "evaluation_parameters", {}
            ).get("num_samples"),
            "cost/generated_tokens_total": summary.get("generated_tokens_total"),
            "cost/known_generated_tokens_total": summary.get(
                "known_generated_tokens_total"
            ),
            "cost/generation_seconds_total": summary.get("generation_seconds_total"),
            "time/execution_seconds": summary.get("elapsed_seconds"),
            "memory/execution_peak_allocated_bytes": summary.get(
                "peak_memory_allocated_bytes"
            ),
            "memory/execution_peak_reserved_bytes": summary.get(
                "peak_memory_reserved_bytes"
            ),
            "provenance/execution_status": summary["status"],
            "provenance/provisional": summary.get("provisional", False),
            "provenance/cost_incomplete": summary.get("cost_incomplete", False),
        }
        sampling_metrics = summary.get("sampling_metrics")
        if sampling_metrics is not None:
            metrics.update(
                {
                    "eval/sample_accuracy": sampling_metrics["mean_sample_accuracy"],
                    "eval/effective_group_fraction": sampling_metrics[
                        "effective_group_fraction"
                    ],
                    "eval/zero_variance_group_fraction": sampling_metrics[
                        "zero_variance_group_fraction"
                    ],
                    "eval/all_correct_group_fraction": sampling_metrics[
                        "group_fractions"
                    ]["all_correct"],
                    "eval/all_wrong_group_fraction": sampling_metrics[
                        "group_fractions"
                    ]["all_wrong"],
                    "eval/positive_coverage_fraction": sampling_metrics[
                        "positive_coverage_fraction"
                    ],
                    "eval/difficulty_easy_fraction": sampling_metrics[
                        "difficulty_fractions"
                    ]["easy"],
                    "eval/difficulty_medium_fraction": sampling_metrics[
                        "difficulty_fractions"
                    ]["medium"],
                    "eval/difficulty_hard_fraction": sampling_metrics[
                        "difficulty_fractions"
                    ]["hard"],
                    "eval/mean_group_reward_std": sampling_metrics[
                        "mean_group_reward_std"
                    ],
                }
            )
            for k_str, value in sampling_metrics["pass_at_k"].items():
                metrics[f"eval/pass_at_{k_str}"] = value
            for outcome, count in sampling_metrics["outcome_counts"].items():
                metrics[f"eval/{outcome}_count"] = count

            hist_table = wandb.Table(
                columns=["correct_count", "examples", "fraction"],
                data=[
                    [
                        item["correct_count"],
                        item["examples"],
                        item["fraction"],
                    ]
                    for item in sampling_metrics["correct_count_histogram"]
                ],
            )
            pass_k_table = wandb.Table(
                columns=["k", "pass_at_k"],
                data=[
                    [int(k_str), value]
                    for k_str, value in sampling_metrics["pass_at_k"].items()
                ],
            )
            self.run.log(
                {
                    "analysis/correct_count_histogram": hist_table,
                    "analysis/correct_count_bar": wandb.plot.bar(
                        hist_table,
                        "correct_count",
                        "examples",
                        title="Questions by correct sample count",
                    ),
                    "analysis/pass_at_k_table": pass_k_table,
                }
            )
        self.run.summary.update(metrics)

        with TemporaryDirectory(prefix="forge-sampling-artifacts-") as temp:
            root = Path(temp)
            sanitized = {
                key: value
                for key, value in summary.items()
                if key not in {"local_path", "run_directory", "tracking_run_url"}
            }
            (root / "summary.json").write_text(
                json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            artifact = wandb.Artifact(
                f"sampling-evaluation-{self.run.id}", type="evaluation-results"
            )
            artifact.add_file(str(root / "summary.json"), name="summary.json")
            if difficulty_path is not None and difficulty_path.is_file():
                artifact.add_file(str(difficulty_path), name="difficulty_groups.json")
            if groups_path is not None and groups_path.is_file():
                artifact.add_file(str(groups_path), name="groups.jsonl")
                with groups_path.open(encoding="utf-8") as stream:
                    groups = [json.loads(line) for line in stream]
                table_rows = [
                    [
                        item["id"],
                        item["summary"]["correct_count"],
                        item["summary"]["num_samples"],
                        item["summary"]["pass_rate"],
                        item["summary"]["group_type"],
                        item["summary"]["difficulty"],
                        item["summary"]["mean_generated_tokens"],
                        item["summary"]["outcome_counts"]["truncated"],
                    ]
                    for item in groups
                    if "summary" in item
                ]
                if table_rows:
                    self.run.log(
                        {
                            "samples/sampling_groups": wandb.Table(
                                columns=[
                                    "id",
                                    "correct_count",
                                    "num_samples",
                                    "pass_rate",
                                    "group_type",
                                    "difficulty",
                                    "mean_generated_tokens",
                                    "truncated_count",
                                ],
                                data=table_rows,
                            )
                        }
                    )
            self.run.log_artifact(artifact).wait()
        self.close(exit_code=0 if summary["status"] == "completed" else 1)


def import_evaluation(
    record: EvaluationRecord,
    config: ForgeConfig,
    *,
    stage: str,
    algorithm: str,
    output_dir: Path,
    notes: str,
) -> dict[str, Any]:
    if record.summary.get("forge_run_id"):
        raise ValueError(
            "This run was tracked live; use its Forge URL or sync its SDK cache instead of importing a duplicate"
        )
    run_id = f"import-{record.source_sha256[:16]}"
    api = assert_private_project(config)
    existing = None
    try:
        existing = api.run(f"{config.entity}/{config.project}/{run_id}")
    except (ValueError, wandb.CommError) as error:
        if not any(
            message in str(error).lower()
            for message in ("could not find run", "not found")
        ):
            raise
    if existing is not None:
        recorded = existing.summary.get(
            "provenance/source_summary_sha256"
        ) or existing.config.get("source_summary_sha256")
        recorded_samples = existing.summary.get(
            "provenance/source_samples_sha256"
        ) or existing.config.get("source_samples_sha256")
        if (
            recorded != record.source_sha256
            or recorded_samples != record.samples_sha256
        ):
            raise ValueError(
                "Existing Forge run has different or unverified immutable source data"
            )
        if (
            existing.config.get("stage") != stage
            or existing.config.get("algorithm") != algorithm
        ):
            raise ValueError(
                "This source run is already registered under another stage or algorithm"
            )
        if existing.summary.get("provenance/import_complete") is True:
            return {
                "id": run_id,
                "name": existing.name,
                "url": existing.url,
                "already_imported": True,
            }
    parameters = record.summary["evaluation_parameters"]
    tracker = ForgeRun(
        config,
        stage=stage,
        algorithm=algorithm,
        job_type="eval",
        dataset=f"gsm8k-val{record.statistics['examples']}",
        run_id=run_id,
        run_config={
            "evaluation_seed": parameters["seed"],
            "training_seed": None,
            "source_summary_sha256": record.source_sha256,
            "source_samples_sha256": record.samples_sha256,
            "model_id": record.summary["model_id"],
            "model_revision": record.summary["revision"],
            "data_source": record.summary["data_source"],
            "evaluation_parameters": parameters,
            "fingerprints": record.summary["fingerprints"],
            "scope": record.summary["mode"],
            "provisional": record.summary["provisional"],
            "history_axis": "examples evaluated; reconstructed from source records, not optimizer steps",
        },
        output_dir=output_dir,
        historical=True,
        notes=notes,
    )
    tracker.run.summary.update(
        {
            "provenance/source_summary_sha256": record.source_sha256,
            "provenance/source_samples_sha256": record.samples_sha256,
            "provenance/source_report_filename": record.summary_path.name,
            "provenance/import_complete": False,
        }
    )
    for step, sample in enumerate(record.samples, start=1):
        tracker.log_evaluation(sample, step=step)
    tracker.finish(record.summary, record.samples_path, record.statistics)
    # finish 已确认历史、表格及文件上传完成，再以新的服务端快照标记导入成功。
    uploaded = wandb.Api(overrides={"base_url": config.base_url}, timeout=30).run(
        f"{config.entity}/{config.project}/{run_id}"
    )
    uploaded.summary.update({"provenance/import_complete": True})
    return {
        "id": run_id,
        "name": tracker.name,
        "url": tracker.url,
        "already_imported": False,
    }


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_sampling_evaluation(
    summary_path: Path,
    config: ForgeConfig,
    *,
    stage: str,
    algorithm: str,
    output_dir: Path,
    notes: str,
) -> dict[str, Any]:
    """将本地已完成的多样本采样评测补录至 Forge，避免仅因网络瞬断而重跑 GPU。"""
    summary_path = summary_path.resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise ValueError("Only completed sampling evaluations can be imported")
    if summary.get("forge_run_id"):
        raise ValueError("This sampling run was already tracked live")

    groups_path = (summary_path.parent / summary["groups_file"]).resolve()
    difficulty_path = (summary_path.parent / summary["difficulty_file"]).resolve()
    if not groups_path.is_file() or not difficulty_path.is_file():
        raise FileNotFoundError("Sampling groups or difficulty file is missing")
    with groups_path.open(encoding="utf-8") as stream:
        groups = [json.loads(line) for line in stream]
    if len(groups) != summary["completed_examples"] or not groups:
        raise ValueError("Sampling group count does not match summary")

    source_sha = _sha256_file(summary_path)
    groups_sha = _sha256_file(groups_path)
    difficulty_sha = _sha256_file(difficulty_path)
    run_id = f"import-{source_sha[:16]}"
    api = assert_private_project(config)
    existing = None
    try:
        existing = api.run(f"{config.entity}/{config.project}/{run_id}")
    except (ValueError, wandb.CommError) as error:
        if not any(
            msg in str(error).lower() for msg in ("could not find run", "not found")
        ):
            raise
    if existing is not None:
        if (
            existing.summary.get("provenance/source_summary_sha256") != source_sha
            or existing.summary.get("provenance/source_groups_sha256") != groups_sha
        ):
            raise ValueError(
                "Existing Forge sampling run has different immutable source data"
            )
        if existing.summary.get("provenance/import_complete") is True:
            return {
                "id": run_id,
                "name": existing.name,
                "url": existing.url,
                "already_imported": True,
            }

    params = summary["evaluation_parameters"]
    subset = bool(summary.get("provisional", False))
    count = int(summary["completed_examples"])
    num_samples = int(params["num_samples"])
    tracker = ForgeRun(
        config,
        stage=stage,
        algorithm=algorithm,
        job_type="eval",
        dataset=f"gsm8k-val{count}-n{num_samples}" + ("-subset" if subset else ""),
        run_id=run_id,
        run_config={
            "evaluation_seed": params["seed"],
            "training_seed": summary.get("training_seed"),
            "source_summary_sha256": source_sha,
            "source_groups_sha256": groups_sha,
            "source_difficulty_sha256": difficulty_sha,
            "model_id": summary["model_id"],
            "model_revision": summary["revision"],
            "data_source": summary["data_source"],
            "evaluation_parameters": params,
            "fingerprints": summary["fingerprints"],
            "scope": summary["mode"],
            "provisional": subset,
            "history_axis": "examples evaluated; reconstructed from immutable local sampling records",
        },
        output_dir=output_dir,
        historical=True,
        notes=notes,
    )
    tracker.run.summary.update(
        {
            "provenance/source_summary_sha256": source_sha,
            "provenance/source_groups_sha256": groups_sha,
            "provenance/source_difficulty_sha256": difficulty_sha,
            "provenance/source_report_filename": summary_path.name,
            "provenance/import_complete": False,
        }
    )
    for step, group in enumerate(groups, start=1):
        tracker.log_sampling_evaluation(group, step=step)
    tracker.finish_sampling(summary, groups_path, difficulty_path)
    uploaded = wandb.Api(overrides={"base_url": config.base_url}, timeout=60).run(
        f"{config.entity}/{config.project}/{run_id}"
    )
    uploaded.summary.update({"provenance/import_complete": True})
    return {
        "id": run_id,
        "name": tracker.name,
        "url": tracker.url,
        "already_imported": False,
    }
