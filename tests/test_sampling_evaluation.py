"""批量左填充温度采样后端与 GSM8K 多样本采样评测测试。"""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import yaml

from eval import sampling
from monitor import forge
from rewards.verifier import VerificationResult
from rollout import hf_backend
from scripts import evaluate_sampling


def test_generate_grouped_left_pads_unequal_prompts_and_trims_post_eos_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = Mock(pad_token_id=0, eos_token_id=99)
    # 第一题短（2 token），第二题长（4 token），检验左侧 padding 对齐
    prompt_map = {
        "short": [11, 12],
        "longer": [21, 22, 23, 24],
    }

    def apply_template(
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> list[int]:
        assert tokenize is True
        assert add_generation_prompt is True
        assert return_dict is False
        return prompt_map[messages[0]["content"]]

    tokenizer.apply_chat_template.side_effect = apply_template
    tokenizer.decode.side_effect = lambda ids, skip_special_tokens: (
        f"decoded:{ids.tolist()}"
    )

    model = Mock(device=torch.device("cpu"))
    model.generation_config = hf_backend.GenerationConfig(
        bos_token_id=1,
        eos_token_id=[99, 0],
        pad_token_id=0,
    )

    def fake_generate(
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        generation_config: hf_backend.GenerationConfig,
    ) -> torch.Tensor:
        assert torch.is_inference_mode_enabled()
        # 验证左侧填充：short 在左侧补两个 0，mask 为 [0, 0, 1, 1]
        assert torch.equal(input_ids, torch.tensor([[0, 0, 11, 12], [21, 22, 23, 24]]))
        assert torch.equal(attention_mask, torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]))
        assert generation_config.do_sample is True
        assert generation_config.num_return_sequences == 2
        assert generation_config.temperature == 0.8
        assert generation_config.top_p == 0.95
        assert generation_config.top_k == 0
        # 返回 2 题 × 2 条 = 4 行，max_new_tokens=4（前 4 列为左填充后的 prompt）：
        # row0: 第 2 个新 token 为 EOS(99)，后面跟 HF 补的 pad(0, 0) -> 实际生成长度应为 2
        # row1: 满 4 个非 EOS token -> 截断 truncated=True，长度 4
        # row2: 恰好第 4 个 token 为 EOS(99) -> 非截断，长度 4
        # row3: 第 1 个 token 为另一合法 EOS(0) -> 长度 1，非截断
        return torch.tensor(
            [
                [0, 0, 11, 12, 5, 99, 0, 0],
                [0, 0, 11, 12, 5, 6, 7, 8],
                [21, 22, 23, 24, 3, 4, 5, 99],
                [21, 22, 23, 24, 0, 0, 0, 0],
            ]
        )

    model.generate.side_effect = fake_generate
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(hf_backend, "perf_counter", Mock(side_effect=[10.0, 21.0]))

    groups = hf_backend.generate_grouped(
        tokenizer,
        model,
        ["short", "longer"],
        max_new_tokens=4,
        num_samples=2,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        top_k=0,
        include_token_ids=True,
    )

    assert len(groups) == 2
    assert len(groups[0]) == 2 and len(groups[1]) == 2

    s00, s01 = groups[0]
    s10, s11 = groups[1]
    assert s00["prompt_tokens"] == 2
    assert s00["completion_token_ids"] == [5, 99]
    assert s00["generated_tokens"] == 2
    assert s00["ended_with_eos"] is True
    assert s00["truncated"] is False

    assert s01["completion_token_ids"] == [5, 6, 7, 8]
    assert s01["generated_tokens"] == 4
    assert s01["ended_with_eos"] is False
    assert s01["truncated"] is True

    assert s10["prompt_tokens"] == 4
    assert s10["completion_token_ids"] == [3, 4, 5, 99]
    assert s10["generated_tokens"] == 4
    assert s10["ended_with_eos"] is True
    assert s10["truncated"] is False

    assert s11["completion_token_ids"] == [0]
    assert s11["generated_tokens"] == 1
    assert s11["ended_with_eos"] is True
    assert s11["truncated"] is False

    # 总生成 token = 2 + 4 + 4 + 1 = 11，分摊耗时之和严格等于批次墙钟 11.0 秒
    total_time = sum(item["generation_seconds"] for g in groups for item in g)
    assert total_time == pytest.approx(11.0)
    assert s00["generation_seconds"] == pytest.approx(2.0)
    assert s01["generation_seconds"] == pytest.approx(4.0)


def test_generate_grouped_rejects_greedy_multi_sample() -> None:
    with pytest.raises(ValueError, match="do_sample"):
        hf_backend.generate_grouped(
            Mock(), Mock(), ["q"], max_new_tokens=8, num_samples=2, do_sample=False
        )


@pytest.fixture
def sampling_bundle(tmp_path: Path) -> dict[str, object]:
    rows = [
        {
            "id": f"gsm8k-train-{index:05d}",
            "source_index": index,
            "question": f"Question {index}",
            "answer": "Reasoning.\n#### 5",
        }
        for index in range(1, 4)
    ]
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    val_path = artifacts / "validation.jsonl"
    val_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    manifest = {
        "mode": "full",
        "artifact_directory": "../artifacts",
        "source": {
            "dataset_id": "openai/gsm8k",
            "dataset_config": "main",
            "revision": "a" * 40,
            "file": "main/train-00000-of-00001.parquet",
            "sha256": "c" * 64,
            "rows": 4,
        },
        "counts": {"train": 1, "validation": 3},
        "splits": {
            "train": {"file": "train.jsonl", "source_ids": ["gsm8k-train-00000"]},
            "validation": {
                "file": "validation.jsonl",
                "sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
                "source_ids": [row["id"] for row in rows],
            },
        },
    }
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    model_dir = tmp_path / "initial"
    model_dir.mkdir()
    model_manifest = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "b" * 40,
        "local_path": str(model_dir),
    }
    (data_dir / "initial_model.json").write_text(
        json.dumps(model_manifest), encoding="utf-8"
    )

    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    (cases_dir / "cases.json").write_text(
        json.dumps(
            {"cases": [{"id": str(i), "manually_checked": i < 20} for i in range(25)]}
        ),
        encoding="utf-8",
    )

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "verifier.yaml").write_text(
        'absolute_tolerance: "0.000001"\n', encoding="utf-8"
    )
    (cfg_dir / "eval_gsm8k.yaml").write_text(
        yaml.safe_dump(
            {
                "data_manifest": "../data/manifest.json",
                "model_manifest": "../data/initial_model.json",
                "verifier_config": "verifier.yaml",
                "review_cases": "../cases/cases.json",
                "seed": 42,
                "max_new_tokens": 16,
                "prompt_template": "{question}\nPut answer in \\boxed{}.",
            }
        ),
        encoding="utf-8",
    )
    sampling_cfg_path = cfg_dir / "eval_sampling.yaml"
    sampling_cfg_path.write_text(
        yaml.safe_dump(
            {
                "evaluation_config": "eval_gsm8k.yaml",
                "tracking_config": None,
                "report_root": "../reports",
                "stage": "E0.5",
                "algorithm": "Initial",
                "seed": 42,
                "num_samples": 4,
                "batch_size": 2,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "k_values": [1, 2, 4],
            }
        ),
        encoding="utf-8",
    )
    return {
        "config_path": sampling_cfg_path,
        "model_manifest": model_manifest,
        "output_root": tmp_path / "runs",
        "reports_root": tmp_path / "reports",
    }


def test_full_sampling_evaluation_computes_pass_at_k_difficulty_and_forge_sync(
    sampling_bundle: dict[str, object],
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path: Path = sampling_bundle["config_path"]  # type: ignore[assignment]
    forge_path = cfg_path.parent / "forge.yaml"
    forge_path.write_text(
        yaml.safe_dump(
            {
                "enabled": True,
                "base_url": forge.FORGE_API,
                "entity": "test-entity",
                "project": "test-project",
            }
        ),
        encoding="utf-8",
    )
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["tracking_config"] = "forge.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    load = Mock(
        return_value=(
            sampling_bundle["model_manifest"],
            loaders[0].return_value,
            loaders[1].return_value,
        )
    )
    monkeypatch.setattr(sampling, "load_initial", load)

    def make_sample(text: str, idx: int) -> dict[str, object]:
        return {
            "prompt": "q",
            "prompt_tokens": 5,
            "sample_index": idx,
            "generated_text": text,
            "generated_tokens": 10,
            "max_new_tokens": 16,
            "do_sample": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "ended_with_eos": True,
            "truncated": False,
            "generation_seconds": 0.25,
            "batch_generation_seconds": 1.0,
            "tokens_per_second": 40.0,
        }

    # 3 道验证题，batch_size=2 拆成 2 个 batch（2 题 + 1 题）：
    # q1: 0/4 正确 (all_wrong, hard)
    # q2: 2/4 正确 (mixed, medium)
    # q3: 4/4 正确 (all_correct, easy)
    grouped_mock = Mock(
        side_effect=[
            [
                [make_sample(r"\boxed{0}", i) for i in range(4)],
                [
                    make_sample(r"\boxed{5}", 0),
                    make_sample(r"\boxed{5}", 1),
                    make_sample(r"\boxed{2}", 2),
                    make_sample(r"\boxed{3}", 3),
                ],
            ],
            [[make_sample(r"\boxed{5}", i) for i in range(4)]],
        ]
    )
    monkeypatch.setattr(sampling, "generate_grouped", grouped_mock)

    tracker = Mock()
    tracker.run = Mock(id="sampling-run-01", summary={})
    tracker.name = "E0.5-Initial-eval-gsm8k-val3-n4-es42"
    tracker.url = "https://forge.example/runs/sampling-run-01"
    monkeypatch.setattr(forge, "ForgeRun", Mock(return_value=tracker))

    config = sampling.load_sampling_config(cfg_path)
    summary = sampling.evaluate_sampling_validation(
        config,
        sampling_bundle["output_root"],  # type: ignore[arg-type]
    )

    assert summary["status"] == "completed"
    assert summary["mode"] == "validation_sampling"
    assert summary["provisional"] is False
    assert summary["completed_examples"] == 3
    assert summary["attempted_generations"] == 12
    assert summary["successful_generations"] == 12
    assert summary["generated_tokens_total"] == 120
    assert summary["generation_seconds_total"] == pytest.approx(3.0)
    assert grouped_mock.call_count == 2

    metrics = summary["sampling_metrics"]
    assert metrics["mean_sample_accuracy"] == pytest.approx(6 / 12)
    assert metrics["pass_at_k"]["1"] == pytest.approx(0.5)
    assert metrics["pass_at_k"]["2"] == pytest.approx((0.0 + 5 / 6 + 1.0) / 3)
    assert metrics["pass_at_k"]["4"] == pytest.approx(2 / 3)
    assert metrics["group_counts"] == {"all_wrong": 1, "mixed": 1, "all_correct": 1}
    assert metrics["effective_group_fraction"] == pytest.approx(1 / 3)
    assert metrics["positive_coverage_fraction"] == pytest.approx(2 / 3)
    assert metrics["difficulty_counts"] == {"hard": 1, "medium": 1, "easy": 1}

    run_dir = Path(summary["run_directory"])
    difficulty = json.loads((run_dir / "difficulty_groups.json").read_text("utf-8"))
    assert [q["difficulty"] for q in difficulty["questions"]] == [
        "hard",
        "medium",
        "easy",
    ]
    local_yaml = (
        sampling_bundle["reports_root"] / "sampling_runs" / "sampling-run-01.yaml"  # type: ignore[operator]
    )
    assert local_yaml.is_file()
    assert tracker.log_sampling_evaluation.call_count == 3
    tracker.finish_sampling.assert_called_once()


def test_failed_batch_generation_records_unknown_cost_honestly(
    sampling_bundle: dict[str, object],
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sampling,
        "load_initial",
        Mock(
            return_value=(
                sampling_bundle["model_manifest"],
                loaders[0].return_value,
                loaders[1].return_value,
            )
        ),
    )
    monkeypatch.setattr(
        sampling,
        "generate_grouped",
        Mock(side_effect=RuntimeError("CUDA out of memory")),
    )
    monkeypatch.setattr(
        sampling,
        "verify_response",
        Mock(return_value=VerificationResult(1, "correct", "5", "5")),
    )

    config = sampling.load_sampling_config(sampling_bundle["config_path"])  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        sampling.evaluate_sampling_validation(
            config,
            sampling_bundle["output_root"],  # type: ignore[arg-type]
        )

    reports = list(
        sampling_bundle["output_root"].glob(
            "gsm8k-sampling-*/validation_sampling-*.json"
        )  # type: ignore[union-attr]
    )
    assert len(reports) == 1
    failed = json.loads(reports[0].read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["failed_stage"] == "generation"
    # 第一批 2 题 × 4 条 = 8 次未知成本生成尝试
    assert failed["attempted_generations"] == 8
    assert failed["successful_generations"] == 0
    assert failed["unknown_generation_cost_calls"] == 8
    assert failed["generated_tokens_total"] is None
    assert failed["cost_incomplete"] is True


def test_sampling_cli_forwards_overrides_and_rejects_test_split(
    sampling_bundle: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = Mock(return_value={"status": "completed"})
    monkeypatch.setattr(evaluate_sampling, "evaluate_sampling_validation", runner)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_sampling.py",
            "--config",
            str(sampling_bundle["config_path"]),
            "--limit",
            "2",
            "--batch-size",
            "1",
            "--no-track",
            "--output-dir",
            str(sampling_bundle["output_root"]),
        ],
    )
    evaluate_sampling.main()
    called_cfg = runner.call_args.args[0]
    assert called_cfg.batch_size == 1
    assert called_cfg.tracking_config is None
    assert runner.call_args.kwargs == {"limit": 2}

    monkeypatch.setattr(sys, "argv", ["evaluate_sampling.py", "--split", "test"])
    with pytest.raises(SystemExit) as exc:
        evaluate_sampling.main()
    assert exc.value.code == 2


def test_forge_run_logs_and_finishes_sampling_artifacts_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = Mock()
    api._service_api.execute_graphql.return_value = {"project": {"access": "PRIVATE"}}
    run = Mock(id="forge-samp-1", url="https://forge.example/runs/forge-samp-1")
    run.summary = {}
    artifact = Mock()
    monkeypatch.setattr(forge.wandb, "login", Mock(return_value=True))
    monkeypatch.setattr(forge.wandb, "Api", Mock(return_value=api))
    monkeypatch.setattr(forge.wandb, "init", Mock(return_value=run))
    monkeypatch.setattr(forge.wandb, "Table", Mock())
    monkeypatch.setattr(forge.wandb.plot, "bar", Mock())
    monkeypatch.setattr(forge.wandb, "Artifact", Mock(return_value=artifact))

    cfg = forge.ForgeConfig(True, forge.FORGE_API, "entity", "project")
    tracker = forge.ForgeRun(
        cfg,
        stage="E0.5",
        algorithm="Initial",
        job_type="eval",
        dataset="gsm8k-val2-n4",
        run_id=None,
        run_config={"evaluation_seed": 42},
        output_dir=tmp_path / "forge",
    )

    group_record = {
        "id": "gsm8k-train-00001",
        "summary": {
            "num_samples": 4,
            "correct_count": 2,
            "pass_rate": 0.5,
            "group_type": "mixed",
            "difficulty": "medium",
            "mean_generated_tokens": 120.0,
            "generated_tokens_total": 480,
            "generation_seconds_total": 2.0,
            "outcome_counts": {
                "correct": 2,
                "incorrect": 2,
                "format_failure": 0,
                "parse_failure": 0,
                "truncated": 0,
            },
        },
    }
    tracker.log_sampling_evaluation(group_record, step=1)
    logged = run.log.call_args.args[0]
    assert logged["eval/sample_accuracy"] == pytest.approx(0.5)
    assert logged["eval/mixed_group_rate"] == pytest.approx(1.0)

    groups_path = tmp_path / "groups.jsonl"
    groups_path.write_text(json.dumps(group_record) + "\n", encoding="utf-8")
    diff_path = tmp_path / "difficulty_groups.json"
    diff_path.write_text('{"questions": []}\n', encoding="utf-8")

    summary = {
        "status": "completed",
        "provisional": False,
        "cost_incomplete": False,
        "completed_examples": 1,
        "generated_tokens_total": 480,
        "known_generated_tokens_total": 480,
        "generation_seconds_total": 2.0,
        "elapsed_seconds": 2.5,
        "evaluation_parameters": {"num_samples": 4},
        "run_directory": "/private/local/dir",
        "sampling_metrics": {
            "mean_sample_accuracy": 0.5,
            "effective_group_fraction": 1.0,
            "zero_variance_group_fraction": 0.0,
            "group_fractions": {"all_correct": 0.0, "all_wrong": 0.0, "mixed": 1.0},
            "positive_coverage_fraction": 1.0,
            "difficulty_fractions": {"easy": 0.0, "medium": 1.0, "hard": 0.0},
            "mean_group_reward_std": 0.5,
            "pass_at_k": {"1": 0.5, "2": 5 / 6, "4": 1.0},
            "outcome_counts": {
                "correct": 2,
                "incorrect": 2,
                "format_failure": 0,
                "parse_failure": 0,
                "truncated": 0,
            },
            "correct_count_histogram": [
                {"correct_count": c, "examples": int(c == 2), "fraction": float(c == 2)}
                for c in range(5)
            ],
        },
    }
    tracker.finish_sampling(summary, groups_path, diff_path)
    assert run.summary["eval/pass_at_1"] == pytest.approx(0.5)
    assert run.summary["eval/pass_at_4"] == pytest.approx(1.0)
    assert run.summary["eval/effective_group_fraction"] == pytest.approx(1.0)
    run.log_artifact.return_value.wait.assert_called_once()
    run.finish.assert_called_once_with(exit_code=0)
