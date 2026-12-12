"""共享离线采样池（含断点续采）与 RSFT / RSFT-Matched 筛选及训练回归测试。"""

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from transformers import PreTrainedModel

from algos import rsft, sft_training
from algos.sft_data import load_training_split
from rollout import checkpoints, pool
from scripts import build_rollout_pool as pool_cli
from scripts import train_rsft as rsft_cli


def _make_sample(text: str, idx: int, tokens: int = 12) -> dict[str, object]:
    return {
        "prompt": "p",
        "prompt_tokens": 4,
        "sample_index": idx,
        "generated_text": text,
        "generated_tokens": tokens,
        "max_new_tokens": 64,
        "do_sample": True,
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": 0,
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "ended_with_eos": True,
        "truncated": False,
        "generation_seconds": 0.2,
        "batch_generation_seconds": 0.8,
        "tokens_per_second": 60.0,
    }


@pytest.fixture
def pool_cfg_path(sft_bundle: dict[str, Path]) -> Path:
    path = sft_bundle["config"].parent / "pool.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "evaluation_config": sft_bundle["evaluation"].name,
                "tracking_config": None,
                "stage": "E1",
                "seed": 42,
                "num_samples": 4,
                "batch_size": 2,
                "temperature": 0.8,
                "top_p": 1.0,
                "top_k": 0,
                "k_values": [1, 2, 4],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_rollout_pool_builds_and_resumes_from_partial_file_preserving_costs(
    sft_bundle: dict[str, Path],
    pool_cfg_path: Path,
    pool_loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_manifest = json.loads(sft_bundle["initial"].read_text(encoding="utf-8"))
    monkeypatch.setattr(
        pool,
        "load_initial",
        Mock(
            return_value=(
                initial_manifest,
                pool_loaders[0].return_value,
                pool_loaders[1].return_value,
            )
        ),
    )

    # sft_bundle 有 5 道训练题 (00000..00004)，参考答案均为 5：
    # q0: 全错 (0/4)
    # q1: 混合 (2/4 正确，长度分别为 20 与 10)
    # q2: 混合 (1/4 正确，长度 15)
    # q3: 全对 (4/4 正确)
    # q4: 混合 (3/4 正确)
    all_groups = [
        [_make_sample(r"\boxed{0}", i, 10) for i in range(4)],
        [
            _make_sample(r"long \boxed{5}", 0, 20),
            _make_sample(r"short \boxed{5}", 1, 10),
            _make_sample(r"\boxed{1}", 2, 10),
            _make_sample(r"\boxed{2}", 3, 10),
        ],
        [
            _make_sample(r"\boxed{9}", 0, 10),
            _make_sample(r"ok \boxed{5}", 1, 15),
            _make_sample(r"\boxed{8}", 2, 10),
            _make_sample(r"\boxed{7}", 3, 10),
        ],
        [_make_sample(r"all \boxed{5}", i, 12) for i in range(4)],
        [
            _make_sample(r"\boxed{5}", 0, 10),
            _make_sample(r"\boxed{5}", 1, 10),
            _make_sample(r"\boxed{5}", 2, 10),
            _make_sample(r"\boxed{0}", 3, 10),
        ],
    ]

    # 第一次运行：在第 2 个 batch 抛异常模拟中断（前 2 题已写入落盘）
    first_gen = Mock(side_effect=[all_groups[:2], RuntimeError("interrupted")])
    monkeypatch.setattr(pool, "generate_grouped", first_gen)
    cfg = pool.load_rollout_pool_config(pool_cfg_path)
    out_root = sft_bundle["output"] / "pools"

    with pytest.raises(RuntimeError, match="interrupted"):
        pool.build_rollout_pool(cfg, out_root)

    run_dirs = list(out_root.glob("gsm8k-rollout-pool-*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    pool_file = run_dir / "pool.jsonl"
    # 模拟崩溃留下的半截未换行残行
    with pool_file.open("ab") as f:
        f.write(b'{"id": "truncated-fragment"')

    # 第二次断点续采：应只对剩余 3 道题（q2, q3, q4）调用生成（batch=2 -> 2 题 + 1 题）
    second_gen = Mock(side_effect=[all_groups[2:4], all_groups[4:5]])
    monkeypatch.setattr(pool, "generate_grouped", second_gen)
    summary = pool.build_rollout_pool(cfg, out_root, resume_dir=run_dir)

    assert summary["status"] == "completed"
    assert summary["resumed_examples"] == 2
    assert summary["completed_examples"] == 5
    assert second_gen.call_count == 2
    # 总生成 token = 40 + 50 + 45 + 48 + 40 = 223
    assert summary["generated_tokens_total"] == 223
    metrics = summary["sampling_metrics"]
    assert metrics["group_counts"] == {"all_wrong": 1, "mixed": 3, "all_correct": 1}
    assert metrics["positive_coverage_count"] == 4
    assert metrics["effective_group_count"] == 3


def _build_complete_test_pool(
    sft_bundle: dict[str, Path],
    pool_cfg_path: Path,
    pool_loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    initial_manifest = json.loads(sft_bundle["initial"].read_text(encoding="utf-8"))
    monkeypatch.setattr(
        pool,
        "load_initial",
        Mock(
            return_value=(
                initial_manifest,
                pool_loaders[0].return_value,
                pool_loaders[1].return_value,
            )
        ),
    )
    groups = [
        [_make_sample(r"\boxed{0}", i, 10) for i in range(4)],  # q0: all_wrong (40 tok)
        [
            _make_sample(r"long \boxed{5}", 0, 20),
            _make_sample(r"short \boxed{5}", 1, 10),
            _make_sample(r"\boxed{1}", 2, 10),
            _make_sample(r"\boxed{2}", 3, 10),
        ],  # q1: mixed (50 tok)
        [
            _make_sample(r"\boxed{9}", 0, 10),
            _make_sample(r"ok \boxed{5}", 1, 15),
            _make_sample(r"\boxed{8}", 2, 10),
            _make_sample(r"\boxed{7}", 3, 10),
        ],  # q2: mixed (45 tok)
        [
            _make_sample(r"all \boxed{5}", i, 12) for i in range(4)
        ],  # q3: all_correct (48 tok)
        [
            _make_sample(r"pick \boxed{5}", 0, 11),
            _make_sample(r"\boxed{0}", 1, 10),
            _make_sample(r"\boxed{0}", 2, 10),
            _make_sample(r"\boxed{0}", 3, 10),
        ],  # q4: mixed (41 tok)
    ]
    monkeypatch.setattr(
        pool,
        "generate_grouped",
        Mock(side_effect=[groups[0:2], groups[2:4], groups[4:5]]),
    )
    cfg = pool.load_rollout_pool_config(pool_cfg_path)
    summary = pool.build_rollout_pool(cfg, sft_bundle["output"] / "pools")
    return Path(summary["run_directory"]) / "pool_summary.json"


def test_rsft_and_rsft_matched_selection_and_discarded_cost_accounting(
    sft_bundle: dict[str, Path],
    pool_cfg_path: Path,
    pool_loaders: tuple[Mock, Mock],
    sft_tokenizer: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_summary_path = _build_complete_test_pool(
        sft_bundle, pool_cfg_path, pool_loaders, monkeypatch
    )
    manifest, rows = load_training_split(sft_bundle["manifest"])

    # 1. 标准 RSFT (shortest_correct)：保留 q1(10 tok), q2(15 tok), q3(12 tok), q4(11 tok) 共 4 题
    examples, audit, prov = rsft.select_and_encode_rsft_examples(
        pool_summary_path,
        rows,
        sft_tokenizer,
        expected_train_sha256=manifest["splits"]["train"]["sha256"],
        expected_initial_revision="b" * 40,
        prompt_template="{question}\nUse \\boxed{}.",
        max_sequence_length=64,
        selection_seed=42,
        selection_strategy="shortest_correct",
        matched_only=False,
    )
    assert len(examples) == 4
    assert prov["rsft_no_correct_questions"] == 1
    assert prov["rsft_excluded_all_correct_questions"] == 0
    # 选中 token = 10 + 15 + 12 + 11 = 48；总生成 token = 40+50+45+48+41 = 224；丢弃 = 176
    assert prov["pool_generated_tokens_total"] == 224
    assert prov["rsft_selected_response_tokens"] == 48
    assert prov["rsft_discarded_response_tokens"] == 176
    # q1 应选中最短的 sample_index=1 (10 tok)
    q1_audit = next(item for item in audit if item["id"] == "gsm8k-train-00001")
    assert q1_audit["selected_sample_index"] == 1

    # 2. RSFT-Matched (matched_only=True)：额外排除全对的 q3，仅保留 3 道 mixed 题
    matched_examples, _, matched_prov = rsft.select_and_encode_rsft_examples(
        pool_summary_path,
        rows,
        sft_tokenizer,
        expected_train_sha256=manifest["splits"]["train"]["sha256"],
        expected_initial_revision="b" * 40,
        prompt_template="{question}\nUse \\boxed{}.",
        max_sequence_length=64,
        selection_seed=42,
        selection_strategy="shortest_correct",
        matched_only=True,
    )
    assert len(matched_examples) == 3
    assert matched_prov["rsft_excluded_all_correct_questions"] == 1
    assert matched_prov["rsft_selected_response_tokens"] == 36
    assert matched_prov["rsft_discarded_response_tokens"] == 188


def test_rsft_cpu_training_creates_verified_rsft_checkpoint(
    sft_bundle: dict[str, Path],
    pool_cfg_path: Path,
    pool_loaders: tuple[Mock, Mock],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_summary_path = _build_complete_test_pool(
        sft_bundle, pool_cfg_path, pool_loaders, monkeypatch
    )
    monkeypatch.setattr(
        sft_training.AutoTokenizer,
        "from_pretrained",
        Mock(return_value=sft_tokenizer),
    )
    monkeypatch.setattr(
        sft_training,
        "load_initial",
        Mock(return_value=({}, sft_tokenizer, cpu_model)),
    )

    base_cfg = sft_training.load_sft_config(sft_bundle["config"])
    rsft_cfg = replace(
        base_cfg,
        algorithm="RSFT",
        rollout_pool_summary=pool_summary_path,
    )
    summary = sft_training.run_sft(rsft_cfg, sft_bundle["output"] / "rsft_runs")

    assert summary["status"] == "completed"
    assert summary["algorithm"] == "RSFT"
    assert summary["optimizer_steps"] == 2  # 4 有效题 / 梯度累积 2 = 2 步
    assert summary["rollout_pool_provenance"]["rsft_discarded_response_tokens"] > 0

    ckpt_path = (
        Path(summary["run_directory"]) / summary["final_checkpoint"] / "checkpoint.json"
    )
    verified = checkpoints.read_checkpoint(ckpt_path, sft_bundle["initial"])
    assert verified["algorithm"] == "RSFT"

    # 若篡改 checkpoint 顶层 algorithm 标签为 DPO（与 provenance 不符），必须拒绝
    tampered = json.loads(ckpt_path.read_text(encoding="utf-8"))
    tampered["algorithm"] = "DPO"
    ckpt_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="verified algorithm"):
        checkpoints.read_checkpoint(ckpt_path, sft_bundle["initial"])


def test_pool_and_rsft_clis_forward_arguments_cleanly(
    sft_bundle: dict[str, Path],
    pool_cfg_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_runner = Mock(return_value={"status": "completed"})
    monkeypatch.setattr(pool_cli, "build_rollout_pool", pool_runner)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_rollout_pool.py",
            "--config",
            str(pool_cfg_path),
            "--limit",
            "3",
            "--batch-size",
            "1",
            "--no-track",
        ],
    )
    pool_cli.main()
    assert pool_runner.call_args.args[0].batch_size == 1
    assert pool_runner.call_args.kwargs["limit"] == 3

    rsft_runner = Mock(return_value={"status": "prepared", "provisional": True})
    monkeypatch.setattr(rsft_cli, "run_sft", rsft_runner)
    rsft_yaml = sft_bundle["config"].parent / "rsft_cli.yaml"
    raw = yaml.safe_load(sft_bundle["config"].read_text(encoding="utf-8"))
    raw["algorithm"] = "RSFT"
    raw["rollout_pool_summary"] = "dummy.json"
    rsft_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")

    override_pool = sft_bundle["output"] / "custom_pool_summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_rsft.py",
            "--config",
            str(rsft_yaml),
            "--pool-summary",
            str(override_pool),
            "--dry-run",
            "--no-track",
        ],
    )
    rsft_cli.main()
    called_cfg = rsft_runner.call_args.args[0]
    assert called_cfg.algorithm == "RSFT"
    assert called_cfg.rollout_pool_summary == override_pool.resolve()
    assert rsft_runner.call_args.kwargs["dry_run"] is True
