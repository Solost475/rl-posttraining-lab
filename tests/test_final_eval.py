"""E6 最终盲测离线 CPU 单元测试：--final 门控、MATH-500 符号验证器、泄漏审计与端到端评测。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from data.prepare_final_tests import audit_overlap_against_split
from eval.final_test import (
    FinalEvalConfig,
    evaluate_final_benchmark,
    load_sealed_test_split,
)
from monitor.final_plots import (
    mcnemar_exact_two_sided,
    pearson_r,
    plot_generalization_scatter,
    plot_gsm8k_val_vs_test,
    plot_math500_accuracy,
    plot_math500_level_heatmap,
    spearman_rho,
)
from rewards.math_verifier import verify_math_response

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    ("pred_box", "ref"),
    [
        ("42", "42"),
        ("0.5", r"\frac{1}{2}"),
        (r"\dfrac{2}{4}", r"\frac{1}{2}"),
        (r"\frac{\sqrt{8}}{2}", r"\sqrt{2}"),
        (r"\frac{1}{\sqrt{2}}", r"\frac{\sqrt{2}}{2}"),
        (r"2x + 1", r"1 + 2x"),
        (r"(x-1)(x+1)", r"x^2 - 1"),
        (r"3\pi", r"\pi \cdot 3"),
        (r"\frac{\pi}{3}", r"\pi/3"),
        (r"45", r"45^\circ"),
        (r"45^{\circ}", r"45^\circ"),
        (r"(3, -2)", r"\left(3,-2\right)"),
        (r"\text{Evelyn}", r"\text{Evelyn}"),
        ("evelyn", r"\text{Evelyn}"),
        (r"1,200", "1200"),
        (r"- \frac{3}{4}", r"-\frac{3}{4}"),
        (r"\$15", "15"),
        (r"5 \text{ cm}", "5"),
        (r"2^3", "8"),
        (r"1, 2", r"2, 1"),
        (r"(-\infty, 5]", r"\left(-\infty, 5\right]"),
    ],
)
def test_math_verifier_accepts_equivalent_answers(pred_box: str, ref: str) -> None:
    res = verify_math_response(f"Reasoning...\nFinal: \\boxed{{{pred_box}}}.", ref)
    assert res.outcome == "correct", (
        f"Expected correct for {pred_box!r} vs {ref!r}, got {res}"
    )
    assert res.reward == 1


@pytest.mark.parametrize(
    ("pred_box", "ref"),
    [
        ("41", "42"),
        (r"\frac{1}{3}", r"\frac{1}{2}"),
        (r"\sqrt{3}", r"\sqrt{2}"),
        (r"x + 1", r"x - 1"),
        (r"(-2, 3)", r"(3, -2)"),
        ("Bob", r"\text{Evelyn}"),
        ("oBb", r"\text{Bob}"),  # 防止 SymPy 将纯文本拆成可交换变量乘积
        (r"-\frac{3}{4}", r"\frac{3}{4}"),
        (r"2\pi", r"3\pi"),
        (r"90^\circ", r"45^\circ"),
    ],
)
def test_math_verifier_rejects_wrong_answers(pred_box: str, ref: str) -> None:
    res = verify_math_response(f"Answer is \\boxed{{{pred_box}}}", ref)
    assert res.outcome == "incorrect", (
        f"Expected incorrect for {pred_box!r} vs {ref!r}, got {res}"
    )
    assert res.reward == 0


def test_math_verifier_outcomes_truncation_format_and_last_boxed() -> None:
    # 截断优先级最高
    assert (
        verify_math_response(r"\boxed{5}", "5", truncated=True).outcome == "truncated"
    )
    # 缺失或未闭合 boxed -> format_failure
    assert verify_math_response("The answer is 5.", "5").outcome == "format_failure"
    assert verify_math_response(r"\boxed{5", "5").outcome == "format_failure"
    # 只取最后一个 boxed，不回退
    assert (
        verify_math_response(r"\boxed{5} wait no \boxed{6}", "5").outcome == "incorrect"
    )
    assert (
        verify_math_response(r"\boxed{6} actually \boxed{5}", "5").outcome == "correct"
    )


def test_overlap_audit_detects_exact_and_near_duplicates() -> None:
    ref = [
        {
            "id": "train-0",
            "question": "Alice has three apples and buys two more apples today.",
        },
        {
            "id": "train-1",
            "question": "A car drives sixty miles per hour for three hours straight.",
        },
    ]
    test = [
        {
            "id": "test-0",
            "question": "  alice has THREE apples and buys two more apples today. ",
        },
        {
            "id": "test-1",
            "question": "A completely unrelated geometry triangle question about angles.",
        },
    ]
    report = audit_overlap_against_split(test, ref, ngram_size=5, threshold=0.9)
    assert report["exact_overlap_count"] == 1
    assert report["exact_matches"] == [{"test_id": "test-0", "reference_id": "train-0"}]
    assert report["near_overlap_count"] == 0


def test_sealed_test_requires_explicit_final_flag(tmp_path: Path) -> None:
    manifest = tmp_path / "dummy.json"
    manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError, match="--final"):
        load_sealed_test_split(
            manifest, expected_benchmark="gsm8k_test", allow_final=False
        )


def test_evaluate_final_benchmark_end_to_end_cpu(tmp_path: Path) -> None:
    data_dir = tmp_path / "processed" / "math500-fake"
    data_dir.mkdir(parents=True)
    rows = [
        {
            "id": "math500-test-0000",
            "source_index": 0,
            "unique_id": "u0",
            "question": "Compute 1/2 + 1/2.",
            "answer": "1",
            "subject": "Algebra",
            "level": 1,
        },
        {
            "id": "math500-test-0001",
            "source_index": 1,
            "unique_id": "u1",
            "question": "Simplify sqrt(8)/2.",
            "answer": r"\sqrt{2}",
            "subject": "Algebra",
            "level": 2,
        },
        {
            "id": "math500-test-0002",
            "source_index": 2,
            "unique_id": "u2",
            "question": "Solve x+1=0.",
            "answer": "-1",
            "subject": "Geometry",
            "level": 3,
        },
    ]
    test_jsonl = data_dir / "test.jsonl"
    test_jsonl.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    file_sha = hashlib.sha256(test_jsonl.read_bytes()).hexdigest()
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    manifest_path = manifest_dir / "math500-fake.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "benchmark": "math500_test",
                "mode": "final_test",
                "source": {
                    "dataset_id": "HuggingFaceH4/MATH-500",
                    "revision": "a" * 40,
                    "file": "test.jsonl",
                    "sha256": file_sha,
                    "rows": 3,
                },
                "artifact_directory": "../processed/math500-fake",
                "counts": {"test": 3},
                "splits": {
                    "test": {
                        "file": "test.jsonl",
                        "sha256": file_sha,
                        "source_ids": [r["id"] for r in rows],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    model_manifest = tmp_path / "initial.json"
    model_manifest.write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "b" * 40,
                "local_path": str(tmp_path),
            }
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "eval_cfg.yaml"
    cfg_path.write_text("benchmark: math500_test\n", encoding="utf-8")
    report_root = tmp_path / "reports"

    cfg = FinalEvalConfig(
        path=cfg_path,
        benchmark="math500_test",
        verifier_kind="math500_symbolic",
        data_manifest=manifest_path,
        model_manifest=model_manifest,
        verifier_config=PROJECT_ROOT / "configs" / "verifier.yaml",
        review_cases=PROJECT_ROOT / "tests" / "fixtures" / "verifier_cases.json",
        seed=42,
        batch_size=2,
        max_new_tokens=64,
        prompt_template="{question}\nPut final answer in \\boxed{}.",
        tracking_config=None,
        report_root=report_root,
        stage="E6",
    )

    with pytest.raises(PermissionError):
        evaluate_final_benchmark(cfg, tmp_path / "out", allow_final=False)

    fake_outputs = {
        "Compute 1/2 + 1/2.": (r"It is \boxed{1.0}.", False),
        "Simplify sqrt(8)/2.": (r"Equals \boxed{\frac{\sqrt{8}}{2}}", False),
        "Solve x+1=0.": ("Still thinking...", True),
    }

    def _fake_gen(
        _tok: Any, _mdl: Any, prompts: list[str], _max_new: int
    ) -> list[list[dict[str, Any]]]:
        out: list[list[dict[str, Any]]] = []
        for p in prompts:
            q = p.splitlines()[0]
            txt, trunc = fake_outputs[q]
            out.append(
                [
                    {
                        "prompt": p,
                        "prompt_tokens": 10,
                        "sample_index": 0,
                        "generated_text": txt,
                        "generated_tokens": 20 if not trunc else 64,
                        "max_new_tokens": 64,
                        "do_sample": False,
                        "ended_with_eos": not trunc,
                        "truncated": trunc,
                        "generation_seconds": 0.1,
                    }
                ]
            )
        return out

    summary = evaluate_final_benchmark(
        cfg,
        tmp_path / "out",
        allow_final=True,
        track=False,
        project_root=tmp_path,
        model_loader=lambda: ({}, object(), object()),
        batch_generator=_fake_gen,
    )
    assert summary["status"] == "completed"
    assert summary["completed_examples"] == 3
    assert summary["outcome_counts"] == {
        "correct": 2,
        "incorrect": 0,
        "format_failure": 0,
        "parse_failure": 0,
        "truncated": 1,
    }
    assert math.isclose(summary["greedy_accuracy"], 2.0 / 3.0)
    assert summary["by_level"]["1"]["accuracy"] == 1.0
    assert summary["by_level"]["2"]["accuracy"] == 1.0
    assert summary["by_level"]["3"]["accuracy"] == 0.0
    assert (report_root / "final_runs" / "math500_test" / "initial.yaml").is_file()

    # display_label 应写入独立注册文件，不覆盖已有同算法历史记录。
    v2_summary = evaluate_final_benchmark(
        cfg,
        tmp_path / "out_v2",
        allow_final=True,
        display_label="Initial v2",
        track=False,
        project_root=tmp_path,
        model_loader=lambda: ({}, object(), object()),
        batch_generator=_fake_gen,
    )
    assert v2_summary["algorithm"] == "Initial"
    assert v2_summary["display_label"] == "Initial v2"
    assert (report_root / "final_runs" / "math500_test" / "initial.yaml").is_file()
    assert (report_root / "final_runs" / "math500_test" / "initial_v2.yaml").is_file()


def test_final_stats_and_plots(tmp_path: Path) -> None:
    assert math.isclose(mcnemar_exact_two_sided(10, 0), 2.0 / 1024.0, rel_tol=1e-9)
    assert math.isclose(mcnemar_exact_two_sided(5, 5), 1.0)
    assert math.isclose(spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) or 0.0, 1.0)
    assert math.isclose(pearson_r([1, 2, 3], [2, 4, 6]) or 0.0, 1.0)

    sample_rows = [
        {
            "algorithm": "Initial",
            "gsm8k_val_pct": 61.8,
            "gsm8k_test_pct": 60.0,
            "gsm8k_test_ci_low_pct": 57.3,
            "gsm8k_test_ci_high_pct": 62.6,
            "math500_pct": 28.0,
            "math500_ci_low_pct": 24.2,
            "math500_ci_high_pct": 32.1,
        },
        {
            "algorithm": "PPO",
            "gsm8k_val_pct": 70.4,
            "gsm8k_test_pct": 68.5,
            "gsm8k_test_ci_low_pct": 65.9,
            "gsm8k_test_ci_high_pct": 71.0,
            "math500_pct": 33.4,
            "math500_ci_low_pct": 29.4,
            "math500_ci_high_pct": 37.6,
        },
    ]
    p1 = plot_gsm8k_val_vs_test(sample_rows, tmp_path / "p1.png")
    p2 = plot_math500_accuracy(sample_rows, tmp_path / "p2.png")
    p3 = plot_math500_level_heatmap(
        {"Initial": {"1": 60.0, "2": 30.0}, "PPO": {"1": 65.0, "2": 40.0}},
        {"1": 43, "2": 90},
        tmp_path / "p3.png",
    )
    p4 = plot_generalization_scatter(sample_rows, tmp_path / "p4.png")
    for p in (p1, p2, p3, p4):
        assert p.is_file()
        assert p.read_bytes().startswith(PNG_MAGIC)
