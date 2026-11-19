import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from rollout import hf_backend
from scripts import run_model

TEST_PROMPT = "Compute 2 + 3."


def test_load_uses_local_safetensors_bfloat16_and_sdpa(
    manifest_path: Path, loaders: tuple[Mock, Mock]
) -> None:
    tokenizer_loader, model_loader = loaders
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_dir = Path(expected["local_path"])

    manifest, tokenizer, model = hf_backend.load_initial(manifest_path)

    assert manifest == expected
    assert tokenizer is tokenizer_loader.return_value
    assert model is model_loader.return_value
    tokenizer_loader.assert_called_once_with(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    model_loader.assert_called_once_with(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    model.to.assert_called_once_with("cuda")
    model.eval.assert_called_once_with()
    model.generate.assert_not_called()
    model.save_pretrained.assert_not_called()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == expected


def test_missing_model_directory_does_not_start_loading(
    manifest_path: Path, loaders: tuple[Mock, Mock]
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    Path(manifest["local_path"]).rmdir()

    with pytest.raises(FileNotFoundError, match="Local Initial directory"):
        hf_backend.load_initial(manifest_path)

    for loader in loaders:
        loader.assert_not_called()


def test_cuda_unavailable_does_not_fall_back_to_cpu(
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", Mock(return_value=False))

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        hf_backend.load_initial(manifest_path)

    for loader in loaders:
        loader.assert_not_called()


def test_unsupported_bfloat16_does_not_start_loading(
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", Mock(return_value=False))

    with pytest.raises(RuntimeError, match="does not support bfloat16"):
        hf_backend.load_initial(manifest_path)

    for loader in loaders:
        loader.assert_not_called()


def test_model_loading_failure_does_not_write_report(
    tmp_path: Path,
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaders[1].side_effect = RuntimeError("loading failed")
    output_dir = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_model.py",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--prompt",
            TEST_PROMPT,
        ],
    )

    with pytest.raises(RuntimeError, match="loading failed"):
        run_model.main()

    assert not output_dir.exists()


def test_cli_generates_without_training(
    tmp_path: Path,
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_model.py",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--prompt",
            TEST_PROMPT,
        ],
    )

    run_model.main()

    reports = list(output_dir.glob("generate-*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["mode"] == "generate"
    assert report["status"] == "completed"
    assert report["prompt"] == TEST_PROMPT
    assert run_model.generate_once is hf_backend.generate_once
    assert report["revision"] == "a" * 40
    assert report["device"] == "cuda:0"
    assert report["dtype"] == "torch.bfloat16"
    assert report["parameters"] == 6
    assert report["peak_memory_allocated_bytes"] == 1024
    assert report["peak_memory_reserved_bytes"] == 2048
    assert "loss" not in report
    assert f"Report: {reports[0]}" in capsys.readouterr().out
    model = loaders[1].return_value
    model.generate.assert_called_once()
    model.train.assert_not_called()
    model.zero_grad.assert_not_called()
    model.save_pretrained.assert_not_called()


def test_generate_uses_chat_template_greedy_decoding_and_inference_mode(
    loaders: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = loaders[0].return_value
    model = loaders[1].return_value
    sequences = model.generate.return_value

    def generate(**kwargs: object) -> torch.Tensor:
        assert torch.is_inference_mode_enabled()
        return sequences

    model.generate.side_effect = generate
    monkeypatch.setattr(hf_backend, "perf_counter", Mock(side_effect=[10.0, 12.0]))

    result = hf_backend.generate_once(tokenizer, model, TEST_PROMPT, max_new_tokens=8)

    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": TEST_PROMPT}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    tokenizer.apply_chat_template.return_value.to.assert_called_once_with(model.device)
    assert model.generate.call_count == 1
    config = model.generate.call_args.kwargs["generation_config"]
    assert config.do_sample is False
    assert config.num_beams == 1
    assert config.max_new_tokens == 8
    assert config.bos_token_id == model.generation_config.bos_token_id
    assert config.eos_token_id == model.generation_config.eos_token_id
    assert config.pad_token_id == model.generation_config.pad_token_id
    assert config.temperature == 1.0
    assert config.top_p == 1.0
    assert config.top_k == 50
    assert config.repetition_penalty == 1.0
    assert model.generation_config.do_sample is True
    assert model.generation_config.repetition_penalty == 1.1
    assert torch.equal(tokenizer.decode.call_args.args[0], torch.tensor([7, 8, 99]))
    assert tokenizer.decode.call_args.kwargs == {"skip_special_tokens": True}
    assert result["prompt_tokens"] == 3
    assert result["generated_tokens"] == 3
    assert result["generated_text"] == r"\boxed{5}"
    assert result["generation_seconds"] == 2.0
    assert result["tokens_per_second"] == 1.5
    assert result["truncated"] is False


@pytest.mark.parametrize("eos_ids", [99, [100, 99]])
def test_eos_at_token_limit_is_not_truncation(
    eos_ids: int | list[int], loaders: tuple[Mock, Mock]
) -> None:
    tokenizer = loaders[0].return_value
    model = loaders[1].return_value
    model.generation_config.eos_token_id = eos_ids

    result = hf_backend.generate_once(tokenizer, model, TEST_PROMPT, max_new_tokens=3)

    assert result["generated_tokens"] == 3
    assert result["ended_with_eos"] is True
    assert result["truncated"] is False


def test_token_limit_without_eos_is_truncation(loaders: tuple[Mock, Mock]) -> None:
    tokenizer = loaders[0].return_value
    model = loaders[1].return_value
    model.generate.return_value = torch.tensor([[1, 2, 3, 7, 8, 9]])

    result = hf_backend.generate_once(tokenizer, model, TEST_PROMPT, max_new_tokens=3)

    assert result["ended_with_eos"] is False
    assert result["truncated"] is True


def test_cli_records_generation_cost_and_completion(
    tmp_path: Path,
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_model.py",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--prompt",
            TEST_PROMPT,
            "--max-new-tokens",
            "3",
        ],
    )

    run_model.main()

    reports = list(output_dir.glob("generate-*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["mode"] == "generate"
    assert report["prompt"] == TEST_PROMPT
    assert report["generated_text"] == r"\boxed{5}"
    assert report["prompt_tokens"] == 3
    assert report["generated_tokens"] == 3
    assert report["max_new_tokens"] == 3
    assert report["do_sample"] is False
    assert report["ended_with_eos"] is True
    assert report["truncated"] is False
    assert report["generation_seconds"] > 0
    assert "loss" not in report
    assert loaders[1].return_value.generate.call_count == 1
    loaders[1].return_value.save_pretrained.assert_not_called()


@pytest.mark.parametrize("max_new_tokens", [0, -1])
def test_invalid_generation_limit_stops_before_loading(
    max_new_tokens: int,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_model.py",
            "--prompt",
            TEST_PROMPT,
            "--max-new-tokens",
            str(max_new_tokens),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        run_model.main()

    assert exc.value.code == 2
    for loader in loaders:
        loader.assert_not_called()


def test_generation_failure_does_not_write_report(
    tmp_path: Path,
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaders[1].return_value.generate.side_effect = RuntimeError("generation failed")
    output_dir = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_model.py",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--prompt",
            TEST_PROMPT,
        ],
    )

    with pytest.raises(RuntimeError, match="generation failed"):
        run_model.main()

    assert not output_dir.exists()


@pytest.mark.parametrize("arguments", [[], ["--smoke", "--prompt", "a question"]])
def test_cli_requires_prompt_and_rejects_diagnostic_flags(
    arguments: list[str],
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["run_model.py", *arguments])

    with pytest.raises(SystemExit) as exc:
        run_model.main()

    assert exc.value.code == 2
    for loader in loaders:
        loader.assert_not_called()
