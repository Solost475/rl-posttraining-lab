import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

if TYPE_CHECKING:
    from transformers import PreTrainedModel

import pytest
import torch

from rollout import hf_backend

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("local GPU integration")
    group.addoption(
        "--run-gpu", action="store_true", help="Enable local GPU integration tests."
    )
    group.addoption(
        "--initial-manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "initial_model.json",
    )
    group.addoption(
        "--gpu-report-dir", type=Path, default=PROJECT_ROOT / "outputs" / "integration"
    )
    group.addoption("--gpu-max-new-tokens", type=int, default=512)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--run-gpu"):
        return
    # 默认不进入 GPU 执行路径；显式启用后才加载本地大模型。
    skip = pytest.mark.skip(reason="GPU integration is opt-in; pass --run-gpu")
    for item in items:
        if item.get_closest_marker("gpu") is not None:
            item.add_marker(skip)


@pytest.fixture
def gpu_manifest(pytestconfig: pytest.Config) -> Path:
    return pytestconfig.getoption("--initial-manifest").expanduser().resolve()


@pytest.fixture
def gpu_report_dir(pytestconfig: pytest.Config) -> Path:
    return pytestconfig.getoption("--gpu-report-dir").expanduser().resolve()


@pytest.fixture
def gpu_max_new_tokens(pytestconfig: pytest.Config) -> int:
    value = pytestconfig.getoption("--gpu-max-new-tokens")
    if value < 1:
        raise pytest.UsageError("--gpu-max-new-tokens must be positive")
    return value


@pytest.fixture
def manifest_path(tmp_path: Path) -> Path:
    path = tmp_path / "initial_model.json"
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    path.write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "a" * 40,
                "local_path": str(model_dir),
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def pool_loaders(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    tokenizer = Mock(vocab_size=151643)
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones((1, 3), dtype=torch.long),
    }
    tokenizer.apply_chat_template.return_value.to.return_value = inputs
    tokenizer.decode.return_value = r"\boxed{5}"
    tokenizer_loader = Mock(return_value=tokenizer)
    model = Mock(dtype=torch.bfloat16, device=torch.device("cuda:0"))
    model.generation_config = hf_backend.GenerationConfig(
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        repetition_penalty=1.1,
        bos_token_id=1,
        eos_token_id=[99, 100],
        pad_token_id=0,
    )
    model.generate.return_value = torch.tensor([[1, 2, 3, 7, 8, 99]])
    model.to.return_value = model
    model.parameters.return_value = [Mock(numel=Mock(return_value=6))]
    model_loader = Mock(return_value=model)
    monkeypatch.setattr(hf_backend.AutoTokenizer, "from_pretrained", tokenizer_loader)
    monkeypatch.setattr(
        hf_backend.AutoModelForCausalLM, "from_pretrained", model_loader
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_name", Mock(return_value="test GPU"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", Mock(return_value=1024))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", Mock(return_value=2048))
    return tokenizer_loader, model_loader


@pytest.fixture
def loaders(
    pool_loaders: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> tuple[Mock, Mock]:
    # 只有测试真实加载路径时才模拟 CUDA 可用性，避免 CPU 优化器尝试访问 CUDA 流。
    monkeypatch.setattr(torch.cuda, "is_available", Mock(return_value=True))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", Mock(return_value=True))
    return pool_loaders


@pytest.fixture
def sft_bundle(tmp_path: Path) -> dict[str, Path]:
    """独立的人工训练/验证数据，不读取下载的数据或本机 GPU。"""
    import hashlib

    import yaml

    directory = tmp_path / "prepared"
    directory.mkdir()
    splits = {}
    for split, indices in (("train", range(5)), ("validation", range(5, 7))):
        rows = [
            {
                "id": f"gsm8k-train-{index:05d}",
                "question": f"Question {index} continued",
                "answer": "Reference reasoning.\n#### 5",
            }
            for index in indices
        ]
        path = directory / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        splits[split] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_ids": [row["id"] for row in rows],
        }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "mode": "full",
                "artifact_directory": "prepared",
                "source": {
                    "dataset_id": "openai/gsm8k",
                    "dataset_config": "main",
                    "file": "main/train-00000-of-00001.parquet",
                    "revision": "a" * 40,
                },
                "counts": {"train": 5, "validation": 2},
                "splits": splits,
            }
        ),
        encoding="utf-8",
    )
    model_dir = tmp_path / "initial"
    model_dir.mkdir()
    (model_dir / "unchanged.txt").write_text("original", encoding="utf-8")
    initial = tmp_path / "initial.json"
    initial.write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "revision": "b" * 40,
                "local_path": str(model_dir),
            }
        ),
        encoding="utf-8",
    )
    evaluation = tmp_path / "eval.yaml"
    evaluation.write_text(
        yaml.safe_dump(
            {
                "data_manifest": manifest.name,
                "model_manifest": initial.name,
                "verifier_config": "unused-verifier.yaml",
                "review_cases": "unused-cases.json",
                "seed": 42,
                "max_new_tokens": 512,
                "prompt_template": "{question}\nUse \\boxed{}.",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "unused-verifier.yaml").write_text(
        'absolute_tolerance: "0.000001"\n', encoding="utf-8"
    )
    (tmp_path / "unused-cases.json").write_text(
        json.dumps(
            {"cases": [{"id": str(i), "manually_checked": True} for i in range(20)]}
        ),
        encoding="utf-8",
    )
    tracking = tmp_path / "forge.yaml"
    tracking.write_text(
        yaml.safe_dump(
            {
                "enabled": True,
                "base_url": "https://api.forge.coreweave.com",
                "entity": "test",
                "project": "test",
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "sft.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "evaluation_config": evaluation.name,
                "tracking_config": None,
                "stage": "E1",
                "training_seed": 42,
                "learning_rate": 0.01,
                "epochs": 1,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 2,
                "max_sequence_length": 64,
                "weight_decay": 0.0,
                "max_grad_norm": 1.0,
                "warmup_ratio": 0.0,
                "gradient_checkpointing": False,
                "checkpoint_every_steps": 0,
                "upload_checkpoint_weights": False,
            }
        ),
        encoding="utf-8",
    )
    return {
        "config": config,
        "evaluation": evaluation,
        "manifest": manifest,
        "initial": initial,
        "model_dir": model_dir,
        "tracking": tracking,
        "output": tmp_path / "runs",
    }


@pytest.fixture
def sft_tokenizer() -> Mock:
    tokenizer = Mock(pad_token_id=0, eos_token_id=4)

    def template(
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> list[int]:
        assert return_dict is False
        return [1, 2] if add_generation_prompt else [1, 2, 3, 4]

    def save(directory: Path) -> None:
        (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    tokenizer.apply_chat_template.side_effect = template
    tokenizer.save_pretrained.side_effect = save
    return tokenizer


@pytest.fixture
def cpu_model() -> "PreTrainedModel":
    from transformers import AutoModelForCausalLM, Qwen2Config

    torch.manual_seed(7)
    return AutoModelForCausalLM.from_config(
        Qwen2Config(
            vocab_size=8,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=64,
        )
    )
