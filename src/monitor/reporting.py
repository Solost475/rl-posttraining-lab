import json
from datetime import UTC, datetime
from pathlib import Path

import torch
import transformers
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def build_report(
    manifest: dict[str, str],
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    *,
    mode: str,
) -> dict[str, object]:
    return {
        "mode": mode,
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "local_path": manifest["local_path"],
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(model.device),
        "device_name": torch.cuda.get_device_name(),
        "dtype": str(model.dtype),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "tokenizer_vocab_size": tokenizer.vocab_size,
    }


def write_report(report: dict[str, object], output_dir: Path) -> Path:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    # 每次独立保存，历史成功或失败记录都不会被后续运行覆盖。
    report_path = output_dir / f"{report['mode']}-{timestamp}.json"
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))
    print("Report:", report_path)
    return report_path
