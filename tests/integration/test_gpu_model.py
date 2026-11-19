from pathlib import Path
from time import perf_counter

import pytest
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from monitor.reporting import build_report, write_report
from rollout.hf_backend import generate_once, load_initial

SMOKE_PROMPT = (
    "What is 2 + 3? Reason step by step and put your final answer "
    r"in \boxed{}."
)


def check_backward(
    tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel
) -> dict[str, object]:
    """仅验证 autograd 链路，不创建优化器或更新权重。"""
    # 重新分词，避免把 inference_mode 创建的张量直接用于反向传播。
    inputs = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": SMOKE_PROMPT},
            {"role": "assistant", "content": r"\boxed{5}"},
        ],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    started = perf_counter()
    with torch.enable_grad():
        # 全 token 内建 loss 只验证环境，不是正式 SFT 的回答 mask 目标。
        loss = model(**inputs, labels=inputs["input_ids"], use_cache=False).loss
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite loss during the backward check.")
        loss.backward()

    gradient_tensors = 0
    nonzero_gradient_tensors = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        if not torch.isfinite(parameter.grad).all().item():
            raise FloatingPointError(f"Non-finite gradient for {name}")
        gradient_tensors += 1
        nonzero_gradient_tensors += int(torch.count_nonzero(parameter.grad).item() > 0)
    if gradient_tensors == 0:
        raise RuntimeError("No trainable parameters produced gradients.")
    if nonzero_gradient_tensors == 0:
        raise RuntimeError("All gradients are zero.")
    torch.cuda.synchronize()
    return {
        "loss": loss.detach().item(),
        "loss_scope": "all_tokens_framework_smoke_only",
        "backward_input_tokens": inputs["input_ids"].numel(),
        "gradient_tensors": gradient_tensors,
        "nonzero_gradient_tensors": nonzero_gradient_tensors,
        "gradients_finite": True,
        "optimizer_steps": 0,
        "forward_backward_seconds": perf_counter() - started,
    }


def run_pipeline(
    manifest_path: Path, output_dir: Path, max_new_tokens: int
) -> dict[str, object]:
    manifest, tokenizer, model = load_initial(manifest_path)
    report = build_report(manifest, tokenizer, model, mode="smoke")
    # 检查调用正式后端，而不是维护一份测试专用的加载或生成实现。
    report.update(generate_once(tokenizer, model, SMOKE_PROMPT, max_new_tokens))
    try:
        report.update(check_backward(tokenizer, model))
    except Exception as error:
        # 反传失败也保留已完成的生成成本，且必须让测试真正失败。
        report.update(
            status="failed",
            failed_stage="backward",
            error_type=type(error).__name__,
            error=str(error),
        )
        write_report(report, output_dir)
        raise
    report["status"] = "passed"
    report["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
    write_report(report, output_dir)
    return report


@pytest.mark.gpu
def test_gpu_model_pipeline(
    gpu_manifest: Path, gpu_report_dir: Path, gpu_max_new_tokens: int
) -> None:
    report = run_pipeline(gpu_manifest, gpu_report_dir, gpu_max_new_tokens)
    assert report["status"] == "passed"
    assert report["generated_tokens"] > 0
    assert report["gradients_finite"] is True
    assert report["nonzero_gradient_tensors"] > 0
    assert report["optimizer_steps"] == 0
