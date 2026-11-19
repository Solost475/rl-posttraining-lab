import json
import math
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def read_initial_manifest(manifest_path: Path) -> dict[str, str]:
    """CPU 预检共用来源；不加载 tokenizer、权重或 CUDA。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != "Qwen/Qwen2.5-0.5B-Instruct":
        raise ValueError("Expected the shared Qwen2.5-0.5B-Instruct Initial")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest.get("revision", "")):
        raise ValueError("Initial must use an exact model commit")
    model_dir = Path(manifest["local_path"]).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Local Initial directory does not exist: {model_dir}")
    return manifest


def load_initial(
    manifest_path: Path,
) -> tuple[dict[str, str], PreTrainedTokenizerBase, PreTrainedModel]:
    """只读取固定的本地 Initial，避免运行时下载导致版本漂移。"""
    return load_local_model(read_initial_manifest(manifest_path))


def load_local_model(
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], PreTrainedTokenizerBase, PreTrainedModel]:
    """Initial 与经过哈希预检的 checkpoint 共用完全相同的 bf16/SDPA 后端。"""
    model_dir = Path(manifest["local_path"]).expanduser().resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this backend requires the GPU.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The CUDA device does not support bfloat16.")

    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    # 使用内置 SDPA，避免额外注意力库成为运行依赖。
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    ).to("cuda")
    model.eval()
    torch.cuda.synchronize()
    return manifest, tokenizer, model


def generate_once(
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    prompt: str,
    max_new_tokens: int,
) -> dict[str, object]:
    """只解码和统计新增 token，避免把输入计入生成成本。"""
    # eval 控制 dropout 等行为；下面还需单独关闭 autograd。
    model.eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    # 未设置项会继承 checkpoint 默认值，需显式中和采样和重复惩罚。
    generation_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        num_return_sequences=1,
        temperature=1.0,
        top_p=1.0,
        top_k=50,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=model.generation_config.pad_token_id,
    )
    prompt_tokens = inputs["input_ids"].shape[1]
    # CUDA 异步执行；同步后才能测量完整生成调用的墙钟耗时。
    torch.cuda.synchronize()
    started = perf_counter()
    with torch.inference_mode():
        sequences = model.generate(**inputs, generation_config=generation_config)
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    completion_ids = sequences[0, prompt_tokens:]
    generated_tokens = completion_ids.numel()
    eos_ids = generation_config.eos_token_id
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids]
    ended_with_eos = completion_ids[-1].item() in eos_ids
    return {
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "generated_text": tokenizer.decode(completion_ids, skip_special_tokens=True),
        "generated_tokens": generated_tokens,
        "max_new_tokens": max_new_tokens,
        "do_sample": generation_config.do_sample,
        "num_beams": generation_config.num_beams,
        "repetition_penalty": generation_config.repetition_penalty,
        "ended_with_eos": ended_with_eos,
        # EOS 恰好落在长度上限处，仍属于正常结束而非截断。
        "truncated": generated_tokens >= max_new_tokens and not ended_with_eos,
        "generation_seconds": elapsed,
        "tokens_per_second": generated_tokens / elapsed,
    }


def _resolve_eos_and_pad_ids(
    tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel
) -> tuple[list[int], int]:
    raw_eos = model.generation_config.eos_token_id
    if raw_eos is None:
        raw_eos = tokenizer.eos_token_id
    eos_ids = list(raw_eos) if isinstance(raw_eos, (list, tuple)) else [raw_eos]
    if not eos_ids or any(item is None for item in eos_ids):
        raise ValueError("Model/tokenizer must define at least one eos_token_id")
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else model.generation_config.pad_token_id
    )
    if pad_id is None:
        pad_id = eos_ids[0]
    return eos_ids, int(pad_id)


def generate_grouped(
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    prompts: list[str],
    *,
    max_new_tokens: int,
    num_samples: int = 1,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    include_token_ids: bool = False,
) -> list[list[dict[str, Any]]]:
    """多题并行 + 每题多条采样；严格使用左侧 padding 并截除首个 EOS 后的填充。"""
    if not prompts or any(not isinstance(prompt, str) for prompt in prompts):
        raise ValueError("prompts must be a nonempty list of strings")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")
    if type(do_sample) is not bool:
        raise ValueError("do_sample must be a literal boolean")
    if not do_sample and num_samples > 1:
        raise ValueError(
            "Greedy decoding is deterministic; enable do_sample when num_samples > 1"
        )
    if do_sample:
        if (
            type(temperature) is bool
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("temperature must be a finite positive number")
        if (
            type(top_p) is bool
            or not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or top_p <= 0
            or top_p > 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")

    model.eval()
    encoded_prompts: list[list[int]] = []
    for prompt in prompts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        if not ids:
            raise ValueError("Tokenized chat prompt cannot be empty")
        encoded_prompts.append(list(ids))

    eos_ids, pad_id = _resolve_eos_and_pad_ids(tokenizer, model)
    eos_set = set(eos_ids)

    # Decoder-only 批量自回归生成必须左对齐 padding，使每行末尾真实 token 紧接首个生成步；
    # 这与 SFT 训练时的右侧 padding 相反。直接构造张量可避免修改全局 tokenizer.padding_side。
    batch_size = len(encoded_prompts)
    max_prompt_tokens = max(len(ids) for ids in encoded_prompts)
    input_ids = torch.full(
        (batch_size, max_prompt_tokens), pad_id, dtype=torch.long, device=model.device
    )
    attention_mask = torch.zeros(
        (batch_size, max_prompt_tokens), dtype=torch.long, device=model.device
    )
    for row_index, ids in enumerate(encoded_prompts):
        start = max_prompt_tokens - len(ids)
        input_ids[row_index, start:] = torch.tensor(
            ids, dtype=torch.long, device=model.device
        )
        attention_mask[row_index, start:] = 1

    # HF GenerationConfig 默认 top_k=50；温度采样默认设 top_k=0 关闭截断，
    # 保证采样分布就是完整的 softmax(logits / T)，避免后续在线 RL 新旧策略分布不一致。
    generation_config = GenerationConfig(
        do_sample=do_sample,
        num_beams=1,
        num_return_sequences=num_samples,
        temperature=float(temperature) if do_sample else 1.0,
        top_p=float(top_p) if do_sample else 1.0,
        top_k=top_k if do_sample else 50,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
        pad_token_id=pad_id,
    )

    torch.cuda.synchronize()
    started = perf_counter()
    with torch.inference_mode():
        sequences = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )
    torch.cuda.synchronize()
    batch_elapsed = perf_counter() - started

    expected_rows = batch_size * num_samples
    if sequences.shape[0] != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} generated sequences, got {sequences.shape[0]}"
        )

    raw_completions = sequences[:, max_prompt_tokens:].detach().cpu()
    trimmed: list[tuple[torch.Tensor, bool]] = []
    total_generated_tokens = 0
    for row_index in range(expected_rows):
        row_ids = raw_completions[row_index]
        first_eos = next(
            (index for index, token in enumerate(row_ids.tolist()) if token in eos_set),
            None,
        )
        if first_eos is not None:
            # 同批提前结束的样本在首个 EOS 后会被 HF 填充 pad_id；
            # 必须截到首个 EOS（含），否则回答长度与 RL 长度归一化会被同批最长样本污染。
            completion_ids = row_ids[: first_eos + 1]
            ended_with_eos = True
        else:
            completion_ids = row_ids
            ended_with_eos = False
        trimmed.append((completion_ids, ended_with_eos))
        total_generated_tokens += completion_ids.numel()

    batch_throughput = (
        total_generated_tokens / batch_elapsed if batch_elapsed > 0 else 0.0
    )
    grouped_results: list[list[dict[str, Any]]] = []
    for prompt_index, prompt in enumerate(prompts):
        prompt_len = len(encoded_prompts[prompt_index])
        samples: list[dict[str, Any]] = []
        for sample_index in range(num_samples):
            flat_index = prompt_index * num_samples + sample_index
            completion_ids, ended_with_eos = trimmed[flat_index]
            generated_tokens = completion_ids.numel()
            # 按样本真实生成 token 占比分摊本批墙钟时间，确保全量求和恰好等于真实生成总耗时。
            sample_seconds = (
                batch_elapsed * (generated_tokens / total_generated_tokens)
                if total_generated_tokens > 0
                else batch_elapsed / expected_rows
            )
            item: dict[str, Any] = {
                "prompt": prompt,
                "prompt_tokens": prompt_len,
                "sample_index": sample_index,
                "generated_text": tokenizer.decode(
                    completion_ids, skip_special_tokens=True
                ),
                "generated_tokens": generated_tokens,
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "temperature": float(temperature) if do_sample else 0.0,
                "top_p": float(top_p) if do_sample else 1.0,
                "top_k": top_k if do_sample else 0,
                "num_beams": 1,
                "repetition_penalty": 1.0,
                "ended_with_eos": ended_with_eos,
                "truncated": generated_tokens >= max_new_tokens and not ended_with_eos,
                "generation_seconds": sample_seconds,
                "batch_generation_seconds": batch_elapsed,
                "tokens_per_second": batch_throughput,
            }
            if include_token_ids:
                item["completion_token_ids"] = completion_ids.tolist()
            samples.append(item)
        grouped_results.append(samples)
    return grouped_results
