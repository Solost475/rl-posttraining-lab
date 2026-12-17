"""离线重用冻结 Val-500 的候选，独立加载各打分器以限制显存。"""

import json
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from algos.dpo import compute_sequence_logprobs
from algos.dpo_training import load_dpo_config
from algos.sft import build_response_labels
from eval.gsm8k import load_validation, render_prompt, sha256_file
from eval.reranking import candidate_answer, evaluate_group
from eval.sampling import _sampling_fingerprints, load_sampling_config
from monitor.forge import ForgeRun, load_forge_config
from rewards.verifier import load_verifier_config, verify_response
from rollout.checkpoints import read_checkpoint
from rollout.hf_backend import read_initial_manifest


def _load_registry(path: Path, project: Path) -> tuple[dict, dict]:
    entry = yaml.safe_load(path.read_text())
    src = entry["source"]
    for field in ("summary", "groups" if "groups" in src else "samples"):
        if sha256_file(project / src[field]) != src[field + "_sha256"]:
            raise ValueError(f"Source hash mismatch for {path}")
    summary = json.loads((project / src["summary"]).read_text())
    if (
        summary["status"] != "completed"
        or summary["provisional"]
        or summary["algorithm"] != entry["algorithm"]
    ):
        raise ValueError(f"Expected completed, full evaluation: {path}")
    return entry, summary


def _load_groups(path: Path, expected: list[dict], template: str, n: int) -> list[dict]:
    with path.open() as f:
        groups = list(map(json.loads, f))
    for g, row in zip(groups, expected, strict=True):
        if (g["id"], g["question"], g["reference_solution"]) != (
            row["id"],
            row["question"],
            row["answer"],
        ):
            raise ValueError("Frozen validation membership or reference mismatch")
        samples = sorted(
            g["samples"], key=lambda item: item["generation"]["sample_index"]
        )
        if [item["generation"]["sample_index"] for item in samples] != list(range(n)):
            raise ValueError("Missing or repeated candidate")
        g["samples"] = samples
        if any(
            s["generation"]["prompt"] != render_prompt(template, row["question"])
            for s in samples
        ):
            raise ValueError("Sampling prompt mismatch")
    return groups


def _encode(tokenizer: Any, groups: list[dict]) -> list[tuple[list[int], int]]:
    encoded = []
    for g in groups:
        messages = [
            {"role": "user", "content": g["samples"][0]["generation"]["prompt"]}
        ]
        prefix = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=False
        )
        for sample in g["samples"]:
            text = sample["generation"]["generated_text"]
            full = tokenizer.apply_chat_template(
                [*messages, {"role": "assistant", "content": text}],
                add_generation_prompt=False,
                return_dict=False,
            )
            if full[: len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError("Inconsistent chat template response boundary")
            encoded.append((full, len(prefix)))
    return encoded


@torch.inference_mode()
def _score(
    model_path: str,
    encoded: list[tuple[list[int], int]],
    pad_id: int,
    *,
    batch_size: int,
    is_lm: bool,
) -> tuple[list[float], float]:
    cls = AutoModelForCausalLM if is_lm else AutoModelForSequenceClassification
    model = (
        cls.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    model.config.pad_token_id = pad_id
    # 按长度分桶，最后恢复 sample_index 原始顺序。DPO 的概率只包含回答部分。
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]))
    output = torch.empty(len(order), device="cpu")
    torch.cuda.synchronize()
    started = perf_counter()
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        rows = [torch.tensor(encoded[i][0]) for i in indices]
        ids = pad_sequence(rows, batch_first=True, padding_value=pad_id).to("cuda")
        lengths = torch.tensor([len(row) for row in rows], device="cuda")
        mask = (torch.arange(ids.shape[1], device="cuda") < lengths[:, None]).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        if is_lm:
            prompt_lengths = torch.tensor(
                [encoded[i][1] for i in indices], device="cuda"
            )
            labels = build_response_labels(ids, mask, prompt_lengths)
            values, _ = compute_sequence_logprobs(logits, labels)
        else:
            values = logits[:, 0]
        del logits
        output[indices] = values.float().cpu()
    if not torch.isfinite(output).all():
        raise FloatingPointError("Non-finite ranking score")
    return output.tolist(), perf_counter() - started


def _compare(
    groups: list[dict],
    scores: dict[str, list[float]],
    budgets: list[int],
    verifier_path: Path,
    path: Path,
) -> dict:
    vf = load_verifier_config(verifier_path)
    results = []
    with path.open("x") as out:
        offset = 0
        for group in groups:
            gens = [s["generation"] for s in group["samples"]]
            row_scores = {
                key: vs[offset : offset + len(gens)] for key, vs in scores.items()
            }
            offset += len(gens)
            answers = [
                candidate_answer(g["generated_text"], g["truncated"]) for g in gens
            ]
            rewards = [
                verify_response(
                    g["generated_text"],
                    group["reference_solution"],
                    config=vf,
                    truncated=g["truncated"],
                ).reward
                for g in gens
            ]
            if rewards != [s["verification"]["reward"] for s in group["samples"]]:
                raise ValueError("Candidate verification changed")
            result = evaluate_group(answers, row_scores, rewards, budgets)
            results.append(result)
            print(
                json.dumps(
                    {
                        "id": group["id"],
                        "scores": row_scores,
                        "rewards": rewards,
                        "metrics": result,
                    }
                ),
                file=out,
            )
    return {
        k: {key: mean(row[k][key] for row in results) for key in methods}
        for k, methods in results[0].items()
    }


def rerank(
    config: Path, output_dir: Path, reward_runs: dict[str, Path], *, track: bool = True
) -> Path:
    settings = yaml.safe_load(config.read_text())
    sampling = load_sampling_config(config.parent / settings["sampling_config"])
    base = sampling.base_evaluation
    manifest, rows = load_validation(base.data_manifest)
    initial = read_initial_manifest(base.model_manifest)
    dpo = load_dpo_config(config.parent / settings["dpo_config"])
    project = Path(__file__).resolve().parents[2]
    _, dpo_summary = _load_registry(
        project / "reports/runs" / (settings["dpo_validation_run"] + ".yaml"), project
    )
    models = {
        "DPO": read_checkpoint(Path(dpo_summary["local_path"]), base.model_manifest)
    }
    if (
        models["DPO"]["algorithm"] != "DPO"
        or models["DPO"]["revision"] != dpo_summary["revision"]
        or models["DPO"]["provenance"]["training_parameters"]["beta"] != dpo.beta
    ):
        raise ValueError("DPO reference or beta mismatch")
    for variant, root in reward_runs.items():
        training = json.loads((root / "training.json").read_text())
        model = read_checkpoint(
            root / training["final_checkpoint"],
            base.model_manifest,
            allowed_algorithms=frozenset({f"RM-{variant}"}),
        )
        if (
            model["revision"] != training["checkpoint_sha256"]
            or training["status"] != "completed"
        ):
            raise ValueError("Incomplete reward checkpoint")
        models[variant] = model
    for m in models.values():
        prov = m["provenance"]
        if (
            prov["provisional"]
            or prov["rollout_pool_provenance"]["pool_sha256"]
            != models["DPO"]["provenance"]["rollout_pool_provenance"]["pool_sha256"]
            or prov["train_sha256"] != manifest["splits"]["train"]["sha256"]
            or prov["validation_sha256"] != manifest["splits"]["validation"]["sha256"]
            or prov["prompt_template"] != base.prompt_template
        ):
            raise ValueError("Ranker trained on a different protocol or subset")
    tolerance = load_verifier_config(base.verifier_config).absolute_tolerance
    expected_protocol = _sampling_fingerprints(
        sampling, str(tolerance), count=len(rows), subset=False
    )["protocol_parameters"]
    candidates = {}
    sources = {}
    for name, rid in settings["sampling_runs"].items():
        entry, summary = _load_registry(
            project / "reports/sampling_runs" / (rid + ".yaml"), project
        )
        if (
            summary["mode"] != "validation_sampling"
            or name != entry["algorithm"]
            or summary["validation_sha256"]
            != manifest["splits"]["validation"]["sha256"]
            or summary["initial_revision"] != initial["revision"]
            or summary["fingerprints"]["protocol_parameters"] != expected_protocol
        ):
            raise ValueError("Validation candidate provenance mismatch")
        candidates[name] = _load_groups(
            project / entry["source"]["groups"],
            rows,
            base.prompt_template,
            sampling.num_samples,
        )
        sources[name] = {
            "id": rid,
            "sha256": entry["source"]["groups_sha256"],
            "protocol": summary["fingerprints"]["protocol_parameters"],
            "reused_tokens": summary["generated_tokens_total"],
            "reused_seconds": summary["generation_seconds_total"],
        }
    if not sources:
        raise ValueError("At least one sampling run is required")

    output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="rerank-", dir=output_dir))
    print("Rerank directory", run, flush=True)
    metadata = {
        "stage": "E7",
        "algorithm": "Best-of-N",
        "evaluation_seed": sampling.seed,
        "provisional": False,
        "mode": "validation_reranking",
        "sources": sources,
        "config": settings,
        "budgets": sampling.k_values,
        "dpo_beta": dpo.beta,
        "models": {k: m["revision"] for k, m in models.items()},
        "training_runs": {
            k: m["provenance"].get("forge_training_run_id") for k, m in models.items()
        },
        "initial_revision": initial["revision"],
        "generated_tokens_total": 0,
    }
    tracker = None
    if track:
        tracker = ForgeRun(
            load_forge_config(base.tracking_config),
            stage="E7",
            algorithm="Best-of-N",
            job_type="rerank",
            dataset=f"gsm8k-val{len(rows)}x{sampling.num_samples}",
            run_id=None,
            run_config=metadata,
            output_dir=run / "forge",
        )
        metadata["forge_run_id"] = tracker.run.id
        metadata["forge_url"] = tracker.url
    start = perf_counter()
    summary = {**metadata, "status": "failed", "results": {}, "costs": {}}
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            initial["local_path"], local_files_only=True
        )
        for idx, (name, groups) in enumerate(candidates.items(), 1):
            encoded = _encode(tokenizer, groups)
            raw = {}
            for key, path in {"Initial": initial, **models}.items():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                lm = key in ("Initial", "DPO")
                raw[key], seconds = _score(
                    path["local_path"],
                    encoded,
                    tokenizer.pad_token_id,
                    batch_size=settings["lm_batch_size" if lm else "reward_batch_size"],
                    is_lm=lm,
                )
                cost = {
                    "seconds": seconds,
                    "input_tokens": sum(len(x) for x, _ in encoded),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
                print(name, key, cost, flush=True)
                summary["costs"][name + "/" + key] = cost
                with (run / f"{name}-{key}.json").open("x") as f:
                    json.dump({"scores": raw[key], "cost": cost}, f)
            scores = {
                "dpo": [
                    dpo.beta * (pi - ref)
                    for pi, ref in zip(raw["DPO"], raw["Initial"], strict=True)
                ],
                **{k: raw[k] for k in reward_runs},
            }
            detail = run / f"{name}.jsonl"
            table = _compare(
                groups, scores, sampling.k_values, base.verifier_config, detail
            )
            summary["results"][name] = {
                "table": table,
                "detail_sha256": sha256_file(detail),
            }
            print(name, table, flush=True)
            if tracker:
                tracker.log_metrics(
                    {
                        f"{name}/{key}_at_{k}": value
                        for k, methods in table.items()
                        for key, value in methods.items()
                    },
                    step=idx,
                )
        summary["status"] = "completed"
    finally:
        summary["elapsed_seconds"] = perf_counter() - start
        with (run / "summary.json").open("x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        if tracker:
            tracker.run.summary.update(
                {
                    "provenance/execution_status": summary["status"],
                    "provenance/source_summary_sha256": sha256_file(
                        run / "summary.json"
                    ),
                    "cost/new_generations": 0,
                    "time/elapsed_seconds": summary["elapsed_seconds"],
                }
            )
            tracker.close(exit_code=int(summary["status"] != "completed"))
    return run
