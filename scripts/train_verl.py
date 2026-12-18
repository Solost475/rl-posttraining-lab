"""E8：在独立环境中执行 verl 官方 GRPO 入口，隔离主库的 CUDA/Transformers 版本。"""

import argparse
import json
import math
import os
import random
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from algos.sft_data import load_training_split
from eval.gsm8k import (
    load_evaluation_config,
    load_validation,
    render_prompt,
    sha256_file,
)
from monitor.forge import ForgeRun, load_forge_config
from rewards.verifier import load_verifier_config
from rollout.hf_backend import read_initial_manifest

ROOT = Path(__file__).resolve().parents[1]


def training_plan(
    config: Path, *, full: bool, max_steps: int | None
) -> tuple[dict, str]:
    """正式运行从原生 GRPO 配置读取预算。预检与短程实验保留各自的评测范围。"""
    settings = yaml.safe_load(config.read_text())
    trainer = settings["trainer"]
    if full:
        main = yaml.safe_load((ROOT / "configs/grpo_gsm8k_seed42.yaml").read_text())
        data = settings["data"]
        rollout = settings["actor_rollout_ref"]["rollout"]
        actor = settings["actor_rollout_ref"]["actor"]
        if (
            data["seed"] != main["training_seed"]
            or rollout["seed"] != main["training_seed"]
            or data["train_batch_size"] != main["prompts_per_step"]
            or rollout["n"] != main["group_size"]
            or data["max_response_length"] != main["max_new_tokens"]
            or actor["ppo_mini_batch_size"] != main["prompts_per_step"]
            or actor["ppo_epochs"] != main["num_iterations"]
        ):
            raise ValueError("E8 sampling or update budget differs from GRPO")
        steps = main["rollout_steps"]
        trainer.update(
            total_training_steps=steps,
            save_freq=main["checkpoint_every_steps"],
            test_freq=steps,
            val_before_train=True,
        )
        return settings, "full"
    if max_steps is not None:
        trainer.update(
            total_training_steps=max_steps,
            save_freq=max_steps,
            test_freq=max_steps,
            val_before_train=False,
        )
        return settings, "smoke"
    return settings, "pilot"


def prepare(run: Path, config: Path, options: dict, scope: str) -> tuple[Path, dict]:
    steps = options["trainer"]["total_training_steps"]
    provisional = scope == "smoke"
    base = load_evaluation_config(ROOT / "configs/eval_gsm8k.yaml")
    initial = read_initial_manifest(base.model_manifest)
    model = Path(initial["local_path"])
    eos = json.loads((model / "generation_config.json").read_text())["eos_token_id"]
    if isinstance(eos, int):
        eos = [eos]
    tolerance = str(load_verifier_config(base.verifier_config).absolute_tolerance)
    manifest, train = load_training_split(base.data_manifest)
    _, val = load_validation(base.data_manifest)
    seed = options["data"]["seed"]
    random.Random(seed).shuffle(train)
    size = steps * options["data"]["train_batch_size"]
    if not 0 < size <= len(train):
        raise ValueError("Training schedule must fit the training split")
    val = val[:8] if provisional else val
    for split, rows in [("train", train[:size]), ("validation", val)]:
        records = []
        for i, r in enumerate(rows):
            records.append(
                {
                    "data_source": "gsm8k",
                    "prompt": [
                        {
                            "role": "user",
                            "content": render_prompt(
                                base.prompt_template, r["question"]
                            ),
                        }
                    ],
                    "reward_model": {"style": "rule", "ground_truth": r["answer"]},
                    "extra_info": {
                        "index": i,
                        "qid": r["id"],
                        "split": split,
                        "tolerance": tolerance,
                        "eos_ids": eos,
                    },
                }
            )
        pq.write_table(pa.Table.from_pylist(records), run / (split + ".parquet"))
    meta = {
        "stage": "E8",
        "scope": scope,
        "algorithm": "GRPO-verl",
        "provisional": provisional,
        "training_seed": seed,
        "evaluation_seed": base.seed,
        "initial_revision": initial["revision"],
        "prompt_template": base.prompt_template,
        "training_questions": size,
        "validation_questions": len(val),
        "steps": steps,
        "train_sha256": manifest["splits"]["train"]["sha256"],
        "validation_sha256": manifest["splits"]["validation"]["sha256"],
        "training_order": [r["id"] for r in train[:size]],
        "validation_order": [r["id"] for r in val],
        "config_sha256": sha256_file(config),
        "verifier_sha256": sha256_file(ROOT / "src/rewards/verifier.py"),
        "manager_sha256": sha256_file(ROOT / "src/rewards/verl_math.py"),
        "settings": options,
    }
    return model, meta


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def log_steps(run: Path, tracker: ForgeRun, logged: int, updates_per_step: int) -> int:
    # 每个 rollout 只输出一次聚合损失，对应的更新次数由 AdamW 回调核对。
    updates = read_rows(run / "optimizer.jsonl")
    for item in read_rows(run / "metrics.jsonl"):
        step = item["step"]
        if step <= logged:
            continue
        count = step * updates_per_step
        if count > len(updates):
            break
        metrics = {
            k: v
            for k, v in item["data"].items()
            if isinstance(v, (int, float)) and math.isfinite(v)
        }
        metrics["train/optimizer_step"] = (
            updates[count - 1]["optimizer_step"] if count else 0
        )
        metrics["train/rollout_step"] = step
        tracker.log_metrics(metrics, step=step)
        logged = step
    return logged


def verify_run(run: Path, meta: dict, updates_per_step: int) -> dict:
    steps = meta["steps"]
    metrics = read_rows(run / "metrics.jsonl")
    updates = read_rows(run / "optimizer.jsonl")
    if [m["step"] for m in metrics if m["step"]] != list(range(1, steps + 1)):
        raise ValueError("Incomplete rollout log")
    if [u["optimizer_step"] for u in updates] != list(
        range(1, steps * updates_per_step + 1)
    ):
        raise ValueError("Unexpected optimizer step count")
    if not any(u["lr"] > 0 for u in updates):
        raise ValueError("Learning rate stayed at zero")
    for item in metrics:
        if item["step"] and not all(
            math.isfinite(item["data"][k])
            for k in ("actor/loss", "actor/grad_norm", "actor/kl_loss")
        ):
            raise ValueError("Non-finite training metrics")
    n = meta["settings"]["actor_rollout_ref"]["rollout"]["n"]
    samples = read_rows(run / "samples.jsonl")
    train = [r for r in samples if r["split"] == "train"]
    val = [r for r in samples if r["split"] == "validation"]
    if Counter(r["id"] for r in train) != Counter(meta["training_order"] * n):
        raise ValueError("Training question count mismatch")
    size = meta["validation_questions"]
    repeats = 1 if meta["provisional"] else 2
    if len(val) != size * repeats:
        raise ValueError("Missing validation round")
    scores = []
    for i in range(repeats):
        batch = val[i * size : (i + 1) * size]
        if Counter(r["id"] for r in batch) != Counter(meta["validation_order"]):
            raise ValueError("Validation membership mismatch")
        scores.append(sum(r["reward"] for r in batch) / size)
    logged_scores = [
        item["data"]["val-core/gsm8k/acc/mean@1"]
        for item in metrics
        if "val-core/gsm8k/acc/mean@1" in item["data"]
    ]
    if len(logged_scores) != repeats or any(
        not math.isclose(a, b, abs_tol=1e-6)
        for a, b in zip(scores, logged_scores, strict=True)
    ):
        raise ValueError("Validation score and sample records disagree")
    ckpt = run / "checkpoints" / f"global_step_{steps}" / "actor/huggingface"
    if not list(ckpt.glob("*.safetensors")):
        raise ValueError("Missing HF checkpoint")
    files = {f.name: sha256_file(f) for f in ckpt.iterdir() if f.is_file()}
    return {
        "optimizer_steps": len(updates),
        "nonzero_lr_steps": sum(u["lr"] > 0 for u in updates),
        "optimizer_sha256": sha256_file(run / "optimizer.jsonl"),
        "checkpoint": str(ckpt.relative_to(run)),
        "files_sha256": files,
        "validation_accuracy": scores,
        "metrics_sha256": sha256_file(run / "metrics.jsonl"),
        "samples_sha256": sha256_file(run / "samples.jsonl"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/verl_grpo_gsm8k_seed42.yaml"
    )
    parser.add_argument("--env", type=Path, default=ROOT / "outputs/env-verl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/e8")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument(
        "--full",
        action="store_true",
        help="Train from Initial on the main GRPO budget and validate all 500 questions before and after.",
    )
    schedule.add_argument(
        "--max-steps", type=int, help="Provisional training with 8 validation questions"
    )
    parser.add_argument("--no-track", action="store_true")
    args = parser.parse_args()
    config = args.config.resolve()
    venv = args.env.resolve()
    target = args.output_dir.resolve()
    target.mkdir(parents=True, exist_ok=True)
    options, scope = training_plan(config, full=args.full, max_steps=args.max_steps)
    run = Path(mkdtemp(dir=target, prefix=f"grpo-{scope}-"))
    print("E8 directory", run, flush=True)
    model, meta = prepare(run, config, options, scope)
    steps = meta["steps"]
    trainer = options["trainer"]
    actor = meta["settings"]["actor_rollout_ref"]["actor"]
    bsz = meta["settings"]["data"]["train_batch_size"]
    group_size = meta["settings"]["actor_rollout_ref"]["rollout"]["n"]
    if bsz % actor["ppo_mini_batch_size"]:
        raise ValueError("Inconsistent PPO mini-batch size")
    updates_per_step = bsz // actor["ppo_mini_batch_size"] * actor["ppo_epochs"]
    cuda = venv / "lib/python3.12/site-packages/nvidia/cu13"
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "CUDA_HOME": str(cuda),
        "PATH": f"{venv}/bin:{cuda}/bin:/usr/lib/wsl/lib:" + os.environ["PATH"],
        "VIRTUAL_ENV": str(venv),
        "VERL_USE_EXTERNAL_MODULES": "rollout.verl_shm",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "RAY_USAGE_STATS_ENABLED": "0",
        # 单机训练只走回环。Ray 2.61 在 Linux 上也用此开关选择回环地址，
        # 直接传 _node_ip_address=127.0.0.1 反而会重新探测默认网卡。
        "RAY_ENABLE_WINDOWS_OR_OSX_CLUSTER": "0",
        "VLLM_HOST_IP": "127.0.0.1",
        "GLOO_SOCKET_IFNAME": "lo",
        "NCCL_SOCKET_IFNAME": "=lo",
        "VLLM_NO_USAGE_STATS": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "HYDRA_FULL_ERROR": "1",
        "VERL_FILE_LOGGER_PATH": str(run / "metrics.jsonl"),
        "E8_SAMPLE_LOG": str(run / "samples.jsonl"),
        "E8_OPTIMIZER_LOG": str(run / "optimizer.jsonl"),
    }
    cmd = [
        str(venv / "bin/python"),
        "-u",
        "-m",
        "verl.trainer.main_ppo",
        "--config-dir",
        str(config.parent),
        "--config-name",
        config.stem,
        f"data.train_files={run}/train.parquet",
        f"data.val_files={run}/validation.parquet",
        f"actor_rollout_ref.model.path={model}",
        f"trainer.default_local_dir={run}/checkpoints",
        f"trainer.total_training_steps={steps}",
        f"trainer.save_freq={trainer['save_freq']}",
        f"trainer.test_freq={trainer['test_freq']}",
        f"trainer.val_before_train={str(trainer['val_before_train']).lower()}",
        f"trainer.validation_data_dir={run}/validation",
        f"trainer.rollout_data_dir={run}/rollouts",
        f"hydra.run.dir={run}/hydra",
    ]
    (run / "preparation.json").write_text(json.dumps(meta, indent=2))
    tracker = None
    if not args.no_track:
        tracker = ForgeRun(
            load_forge_config(ROOT / "configs/forge.yaml"),
            stage="E8",
            algorithm=meta["algorithm"],
            job_type="train",
            dataset=f"gsm8k-online-s{steps}x{bsz}x{group_size}",
            run_id=None,
            run_config=meta,
            output_dir=run / "forge",
        )
        meta["forge_run_id"] = tracker.run.id
    start = perf_counter()
    summary = {**meta, "status": "failed"}
    logged = -1
    try:
        with (
            (run / "verl.log").open("x") as logfile,
            subprocess.Popen(
                cmd, cwd=run, env=env, stdout=logfile, stderr=subprocess.STDOUT
            ) as child,
        ):
            while child.poll() is None:
                try:
                    child.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    if tracker:
                        logged = log_steps(run, tracker, logged, updates_per_step)
            if child.returncode:
                raise RuntimeError(
                    f"verl exited with {child.returncode}, see {run}/verl.log"
                )
        summary.update(verify_run(run, meta, updates_per_step))
        summary["status"] = "completed"
    finally:
        summary["elapsed_seconds"] = perf_counter() - start
        samples = read_rows(run / "samples.jsonl")
        for split in ("train", "validation"):
            batch = [x for x in samples if x["split"] == split]
            summary[split + "_tokens"] = sum(x["tokens"] for x in batch)
            summary[split + "_generations"] = len(batch)
        with (run / "training.json").open("x") as stream:
            json.dump(summary, stream, indent=2)
        if tracker:
            log_steps(run, tracker, logged, updates_per_step)
            tracker.run.summary.update(
                {
                    "provenance/execution_status": summary["status"],
                    "provenance/source_summary_sha256": sha256_file(
                        run / "training.json"
                    ),
                    "time/elapsed_seconds": summary["elapsed_seconds"],
                    "cost/rollout_tokens": summary["train_tokens"],
                    "cost/validation_tokens": summary["validation_tokens"],
                    "train/optimizer_steps_completed": summary.get("optimizer_steps"),
                    "checkpoint/path": summary.get("checkpoint"),
                }
            )
            tracker.close(exit_code=int(summary["status"] != "completed"))


if __name__ == "__main__":
    main()
