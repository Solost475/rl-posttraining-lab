import argparse
from pathlib import Path

import torch

from monitor.reporting import build_report, write_report
from rollout.hf_backend import generate_once, load_initial

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate from the fixed local Initial."
    )
    parser.add_argument(
        "--prompt", required=True, help="User prompt for greedy generation."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "initial_model.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "model_runs",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    manifest, tokenizer, model = load_initial(args.manifest.expanduser().resolve())
    report = build_report(manifest, tokenizer, model, mode="generate")
    report.update(generate_once(tokenizer, model, args.prompt, args.max_new_tokens))
    report["status"] = "completed"
    # 这是本进程的 PyTorch 峰值，不是整张 GPU 的总占用。
    report["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
    write_report(report, args.output_dir)


if __name__ == "__main__":
    main()
