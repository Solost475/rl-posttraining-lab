# Repository Guidelines

This project compares mathematical-reasoning post-training methods on a single GPU. Source directories and commands remain planned until implemented.

## Project Structure & Module Organization

- `src/`: Python modules in `rewards/`, `rollout/`, `algos/`, `eval/`, and `monitor/`.
- `configs/`: experiment YAML with seeds and data versions, e.g. `grpo_gsm8k_seed42.yaml`.
- `data/`: split scripts, manifests, hashes, and deduplication reports.
- `tests/`: verifier, algorithm, evaluation, and numerical-alignment tests.
- `scripts/`: smoke runs, core experiments, and report generation.
- `reports/`: versioned experiment registries (`runs/`, `sampling_runs/`), stage notes, and `notes/learning_notes.md`.

Keep downloaded datasets, checkpoints, generated logs, and plots out of Git.

## Build, Test, and Development Commands

Implement these entry points first. Declare pytest and Ruff as development dependencies in `pyproject.toml`; commit `uv.lock`.

- `uv sync --dev`: install the pinned development environment.
- `uv run pytest`: run the test suite.
- `uv run ruff check .` and `uv run ruff format .`: lint and format Python.
- `bash scripts/run_smoke.sh`: exercise a minimal end-to-end workflow.
- `bash scripts/run_core.sh`: reproduce the core experiments.
- `uv run python scripts/make_report.py`: generate figures from recorded results.

## Coding Style & Naming Conventions

Use four spaces, public-interface type hints, `snake_case` functions/modules, `PascalCase` classes, and `UPPER_SNAKE_CASE` constants. Keep method settings and ablations in YAML. Separate generation, verification, optimization, and evaluation.

Add short explanatory comments for non-obvious constraints and design decisions, including why framework calls are configured a particular way. Name modules after their functional responsibilities. Reuse normal functional modules for smoke checks: use parameters or configurations when only reducing run size, and keep multi-stage GPU diagnostics in reusable, opt-in integration tests instead of adding training branches to inference entry points. Shell entry points should remain thin wrappers.

## Testing Guidelines

Use pytest with `tests/test_<module>.py` files and `test_<behavior>` functions. Cover answer parsing, truncation, all-correct/all-wrong groups, token masks, advantage calculations, and hand-calculated Pass@k examples. Target at least 50 verifier cases, including 20 manually checked cases. Compare DPO and GRPO numerically against a pinned TRL version. Run relevant tests before submitting changes; document GPU-dependent checks and skipped checks.

Mark real local GPU integration tests with `gpu` and require explicit `--run-gpu`; ordinary `uv run pytest` must not load the local GPU model. Keep reusable integration checks, and delete only one-off diagnostic scripts after use.

## Git & GitHub Workflow

Manage the entire project with Git (`main` as the default branch) and synchronize verified milestones to the project's GitHub repository (`origin`).

- **Repository Setup & Remote Safety**: Configure Git identity (`user.name`, `user.email`) and bind the GitHub `origin` remote before the first push. Confirm repository visibility (private vs. public) with the user before uploading to GitHub. Never commit or push credentials, API keys, tokens, SSH keys, or `.env` files, and never force-push (`git push --force`) or rewrite published `main` history without explicit user approval.
- **What to Track vs. Exclude**: Track source code (`src/`), experiment configs (`configs/`), data scripts and manifests (`data/prepare_*.py`, `data/manifests/`), tests (`tests/`), scripts (`scripts/`), versioned `reports/` (`runs/`, `sampling_runs/`, `notes/`), environment lockfiles (`pyproject.toml`, `uv.lock`, `.python-version`), and project documentation (`AGENTS.md`, `PROJECT_PLAN.md`, `PROGRESS.md`, `README.md`). Exclude virtual environments, caches, machine-local manifests (`data/initial_model.json`), raw/processed datasets, model weights and checkpoints (`*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`), and top-level artifact directories (`/outputs/`, `/logs/`, `/runs/`, `/models/`, `/checkpoints/`, `/plots/`). Inspect `git status` and `git diff --cached --stat` before committing to ensure no secrets or oversized files are staged.
- **Commit Rhythm & Conventions**: Commit at each verified milestone or logical unit of work instead of accumulating unrelated changes. Adopt focused, imperative Conventional Commits, e.g. `feat(rewards): parse boxed fractions`, `fix(algos): align DPO ref logprob batching`, `docs(reports): record E1 RSFT validation`. Use short-lived feature or experiment branches (`feat/<topic>`, `exp/<stage>`) for larger refactors or exploratory work when appropriate. PRs should describe the problem, changes, validation, and relevant issues, including configurations, seeds, and costs for experiments, and screenshots for dashboard changes.
- **Pre-Commit & Pre-Push Checks**: Before committing code changes, run `uv run ruff check .`, `uv run ruff format --check .`, `uv run pytest` (offline CPU suite), and `git diff --check`. Update `PROGRESS.md` with each milestone commit, and push verified commits to GitHub (`git push origin <branch>`); ask for confirmation before the initial remote push or any change to public visibility.

## Experiment Integrity & Collaboration

Keep the shared Initial checkpoint and evaluation protocol consistent. Reserve test-set access for explicit final evaluation (`--final`). Record generation costs, including discarded samples; never invent results. Code in this repository (both infrastructure and core post-training algorithms) is AI-implemented in readable, white-box PyTorch with concise Chinese comments rather than handwritten by the user; do not assume or claim the user handwrote the codebase, and keep implementations transparent for line-by-line code walkthroughs while the user directs experimental design, budget alignment, manual verification, and conclusions. Never commit credentials.

## Long-running jobs in Codex

For authorized long training, sampling, or evaluation jobs on this WSL host, use a detached tmux session and send one exit notification to the initiating conversation. Choose a unique session name and fresh output directory. Expand the thread ID in the initiating shell because an existing tmux server can retain an older thread ID.

```bash
tmux new-session -d -s "$session_name" -e "PATH=$PATH" -e "CODEX_THREAD_ID=$CODEX_THREAD_ID" \
    python3 scripts/notify_on_exit.py --thread "$CODEX_THREAD_ID" --dir "$job_dir" -- "${command[@]}"
```

For an existing queue that writes a final `returncode` to `events.jsonl`, use its directory and replace `-- "${command[@]}"` with `--pid "$queue_pid"` for the outer queue process. Verify startup and `notification.log` once, then end the turn. Leave logs on disk and skip periodic chat polling. On notification, check the recorded results against the original acceptance criteria and report briefly. Check progress on demand when the user asks.

## Experiment Tracking

Use the configured private Forge project as the shared viewing destination for implemented training/evaluation jobs, while retaining immutable local JSON/JSONL as the source of truth. Keep credentials in SDK login storage or environment variables, never source files, YAML, notes, Git, or uploaded configuration. Verify project privacy before uploading.

Run names should expose stage, algorithm, job type, dataset/scope, and the relevant training/evaluation seed; keep unique IDs separate from human-readable names. Record stage observations, limitations, hypotheses to test, and owner-reviewed conclusions separately. Initial has no prior improvement: report N/A, not zero. Compare results only when question membership and the recorded evaluation protocol match.

Import completed historical measurements instead of rerunning models solely for logging, and label imports explicitly; reconstructed evaluation progress is not a training curve. Future training entry points should reuse the Forge tracker and log actual optimizer steps, losses, tokens, time, and checkpoints rather than inventing unavailable metrics.

## Progress Tracking & High-Priority Learning Notes

Read `PROJECT_PLAN.md` and `PROGRESS.md` before work and after compaction. After each part, update progress **before** guiding the next step. Record changes, files, checks, status, blockers, next action, and acceptance criteria. Preserve milestones; distinguish planned, executed, and verified work. Guide one part at a time.

Treat `reports/notes/learning_notes.md` as a **top-priority (P0) milestone deliverable** alongside `PROGRESS.md`: after every verified experiment or algorithm milestone, immediately update the top-level multi-method comparison scoreboard, visual Mermaid charts (overall accuracy, difficulty stratification, training dynamics), full cost & VRAM ledger, code-reading/engineering pitfalls, STAR narrative, and interview Q&A before reporting completion or pushing to GitHub.
