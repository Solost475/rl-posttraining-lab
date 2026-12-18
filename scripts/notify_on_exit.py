"""在独立 tmux 会话中运行命令或等待已有队列，退出后唤醒指定 Codex 对话。"""

import argparse
import json
import os
import select
import shutil
import subprocess
from pathlib import Path
from uuid import UUID


def wait_for_queue(pid: int, directory: Path) -> int | None:
    # 等外层队列写完退出记录。pidfd 固定进程身份，内核在退出时唤醒等待者。
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        pass  # 注册通知前队列可能刚好结束，仍需读取落盘结果。
    else:
        try:
            select.select([descriptor], [], [])
        finally:
            os.close(descriptor)

    # 非父进程无法取得退出码，队列被强杀时末条记录可能只有启动信息。
    try:
        last = (directory / "events.jsonl").read_text().splitlines()[-1]
        code = json.loads(last)["returncode"]
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return None
    return code if type(code) is int else None


def run_job(command: list[str], directory: Path) -> int:
    with (directory / "0.log").open("x") as log:
        try:
            return subprocess.run(
                command, check=False, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        except OSError as error:
            print(error, file=log)
            return 127


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thread", required=True, type=UUID)
    parser.add_argument("--dir", required=True, type=Path, dest="directory")
    parser.add_argument("--pid", type=int, help="已有队列的外层进程 PID")
    parser.add_argument("command", nargs="*")
    args = parser.parse_args()
    if (args.pid is not None) == bool(args.command):
        parser.error("请选择 --pid 或在 -- 后提供命令")
    if args.pid is not None and args.pid <= 0:
        parser.error("--pid 必须为正整数")
    if not shutil.which("codex"):
        parser.error("需要支持 queue --resume 的 Codex CLI")

    directory = args.directory.resolve()
    if args.command:
        directory.mkdir(parents=True)
    # 每次任务使用独立目录，排他创建避免重复挂接或重复投递。
    with (directory / "notification.log").open("x") as receipt:
        print(f"watcher={os.getpid()} thread={args.thread}", file=receipt, flush=True)
        if args.command:
            code = run_job(args.command, directory)
        else:
            code = wait_for_queue(args.pid, directory)
        status = f"退出码 {code}" if code is not None else "退出码未知，请核查"
        message = (
            f"【后台任务退出通知】{status}。记录目录 {directory}。"
            "请按原任务授权核对结果并简短汇报。"
        )
        print(message, file=receipt, flush=True)
        # 唤醒失败时消息可能已入队，保留 CLI 警告，避免盲目重发。
        result = subprocess.run(
            [
                "codex",
                "queue",
                "--thread",
                str(args.thread),
                "--resume",
                "--message",
                message,
            ],
            check=False,
            stdout=receipt,
            stderr=subprocess.STDOUT,
        )
        print(f"queue_exit={result.returncode}", file=receipt)
        raise SystemExit(result.returncode or (1 if code is None else code))


if __name__ == "__main__":
    main()
