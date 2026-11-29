"""Measure argv-only subprocess pipelines and bound their lifetime on Linux."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path

from benchmarks.scripts.runtime.command import CommandSpec


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    process_started_ns: int
    process_finished_ns: int
    producer_finished_ns: int | None = None
    timeout_seconds: int | None = None


def run_logged(
    spec: CommandSpec,
    stdout_path: Path,
    stderr_path: Path,
    *,
    label: str,
    observe_stderr: Callable[[bytes], None] | None = None,
) -> ProcessResult:
    """Wait for every stage and keep the producer's exit time for pipeline diagnostics."""
    if not spec or any(not command for command in spec):
        raise ValueError("Command specification cannot be empty")
    timeout = int(os.environ.get("TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS", "1800"))
    if timeout <= 0:
        raise ValueError("TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS must be a positive integer")
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    processes: list[subprocess.Popen[bytes]] = []
    finished = [0] * len(spec)
    workers: list[threading.Thread] = []
    completed = False

    def wait(index: int, process: subprocess.Popen[bytes]) -> None:
        process.wait()
        finished[index] = time.perf_counter_ns()

    with ExitStack() as stack:
        stdout = stack.enter_context(stdout_path.open("wb"))
        stderr = stack.enter_context(stderr_path.open("wb", buffering=0))

        def copy_progress(fd: int, observe: Callable[[bytes], None]) -> None:
            while chunk := os.read(fd, 4096):
                stderr.write(chunk)
                observe(chunk)

        previous = None
        start = time.perf_counter_ns()
        deadline = start / 1e9 + timeout
        try:
            for i, command in enumerate(spec):
                capture = i == 0 and observe_stderr is not None
                proc = subprocess.Popen(
                    command,
                    stdin=previous,
                    stdout=stdout if i == len(spec) - 1 else subprocess.PIPE,
                    stderr=subprocess.PIPE if capture else stderr,
                    start_new_session=True,
                )
                processes.append(proc)
                if previous is not None:
                    previous.close()
                previous = proc.stdout
                if previous is not None:
                    stack.enter_context(previous)
                if proc.stderr is not None and observe_stderr is not None:
                    stream = stack.enter_context(proc.stderr)

                    workers.append(
                        threading.Thread(
                            target=copy_progress, args=(stream.fileno(), observe_stderr)
                        )
                    )
                workers.append(threading.Thread(target=wait, args=(i, proc)))
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(max(0.0, deadline - time.perf_counter()))
            if not any(worker.is_alive() for worker in workers):
                completed = True
                code = next((p.returncode for p in processes if p.returncode), 0)
                return ProcessResult(code, start, max(finished), finished[0])
            stderr.write(f"Benchmark process timed out after {timeout} seconds\n".encode())
            code = 124
        except OSError as exc:
            stderr.write(f"Failed to start {label}: {exc}\n".encode())
            code = 127
        finally:
            if not completed:
                for process in processes:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                for process in processes:
                    process.wait()
                for worker in workers:
                    if worker.ident is not None:
                        worker.join()
        return ProcessResult(
            code, start, time.perf_counter_ns(), timeout_seconds=timeout if code == 124 else None
        )
