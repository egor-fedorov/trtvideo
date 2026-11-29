import sys
from pathlib import Path

import pytest

from benchmarks.scripts.runtime.process import run_logged


@pytest.mark.parametrize("pipeline", [False, True])
def test_timeout_kills_descendants_and_preserves_logs(tmp_path, monkeypatch, pipeline):
    monkeypatch.setenv("TRTVIDEO_BENCHMARK_TIMEOUT_SECONDS", "1")
    source = (
        "import subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "print(child.pid,file=sys.stderr,flush=True); time.sleep(60)"
    )
    commands = [[sys.executable, "-c", source]]
    if pipeline:
        commands.append([sys.executable, "-c", "import sys; sys.stdin.read()"])
    result = run_logged(
        commands,
        tmp_path / "stdout",
        tmp_path / "stderr",
        label="test",
        observe_stderr=(lambda _: None) if pipeline else None,
    )
    assert result.returncode == 124 and result.timeout_seconds == 1
    pid, message = (tmp_path / "stderr").read_text().splitlines()
    assert "timed out" in message
    try:
        state = Path(f"/proc/{int(pid)}/stat").read_text().split()[2]
    except FileNotFoundError:
        return
    assert state in {"Z", "X"}
