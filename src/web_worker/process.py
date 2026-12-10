"""Start child processes in their own group and kill whole process trees (no psutil)."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import IO, Optional, Union

WINDOWS = os.name == "nt"


def start(command: list[str], *, cwd: Optional[Path] = None, env: Optional[dict] = None,
          stdout: Union[int, IO, None] = subprocess.DEVNULL,
          stderr: Union[int, IO, None] = subprocess.STDOUT) -> subprocess.Popen:
    """Popen in a new process group/session, so Ctrl+C reaches the worker, not the child."""
    kwargs: dict = {}
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(command, cwd=str(cwd) if cwd else None, env=env,
                            stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, **kwargs)


def kill_tree(process: subprocess.Popen, wait_seconds: float = 15.0) -> None:
    """Kill the process and everything it started."""
    if WINDOWS:
        # /T walks the tree by parent PID, so run it even if the parent has just exited.
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if process.poll() is None:
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=wait_seconds)
    except subprocess.TimeoutExpired:
        pass
