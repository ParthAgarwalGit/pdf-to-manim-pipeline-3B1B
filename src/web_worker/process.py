"""Start child processes in their own group and kill whole process trees (no psutil).

On Windows each child also goes into its own Job Object with
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE. Only the worker holds the job handle, so
when the worker dies for any reason (even TerminateProcess) Windows closes the
handle and kills the child and everything it started (manim, ffmpeg, Blender).
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import IO, Optional, Union

from .scrub import LOGGER_NAME

log = logging.getLogger(LOGGER_NAME)

WINDOWS = os.name == "nt"

if WINDOWS:
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                                  wintypes.DWORD)
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel32.CloseHandle.restype = wintypes.BOOL

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259

# Popen attribute holding the Job Object handle for the child's life.
_JOB_ATTR = "_studio_kill_on_close_job"


def _kill_on_close_job() -> Optional[int]:
    """A new Job Object that kills its processes when its last handle closes (not inheritable)."""
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _kernel32.SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                             ctypes.byref(limits), ctypes.sizeof(limits)):
        _kernel32.CloseHandle(job)
        return None
    return job


def _assign(job: int, pid: int) -> bool:
    # Popen still holds the child's handle, so this pid can't have been reused yet.
    handle = _kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
    if not handle:
        return False
    try:
        return bool(_kernel32.AssignProcessToJobObject(job, handle))
    finally:
        _kernel32.CloseHandle(handle)


def start(command: list[str], *, cwd: Optional[Path] = None, env: Optional[dict] = None,
          stdout: Union[int, IO, None] = subprocess.DEVNULL,
          stderr: Union[int, IO, None] = subprocess.STDOUT) -> subprocess.Popen:
    """Popen in a new process group/session, so Ctrl+C reaches the worker, not the child.

    On Windows the child is also put in a kill-on-close Job Object; call ``release``
    (or ``kill_tree``) once it has exited.
    """
    kwargs: dict = {}
    job = None
    if WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        job = _kill_on_close_job()
        if job is None:
            log.warning("Could not create a Job Object (error %d); a hard kill of the worker "
                        "would leave this process running", ctypes.get_last_error())
    else:
        kwargs["start_new_session"] = True
    try:
        child = subprocess.Popen(command, cwd=str(cwd) if cwd else None, env=env,
                                 stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, **kwargs)
    except BaseException:
        if job is not None:
            _kernel32.CloseHandle(job)
        raise
    if job is not None:
        if _assign(job, child.pid):
            setattr(child, _JOB_ATTR, job)
        else:
            log.warning("Could not add pid %d to a Job Object (error %d)", child.pid,
                        ctypes.get_last_error())
            _kernel32.CloseHandle(job)
    return child


def release(process: subprocess.Popen) -> None:
    """Close the child's Job Object handle; Windows then kills anything still in the job."""
    job = getattr(process, _JOB_ATTR, None)
    if job is not None:
        setattr(process, _JOB_ATTR, None)
        _kernel32.CloseHandle(job)


def kill_tree(process: subprocess.Popen, wait_seconds: float = 15.0) -> None:
    """Kill the process and everything it started."""
    if WINDOWS:
        # /T walks the tree by parent PID, so run it even if the parent has just exited.
        _taskkill(process.pid)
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
    release(process)


def _taskkill(pid: int) -> None:
    try:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        pass


# -- a pipeline left over from an earlier worker process ----------------------

def alive(pid: int) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if WINDOWS:
        handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def command_line(pid: int) -> Optional[str]:
    """The command line of a running process, or None when it can't be read."""
    if WINDOWS:
        query = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", query],
                                    stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return None
        text = result.stdout.decode("utf-8", "replace").strip()
        return text if result.returncode == 0 and text else None
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except OSError:
        return None
    return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip() or None


def kill_leftover(pid, marker: str, wait_seconds: float = 15.0) -> bool:
    """Kill the tree of ``pid`` if it is alive AND its command line contains ``marker``.

    PIDs get reused, so a process whose command line doesn't name the marker (the
    job id) is never touched. True when a leftover was found and killed.
    """
    if not marker or not alive(pid):
        return False
    line = command_line(pid)
    if line is None or marker not in line:
        return False
    if WINDOWS:
        _taskkill(pid)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)  # the pipeline leads its own session
        except (ProcessLookupError, PermissionError):
            pass
    deadline = time.monotonic() + wait_seconds
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    return True
