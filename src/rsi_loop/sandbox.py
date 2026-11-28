"""Run generated Python in a child process with time, memory, and import limits.

This is a local subprocess sandbox, not a virtual machine. A hostile program
that breaks out of the import block is still confined by the process timeout
and resource limits, but this is not a substitute for a container when the
model is untrusted. Network namespaces are requested when the kernel allows
them; the import block covers the usual sockets API either way.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# The child is a fresh interpreter. Limits are applied inside this script so
# the parent does not need preexec_fn (which can deadlock once PyTorch has
# started its threads).
_WRAPPER = r'''
import os
import resource
import sys

_BLOCKED = {
    "socket",
    "subprocess",
    "multiprocessing",
    "ctypes",
    "cffi",
    "shutil",
    "pickle",
    "ssl",
    "urllib",
    "http",
    "ftplib",
    "telnetlib",
    "pty",
    "asyncio",
    "webbrowser",
}


def _limits(memory_mb: int, cpu_s: int) -> None:
    mem = int(memory_mb) * 1024 * 1024
    for key in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
        try:
            resource.setrlimit(key, (mem, mem))
        except (ValueError, OSError):
            pass
    cpu_s = max(1, int(cpu_s))
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except (ValueError, OSError):
        pass
    if hasattr(os, "unshare") and hasattr(os, "CLONE_NEWNET"):
        try:
            os.unshare(os.CLONE_NEWNET)
        except OSError:
            pass


class _Blocker:
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in _BLOCKED:
            raise ImportError("blocked in sandbox: " + fullname)
        return None


def _patch_os() -> None:
    def deny(*_args, **_kwargs):
        raise RuntimeError("blocked in sandbox")

    for name in (
        "system",
        "popen",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "spawnl",
        "spawnle",
        "spawnv",
        "spawnve",
        "fork",
        "forkpty",
    ):
        if hasattr(os, name):
            setattr(os, name, deny)


def main() -> None:
    memory_mb = int(sys.argv[1])
    cpu_s = int(sys.argv[2])
    script = sys.argv[3]
    _limits(memory_mb, cpu_s)
    sys.meta_path.insert(0, _Blocker())
    _patch_os()
    with open(script, "r", encoding="utf-8") as handle:
        source = handle.read()
    compiled = compile(source, script, "exec")
    exec(compiled, {"__name__": "__main__", "__file__": script})


if __name__ == "__main__":
    main()
'''


@dataclass
class SandboxResult:
    ok: bool
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    error: str = ""


def _clip(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def run_python(
    source: str,
    *,
    timeout_s: float = 2.0,
    memory_mb: int = 512,
) -> SandboxResult:
    """Execute source. ok is True only when the process exits 0 in time."""
    # Leave headroom over the wall-clock timeout so the parent, not RLIMIT_CPU,
    # is what stops a tight loop. RLIMIT_CPU still stops a process that ignores
    # the parent's signal.
    cpu_s = max(1, int(timeout_s) + 1)
    with tempfile.TemporaryDirectory(prefix="rsi-sandbox-") as directory:
        work = Path(directory)
        user_path = work / "user_code.py"
        wrapper_path = work / "wrapper.py"
        user_path.write_text(source, encoding="utf-8")
        wrapper_path.write_text(_WRAPPER, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONNOUSERSITE": "1",
            "PYTHONHASHSEED": "0",
            "HOME": str(work),
            "TMPDIR": str(work),
        }
        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-S",
                str(wrapper_path),
                str(memory_mb),
                str(cpu_s),
                str(user_path),
            ],
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            return SandboxResult(
                ok=False,
                returncode=None,
                stdout="",
                stderr="",
                timed_out=True,
                error="timeout",
            )
        return SandboxResult(
            ok=proc.returncode == 0,
            returncode=proc.returncode,
            stdout=_clip(stdout or ""),
            stderr=_clip(stderr or ""),
            timed_out=False,
            error="" if proc.returncode == 0 else "nonzero exit",
        )


def _kill_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
