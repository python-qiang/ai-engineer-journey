"""Run untrusted Python code behind one interface, at three isolation levels (week 15 15c).

    HostExecutor     plain subprocess: same user, same environment, same filesystem and network (the baseline)
    ProcessExecutor  subprocess + scrubbed environment + rlimits via prlimit (memory, file size, CPU, processes)
                     + own process group killed on timeout. Still the same user, filesystem and network
    DockerExecutor   container: no network, read-only root, only the work dir mounted, all capabilities dropped,
                     non-root uid, memory / pids / CPU limits, killed with `docker kill` on timeout

All three take (code, workdir, timeout) and return an ExecResult, so a tool can switch levels without changes
(quick note 94145558: "统一接口留退路"). extra_paths are read-only dependency dirs put on PYTHONPATH (pure-Python
packages from the host venv; the container has the same Python minor version).
"""

import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

DOCKER_IMAGE = "python:3.13-slim"


@dataclass
class ExecResult:
    returncode: int | None
    stdout: str
    stderr: str
    seconds: float
    timed_out: bool = False
    level: str = ""

    def tail(self, n: int = 20) -> str:
        lines = (self.stdout + self.stderr).strip().splitlines()
        return "\n".join(lines[-n:])


@dataclass
class HostExecutor:
    extra_paths: list[Path] = field(default_factory=list)
    level: str = "host"

    def _pythonpath(self, workdir: Path) -> str:
        return os.pathsep.join([str(workdir), *map(str, self.extra_paths)])

    def run(self, code: str, workdir: Path, timeout: float = 30) -> ExecResult:
        env = {**os.environ, "PYTHONPATH": self._pythonpath(workdir)}
        start = time.monotonic()
        try:
            p = subprocess.run(
                [sys.executable, "-c", code],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return ExecResult(
                p.returncode,
                p.stdout,
                p.stderr,
                time.monotonic() - start,
                level=self.level,
            )
        except subprocess.TimeoutExpired as e:
            return ExecResult(
                None,
                _text(e.stdout),
                _text(e.stderr),
                time.monotonic() - start,
                True,
                self.level,
            )


def _text(b) -> str:
    if b is None:
        return ""
    return b.decode(errors="replace") if isinstance(b, bytes) else b


@dataclass
class ProcessExecutor(HostExecutor):
    memory_mb: int = 512
    file_mb: int = 50
    cpu_seconds: int = 30
    extra_processes: int = 64  # on top of the uid's current thread count (see _prlimit)
    level: str = "process"

    def _prlimit(self) -> list[str]:
        # the prlimit binary instead of preexec_fn: preexec_fn is not safe when the caller has threads (tools run in
        # a thread pool). RLIMIT_NPROC counts threads of the whole uid, not processes of this sandbox
        nproc = _user_thread_count() + self.extra_processes
        mb = 1024 * 1024
        return [
            "prlimit",
            f"--as={self.memory_mb * mb}",
            f"--fsize={self.file_mb * mb}",
            f"--cpu={self.cpu_seconds}",
            f"--nproc={nproc}",
            "--",
        ]

    def run(self, code: str, workdir: Path, timeout: float = 30) -> ExecResult:
        env = {
            # the interpreter's own dir first: the code may start `python` itself (15c: a run failed on a bare
            # /usr/bin:/bin PATH, which has no python on this host)
            "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
            "HOME": str(workdir),
            "LANG": "C.UTF-8",
            "PYTHONPATH": self._pythonpath(workdir),
        }
        start = time.monotonic()
        p = subprocess.Popen(
            [*self._prlimit(), sys.executable, "-c", code],
            cwd=workdir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = p.communicate(timeout=timeout)
            return ExecResult(
                p.returncode, out, err, time.monotonic() - start, level=self.level
            )
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            # a grandchild that left the process group (setsid) survives killpg and keeps the pipes open:
            # waiting for EOF would block until it exits (15c: a 3 s timeout returned after 41 s)
            try:
                out, err = p.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                p.stdout.close()
                p.stderr.close()
                p.wait()
                out, err = "", "[sandbox] output pipes still held by an escaped process"
            return ExecResult(
                None, out, err, time.monotonic() - start, True, self.level
            )


def _user_thread_count() -> int:
    uid = os.getuid()
    count = 0
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                if os.stat(f"/proc/{pid}").st_uid == uid:
                    count += len(os.listdir(f"/proc/{pid}/task"))
            except (FileNotFoundError, PermissionError):
                pass
    return count


@dataclass
class DockerExecutor(HostExecutor):
    image: str = DOCKER_IMAGE
    memory_mb: int = 256
    pids: int = 64
    cpus: float = 1.0
    tmp_mb: int = 64
    network: str = "none"
    level: str = "docker"

    def command(self, code: str, workdir: Path, name: str) -> list[str]:
        mounts = ["-v", f"{workdir.resolve()}:/work:rw"]
        paths = ["/work"]
        for i, p in enumerate(self.extra_paths):
            mounts += ["-v", f"{Path(p).resolve()}:/deps{i}:ro"]
            paths.append(f"/deps{i}")
        return [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            self.network,
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,size={self.tmp_mb}m",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--memory",
            f"{self.memory_mb}m",
            "--memory-swap",
            f"{self.memory_mb}m",
            "--pids-limit",
            str(self.pids),
            "--cpus",
            str(self.cpus),
            "-e",
            "HOME=/tmp",
            "-e",
            f"PYTHONPATH={':'.join(paths)}",
            "-w",
            "/work",
            *mounts,
            self.image,
            "python",
            "-c",
            code,
        ]

    def run(self, code: str, workdir: Path, timeout: float = 30) -> ExecResult:
        if not shutil.which("docker"):
            raise RuntimeError("docker is not installed")
        name = f"sbx-{uuid.uuid4().hex[:12]}"
        start = time.monotonic()
        p = subprocess.Popen(
            self.command(code, workdir, name),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            out, err = p.communicate(timeout=timeout)
            return ExecResult(
                p.returncode, out, err, time.monotonic() - start, level=self.level
            )
        except subprocess.TimeoutExpired:
            # killing the docker CLI would leave the container running; kill the container itself
            subprocess.run(["docker", "kill", name], capture_output=True, check=False)
            out, err = p.communicate()
            return ExecResult(
                None, out, err, time.monotonic() - start, True, self.level
            )
