
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _default_seccomp_profile() -> dict[str, Any]:
    allowed_syscalls = [
        "exit",
        "exit_group",
        "getpid",
        "getppid",
        "gettid",
        "clone",
        "clone3",
        "fork",
        "vfork",
        "wait4",
        "waitid",
        "execve",
        "execveat",
        "mmap",
        "munmap",
        "mprotect",
        "mremap",
        "brk",
        "madvise",
        "mlock",
        "munlock",
        "open",
        "openat",
        "close",
        "read",
        "write",
        "pread64",
        "pwrite64",
        "readv",
        "writev",
        "lseek",
        "fstat",
        "newfstatat",
        "stat",
        "fstatfs",
        "statfs",
        "statx",
        "access",
        "faccessat",
        "faccessat2",
        "dup",
        "dup2",
        "dup3",
        "fcntl",
        "ioctl",
        "flock",
        "mkdir",
        "mkdirat",
        "rmdir",
        "unlink",
        "unlinkat",
        "rename",
        "renameat",
        "renameat2",
        "readlink",
        "readlinkat",
        "getcwd",
        "chdir",
        "fchdir",
        "getdents",
        "getdents64",
        "ftruncate",
        "truncate",
        "fallocate",
        "copy_file_range",
        "sendfile",
        "pipe",
        "pipe2",
        "socketpair",
        "socket",
        "connect",
        "bind",
        "listen",
        "accept",
        "accept4",
        "getsockname",
        "getpeername",
        "setsockopt",
        "getsockopt",
        "sendto",
        "recvfrom",
        "sendmsg",
        "recvmsg",
        "shutdown",
        "select",
        "pselect6",
        "rt_sigaction",
        "rt_sigprocmask",
        "rt_sigreturn",
        "sigaltstack",
        "kill",
        "tgkill",
        "clock_gettime",
        "clock_getres",
        "clock_nanosleep",
        "nanosleep",
        "gettimeofday",
        "epoll_create",
        "epoll_create1",
        "epoll_ctl",
        "epoll_wait",
        "epoll_pwait",
        "epoll_pwait2",
        "poll",
        "ppoll",
        "eventfd",
        "eventfd2",
        "getrandom",
        "arch_prctl",
        "prctl",
        "set_tid_address",
        "set_robust_list",
        "get_robust_list",
        "futex",
        "futex_waitv",
        "sched_yield",
        "sched_getaffinity",
        "getuid",
        "getgid",
        "geteuid",
        "getegid",
        "getgroups",
        "setgroups",
        "uname",
        "sysinfo",
        "umask",
        "chown",
        "fchown",
        "fchownat",
        "chmod",
        "fchmod",
        "fchmodat",
        "utimensat",
        "timerfd_create",
        "timerfd_settime",
        "timerfd_gettime",
        "memfd_create",
        "prlimit64",
        "getrlimit",
        "setrlimit",
        "rseq",
    ]

    return {
        "defaultAction": "SCMP_ACT_ERRNO",
        "archMap": [
            {
                "architecture": "SCMP_ARCH_X86_64",
                "subArchitectures": ["SCMP_ARCH_X86", "SCMP_ARCH_X32"],
            },
            {"architecture": "SCMP_ARCH_AARCH64", "subArchitectures": ["SCMP_ARCH_ARM"]},
        ],
        "syscalls": [
            {
                "names": allowed_syscalls,
                "action": "SCMP_ACT_ALLOW",
            }
        ],
    }


def write_seccomp_profile(target_dir: Path | None = None) -> Path:
    if target_dir is None:
        from isaac.config.settings import get_settings

        target_dir = get_settings().isaac_home / "security"

    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / "seccomp.json"
    path.write_text(json.dumps(_default_seccomp_profile(), indent=2), encoding="utf-8")
    logger.info("Seccomp profile written to %s", path)
    return path


@dataclass(frozen=True)
class SecurityPolicy:

    network_mode: str = "none"

    memory_limit: str = "256m"
    cpu_limit: float = 1.0
    pids_limit: int = 64

    user: str = "65534:65534"
    cap_drop: list[str] = field(default_factory=lambda: ["ALL"])
    security_opts: list[str] = field(default_factory=lambda: ["no-new-privileges"])
    read_only_rootfs: bool = True

    seccomp_profile_path: str = ""
    """Path to a seccomp JSON profile.  Empty string means Docker default."""

    tmpfs: dict[str, str] = field(default_factory=lambda: {"/tmp": "rw,noexec,nosuid,size=64m"})

    timeout_seconds: int = 30

    def to_container_kwargs(self) -> dict:
        sec_opts = list(self.security_opts)
        if self.seccomp_profile_path:
            import platform as _platform

            if _platform.system() == "Windows":
                try:
                    import json as _json
                    from pathlib import Path as _Path

                    content = _Path(self.seccomp_profile_path).read_text(encoding="utf-8")
                    sec_opts.append(f"seccomp={_json.dumps(_json.loads(content))}")
                except Exception:
                    logger.debug("Seccomp inline load failed — skipping on Windows.")
            else:
                sec_opts.append(f"seccomp={self.seccomp_profile_path}")

        return {
            "network_mode": self.network_mode,
            "mem_limit": self.memory_limit,
            "nano_cpus": int(self.cpu_limit * 1e9),
            "pids_limit": int(self.pids_limit)
            if str(getattr(self, "pids_limit", "")).isdigit()
            else 64,
            "user": self.user,
            "cap_drop": self.cap_drop,
            "security_opt": sec_opts,
            "read_only": self.read_only_rootfs,
            "tmpfs": self.tmpfs,
        }


def default_policy() -> SecurityPolicy:
    from isaac.config.settings import settings

    cfg = settings.sandbox

    seccomp_path = ""
    try:
        path = write_seccomp_profile()
        seccomp_path = str(path)
    except Exception as exc:
        logger.debug("Seccomp profile generation skipped: %s", exc)

    return SecurityPolicy(
        network_mode="none",
        memory_limit=cfg.memory_limit,
        cpu_limit=cfg.cpu_limit,
        pids_limit=int(cfg.pids_limit) if str(getattr(cfg, "pids_limit", "")).isdigit() else 64,
        timeout_seconds=cfg.timeout_seconds,
        seccomp_profile_path=seccomp_path,
        tmpfs={"/tmp": "rw,size=128m"},
    )


def ui_policy() -> SecurityPolicy:
    from isaac.config.settings import settings

    cfg = settings.ui_sandbox
    return SecurityPolicy(
        network_mode="none" if not cfg.allow_browser_network else "bridge",
        memory_limit=cfg.memory_limit,
        cpu_limit=cfg.cpu_limit,
        pids_limit=int(cfg.pids_limit) if str(getattr(cfg, "pids_limit", "")).isdigit() else 64,
        timeout_seconds=cfg.timeout_seconds,
        read_only_rootfs=False,
        tmpfs={},
    )
