#!/usr/bin/env python3
"""Enter an OCI root filesystem and replace this process with a command.

This helper is intentionally dependency-free so it can run before the chroot.
It drops every Linux capability and enables no-new-privileges before executing
the requested command inside the unpacked image.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys


PR_CAPBSET_DROP = 24
PR_SET_NO_NEW_PRIVS = 38
LINUX_CAPABILITY_VERSION_3 = 0x20080522


class CapabilityHeader(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("pid", ctypes.c_int),
    ]


class CapabilityData(ctypes.Structure):
    _fields_ = [
        ("effective", ctypes.c_uint32),
        ("permitted", ctypes.c_uint32),
        ("inheritable", ctypes.c_uint32),
    ]


def _drop_capabilities(libc: ctypes.CDLL) -> None:
    # Drop CAP_SETPCAP last because every PR_CAPBSET_DROP call requires it.
    for capability in range(63, -1, -1):
        libc.prctl(PR_CAPBSET_DROP, capability, 0, 0, 0)
    header = CapabilityHeader(LINUX_CAPABILITY_VERSION_3, 0)
    data = (CapabilityData * 2)()
    if libc.capset(ctypes.byref(header), ctypes.byref(data)) != 0:
        raise OSError(ctypes.get_errno(), "capset failed")
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")


def main() -> int:
    raw_args = sys.argv[1:]
    if not raw_args:
        raise ValueError("rootfs_entry.py requires a rootfs path")
    rootfs = raw_args.pop(0)
    cwd = "/"
    shell = False
    while raw_args:
        value = raw_args.pop(0)
        if value == "--":
            break
        if value == "--cwd":
            if not raw_args:
                raise ValueError("--cwd requires a path")
            cwd = raw_args.pop(0)
        elif value == "--shell":
            shell = True
        else:
            raise ValueError(f"unknown rootfs_entry.py option: {value}")
    command = raw_args
    if not command:
        raise ValueError("rootfs_entry.py requires a command after --")

    libc_name = ctypes.util.find_library("c")
    if libc_name is None:
        raise RuntimeError("could not locate libc")
    libc = ctypes.CDLL(libc_name, use_errno=True)

    os.chroot(rootfs)
    os.chdir("/")
    _drop_capabilities(libc)
    os.chdir(cwd)
    os.closerange(3, 1024)
    if shell:
        os.execv("/bin/sh", ["/bin/sh", "-c", " ".join(command)])
    executable = command[0]
    if "/" not in executable:
        search_path = os.environ.get(
            "PATH",
            "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        )
        for directory in search_path.split(":"):
            candidate = os.path.join(directory or ".", executable)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                executable = candidate
                break
        else:
            raise OSError(f"command not found in chroot: {command[0]}")
    os.execv(executable, [executable, *command[1:]])
    return 127


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(f"rootfs entry failed: {error}", file=sys.stderr)
        raise SystemExit(126) from error
