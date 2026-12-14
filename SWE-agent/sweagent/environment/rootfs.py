"""SWE-ReX deployment for directly started, unpacked OCI root filesystems."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

import pexpect
from pydantic import BaseModel, ConfigDict, Field, model_validator
from swerex.deployment.abstract import AbstractDeployment
from swerex.deployment.hooks.abstract import CombinedDeploymentHook, DeploymentHook
from swerex.exceptions import (
    CommandTimeoutError,
    NonZeroExitCodeError,
    SessionDoesNotExistError,
    SessionExistsError,
)
from swerex.runtime.abstract import (
    Action,
    BashAction,
    BashInterruptAction,
    BashObservation,
    CloseBashSessionResponse,
    CloseResponse,
    CloseSessionRequest,
    CloseSessionResponse,
    Command,
    CommandResponse,
    CreateBashSessionRequest,
    CreateSessionRequest,
    CreateSessionResponse,
    IsAliveResponse,
    Observation,
    ReadFileRequest,
    ReadFileResponse,
    UploadRequest,
    UploadResponse,
    WriteFileRequest,
    WriteFileResponse,
)
from swerex.runtime.config import LocalRuntimeConfig
from swerex.runtime.local import BashSession, LocalRuntime, _strip_control_chars
from swerex.utils.log import get_logger
from typing_extensions import Self


_ENTRYPOINT = Path(__file__).with_name("rootfs_entry.py")
_BASE_ENV = {
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "PAGER": "cat",
    "PIP_PROGRESS_BAR": "off",
    "TERM": "xterm-256color",
}


class RootfsDeploymentConfig(BaseModel):
    """Start an already-unpacked OCI root filesystem directly with chroot."""

    type: Literal["rootfs"] = "rootfs"
    image: str = Field(description="Path to the unpacked OCI root filesystem.")
    startup_timeout: float = 30.0
    remove_images: bool = False
    runtime: Literal["auto", "chroot", "proot"] = "auto"

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_rootfs(self) -> Self:
        path = Path(self.image).expanduser()
        if not path.is_absolute():
            raise ValueError("rootfs image path must be absolute")
        if not path.is_dir():
            raise ValueError(f"rootfs image directory does not exist: {path}")
        if not (path / "bin" / "sh").exists() and not (path / "usr" / "bin" / "env").exists():
            raise ValueError(f"rootfs does not look like an operating system image: {path}")
        return self

    @property
    def rootfs(self) -> Path:
        return Path(self.image).expanduser().resolve()

    def get_deployment(self) -> AbstractDeployment:
        return RootfsDeployment.from_config(self)


class RootfsBashSession(BashSession):
    """A persistent bash REPL whose process tree is confined with chroot."""

    def __init__(
        self,
        request: CreateBashSessionRequest,
        *,
        rootfs: Path,
        logger: logging.Logger | None = None,
        runtime: Literal["auto", "chroot", "proot"] = "auto",
    ) -> None:
        super().__init__(request, logger=logger)
        self.rootfs = rootfs
        self.runtime = runtime

    async def start(self) -> CreateSessionResponse:
        if self.runtime == "proot":
            command = _proot_command(
                self.rootfs,
                cwd="/",
                trailing_command=["/usr/bin/env", "bash"],
            )
        else:
            command = [
                sys.executable,
                str(_ENTRYPOINT),
                str(self.rootfs),
                "--",
                "/usr/bin/env",
                "bash",
            ]
        self._shell = pexpect.spawn(
            command[0],
            command[1:],
            encoding="utf-8",
            codec_errors="backslashreplace",
            echo=False,
            env=dict(_BASE_ENV, PS1=self._ps1, PS2="", PS0=""),
        )
        time.sleep(0.3)
        cmds = []
        if self.request.startup_source:
            cmds.extend(f"source {path}" for path in self.request.startup_source)
            cmds.append("sleep 0.3")
        cmds.extend(self._get_reset_commands())
        self.shell.sendline(" ; ".join(cmds))
        self.shell.expect(self._ps1, timeout=self.request.startup_timeout)
        output = _strip_control_chars(self.shell.before)
        return CreateSessionResponse(output=output)


class RootfsRuntime(LocalRuntime):
    """SWE-ReX local runtime with every action redirected into a chroot."""

    def __init__(
        self,
        *,
        rootfs: Path,
        logger: logging.Logger | None = None,
        runtime: Literal["auto", "chroot", "proot"] = "auto",
    ) -> None:
        LocalRuntime.__init__(self, logger=logger)
        self.rootfs = rootfs.resolve()
        if runtime == "auto":
            runtime = "proot" if shutil.which("proot") and shutil.which("setpriv") else "chroot"
        self.runtime = runtime

    @classmethod
    def from_rootfs(cls, rootfs: Path) -> Self:
        return cls(rootfs=rootfs)

    async def create_session(self, request: CreateSessionRequest) -> CreateSessionResponse:
        if request.session in self.sessions:
            raise SessionExistsError(f"session {request.session} already exists")
        if not isinstance(request, CreateBashSessionRequest):
            raise ValueError(f"unknown session type: {request!r}")
        session = RootfsBashSession(
            request,
            rootfs=self.rootfs,
            logger=self.logger,
            runtime=self.runtime,
        )
        self.sessions[request.session] = session
        return await session.start()

    async def execute(self, command: Command) -> CommandResponse:
        if command.shell:
            if not isinstance(command.command, str):
                raise TypeError("shell commands must be strings")
            trailing = ["/bin/sh", "-c", command.command]
        else:
            raw = command.command if isinstance(command.command, list) else [command.command]
            trailing = [str(value) for value in raw]
        if self.runtime == "proot":
            argv = _proot_command(
                self.rootfs,
                cwd=command.cwd or "/",
                trailing_command=trailing,
            )
        elif command.shell:
            argv = [
                sys.executable,
                str(_ENTRYPOINT),
                str(self.rootfs),
                "--cwd",
                command.cwd or "/",
                "--shell",
                "--",
                command.command,
            ]
        else:
            argv = [
                sys.executable,
                str(_ENTRYPOINT),
                str(self.rootfs),
                "--cwd",
                command.cwd or "/",
                "--",
                *trailing,
            ]
        env = dict(_BASE_ENV)
        if command.env:
            env.update(command.env)
        try:
            result = subprocess.run(
                argv,
                timeout=command.timeout,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if command.merge_output_streams else subprocess.PIPE,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise CommandTimeoutError(
                f"Timeout ({command.timeout}s) exceeded while running command"
            ) from error
        response = CommandResponse(
            stdout=result.stdout.decode(errors="backslashreplace"),
            stderr=(
                result.stderr.decode(errors="backslashreplace")
                if result.stderr is not None
                else ""
            ),
            exit_code=result.returncode,
        )
        if command.check and result.returncode != 0:
            message = (
                f"Command {command.command!r} failed with exit code {result.returncode}. "
                f"Stdout:\n{response.stdout!r}\nStderr:\n{response.stderr!r}"
            )
            if command.error_msg:
                message = f"{command.error_msg}: {message}"
            raise NonZeroExitCodeError(message)
        return response

    def _guest_path(self, path: str) -> Path:
        relative = Path(path.lstrip("/"))
        if any(part == ".." for part in relative.parts):
            raise ValueError(f"guest path may not contain '..': {path}")
        return self.rootfs / relative

    async def read_file(self, request: ReadFileRequest) -> ReadFileResponse:
        content = self._guest_path(request.path).read_text(
            encoding=request.encoding,
            errors=request.errors,
        )
        return ReadFileResponse(content=content)

    async def write_file(self, request: WriteFileRequest) -> WriteFileResponse:
        path = self._guest_path(request.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(request.content)
        return WriteFileResponse()

    async def upload(self, request: UploadRequest) -> UploadResponse:
        target = self._guest_path(request.target_path)
        source = Path(request.source_path)
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, target)
        return UploadResponse()


class RootfsDeployment(AbstractDeployment):
    """An image deployment that starts directly on the host without Docker."""

    def __init__(
        self,
        *,
        logger: logging.Logger | None = None,
        **kwargs: Any,
    ) -> None:
        self._config = RootfsDeploymentConfig(**kwargs)
        self._runtime: RootfsRuntime | None = None
        self.logger = logger or get_logger("rex-deploy")
        self._hooks = CombinedDeploymentHook()

    @classmethod
    def from_config(cls, config: RootfsDeploymentConfig) -> Self:
        return cls(**config.model_dump())

    def add_hook(self, hook: DeploymentHook) -> None:
        self._hooks.add_hook(hook)

    async def is_alive(self, *, timeout: float | None = None) -> IsAliveResponse:
        if self._runtime is None:
            return IsAliveResponse(is_alive=False, message="Runtime is None.")
        return await self._runtime.is_alive(timeout=timeout)

    async def start(self) -> None:
        self._hooks.on_custom_step("Starting unpacked rootfs")
        self._runtime = RootfsRuntime(
            rootfs=self._config.rootfs,
            logger=self.logger,
            runtime=self._config.runtime,
        )

    async def stop(self) -> None:
        if self._runtime is not None:
            await self._runtime.close()
            self._runtime = None

    @property
    def runtime(self) -> RootfsRuntime:
        if self._runtime is None:
            raise RuntimeError("Rootfs runtime is not started")
        return self._runtime


def _proot_command(
    rootfs: Path,
    *,
    cwd: str,
    trailing_command: list[str],
) -> list[str]:
    return [
        "setpriv",
        "--bounding-set=-all",
        "--inh-caps=-all",
        "--ambient-caps=-all",
        "--no-new-privs",
        "proot",
        "-r",
        str(rootfs),
        "-b",
        "/proc",
        "-b",
        "/dev",
        "-w",
        cwd,
        *trailing_command,
    ]
