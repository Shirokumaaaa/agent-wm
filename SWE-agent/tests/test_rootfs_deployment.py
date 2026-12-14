from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from swerex.runtime.abstract import BashAction, Command, CreateBashSessionRequest

from sweagent.environment.rootfs import RootfsDeploymentConfig, RootfsRuntime


pytestmark = pytest.mark.skipif(
    os.geteuid() != 0,
    reason="direct rootfs deployment requires CAP_SYS_CHROOT",
)


def test_rootfs_deployment_config_round_trip():
    config = RootfsDeploymentConfig.model_validate(
        {"type": "rootfs", "image": "/", "startup_timeout": 5}
    )
    assert config.rootfs == Path("/")
    assert type(config.get_deployment()).__name__ == "RootfsDeployment"


def test_rootfs_runtime_executes_without_capabilities():
    async def run() -> None:
        runtime = RootfsRuntime(rootfs=Path("/"))
        await runtime.create_session(CreateBashSessionRequest(startup_timeout=5))
        observation = await runtime.run_in_session(
            BashAction(
                command="grep '^CapEff:' /proc/self/status",
                timeout=5,
                check="raise",
            )
        )
        await runtime.close()
        assert "0000000000000000" in observation.output

    asyncio.run(run())


def test_rootfs_runtime_execute():
    async def run() -> None:
        runtime = RootfsRuntime(rootfs=Path("/"))
        response = await runtime.execute(
            Command(command=["sh", "-c", "test 1 = 1"], check=True)
        )
        await runtime.close()
        assert response.exit_code == 0

    asyncio.run(run())
