"""Framework-neutral execution dispatch for single and batch harnesses."""

from collections.abc import Sequence
from typing import cast

from ..plugin_api.interfaces import BatchHarnessPlugin, HarnessPlugin
from .contracts import RunArtifact, RunRequest


def execute(harness: HarnessPlugin, request: RunRequest) -> RunArtifact:
    """Run one task through a harness plugin."""
    return harness.execute(request)


def execute_batch(
    harness: HarnessPlugin, requests: Sequence[RunRequest]
) -> list[RunArtifact]:
    """Use a native batch method when available, otherwise execute serially."""
    batch_method = getattr(harness, "execute_batch", None)
    if callable(batch_method):
        return cast(BatchHarnessPlugin, harness).execute_batch(requests)
    return [harness.execute(request) for request in requests]
