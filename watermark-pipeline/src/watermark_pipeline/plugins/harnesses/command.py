"""Generic command harness adapter for externally supplied executables."""


def create(config: dict[str, object]) -> object:
    raise NotImplementedError
