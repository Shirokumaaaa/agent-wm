"""Future key builder for normalized action/observation chains (pending)."""


def create(config: dict[str, object]) -> object:
    del config
    raise NotImplementedError(
        "action-chain key building is an optional strategy and is not implemented"
    )
