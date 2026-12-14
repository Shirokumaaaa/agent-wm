"""Plugin factory registry. Core code depends on interfaces, not integrations."""

from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Any


PluginFactory = Callable[[Mapping[str, Any]], Any]


class PluginRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, dict[str, PluginFactory]] = {}

    def register(self, category: str, plugin_id: str, factory: PluginFactory) -> None:
        self._factories.setdefault(category, {})[plugin_id] = factory

    def create(
        self, category: str, plugin_id: str, config: Mapping[str, Any]
    ) -> Any:
        factory_ref = config.get("factory")
        if isinstance(factory_ref, str):
            module_name, separator, attribute = factory_ref.partition(":")
            if not separator or not module_name or not attribute:
                raise ValueError(
                    f"{category} plugin {plugin_id} factory must use module:callable"
                )
            factory = getattr(import_module(module_name), attribute)
        else:
            try:
                factory = self._factories[category][plugin_id]
            except KeyError as error:
                raise KeyError(f"Unknown {category} plugin: {plugin_id}") from error
        return factory(config)
