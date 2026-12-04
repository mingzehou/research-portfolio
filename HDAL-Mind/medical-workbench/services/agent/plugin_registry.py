from __future__ import annotations

from typing import Any, Callable

from .runtime import ToolRegistry


ProviderFactory = Callable[[dict[str, Any]], Any]
ToolPluginFactory = Callable[[dict[str, Callable[..., Any]]], ToolRegistry]


class AgentPluginRegistry:
    """Explicit extension points for model adapters and tool packs.

    Plugins are registered by trusted application code at startup. The registry never imports
    a Python path supplied by a model, API request, or workspace configuration.
    """

    def __init__(self):
        self._providers: dict[str, dict[str, Any]] = {}
        self._tool_plugins: dict[str, dict[str, Any]] = {}

    def register_provider(self, plugin_id: str, factory: ProviderFactory, *, version: str = "0.1.0", description: str = "") -> None:
        self._register(self._providers, plugin_id, factory, version, description)

    def register_tool_plugin(self, plugin_id: str, factory: ToolPluginFactory, *, version: str = "0.1.0", description: str = "") -> None:
        self._register(self._tool_plugins, plugin_id, factory, version, description)

    @staticmethod
    def _register(registry: dict, plugin_id: str, factory: Callable, version: str, description: str) -> None:
        if not plugin_id or len(plugin_id) > 80 or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-_." for char in plugin_id):
            raise ValueError("plugin ID must be lowercase and URL-safe")
        if plugin_id in registry:
            raise ValueError(f"plugin already registered: {plugin_id}")
        if not callable(factory):
            raise TypeError("plugin factory must be callable")
        registry[plugin_id] = {"factory": factory, "version": str(version)[:40], "description": str(description)[:240]}

    def create_provider(self, settings: dict[str, Any]):
        plugin_id = str(settings.get("provider", ""))
        item = self._providers.get(plugin_id)
        if not item:
            raise ValueError(f"provider plugin is not allowlisted: {plugin_id or 'empty'}")
        return item["factory"](settings)

    def create_tool_registry(self, services: dict[str, Callable[..., Any]], plugin_ids: list[str] | None = None) -> ToolRegistry:
        registry = ToolRegistry()
        selected = plugin_ids if plugin_ids is not None else sorted(self._tool_plugins)
        for plugin_id in selected:
            item = self._tool_plugins.get(plugin_id)
            if not item:
                raise ValueError(f"tool plugin is not allowlisted: {plugin_id}")
            plugin_registry = item["factory"](services)
            if not isinstance(plugin_registry, ToolRegistry):
                raise TypeError(f"tool plugin {plugin_id} did not return ToolRegistry")
            for name in plugin_registry.names():
                registry.register(plugin_registry.get(name))
        return registry

    def catalog(self) -> list[dict[str, str]]:
        rows = []
        for kind, values in (("provider", self._providers), ("tool-pack", self._tool_plugins)):
            for plugin_id, item in values.items():
                rows.append({"id": plugin_id, "kind": kind, "version": item["version"], "description": item["description"]})
        return sorted(rows, key=lambda item: (item["kind"], item["id"]))
