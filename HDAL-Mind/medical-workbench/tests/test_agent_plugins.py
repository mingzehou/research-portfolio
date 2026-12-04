import unittest

from services.agent.plugin_registry import AgentPluginRegistry


class Provider:
    provider_id = "local"
    model_id = "unit-test"


class PluginRegistryTests(unittest.TestCase):
    def test_registry_resolves_only_explicit_provider_plugins(self):
        registry = AgentPluginRegistry()
        registry.register_provider("local", lambda settings: Provider(), version="1.0")
        provider = registry.create_provider({"provider": "local"})
        self.assertEqual(provider.provider_id, "local")
        self.assertEqual(registry.catalog()[0]["id"], "local")

    def test_unknown_or_duplicate_provider_plugin_is_rejected(self):
        registry = AgentPluginRegistry()
        with self.assertRaises(ValueError):
            registry.create_provider({"provider": "untrusted-import-path"})
        registry.register_provider("local", lambda settings: Provider())
        with self.assertRaises(ValueError):
            registry.register_provider("local", lambda settings: Provider())


if __name__ == "__main__":
    unittest.main()
