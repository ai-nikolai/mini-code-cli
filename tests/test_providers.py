"""Tests for global model-provider definitions."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

from mini_code_cli import providers


class ProviderRegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "providers.json")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_crud_redaction_default_and_env_key(self):
        os.environ["TEST_PROVIDER_KEY"] = "env-secret-key-123"
        try:
            result = providers.upsert_provider({
                "name": "Test Provider",
                "base_url": "https://api.example.test/",
                "model": "test-model",
                "api_key": "sk-stored-secret-123",
                "set_default": True,
            }, self.path)
            provider = result["provider"]
            self.assertEqual(provider["id"], "test-provider")
            self.assertEqual(provider["base_url"], "https://api.example.test")
            self.assertTrue(provider["has_api_key"])
            self.assertNotIn("api_key", provider)
            self.assertNotIn("sk-stored-secret", json.dumps(result))
            self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)
            resolved = providers.resolve_provider("test-provider", self.path)
            self.assertEqual(resolved["api_key"], "sk-stored-secret-123")
            second = providers.upsert_provider({
                "name": "Env Provider",
                "base_url": "http://localhost:30000",
                "model": "m2",
                "api_key_env": "TEST_PROVIDER_KEY",
            }, self.path)
            self.assertEqual(second["default_provider"],
                             "test-provider")
            providers.set_default_provider("env-provider", self.path)
            env_provider = providers.resolve_provider(None, self.path)
            self.assertEqual(env_provider["id"], "env-provider")
            self.assertEqual(env_provider["api_key"], "env-secret-key-123")
            state = providers.delete_provider("test-provider", self.path)
            self.assertEqual([p["id"] for p in state["providers"]],
                             ["env-provider"])
            self.assertEqual(state["default_provider"], "env-provider")
            with self.assertRaises(providers.ProviderError):
                providers.delete_provider("missing", self.path)
        finally:
            os.environ.pop("TEST_PROVIDER_KEY", None)

    def test_invalid_provider_rejected(self):
        with self.assertRaises(providers.ProviderError):
            providers.upsert_provider({"name": "No URL"}, self.path)
        with self.assertRaises(providers.ProviderError):
            providers.upsert_provider(
                {"name": "Bad", "base_url": "ftp://example.com"}, self.path)

    def test_cli_list_providers_json(self):
        providers.upsert_provider({
            "name": "Listed", "base_url": "https://api.example.test",
            "model": "m", "set_default": True,
        }, self.path)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        completed = subprocess.run(
            [sys.executable, "-m", "mini_code_cli", "--list-providers",
             "--providers-file", self.path],
            capture_output=True, text=True, timeout=30, cwd=root)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["default_provider"], "listed")
        self.assertEqual(payload["providers"][0]["name"], "Listed")


if __name__ == "__main__":
    unittest.main()
