import unittest
from unittest import mock

from maca import maca_config as config
from maca.jsonrpc.dispatcher import JsonRpcDispatcher
from maca.models.claude import ClaudeClient
from maca.models.factory import get_model_client
from maca.models.gemini import GeminiClient
from maca.models.local_gemma import LocalGemmaClient
from maca.models.router import ModelRouter


class TestModelRouter(unittest.TestCase):
    def test_default_gemini_models(self):
        self.assertEqual(config.GEMINI_MODEL, "gemini-4-hydrogen")
        self.assertEqual(config.GEMINI_COMPLEX_MODEL, "gemini-4-neon")
        self.assertEqual(config.resolve_gemini_model("SIMPLE"), "gemini-4-hydrogen")
        self.assertEqual(config.resolve_gemini_model("MEDIUM"), "gemini-4-hydrogen")
        self.assertEqual(config.resolve_gemini_model(None), "gemini-4-hydrogen")
        self.assertEqual(config.resolve_gemini_model("COMPLEX"), "gemini-4-neon")
        self.assertEqual(config.resolve_gemini_model("VERY_COMPLEX"), "gemini-4-neon")
        self.assertEqual(config.resolve_gemini_model("very_complex"), "gemini-4-neon")

    def test_override_gemini_selects_hydrogen_for_simple_and_medium(self):
        with mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"):
            for complexity in ("SIMPLE", "MEDIUM"):
                name, client = ModelRouter.select_model(complexity, model_override="gemini")
                self.assertEqual(name, "GEMINI")
                self.assertIsInstance(client, GeminiClient)
                self.assertEqual(client.model, config.GEMINI_MODEL)

    def test_override_gemini_selects_neon_for_complex_and_very_complex(self):
        with mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"):
            for complexity in ("COMPLEX", "VERY_COMPLEX"):
                name, client = ModelRouter.select_model(complexity, model_override="gemini")
                self.assertEqual(name, "GEMINI")
                self.assertIsInstance(client, GeminiClient)
                self.assertEqual(client.model, config.GEMINI_COMPLEX_MODEL)

    def test_override_claude(self):
        with mock.patch.object(config, "get_claude_api_key", return_value="fake_key"):
            name, client = ModelRouter.select_model("SIMPLE", model_override="claude")
            self.assertEqual(name, "CLAUDE")
            self.assertIsInstance(client, ClaudeClient)

    def test_override_gemma(self):
        name, client = ModelRouter.select_model("COMPLEX", model_override="gemma")
        self.assertEqual(name, "GEMMA")
        self.assertIsInstance(client, LocalGemmaClient)

    def test_simple_defaults_to_gemma(self):
        name, client = ModelRouter.select_model("SIMPLE")
        self.assertEqual(name, "GEMMA (LOCAL)")
        self.assertIsInstance(client, LocalGemmaClient)

    def test_medium_picks_gemini_when_online(self):
        with mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"):
            name, client = ModelRouter.select_model(
                "MEDIUM",
                is_gemini_online_fn=lambda: True,
                is_claude_online_fn=lambda: False,
            )
            self.assertEqual(name, "GEMINI (REMOTE)")
            self.assertIsInstance(client, GeminiClient)
            self.assertEqual(client.model, config.GEMINI_MODEL)

    def test_medium_picks_claude_when_gemini_offline(self):
        with mock.patch.object(config, "get_claude_api_key", return_value="fake_key"):
            name, client = ModelRouter.select_model(
                "MEDIUM",
                is_gemini_online_fn=lambda: False,
                is_claude_online_fn=lambda: True,
            )
            self.assertEqual(name, "CLAUDE (REMOTE)")
            self.assertIsInstance(client, ClaudeClient)

    def test_complex_picks_claude_when_online(self):
        with mock.patch.object(config, "get_claude_api_key", return_value="fake_key"):
            name, client = ModelRouter.select_model(
                "COMPLEX",
                is_gemini_online_fn=lambda: True,
                is_claude_online_fn=lambda: True,
            )
            self.assertEqual(name, "CLAUDE (REMOTE)")
            self.assertIsInstance(client, ClaudeClient)

    def test_complex_falls_back_to_gemini(self):
        with mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"):
            for complexity in ("COMPLEX", "VERY_COMPLEX"):
                name, client = ModelRouter.select_model(
                    complexity,
                    is_gemini_online_fn=lambda: True,
                    is_claude_online_fn=lambda: False,
                )
                self.assertEqual(name, "GEMINI (REMOTE)")
                self.assertIsInstance(client, GeminiClient)
                self.assertEqual(client.model, config.GEMINI_COMPLEX_MODEL)

    def test_complex_falls_back_to_gemma_when_both_offline(self):
        name, client = ModelRouter.select_model(
            "COMPLEX",
            is_gemini_online_fn=lambda: False,
            is_claude_online_fn=lambda: False,
        )
        self.assertEqual(name, "GEMMA (LOCAL)")
        self.assertIsInstance(client, LocalGemmaClient)

    def test_factory_and_dispatcher_respect_complexity_for_gemini(self):
        medium_client = get_model_client("GEMINI (REMOTE)", complexity="MEDIUM")
        self.assertIsInstance(medium_client, GeminiClient)
        self.assertEqual(medium_client.model, config.GEMINI_MODEL)

        complex_client = get_model_client("GEMINI (REMOTE)", complexity="COMPLEX")
        self.assertIsInstance(complex_client, GeminiClient)
        self.assertEqual(complex_client.model, config.GEMINI_COMPLEX_MODEL)

        very_complex_client = get_model_client("GEMINI", complexity="VERY_COMPLEX")
        self.assertIsInstance(very_complex_client, GeminiClient)
        self.assertEqual(very_complex_client.model, config.GEMINI_COMPLEX_MODEL)

        _, rpc_medium, *_ = JsonRpcDispatcher._extract_agent_context(
            {"model_name": "GEMINI (REMOTE)", "context": {"complexity": "MEDIUM"}}
        )
        self.assertIsInstance(rpc_medium, GeminiClient)
        self.assertEqual(rpc_medium.model, config.GEMINI_MODEL)

        _, rpc_complex, *_ = JsonRpcDispatcher._extract_agent_context(
            {"model_name": "GEMINI (REMOTE)", "context": {"complexity": "VERY_COMPLEX"}}
        )
        self.assertIsInstance(rpc_complex, GeminiClient)
        self.assertEqual(rpc_complex.model, config.GEMINI_COMPLEX_MODEL)


if __name__ == "__main__":
    unittest.main()
