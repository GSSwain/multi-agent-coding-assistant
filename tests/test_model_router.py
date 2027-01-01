import unittest
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.models.claude import ClaudeClient
from swainiti.models.factory import get_model_client
from swainiti.models.gemini import GeminiClient
from swainiti.models.local_llm import LocalLLMClient, LocalOllamaClient
from swainiti.models.router import ModelRouter, format_local_model_label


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

    def test_override_local_and_family_aliases(self):
        name, client = ModelRouter.select_model("COMPLEX", model_override="local")
        self.assertEqual(name, format_local_model_label(client.model))
        self.assertTrue(name.startswith("LOCAL"))
        self.assertIsInstance(client, LocalOllamaClient)
        self.assertIsInstance(client, LocalLLMClient)
        self.assertIsInstance(client, LocalOllamaClient)

        # Backwards-compatible gemma alias
        gemma_name, gemma_client = ModelRouter.select_model("COMPLEX", model_override="gemma")
        self.assertTrue(gemma_name.startswith("LOCAL"))
        self.assertIsInstance(gemma_client, LocalOllamaClient)
        self.assertEqual(gemma_client.family, "gemma")

        # Open-model family overrides (qwen, phi) select family-appropriate tags across all complexities
        with mock.patch("swainiti.local_model_selector.detect_total_memory_gb", return_value=32.0):
            for complexity in ("SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX"):
                qwen_name, qwen_client = ModelRouter.select_model(complexity, model_override="qwen")
                self.assertIn("qwen", qwen_client.model.lower())
                self.assertEqual(qwen_client.family, "qwen")
                self.assertEqual(qwen_name, format_local_model_label(qwen_client.model))

            for complexity in ("SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX"):
                phi_name, phi_client = ModelRouter.select_model(complexity, model_override="phi")
                self.assertIn("phi", phi_client.model.lower())
                self.assertEqual(phi_client.family, "phi")
                self.assertEqual(phi_name, format_local_model_label(phi_client.model))

        # Explicit Ollama tag override
        tag_name, tag_client = ModelRouter.select_model("COMPLEX", model_override="qwen3-coder:30b")
        self.assertEqual(tag_name, "LOCAL (qwen3-coder:30b)")
        self.assertEqual(tag_client.model, "qwen3-coder:30b")
        self.assertEqual(tag_client.family, "qwen")

    def test_override_new_five_open_model_families_and_validate_config(self):
        expected_at_32gb = {
            "gpt-oss": "gpt-oss:20b",
            "granite": "granite4:small-h",
            "llama": "llama3.1:8b",
            "deepseek": "deepseek-r1:32b",
            "mistral": "devstral-small-2:24b",
        }
        with mock.patch("swainiti.local_model_selector.detect_total_memory_gb", return_value=32.0):
            for fam, expected_tag in expected_at_32gb.items():
                config.validate_config("COMPLEX", selected_agent=fam.upper())
                for complexity in ("SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX"):
                    name, client = ModelRouter.select_model(complexity, model_override=fam)
                    self.assertIsInstance(client, LocalOllamaClient)
                    self.assertEqual(client.family, fam)
                    self.assertEqual(client.model, expected_tag)
                    self.assertEqual(name, format_local_model_label(expected_tag))

    def test_override_unsupported_family_ram_raises_instead_of_falling_back_to_gemma(self):
        with (
            mock.patch.object(config, "OLLAMA_MODEL", "gemma4:12b-it-q4_K_M"),
            mock.patch("swainiti.local_model_selector.detect_total_memory_gb", return_value=12.0),
            self.assertRaises(RuntimeError) as ctx,
        ):
            ModelRouter.select_model("SIMPLE", model_override="gpt-oss")
        self.assertIn("gpt-oss", str(ctx.exception))
        self.assertIn("16 GB", str(ctx.exception))

    def test_simple_defaults_to_local(self):
        name, client = ModelRouter.select_model("SIMPLE")
        self.assertEqual(name, format_local_model_label(client.model))
        self.assertTrue(name.startswith("LOCAL"))
        self.assertIsInstance(client, LocalOllamaClient)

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

    def test_complex_falls_back_to_local_when_both_offline(self):
        name, client = ModelRouter.select_model(
            "COMPLEX",
            is_gemini_online_fn=lambda: False,
            is_claude_online_fn=lambda: False,
        )
        self.assertEqual(name, format_local_model_label(client.model))
        self.assertTrue(name.startswith("LOCAL"))
        self.assertIsInstance(client, LocalOllamaClient)

    def test_factory_respects_complexity_for_gemini_and_local_tag(self):
        medium_client = get_model_client("GEMINI (REMOTE)", complexity="MEDIUM")
        self.assertIsInstance(medium_client, GeminiClient)
        self.assertEqual(medium_client.model, config.GEMINI_MODEL)

        complex_client = get_model_client("GEMINI (REMOTE)", complexity="COMPLEX")
        self.assertIsInstance(complex_client, GeminiClient)
        self.assertEqual(complex_client.model, config.GEMINI_COMPLEX_MODEL)

        very_complex_client = get_model_client("GEMINI", complexity="VERY_COMPLEX")
        self.assertIsInstance(very_complex_client, GeminiClient)
        self.assertEqual(very_complex_client.model, config.GEMINI_COMPLEX_MODEL)

        local_tagged = get_model_client("LOCAL (qwen3-coder:30b)")
        self.assertIsInstance(local_tagged, LocalOllamaClient)
        self.assertEqual(local_tagged.model, "qwen3-coder:30b")
        self.assertEqual(local_tagged.family, "qwen")


if __name__ == "__main__":
    unittest.main()
