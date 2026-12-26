import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent import _with_default_model

CONFIG_FILE = Path(__file__).parent.parent / "src" / "config.py"


def _load_config(**env):
    """Run config.py with only the given variables set, ignoring any local .env."""
    with patch.dict(os.environ, env, clear=True), patch("dotenv.load_dotenv"):
        return runpy.run_path(str(CONFIG_FILE))


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        config = _load_config()

        self.assertEqual(config["DBPEDIA_SPARQL_ENDPOINT"], "http://research.liberai.org:7878/sparql")
        self.assertEqual(config["LLM_BASE_URL"], "https://openrouter.ai/api/v1")
        self.assertEqual(config["DEFAULT_MODEL"], "qwen/qwen3.5-122b-a10b")
        self.assertEqual(config["JUDGE_MODEL"], "anthropic/claude-sonnet-4.6")
        self.assertIsNone(config["LLM_API_KEY"])

    def test_overrides(self):
        env = {
            "DBPEDIA_SPARQL_ENDPOINT": "http://localhost:8890/sparql",
            "LLM_BASE_URL": "http://localhost:11434/v1",
            "LLM_API_KEY": "llm-key",
            "DEFAULT_MODEL": "llama3",
            "JUDGE_MODEL": "mistral",
        }
        config = _load_config(**env)

        self.assertEqual({name: config[name] for name in env}, env)

    def test_api_key_falls_back_to_openrouter(self):
        self.assertEqual(_load_config(OPENROUTER_API_KEY="or-key")["LLM_API_KEY"], "or-key")
        self.assertEqual(
            _load_config(LLM_API_KEY="", OPENROUTER_API_KEY="or-key")["LLM_API_KEY"], "or-key"
        )

    def test_llm_api_key_takes_precedence(self):
        config = _load_config(LLM_API_KEY="llm-key", OPENROUTER_API_KEY="or-key")

        self.assertEqual(config["LLM_API_KEY"], "llm-key")


class DefaultModelListTests(unittest.TestCase):
    MODELS = [{"id": "vendor/known", "label": "Known"}]

    def test_missing_default_is_added(self):
        self.assertEqual(
            _with_default_model(self.MODELS, "llama3"),
            [{"id": "llama3", "label": "llama3"}, *self.MODELS],
        )

    def test_listed_default_is_not_duplicated(self):
        self.assertEqual(_with_default_model(self.MODELS, "vendor/known"), self.MODELS)


if __name__ == "__main__":
    unittest.main()
