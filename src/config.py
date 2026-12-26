import os

from dotenv import load_dotenv


load_dotenv(override=True)

# DBpedia
DBPEDIA_SPARQL_ENDPOINT=os.getenv("DBPEDIA_SPARQL_ENDPOINT", "http://research.liberai.org:7878/sparql")

# LLM (any OpenAI-compatible API; OpenRouter by default)
LLM_BASE_URL=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_API_KEY=os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")

# Models
DEFAULT_MODEL=os.getenv("DEFAULT_MODEL", "qwen/qwen3.5-122b-a10b")
JUDGE_MODEL=os.getenv("JUDGE_MODEL", "anthropic/claude-sonnet-4.6")
