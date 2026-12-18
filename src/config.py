import os

from dotenv import load_dotenv


load_dotenv(override=True)

# DBpedia
DBPEDIA_SPARQL_ENDPOINT=os.getenv("DBPEDIA_SPARQL_ENDPOINT", "http://research.liberai.org:7878/sparql")

# LLM / OpenRouter
LLM_BASE_URL=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_API_KEY=os.getenv("OPENROUTER_API_KEY")

# Models
DEFAULT_MODEL=os.getenv("DEFAULT_MODEL", "qwen/qwen3.5-122b-a10b")
JUDGE_MODEL=os.getenv("JUDGE_MODEL", "anthropic/claude-sonnet-4.6")

# Redis entity linking
NEF_REDIS_HOST=os.getenv("NEF_REDIS_HOST")
NEF_REDIS_PORT=os.getenv("NEF_REDIS_PORT", 6379)
NEF_REDIS_PASSWORD=os.getenv("NEF_REDIS_PASSWORD")
