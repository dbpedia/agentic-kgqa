import importlib.util
import sys
import types
import unittest

# src.agent imports the embedding stack (torch, sentence-transformers) at module
# level. _extract_sparql needs neither, so stub them only when they are absent.
if importlib.util.find_spec("torch") is None:
    sys.modules.setdefault("torch", types.ModuleType("torch"))
if importlib.util.find_spec("sentence_transformers") is None:
    stub = types.ModuleType("sentence_transformers")
    stub.SentenceTransformer = object
    stub.util = object
    sys.modules.setdefault("sentence_transformers", stub)

from src.agent import _extract_sparql  # noqa: E402

QUERY = (
    "SELECT DISTINCT ?uri WHERE {\n"
    "  <http://dbpedia.org/resource/Keanu_Reeves> <http://dbpedia.org/ontology/birthPlace> ?uri .\n"
    "}"
)


class ExtractSparqlTests(unittest.TestCase):
    def test_fence_tag_is_not_part_of_the_query(self):
        for tag in ["sparql", "SPARQL", "Sparql", "sql", "SQL", "rq", ""]:
            with self.subTest(tag=tag):
                self.assertEqual(_extract_sparql(f"Here you go:\n```{tag}\n{QUERY}\n```"), QUERY)

    def test_unfenced_query_after_explanation(self):
        self.assertEqual(_extract_sparql(f"The query is:\n{QUERY}"), QUERY)


if __name__ == "__main__":
    unittest.main()
