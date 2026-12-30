import unittest

from src.agent import _extract_sparql

QUERY = (
    "SELECT DISTINCT ?uri WHERE {\n"
    "  ?uri <http://dbpedia.org/property/title> <http://dbpedia.org/resource/Chancellor_of_Germany> .\n"
    "}"
)
ANALYSIS = '```json\n{\n  "entities": ["Germany"],\n  "answer_type": "list"\n}\n```'


class ExtractSparqlBlockTests(unittest.TestCase):
    def test_query_block_after_a_json_analysis_block(self):
        reply = f"## Step 1: Analysis\n\n{ANALYSIS}\n\n## Step 2: SPARQL\n\n```sparql\n{QUERY}\n```"
        self.assertEqual(_extract_sparql(reply), QUERY)

    def test_untagged_query_block_after_a_json_block(self):
        self.assertEqual(_extract_sparql(f"{ANALYSIS}\n\n```\n{QUERY}\n```"), QUERY)

    def test_single_sparql_block_unchanged(self):
        self.assertEqual(_extract_sparql(f"Here it is:\n```sparql\n{QUERY}\n```"), QUERY)

    def test_prefixed_query_block(self):
        query = "PREFIX dbo: <http://dbpedia.org/ontology/>\nASK WHERE { ?x a dbo:Chancellor }"
        self.assertEqual(_extract_sparql(f"{ANALYSIS}\n```sparql\n{query}\n```"), query)

    def test_query_block_starting_with_a_comment_is_still_first(self):
        query = f"# people who held the office\n{QUERY}"
        reply = f"```sparql\n{query}\n```\nAlternative:\n```sparql\nASK {{ ?x ?p ?o }}\n```"
        self.assertEqual(_extract_sparql(reply), query)

    def test_no_query_block_falls_back_to_the_first_block(self):
        self.assertEqual(_extract_sparql("```\n# just a comment\n```\n```\nnot a query\n```"), "# just a comment")

    def test_unfenced_query_unchanged(self):
        self.assertEqual(_extract_sparql(f"The query is:\n{QUERY}"), QUERY)


if __name__ == "__main__":
    unittest.main()
