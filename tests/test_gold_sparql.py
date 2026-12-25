import unittest
from pathlib import Path

import yaml

from src.gold_sparql import repair_bare_aggregate

DB25 = Path(__file__).parent.parent / "benchmark" / "questions_db25.yaml"
AFFECTED_DB25 = {1, 11, 25, 30, 33, 61, 66, 70, 82, 89, 91}


class RepairBareAggregateTests(unittest.TestCase):
    def test_outer_distinct_is_dropped(self):
        self.assertEqual(
            repair_bare_aggregate("SELECT DISTINCT COUNT(?x) WHERE { ?x ?p ?o }"),
            "SELECT (COUNT(?x) AS ?value) WHERE { ?x ?p ?o }")

    def test_inner_distinct_is_kept(self):
        self.assertEqual(
            repair_bare_aggregate("SELECT COUNT(DISTINCT ?x) { ?x ?p ?o }"),
            "SELECT (COUNT(DISTINCT ?x) AS ?value) { ?x ?p ?o }")

    def test_alias_does_not_clash_with_a_query_variable(self):
        self.assertEqual(
            repair_bare_aggregate("SELECT SUM(?value) WHERE { ?x ?p ?value }"),
            "SELECT (SUM(?value) AS ?value_) WHERE { ?x ?p ?value }")

    def test_valid_queries_are_unchanged(self):
        for query in ("SELECT (COUNT(?x) AS ?n) WHERE { ?x ?p ?o }",
                      "SELECT DISTINCT ?x WHERE { ?x ?p ?o } ORDER BY DESC(COUNT(?o))",
                      "ASK { ?x ?p ?o }"):
            self.assertEqual(repair_bare_aggregate(query), query)

    def test_only_the_affected_db25_queries_change(self):
        with open(DB25, encoding="utf-8") as f:
            questions = yaml.safe_load(f)["questions"]
        changed = {q["id"] for q in questions
                   if repair_bare_aggregate(q["query"]["sparql"]) != q["query"]["sparql"]}
        self.assertEqual(changed, AFFECTED_DB25)


if __name__ == "__main__":
    unittest.main()
