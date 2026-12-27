import unittest
from unittest.mock import patch

from rdflib import Graph, Literal, URIRef

from src import validator

BAND = "http://dbpedia.org/resource/Example_Band"
PROPERTY = "http://dbpedia.org/property/"


class ProbeLimitTests(unittest.TestCase):
    """The probe LIMIT must count properties, not property values."""

    def setUp(self):
        self.graph = Graph()
        patcher = patch.object(validator, "execute", side_effect=self._execute)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _execute(self, sparql, timeout=None):
        """Answer the query from the in-memory graph instead of the endpoint."""
        rows = [
            {str(name): str(value) for name, value in row.asdict().items()}
            for row in self.graph.query(sparql)
        ]
        return {"type": "select", "vars": ["p", "o"], "rows": rows, "total": len(rows)}

    def _add(self, name, *values):
        for value in values:
            self.graph.add((URIRef(BAND), URIRef(PROPERTY + name), value))

    def _names(self, props):
        return {uri.removeprefix(PROPERTY) for uri, _ in props}

    def test_unfiltered_probe_lists_properties_next_to_a_many_valued_one(self):
        self._add("associatedActs", *(Literal(f"Act {i}") for i in range(40)))
        self._add("origin", Literal("Leeds"))
        self._add("genre", Literal("Rock"))

        props = validator._probe_unfiltered(BAND)

        self.assertEqual(self._names(props), {"associatedActs", "origin", "genre"})
        self.assertEqual(dict(props)[PROPERTY + "origin"], "Leeds")

    def test_keyword_probe_lists_properties_next_to_a_many_valued_one(self):
        self._add("memberNames", *(Literal(f"Member {i}") for i in range(20)))
        self._add("pastMembers", Literal("Someone"))
        self._add("origin", Literal("Leeds"))

        props = validator._probe_keyword(BAND, "member")

        self.assertEqual(self._names(props), {"memberNames", "pastMembers"})

    def test_uri_only_probe_returns_a_uri_example(self):
        leeds = "http://dbpedia.org/resource/Leeds"
        self._add("origin", Literal("Leeds, England"), URIRef(leeds))
        self._add("genre", Literal("Rock"))

        for props in (
            validator._probe_unfiltered(BAND, require_uri_value=True),
            validator._probe_keyword(BAND, "origin", require_uri_value=True),
        ):
            self.assertEqual(props, [(PROPERTY + "origin", leeds)])


if __name__ == "__main__":
    unittest.main()
