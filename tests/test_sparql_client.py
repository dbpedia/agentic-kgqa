import unittest
from io import BytesIO
from unittest.mock import patch

from src import sparql_client


class SparqlResponseTests(unittest.TestCase):
    def execute(self, payload, query="SELECT ?x WHERE { ?x ?p ?o }"):
        with patch("urllib.request.urlopen", return_value=BytesIO(payload)):
            return sparql_client.execute(query)

    def test_error_payload_requires_fallback(self):
        result = self.execute(b'{"error":"service unavailable"}')
        self.assertEqual(result["type"], "error")
        self.assertTrue(sparql_client.needs_fix(result)[0])

    def test_missing_bindings_is_an_error(self):
        result = self.execute(b'{"head":{"vars":["x"]},"results":{}}')
        self.assertEqual(result["type"], "error")

    def test_empty_bindings_are_a_valid_select_response(self):
        result = self.execute(b'{"head":{"vars":["x"]},"results":{"bindings":[]}}')
        self.assertEqual(result["type"], "select")
        self.assertEqual(result["total"], 0)

    def test_false_is_a_valid_ask_response(self):
        result = self.execute(b'{"boolean":false}', "ASK { ?x ?p ?o }")
        self.assertEqual(result, {"type": "ask", "result": False})
        self.assertFalse(sparql_client.needs_fix(result)[0])

    def test_populated_select_still_passes(self):
        result = self.execute(
            b'{"head":{"vars":["x"]},"results":{"bindings":'
            b'[{"x":{"type":"literal","value":"Paris"}}]}}'
        )
        self.assertEqual(result["rows"], [{"x": "Paris"}])
        self.assertFalse(sparql_client.needs_fix(result)[0])
