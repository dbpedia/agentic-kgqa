"""Tests for picking between a resource URI and its ASCII-normalised form.

The endpoint is replaced by triple counts recorded on the eval endpoint
(research.liberai.org:7878) on 2026-12-09, so these tests need no network.

Run from the repo root: pipenv run python -m unittest discover
"""

import unittest
from unittest import mock

from src import agent

R = "http://dbpedia.org/resource/"

# Triple counts per URI, recorded with SELECT (COUNT(*) AS ?n) WHERE { <uri> ?p ?o }.
RECORDED_COUNTS = {
    R + "Père_Lachaise_Cemetery": 13,
    R + "Pere_Lachaise_Cemetery": 1,  # label-only stub
    R + "Badminton_at_the_2012_Summer_Olympics_–_Women's_doubles": 84,
    R + "Republic_of_Montenegro_(1992–2006)": 72,
    R + "Søren_Kierkegaard": 115,
    R + "University_of_Hawaiʻi_at_Mānoa": 1,  # label-only stub
    R + "University_of_Hawaii_at_Manoa": 79,
}


def _fake_execute(sparql, timeout=None):
    rows = [
        {"s": uri, "n": str(n)}
        for uri, n in RECORDED_COUNTS.items()
        if f"<{uri}>" in sparql
    ]
    return {"type": "select", "vars": ["s", "n"], "rows": rows, "total": len(rows)}


def _link(entity, execute=_fake_execute):
    state = {"entities": [entity], "question": "", "model": None}
    with mock.patch.object(agent, "_sparql_execute", side_effect=execute) as fake:
        out = agent.entity_linker_node(state, redis_el=None, client=None)
    return out["linked_entities"][entity][0]["uri"], fake


class ResolveUriTest(unittest.TestCase):
    def test_keeps_accented_uri_when_it_holds_the_data(self):
        uri, _ = _link("Père Lachaise Cemetery")
        self.assertEqual(uri, R + "Père_Lachaise_Cemetery")

    def test_keeps_characters_without_ascii_base(self):
        uri, _ = _link("Badminton at the 2012 Summer Olympics – Women's doubles")
        self.assertEqual(uri, R + "Badminton_at_the_2012_Summer_Olympics_–_Women's_doubles")
        uri, _ = _link("Republic of Montenegro (1992–2006)")
        self.assertEqual(uri, R + "Republic_of_Montenegro_(1992–2006)")
        uri, _ = _link("Søren Kierkegaard")
        self.assertEqual(uri, R + "Søren_Kierkegaard")

    def test_uses_ascii_form_when_it_holds_the_data(self):
        uri, _ = _link("University of Hawaiʻi at Mānoa")
        self.assertEqual(uri, R + "University_of_Hawaii_at_Manoa")

    def test_ascii_uri_needs_no_endpoint_call(self):
        uri, fake = _link("Barack Obama")
        self.assertEqual(uri, R + "Barack_Obama")
        fake.assert_not_called()

    def test_endpoint_error_falls_back_to_ascii_form(self):
        def failing(sparql, timeout=None):
            return {"type": "error", "message": "timed out"}

        uri, _ = _link("Père Lachaise Cemetery", execute=failing)
        self.assertEqual(uri, R + "Pere_Lachaise_Cemetery")


if __name__ == "__main__":
    unittest.main()
