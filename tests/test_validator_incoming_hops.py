import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from src import validator


RESOURCE = "http://dbpedia.org/resource/"
PROPERTY = "http://dbpedia.org/property/"


def select_result(*rows):
    return {"type": "select", "rows": list(rows), "total": len(rows)}


class IntermediateHopTests(unittest.TestCase):
    def test_validator_probes_the_intermediate_resource_from_an_incoming_edge(self):
        denali = f"{RESOURCE}Denali"
        peak = f"{RESOURCE}Kahiltna_Peaks"
        incoming_edge = f"?peak <{PROPERTY}parentPeak> <{denali}>"
        sparql = f"""
            SELECT ?peak ?country WHERE {{
              {incoming_edge} .
              ?peak <{PROPERTY}country> ?country .
            }}
        """

        def execute(query, timeout):
            self.assertEqual(timeout, 10)
            if "SELECT DISTINCT ?peak WHERE" in query:
                self.assertIn(f"{incoming_edge} .", query)
                return select_result({"peak": peak})
            if f"<{peak}> ?p ?o ." in query:
                return select_result({"p": f"{PROPERTY}location", "o": "Alaska"})
            if f"?s ?p <{denali}> ." in query:
                return select_result()
            self.assertIn(f"<{denali}> ?p ?o .", query)
            return select_result()

        with patch.object(validator, "execute", side_effect=execute), redirect_stdout(StringIO()):
            result = validator.validate({
                "sparql_final": sparql,
                "exec_result": select_result(),
                "concepts": ["location"],
                "num_hops": 2,
            })

        self.assertEqual(result["validator_action"], "retry_query_builder")
        self.assertIn(peak, result["probe_results"])
        self.assertIn(f"{PROPERTY}location", result["probe_context"])

    def test_outgoing_hop_keeps_its_orientation(self):
        edge = f"<{RESOURCE}University_of_Oxford> <{PROPERTY}country> ?country"
        sparql = f"{edge} . ?country <{PROPERTY}area> ?area ."
        country = f"{RESOURCE}United_Kingdom"

        with patch.object(validator, "execute", return_value=select_result({"country": country})) as execute:
            self.assertEqual(validator._resolve_intermediate_entities(sparql), [country])

        self.assertIn(f"{edge} .", execute.call_args.args[0])

    def test_first_hop_can_end_the_group_without_a_period(self):
        entity = f"{RESOURCE}Denali"
        predicate = f"{PROPERTY}parentPeak"
        for incoming, edge in [
            (True, f"?peak <{predicate}> <{entity}>"),
            (False, f"<{entity}> <{predicate}> ?peak"),
        ]:
            with self.subTest(incoming=incoming):
                query = f"SELECT ?country WHERE {{ ?peak <{PROPERTY}country> ?country . {edge} }}"
                self.assertEqual(
                    validator._find_intermediate_hops(query),
                    [(entity, predicate, "peak", incoming)],
                )

    def test_single_incoming_edge_does_not_trigger_an_intermediate_probe(self):
        sparql = f"SELECT ?peak WHERE {{ ?peak <{PROPERTY}parentPeak> <{RESOURCE}Denali> . }}"
        with patch.object(validator, "execute") as execute:
            self.assertEqual(validator._resolve_intermediate_entities(sparql), [])
        execute.assert_not_called()
