import unittest
from unittest.mock import patch

from src import query_executor, validator


class QueryExecutorFallbackTests(unittest.TestCase):
    def test_failed_swap_restores_original_sparql_result_and_clears_fallback(self):
        original_sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  <http://dbpedia.org/resource/Stewart_Bovell> "
            "<http://dbpedia.org/ontology/militaryBranch> ?unit .\n"
            "  ?unit <http://dbpedia.org/ontology/slogan> ?uri .\n"
            "}"
        )
        orig_result = {"type": "select", "vars": ["uri"], "rows": [], "total": 0}
        swap_result = {"type": "select", "vars": ["uri"], "rows": [], "total": 0}

        with patch.object(
            query_executor, "execute", side_effect=[orig_result, swap_result]
        ) as mock_exec:
            out = query_executor.run(original_sparql)

        self.assertEqual(mock_exec.call_count, 2)
        self.assertEqual(out["sparql"], original_sparql)
        self.assertEqual(out["result"], orig_result)
        self.assertEqual(out["attempts"], 2)
        self.assertIsNone(out["fallback"])

    def test_successful_swap_returns_swapped_sparql_and_sets_fallback(self):
        original_sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  ?uri <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "
            "<http://dbpedia.org/ontology/Film> .\n"
            "  ?uri <http://dbpedia.org/ontology/music> "
            "<http://dbpedia.org/resource/Ennio_Morricone> .\n"
            "}"
        )
        expected_swapped = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  ?uri <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "
            "<http://dbpedia.org/ontology/Film> .\n"
            "  ?uri <http://dbpedia.org/property/music> "
            "<http://dbpedia.org/resource/Ennio_Morricone> .\n"
            "}"
        )
        orig_result = {"type": "select", "vars": ["uri"], "rows": [], "total": 0}
        swap_result = {
            "type": "select",
            "vars": ["uri"],
            "rows": [{"uri": "http://dbpedia.org/resource/The_Mission_(1986_film)"}],
            "total": 1,
        }

        with patch.object(
            query_executor, "execute", side_effect=[orig_result, swap_result]
        ):
            out = query_executor.run(original_sparql)

        self.assertEqual(out["sparql"], expected_swapped)
        self.assertEqual(out["result"], swap_result)
        self.assertEqual(out["attempts"], 2)
        self.assertEqual(out["fallback"], "dbo_to_dbp")

    def test_failed_swap_timeout_does_not_mask_empty_result_or_trigger_validator_give_up(self):
        original_sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  <http://dbpedia.org/resource/Starbucks> "
            "<http://dbpedia.org/ontology/numberOfLocations> ?uri .\n"
            "}"
        )
        orig_result = {"type": "select", "vars": ["uri"], "rows": [], "total": 0}
        swap_timeout = {"type": "error", "message": "timed out"}

        with patch.object(
            query_executor, "execute", side_effect=[orig_result, swap_timeout]
        ):
            exec_out = query_executor.run(original_sparql)

        self.assertEqual(exec_out["sparql"], original_sparql)
        self.assertEqual(exec_out["result"], orig_result)
        self.assertEqual(exec_out["attempts"], 2)
        self.assertIsNone(exec_out["fallback"])

        probe_response = {
            "type": "select",
            "vars": ["p", "o"],
            "rows": [
                {
                    "p": "http://dbpedia.org/property/numLocations",
                    "o": "23768",
                }
            ],
            "total": 1,
        }
        state = {
            "sparql": original_sparql,
            "sparql_final": exec_out["sparql"],
            "exec_result": exec_out["result"],
            "concepts": ["locations"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", return_value=probe_response):
            val_out = validator.validate(state)

        self.assertEqual(val_out["validator_action"], "retry_query_builder")
        self.assertIn("http://dbpedia.org/resource/Starbucks", val_out["probe_results"])

    def test_failed_swap_preserves_dbo_first_hop_for_validator_two_hop_chaining(self):
        # Mixed-namespace 2-hop query (DB26 Q37 pattern): first hop exists only
        # under dbo:militaryBranch while the second hop needs live dbp: probing
        # on the resolved intermediate entity (Royal_Australian_Air_Force).
        original_sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  <http://dbpedia.org/resource/Stewart_Bovell> "
            "<http://dbpedia.org/ontology/militaryBranch> ?unit .\n"
            "  ?unit <http://dbpedia.org/ontology/slogan> ?uri .\n"
            "}"
        )
        empty_select = {"type": "select", "vars": ["uri"], "rows": [], "total": 0}

        def fake_execute(sparql, timeout=40):
            if "SELECT DISTINCT ?unit" in sparql:
                if "<http://dbpedia.org/ontology/militaryBranch>" in sparql:
                    return {
                        "type": "select",
                        "vars": ["unit"],
                        "rows": [
                            {"unit": "http://dbpedia.org/resource/Royal_Australian_Air_Force"}
                        ],
                        "total": 1,
                    }
                return {"type": "select", "vars": ["unit"], "rows": [], "total": 0}
            if "<http://dbpedia.org/resource/Royal_Australian_Air_Force> ?p ?o" in sparql:
                return {
                    "type": "select",
                    "vars": ["p", "o"],
                    "rows": [
                        {
                            "p": "http://dbpedia.org/property/motto",
                            "o": "Per Ardua ad Astra",
                        }
                    ],
                    "total": 1,
                }
            return empty_select

        with patch.object(query_executor, "execute", side_effect=fake_execute):
            exec_out = query_executor.run(original_sparql)

        self.assertEqual(exec_out["sparql"], original_sparql)
        self.assertIsNone(exec_out["fallback"])

        state = {
            "sparql": original_sparql,
            "sparql_final": exec_out["sparql"],
            "exec_result": exec_out["result"],
            "concepts": ["motto"],
            "validator_attempts": 0,
            "num_hops": 2,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", side_effect=fake_execute):
            val_out = validator.validate(state)

        self.assertEqual(val_out["validator_action"], "retry_query_builder")
        self.assertIn(
            "http://dbpedia.org/resource/Royal_Australian_Air_Force",
            val_out["probe_results"],
        )
        self.assertIn("http://dbpedia.org/property/motto", val_out["probe_context"])

    def test_no_dbo_properties_skips_swap_and_keeps_attempts_one(self):
        sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  ?uri <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "
            "<http://dbpedia.org/ontology/Film> .\n"
            "  ?uri <http://dbpedia.org/property/music> "
            "<http://dbpedia.org/resource/Ennio_Morricone> .\n"
            "}"
        )
        orig_result = {"type": "select", "vars": ["uri"], "rows": [], "total": 0}

        with patch.object(query_executor, "execute", return_value=orig_result) as mock_exec:
            out = query_executor.run(sparql)

        self.assertEqual(mock_exec.call_count, 1)
        self.assertEqual(out["sparql"], sparql)
        self.assertEqual(out["result"], orig_result)
        self.assertEqual(out["attempts"], 1)
        self.assertIsNone(out["fallback"])

    def test_initial_pass_does_not_swap(self):
        sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  <http://dbpedia.org/resource/Keanu_Reeves> "
            "<http://dbpedia.org/ontology/birthPlace> ?uri .\n"
            "}"
        )
        orig_result = {
            "type": "select",
            "vars": ["uri"],
            "rows": [{"uri": "http://dbpedia.org/resource/Beirut"}],
            "total": 1,
        }

        with patch.object(query_executor, "execute", return_value=orig_result) as mock_exec:
            out = query_executor.run(sparql)

        self.assertEqual(mock_exec.call_count, 1)
        self.assertEqual(out["sparql"], sparql)
        self.assertEqual(out["result"], orig_result)
        self.assertEqual(out["attempts"], 1)
        self.assertIsNone(out["fallback"])
