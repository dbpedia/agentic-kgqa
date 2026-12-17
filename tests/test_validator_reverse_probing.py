import unittest
from unittest.mock import patch

from src import validator


class ReverseProbingTests(unittest.TestCase):
    def test_extract_object_and_subject_entities_positions(self):
        sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  <http://dbpedia.org/resource/SubjectOnly> <http://dbpedia.org/ontology/p1> ?x .\n"
            "  ?x <http://dbpedia.org/ontology/p2> <http://dbpedia.org/resource/ObjectOnly> ;\n"
            "     <http://dbpedia.org/ontology/p3> <http://dbpedia.org/resource/SemiObject> .\n"
            "  <http://dbpedia.org/resource/BothRoles> <http://dbpedia.org/ontology/p4> ?y .\n"
            "  ?z <http://dbpedia.org/ontology/p5> <http://dbpedia.org/resource/BothRoles> .\n"
            "  FILTER(?x != <http://dbpedia.org/resource/FilterOnly>)\n"
            "}"
        )
        objs = validator._extract_object_entities(sparql)
        subjs = validator._extract_subject_entities(sparql)

        self.assertEqual(
            objs,
            {
                "http://dbpedia.org/resource/ObjectOnly",
                "http://dbpedia.org/resource/SemiObject",
                "http://dbpedia.org/resource/BothRoles",
            },
        )
        self.assertEqual(
            subjs,
            {
                "http://dbpedia.org/resource/SubjectOnly",
                "http://dbpedia.org/resource/BothRoles",
            },
        )
        self.assertNotIn("http://dbpedia.org/resource/FilterOnly", objs)
        self.assertNotIn("http://dbpedia.org/resource/FilterOnly", subjs)

    def test_object_position_entity_probes_incoming_and_formats_direction(self):
        # DB26 Q18 pattern: Denali is in object position (?peak <pred> <Denali>)
        sparql = (
            "SELECT DISTINCT ?peak ?country WHERE {\n"
            "  ?peak <http://dbpedia.org/property/parentMountainPeak> "
            "<http://dbpedia.org/resource/Denali> .\n"
            "  ?peak <http://dbpedia.org/property/country> ?country .\n"
            "}"
        )
        queries_run = []

        def fake_execute(query, timeout=10):
            queries_run.append(query)
            if "?s ?p <http://dbpedia.org/resource/Denali>" in query:
                return {
                    "type": "select",
                    "vars": ["p", "o"],
                    "rows": [
                        {
                            "p": "http://dbpedia.org/property/parentPeak",
                            "o": "http://dbpedia.org/resource/Kahiltna_Dome",
                        }
                    ],
                    "total": 1,
                }
            return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}

        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["peak", "country"], "rows": [], "total": 0},
            "concepts": ["parent peak"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", side_effect=fake_execute):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertEqual(len(queries_run), 1)
        self.assertIn("?s ?p <http://dbpedia.org/resource/Denali>", queries_run[0])
        self.assertIn("GROUP BY ?p", queries_run[0])
        self.assertIn("INCOMING (?s <predicate> <http://dbpedia.org/resource/Denali>)", out["probe_context"])
        self.assertIn(
            "?s <http://dbpedia.org/property/parentPeak> <http://dbpedia.org/resource/Denali>",
            out["probe_context"],
        )
        self.assertEqual(
            out["probe_results"]["http://dbpedia.org/resource/Denali"]["parent peak (incoming)"],
            [
                (
                    "http://dbpedia.org/property/parentPeak",
                    "http://dbpedia.org/resource/Kahiltna_Dome",
                )
            ],
        )

    def test_object_position_unfiltered_reverse_fallback_is_cached_and_deduplicated(self):
        sparql = (
            "SELECT DISTINCT ?peak ?country WHERE {\n"
            "  ?peak <http://dbpedia.org/property/parentMountainPeak> "
            "<http://dbpedia.org/resource/Denali> .\n"
            "}"
        )
        unfiltered_calls = 0

        def fake_execute(query, timeout=10):
            nonlocal unfiltered_calls
            if "?s ?p <http://dbpedia.org/resource/Denali>" in query:
                if "CONTAINS(" in query:
                    return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}
                unfiltered_calls += 1
                return {
                    "type": "select",
                    "vars": ["p", "o"],
                    "rows": [
                        {
                            "p": "http://dbpedia.org/property/parentPeak",
                            "o": "http://dbpedia.org/resource/Kahiltna_Dome",
                        }
                    ],
                    "total": 1,
                }
            return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}

        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["peak", "country"], "rows": [], "total": 0},
            "concepts": ["children", "elevation"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", side_effect=fake_execute):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertEqual(unfiltered_calls, 1)
        self.assertIn('Concept "children":', out["probe_context"])
        self.assertNotIn('Concept "elevation":', out["probe_context"])

    def test_subject_position_reversed_direction_recovers_via_reverse_keyword_probe(self):
        # DB26 Q48 Qwen pattern: entity placed in subject position by mistake,
        # outgoing keyword probe misses, reverse keyword probe finds dbp:playedFor.
        sparql = (
            "SELECT (COUNT(DISTINCT ?team) AS ?count) WHERE {\n"
            "  <http://dbpedia.org/resource/HC_Slovan_Bratislava> "
            "<http://dbpedia.org/property/currentMember> ?member .\n"
            "  ?member <http://dbpedia.org/property/team> ?team .\n"
            "  FILTER(?team != <http://dbpedia.org/resource/HC_Slovan_Bratislava>)\n"
            "}"
        )
        queries_run = []

        def fake_execute(query, timeout=10):
            queries_run.append(query)
            if "<http://dbpedia.org/resource/HC_Slovan_Bratislava> ?p ?o" in query:
                if "CONTAINS(" in query:
                    return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}
                return {
                    "type": "select",
                    "vars": ["p", "o"],
                    "rows": [{"p": "http://dbpedia.org/property/arena", "o": "Ondrej Nepela Arena"}],
                    "total": 1,
                }
            if "?s ?p <http://dbpedia.org/resource/HC_Slovan_Bratislava>" in query:
                if "CONTAINS(" in query:
                    return {
                        "type": "select",
                        "vars": ["p", "o"],
                        "rows": [
                            {
                                "p": "http://dbpedia.org/property/playedFor",
                                "o": "http://dbpedia.org/resource/Jan_Horáček",
                            }
                        ],
                        "total": 1,
                    }
            return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}

        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["count"], "rows": [{"count": "0"}], "total": 1},
            "concepts": ["played team"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", side_effect=fake_execute):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertIn(
            "?s <http://dbpedia.org/property/playedFor> <http://dbpedia.org/resource/HC_Slovan_Bratislava>",
            out["probe_context"],
        )
        # Outgoing already returned properties, so unfiltered reverse must NOT run.
        unfiltered_rev = [
            q for q in queries_run
            if "?s ?p <http://dbpedia.org/resource/HC_Slovan_Bratislava>" in q and "CONTAINS(" not in q
        ]
        self.assertEqual(unfiltered_rev, [])

    def test_subject_position_matching_outgoing_keyword_skips_reverse_probe(self):
        sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  <http://dbpedia.org/resource/Starbucks> "
            "<http://dbpedia.org/ontology/numberOfLocations> ?uri .\n"
            "}"
        )
        queries_run = []

        def fake_execute(query, timeout=10):
            queries_run.append(query)
            return {
                "type": "select",
                "vars": ["p", "o"],
                "rows": [{"p": "http://dbpedia.org/property/numLocations", "o": "23768"}],
                "total": 1,
            }

        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0},
            "concepts": ["locations"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", side_effect=fake_execute):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertEqual(len(queries_run), 1)
        self.assertNotIn("INCOMING", out["probe_context"])

    def test_object_only_entity_falls_back_to_outgoing_when_incoming_is_empty(self):
        sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  ?uri <http://dbpedia.org/property/numberOfLocations> "
            "<http://dbpedia.org/resource/Starbucks> .\n"
            "}"
        )

        def fake_execute(query, timeout=10):
            if "<http://dbpedia.org/resource/Starbucks> ?p ?o" in query:
                return {
                    "type": "select",
                    "vars": ["p", "o"],
                    "rows": [{"p": "http://dbpedia.org/property/numLocations", "o": "23768"}],
                    "total": 1,
                }
            return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}

        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0},
            "concepts": ["locations"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", side_effect=fake_execute):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertIn("http://dbpedia.org/property/numLocations", out["probe_context"])
        self.assertNotIn("INCOMING", out["probe_context"])

    def test_dead_uri_still_triggers_rule_4_5_when_both_directions_empty(self):
        sparql = (
            "SELECT DISTINCT ?uri WHERE {\n"
            "  ?uri <http://dbpedia.org/property/series> "
            "<http://dbpedia.org/resource/Oddworld_(series)> .\n"
            "}"
        )
        empty = {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}
        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0},
            "concepts": ["publisher"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {
                "Oddworld": [
                    {
                        "uri": "http://dbpedia.org/resource/Oddworld_(series)",
                        "score": 1.0,
                        "source": "heuristic",
                    }
                ]
            },
        }
        with patch.object(validator, "execute", return_value=empty):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertIn("dead URI", out["validator_reason"])
        self.assertEqual(
            out["linked_entities"]["Oddworld"][0]["uri"],
            "http://dbpedia.org/resource/Oddworld",
        )

    def test_feature_flag_false_disables_reverse_probing(self):
        sparql = (
            "SELECT DISTINCT ?peak WHERE {\n"
            "  ?peak <http://dbpedia.org/property/parentMountainPeak> "
            "<http://dbpedia.org/resource/Denali> .\n"
            "}"
        )
        queries_run = []

        def fake_execute(query, timeout=10):
            queries_run.append(query)
            return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}

        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["peak"], "rows": [], "total": 0},
            "concepts": ["parent peak"],
            "validator_attempts": 0,
            "num_hops": 1,
            "linked_entities": {},
        }
        with patch.object(validator, "ENABLE_REVERSE_PROBING", False), \
             patch.object(validator, "execute", side_effect=fake_execute):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "give_up")
        self.assertTrue(all("?s ?p" not in q for q in queries_run))

    def test_keyword_extraction_sanitizes_punctuation_and_quotes(self):
        self.assertEqual(
            validator._extract_keywords('author\'s "release" date, in 1990'),
            ["author", "release", "date", "1990"],
        )

    def test_intermediate_entity_with_empty_outgoing_falls_back_to_reverse_probe(self):
        sparql = (
            "SELECT DISTINCT ?ans WHERE {\n"
            "  <http://dbpedia.org/resource/EntityA> <http://dbpedia.org/ontology/link> ?mid .\n"
            "  ?mid <http://dbpedia.org/ontology/target> ?ans .\n"
            "}"
        )

        def fake_execute(query, timeout=10):
            if "SELECT DISTINCT ?mid" in query:
                return {
                    "type": "select",
                    "vars": ["mid"],
                    "rows": [{"mid": "http://dbpedia.org/resource/EntityMid"}],
                    "total": 1,
                }
            if "<http://dbpedia.org/resource/EntityA> ?p ?o" in query:
                return {
                    "type": "select",
                    "vars": ["p", "o"],
                    "rows": [{"p": "http://dbpedia.org/property/link", "o": "http://dbpedia.org/resource/EntityMid"}],
                    "total": 1,
                }
            if "?s ?p <http://dbpedia.org/resource/EntityMid>" in query:
                return {
                    "type": "select",
                    "vars": ["p", "o"],
                    "rows": [{"p": "http://dbpedia.org/property/targetOf", "o": "http://dbpedia.org/resource/AnswerNode"}],
                    "total": 1,
                }
            return {"type": "select", "vars": ["p", "o"], "rows": [], "total": 0}

        state = {
            "sparql_final": sparql,
            "exec_result": {"type": "select", "vars": ["ans"], "rows": [], "total": 0},
            "concepts": ["target"],
            "validator_attempts": 0,
            "num_hops": 2,
            "linked_entities": {},
        }
        with patch.object(validator, "execute", side_effect=fake_execute):
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertIn(
            "?s <http://dbpedia.org/property/targetOf> <http://dbpedia.org/resource/EntityMid>",
            out["probe_context"],
        )
