import json
import unittest
from unittest.mock import Mock

from src.evaluate import compare_sparql


class JudgeVerdictTests(unittest.TestCase):
    def compare(self, **overrides):
        verdict = {
            "match": True, "bgp_nodes": True, "bgp_predicates": True,
            "inner_ops": True, "outer_ops": True, "explanation": "same query",
        }
        verdict.update(overrides)
        client = Mock()
        choice = Mock()
        choice.message.content = json.dumps(verdict)
        client.chat.completions.create.return_value.choices = [choice]
        return compare_sparql("ASK {}", "ASK {}", client)

    def test_string_false_does_not_count_as_a_match(self):
        self.assertIs(self.compare(match="false")["match"], False)

    def test_match_requires_all_four_axes(self):
        for value in (False, "false", 1, None):
            with self.subTest(value=value):
                self.assertIs(self.compare(inner_ops=value)["match"], False)

    def test_valid_verdict_keeps_explanation(self):
        self.assertIs(self.compare()["match"], True)
        result = self.compare(match=False, outer_ops=False, explanation="different limit")
        self.assertIs(result["match"], False)
        self.assertEqual(result["explanation"], "different limit")
