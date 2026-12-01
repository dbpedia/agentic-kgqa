import unittest

from src.evaluate import _prf, _result_set_match


class UnboundResultTests(unittest.TestCase):
    def test_unbound_gold_row_does_not_match_a_bound_value(self):
        generated = {"type": "select", "vars": ["result"], "rows": [{"result": "Paris"}]}
        gold = {"type": "select", "vars": ["result"], "rows": [{}]}

        self.assertFalse(_result_set_match(generated, gold))
        self.assertEqual(_prf(generated, gold), (0.0, 0.0, 0.0))

    def test_unbound_gold_row_preserves_partial_result_set_scores(self):
        generated = {
            "type": "select",
            "vars": ["result"],
            "rows": [{"result": "Paris"}, {"result": "Rome"}],
        }
        gold = {"type": "select", "vars": ["result"], "rows": [{"result": "Paris"}, {}]}

        self.assertFalse(_result_set_match(generated, gold))
        self.assertEqual(_prf(generated, gold), (0.5, 0.5, 0.5))

    def test_matching_unbound_rows_still_score_as_equal(self):
        result = {"type": "select", "vars": ["result"], "rows": [{}]}

        self.assertTrue(_result_set_match(result, result))
        self.assertEqual(_prf(result, result), (1.0, 1.0, 1.0))

    def test_bound_gold_row_still_allows_extra_generated_columns(self):
        generated = {
            "type": "select",
            "vars": ["result", "country"],
            "rows": [{"result": "Paris", "country": "France"}],
        }
        gold = {"type": "select", "vars": ["result"], "rows": [{"result": "Paris"}]}

        self.assertTrue(_result_set_match(generated, gold))
        self.assertEqual(_prf(generated, gold), (1.0, 1.0, 1.0))
