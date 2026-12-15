import unittest

from src.evaluate import _prf, _result_set_match


def _select(variables, rows):
    return {"type": "select", "vars": variables, "rows": [dict(zip(variables, row)) for row in rows]}


class ColumnSupersetTests(unittest.TestCase):
    def test_wrong_row_in_answer_column_is_not_a_match(self):
        # Every gold value appears somewhere, but the second generated row is wrong.
        generated = _select(["uri", "other"], [("A", "B"), ("WRONG", "WRONG2")])
        gold = _select(["uri"], [("A",), ("B",)])

        self.assertFalse(_result_set_match(generated, gold))
        self.assertNotEqual(_prf(generated, gold), (1.0, 1.0, 1.0))

    def test_duplicate_gold_rows_still_match_extra_columns(self):
        generated = _select(["uri", "date"], [("A", "1870"), ("B", "1880")])
        gold = _select(["uri"], [("A",), ("B",), ("A",)])

        self.assertTrue(_result_set_match(generated, gold))
        self.assertEqual(_prf(generated, gold), (1.0, 1.0, 1.0))

    def test_duplicate_generated_rows_still_match_extra_columns(self):
        generated = _select(["uri", "date"], [("A", "1870"), ("A", "1870"), ("B", "1880")])
        gold = _select(["uri"], [("A",), ("B",)])

        self.assertTrue(_result_set_match(generated, gold))
        self.assertEqual(_prf(generated, gold), (1.0, 1.0, 1.0))

    def test_missing_gold_value_is_not_a_match(self):
        generated = _select(["uri", "date"], [("A", "1870")])
        gold = _select(["uri"], [("A",), ("B",)])

        self.assertFalse(_result_set_match(generated, gold))

    def test_generated_row_without_the_answer_column_is_not_a_match(self):
        generated = {"type": "select", "vars": ["uri", "date"],
                     "rows": [{"uri": "A", "date": "1870"}, {"date": "1880"}]}
        gold = _select(["uri"], [("A",)])

        self.assertFalse(_result_set_match(generated, gold))


if __name__ == "__main__":
    unittest.main()
