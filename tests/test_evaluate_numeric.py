import unittest

from src.evaluate import _prf, _result_set_match


def single_result(value):
    return {"type": "select", "vars": ["n"], "rows": [{"n": value}]}


class NumericResultTests(unittest.TestCase):
    def test_distinct_numbers_do_not_receive_full_credit(self):
        for generated, gold in [
            ("9007199254740993", "9007199254740992"),
            ("1.0000000000000001", "1"),
            ("1e400", "2e400"),
            ("1.00000000000000000000000000001", "1"),
        ]:
            with self.subTest(generated=generated, gold=gold):
                pair = single_result(generated), single_result(gold)
                self.assertFalse(_result_set_match(*pair))
                self.assertEqual(_prf(*pair), (0.0, 0.0, 0.0))

    def test_equivalent_magnitudes_still_match(self):
        for generated in ["42.0", "-42", "4.2e1"]:
            with self.subTest(generated=generated):
                pair = single_result(generated), single_result("42")
                self.assertTrue(_result_set_match(*pair))
                self.assertEqual(_prf(*pair), (1.0, 1.0, 1.0))
