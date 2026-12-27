import unittest
from unittest import mock

from src import query_executor, validator

QUERY = (
    "SELECT (COUNT(?x) AS ?n) WHERE { "
    "?x <http://dbpedia.org/ontology/award> <http://dbpedia.org/resource/Some_Award> }"
)
SWAPPED = QUERY.replace("/ontology/award", "/property/award")

ZERO_COUNT = {"type": "select", "vars": ["n"], "rows": [{"n": "0"}], "total": 1}
EMPTY = {"type": "select", "vars": ["n"], "rows": [], "total": 0}
BAD_REQUEST = {"type": "error", "message": "HTTP 400: Bad Request"}
TIMEOUT = {"type": "error", "message": "timed out"}


class ExecutorFallbackTests(unittest.TestCase):
    def test_keeps_original_zero_count_when_swap_errors(self):
        with mock.patch.object(query_executor, "execute", side_effect=[ZERO_COUNT, BAD_REQUEST]):
            out = query_executor.run(QUERY)

        self.assertEqual(out["sparql"], QUERY)
        self.assertEqual(out["result"], ZERO_COUNT)
        self.assertIsNone(out["fallback"])
        self.assertEqual(out["attempts"], 2)

    def test_still_returns_swap_when_both_ran_without_error(self):
        with mock.patch.object(query_executor, "execute", side_effect=[ZERO_COUNT, EMPTY]):
            out = query_executor.run(QUERY)

        self.assertEqual(out["sparql"], SWAPPED)
        self.assertEqual(out["result"], EMPTY)
        self.assertEqual(out["fallback"], "dbo_to_dbp")


def _give_up_state(result, **extra):
    return {
        "sparql_final": "SELECT broken",
        "exec_result": result,
        "validator_attempts": validator.MAX_VALIDATOR_RETRIES,
        **extra,
    }


class ValidatorGiveUpTests(unittest.TestCase):
    def test_give_up_on_error_returns_last_query_that_ran(self):
        state = _give_up_state(TIMEOUT, best_sparql=QUERY, best_result=ZERO_COUNT)

        out = validator.validate(state)

        self.assertEqual(out["validator_action"], "give_up")
        self.assertEqual(out["sparql_final"], QUERY)
        self.assertEqual(out["exec_result"], ZERO_COUNT)

    def test_give_up_on_error_without_earlier_result_is_unchanged(self):
        out = validator.validate(_give_up_state(BAD_REQUEST))

        self.assertEqual(out["validator_action"], "give_up")
        self.assertEqual(out["sparql_final"], "SELECT broken")
        self.assertEqual(out["exec_result"], BAD_REQUEST)

    def test_give_up_on_a_result_that_ran_keeps_that_result(self):
        state = _give_up_state(EMPTY, best_sparql=QUERY, best_result=ZERO_COUNT)

        out = validator.validate(state)

        self.assertEqual(out["validator_action"], "give_up")
        self.assertEqual(out["sparql_final"], "SELECT broken")
        self.assertEqual(out["exec_result"], EMPTY)


if __name__ == "__main__":
    unittest.main()
