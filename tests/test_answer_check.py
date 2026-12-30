import unittest
from unittest.mock import patch

from src import answer_check, validator
from src.agent import SYSTEM_PROMPT

CITY_QUERY = "SELECT ?x WHERE { <http://dbpedia.org/resource/A> <http://dbpedia.org/ontology/p> ?x . }"


def _select(*values):
    return {"type": "select", "vars": ["x"], "rows": [{"x": v} for v in values], "total": len(values)}


EMPTY = _select()


def _reply(verdict, reason=""):
    return lambda messages: f'{{"verdict": "{verdict}", "reason": "{reason}"}}'


class ShapeTests(unittest.TestCase):
    def test_mismatched_shapes_are_reported(self):
        uri = "http://dbpedia.org/resource/A"
        for answer_type, result in [
            ("count", _select(uri)),
            ("resource", _select("-1950.0", "1980.0")),
            ("boolean", _select(uri)),
            ("resource", {"type": "ask", "result": True}),
            ("literal", {"type": "select", "vars": ["x"], "rows": [{}], "total": 1}),
        ]:
            with self.subTest(answer_type=answer_type, result=result):
                self.assertIsNotNone(answer_check.check_shape(answer_type, result))

    def test_matching_shapes_are_accepted(self):
        for answer_type, result in [
            ("count", _select("3")),
            ("resource", _select("http://dbpedia.org/resource/A")),
            ("boolean", {"type": "ask", "result": False}),
            ("literal", _select("1980")),
            ("list", _select("1980", "1990")),
        ]:
            with self.subTest(answer_type=answer_type, result=result):
                self.assertIsNone(answer_check.check_shape(answer_type, result))


class ReviewTests(unittest.TestCase):
    def test_types_are_shown_to_the_llm(self):
        dam = "http://dbpedia.org/resource/Brownlee_Dam"
        types = {"type": "select", "vars": ["s", "t"], "total": 1,
                 "rows": [{"s": dam, "t": "http://dbpedia.org/ontology/Dam"}]}
        prompts = []

        def llm(messages):
            prompts.append(messages[0]["content"])
            return '{"verdict": "retry", "reason": "dams, not cities"}'

        with patch.object(answer_check, "execute", return_value=types):
            problem = answer_check.review("Which cities?", CITY_QUERY, _select(dam), llm)

        self.assertEqual(problem, "dams, not cities")
        self.assertIn("Brownlee_Dam (types: Dam)", prompts[0])

    def test_llm_failure_accepts_the_result(self):
        def broken(messages):
            raise RuntimeError("down")

        for llm in (broken, lambda messages: "not json"):
            self.assertIsNone(answer_check.review("Q?", CITY_QUERY, _select("1"), llm))


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        # No test may reach the live endpoint.
        for module in (answer_check, validator):
            patcher = patch.object(module, "execute", return_value=EMPTY)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _state(self, result, **extra):
        return {"question": "Q?", "answer_type": "resource", "concepts": ["p"], "num_hops": 1,
                "sparql_final": CITY_QUERY, "exec_result": result, "validator_attempts": 0, **extra}

    def test_accepted_answer_passes(self):
        out = validator.validate(self._state(_select("Paris")), _reply("accept"))

        self.assertEqual(out["validator_action"], "pass")

    def test_rejected_answer_retries_with_the_reason(self):
        out = validator.validate(self._state(_select("Dam")), _reply("retry", "not a city"))

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertEqual(out["validator_attempts"], 1)
        self.assertIn("not a city", out["answer_feedback"])
        self.assertIn(CITY_QUERY, out["answer_feedback"])

    def test_only_an_empty_result_triggers_the_live_probe_override(self):
        probe = {"type": "select", "vars": ["p", "o"], "total": 1,
                 "rows": [{"p": "http://dbpedia.org/property/city", "o": "Paris"}]}
        override = "ACTUAL DBpedia properties found via live probe"
        self.assertIn(override, SYSTEM_PROMPT)

        with patch.object(validator, "execute", return_value=probe):
            empty    = validator.validate(self._state(EMPTY))
            rejected = validator.validate(self._state(_select("Dam")), _reply("retry", "not a city"))

        self.assertIn(override, empty["probe_context"])
        self.assertNotIn(override, rejected["probe_context"])
        self.assertIn("http://dbpedia.org/property/city", rejected["probe_context"])
        # The prompt's feedback rule must recognise the text the validator sends.
        trigger = "A previous query returned a result that does not answer the question"
        self.assertIn(trigger, rejected["answer_feedback"])
        self.assertIn(trigger, " ".join(SYSTEM_PROMPT.split()))

    def test_empty_retry_falls_back_to_the_rejected_answer(self):
        first = _select("Dam")
        out = validator.validate(self._state(first), _reply("retry", "not a city"))
        out = validator.validate({**out, "sparql_final": "SELECT 2", "exec_result": EMPTY,
                                  "exec_fallback": "dbo_to_dbp"})

        self.assertEqual(out["validator_action"], "give_up")
        self.assertEqual(out["sparql_final"], CITY_QUERY)
        self.assertEqual(out["exec_result"], first)
        self.assertIsNone(out["exec_fallback"])

    def test_retries_stop_and_keep_the_first_of_equal_answers(self):
        state = self._state(_select("first"))
        for n in range(validator.MAX_VALIDATOR_RETRIES):
            state = validator.validate(state, _reply("retry", "wrong"))
            self.assertEqual(state["validator_action"], "retry_query_builder")
            state = {**state, "sparql_final": f"SELECT {n}", "exec_result": _select(f"retry{n}")}
        out = validator.validate(state, _reply("retry", "wrong"))

        self.assertEqual(out["validator_action"], "give_up")
        self.assertEqual(out["exec_result"], _select("first"))

    def test_well_shaped_answer_beats_a_badly_shaped_one(self):
        better = _select("http://dbpedia.org/resource/B")
        state = validator.validate(self._state(_select("1980")), _reply("retry", "wrong"))
        state = {**state, "sparql_final": "SELECT 2", "exec_result": better,
                 "validator_attempts": validator.MAX_VALIDATOR_RETRIES}
        out = validator.validate(state, _reply("retry", "wrong"))

        self.assertEqual(out["exec_result"], better)

    def test_flag_disables_the_check(self):
        with patch.object(validator, "ENABLE_ANSWER_CHECK", False):
            out = validator.validate(self._state(_select("1980")), _reply("retry", "wrong"))

        self.assertEqual(out["validator_action"], "pass")


if __name__ == "__main__":
    unittest.main()
