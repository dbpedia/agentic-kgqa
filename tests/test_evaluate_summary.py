import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import src.evaluate as evaluate


class _Graph:
    """Stand-in for the LangGraph pipeline: errors on some questions."""

    def __init__(self, steps):
        self.steps = list(steps)  # (exec_attempts, validator_attempts), or None to raise

    def invoke(self, state):
        steps = self.steps.pop(0)
        if steps is None:
            raise RuntimeError("LLM provider returned 502")
        return {
            "sparql_final": "SELECT ?x WHERE { ?x ?p ?o }",
            "exec_attempts": steps[0],
            "validator_attempts": steps[1],
            "validator_action": "pass",
        }


class _NoRedis:
    def __init__(self):
        raise ConnectionError("no redis in tests")


def _run(steps):
    """Run evaluate_pipeline on len(steps) questions with LLM, Redis and SPARQL stubbed."""
    agent = types.ModuleType("src.agent")
    agent.KGQAAgent = object
    agent.build_graph = lambda **kwargs: _Graph(steps)
    entity_linking = types.ModuleType("src.entity_linking")
    entity_linking.RedisEntityLinking = _NoRedis
    questions = [
        {"id": str(i), "question": f"q{i}", "expected_sparql": "SELECT ?x WHERE { ?x ?p ?o }"}
        for i in range(len(steps))
    ]
    row = {"type": "select", "vars": ["x"], "rows": [{"x": "a"}]}

    with tempfile.TemporaryDirectory() as evals_dir, \
            mock.patch.dict(sys.modules, {"src.agent": agent, "src.entity_linking": entity_linking}), \
            mock.patch.object(evaluate, "EVALS_DIR", Path(evals_dir)), \
            mock.patch.object(evaluate, "load_benchmark", return_value=questions), \
            mock.patch.object(evaluate, "_get_judge_client", return_value=None), \
            mock.patch.object(evaluate, "compare_sparql", return_value={"match": False}), \
            mock.patch.object(evaluate, "_execute_sparql", return_value=row), \
            mock.patch.object(evaluate, "_load_gold_cache_db26", return_value={}), \
            redirect_stdout(StringIO()):
        payload = evaluate.evaluate_pipeline(n=len(steps), model="m", start=0, benchmark="db26")
        saved = list(Path(evals_dir).iterdir())
    return payload, saved


class SummaryStepsTests(unittest.TestCase):
    def test_errored_question_counts_as_zero_steps_in_median(self):
        # Steps 0 (error), 1, 1, 9, 9 -> median 1. Without the error counted,
        # the median index pointed at the 9s.
        payload, _ = _run([None, (1, 0), (1, 0), (5, 4), (5, 4)])
        self.assertEqual(payload["summary"]["median_steps_per_question"], 1)

    def test_half_of_questions_erroring_still_saves_results(self):
        payload, saved = _run([None, None, (1, 0), (1, 0)])
        self.assertEqual(payload["summary"]["median_steps_per_question"], 0.5)
        self.assertEqual(len(payload["results"]), 4)
        self.assertEqual(len(saved), 1)

    def test_every_question_erroring_still_saves_results(self):
        payload, saved = _run([None, None, None])
        self.assertEqual(payload["summary"]["median_steps_per_question"], 0)
        self.assertEqual(len(saved), 1)

    def test_no_questions(self):
        payload, saved = _run([])
        self.assertEqual(payload["summary"]["median_steps_per_question"], 0)
        self.assertEqual(len(saved), 1)


if __name__ == "__main__":
    unittest.main()
