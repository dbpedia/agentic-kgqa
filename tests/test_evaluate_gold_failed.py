import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import src.agent
import src.entity_linking
import src.evaluate as evaluate
from src.evaluate import _gold_failed, _gold_failed_summary, _prf


ANSWER = {"type": "select", "vars": ["uri"], "rows": [{"uri": "http://dbpedia.org/resource/Paris"}]}


class GoldFailedTests(unittest.TestCase):
    def test_failed_or_empty_gold_is_flagged(self):
        for gold in (
            {"type": "error", "message": "HTTP 400: Bad Request"},
            {"type": "error", "message": "timed out"},
            {"type": "select", "vars": ["uri"], "rows": []},
        ):
            with self.subTest(gold=gold):
                self.assertTrue(_gold_failed(gold))
                # this is why it matters: even the right answer scores 0
                self.assertEqual(_prf(ANSWER, gold), (0.0, 0.0, 0.0))

    def test_real_gold_is_not_flagged(self):
        self.assertFalse(_gold_failed(ANSWER))
        self.assertFalse(_gold_failed({"type": "ask", "result": False}))

    def test_summary_names_failed_gold_and_scores_the_rest(self):
        results = [
            {"question_id": 1, "f1": 1.0, "gold_failed": False},
            {"question_id": 2, "f1": 0.5, "gold_failed": False},
            {"question_id": 3, "f1": 0.0, "gold_failed": True},
        ]
        self.assertEqual(
            _gold_failed_summary(results),
            {"gold_failed_ids": [3], "avg_f1_valid_gold": 0.75},
        )

    def test_summary_without_failed_gold_equals_avg_f1(self):
        results = [{"question_id": 1, "f1": 1.0}, {"question_id": 2, "f1": 0.0}]
        self.assertEqual(
            _gold_failed_summary(results),
            {"gold_failed_ids": [], "avg_f1_valid_gold": 0.5},
        )
        self.assertEqual(_gold_failed_summary([]), {"gold_failed_ids": [], "avg_f1_valid_gold": 0.0})


class EvaluatePipelineReportsFailedGoldTests(unittest.TestCase):
    """Runs evaluate_pipeline end to end with a fake pipeline and a fake endpoint: no LLM, no network."""

    def test_failed_gold_is_named_in_the_saved_summary(self):
        questions = [
            {"id": 1, "question": "Capital of France?", "expected_sparql": "GOLD 1"},
            {"id": 2, "question": "A question whose gold times out", "expected_sparql": "GOLD 2"},
        ]
        endpoint = {"ANSWER": ANSWER, "GOLD 1": ANSWER, "GOLD 2": {"type": "error", "message": "timed out"}}
        graph = mock.Mock()
        graph.invoke.return_value = {"sparql_final": "ANSWER"}

        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(src.agent, "build_graph", return_value=graph), \
                mock.patch.object(src.entity_linking, "RedisEntityLinking", side_effect=RuntimeError("no redis")), \
                mock.patch.object(evaluate, "load_benchmark", return_value=questions), \
                mock.patch.object(evaluate, "_get_judge_client", return_value=None), \
                mock.patch.object(evaluate, "compare_sparql", return_value={"match": False}), \
                mock.patch.object(evaluate, "_execute_sparql", side_effect=endpoint.get), \
                mock.patch.object(evaluate, "EVALS_DIR", Path(out)):
            payload = evaluate.evaluate_pipeline(n=2, model="fake", benchmark="test")
            saved = json.load(open(next(Path(out).glob("eval_test_*.json"))))

        for summary in (payload["summary"], saved["summary"]):
            self.assertEqual(summary["avg_f1"], 0.5)  # unchanged: the failed gold still counts as 0
            self.assertEqual(summary["gold_failed_ids"], [2])
            self.assertEqual(summary["avg_f1_valid_gold"], 1.0)
        self.assertEqual([r["gold_failed"] for r in saved["results"]], [False, True])


if __name__ == "__main__":
    unittest.main()
