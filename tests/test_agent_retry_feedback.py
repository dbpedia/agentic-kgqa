import importlib.machinery
import importlib.util
import sys
import types
import unittest
from unittest.mock import patch


def _make_stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    return mod


# Stub optional runtime dependencies only when absent so tests run in minimal
# environments without torch/redis/pandas/langgraph while still running the
# real LangGraph integration test whenever langgraph is installed.
_HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None

if not _HAS_LANGGRAPH:
    lg = _make_stub("langgraph")
    lg_graph = _make_stub("langgraph.graph")
    lg_graph.StateGraph = object
    lg_graph.END = "END"
    sys.modules.setdefault("langgraph", lg)
    sys.modules.setdefault("langgraph.graph", lg_graph)

if importlib.util.find_spec("openai") is None:
    openai_mod = _make_stub("openai")
    openai_mod.OpenAI = object
    sys.modules.setdefault("openai", openai_mod)

if importlib.util.find_spec("dotenv") is None:
    dotenv_mod = _make_stub("dotenv")
    dotenv_mod.load_dotenv = lambda *a, **kw: None
    sys.modules.setdefault("dotenv", dotenv_mod)

if importlib.util.find_spec("redis") is None:
    sys.modules.setdefault("redis", _make_stub("redis"))

if importlib.util.find_spec("pandas") is None:
    sys.modules.setdefault("pandas", _make_stub("pandas"))

if importlib.util.find_spec("torch") is None:
    sys.modules.setdefault("torch", _make_stub("torch"))

if importlib.util.find_spec("sentence_transformers") is None:
    st_mod = _make_stub("sentence_transformers")
    st_mod.SentenceTransformer = object
    st_mod.util = object
    sys.modules.setdefault("sentence_transformers", st_mod)

if importlib.util.find_spec("rdflib") is None:
    rdflib_mod = _make_stub("rdflib")
    rdflib_ns = _make_stub("rdflib.namespace")
    rdflib_ns.RDFS = object()
    rdflib_mod.namespace = rdflib_ns
    sys.modules.setdefault("rdflib", rdflib_mod)
    sys.modules.setdefault("rdflib.namespace", rdflib_ns)

from src import agent  # noqa: E402


_BASE_STATE = {
    "question": "What are the 10 oldest works by Mark Twain?",
    "model": "test-model",
    "entities": ["Mark Twain"],
    "concepts": ["author", "publication date"],
    "answer_type": "resource",
    "aggregator": "ORDER_BY_ASC",
    "join_type": "SINGLE",
    "has_type_filter": False,
    "num_hops": 1,
    "linked_entities": {
        "Mark Twain": [{"uri": "http://dbpedia.org/resource/Mark_Twain", "score": 1.0, "source": "redis"}]
    },
    "ontology_terms": {
        "author": [
            {
                "uri": "http://dbpedia.org/ontology/author",
                "label": "author",
                "score": 0.9,
                "confidence_pct": 95.0,
                "domain": "Work",
                "range": "Person",
                "source": "dbo",
            }
        ]
    },
    "probe_context": "",
    "probe_results": {},
    "validator_attempts": 0,
    "exec_attempts": 0,
}

_Q0 = (
    "SELECT DISTINCT ?uri WHERE {\n"
    "  ?uri <http://dbpedia.org/ontology/author> <http://dbpedia.org/resource/Mark_Twain> .\n"
    "  ?uri <http://dbpedia.org/ontology/publicationDate> ?date .\n"
    "} ORDER BY ASC(?date) LIMIT 10"
)
_Q1 = (
    "SELECT DISTINCT ?uri WHERE {\n"
    "  ?uri <http://dbpedia.org/property/author> <http://dbpedia.org/resource/Mark_Twain> .\n"
    "  ?uri <http://dbpedia.org/property/pubDate> ?date .\n"
    "} ORDER BY ASC(?date) LIMIT 10"
)
_Q2 = (
    "SELECT DISTINCT ?uri WHERE {\n"
    "  ?uri <http://dbpedia.org/property/author> <http://dbpedia.org/resource/Mark_Twain> .\n"
    "  ?uri <http://dbpedia.org/property/releaseDate> ?date .\n"
    "} ORDER BY ASC(?date) LIMIT 10"
)


class QueryBuilderRetryFeedbackTests(unittest.TestCase):
    def test_first_attempt_prompt_omits_failed_attempts_section(self):
        captured = []

        def fake_chat(client, messages, model=None, max_tokens=None):
            captured.append(messages[1]["content"])
            return f"```sparql\n{_Q0}\n```"

        with patch.object(agent, "_chat", side_effect=fake_chat):
            out = agent.query_builder_node(dict(_BASE_STATE), client=None)

        self.assertEqual(out["sparql"], _Q0)
        self.assertNotIn("Previous failed attempt(s)", captured[0])

    def test_query_executor_node_records_failed_attempt_without_mutating_state(self):
        prior = []
        state = {**_BASE_STATE, "sparql": _Q0, "failed_attempts": prior}
        exec_out = {
            "sparql": _Q0,
            "result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0},
            "attempts": 2,
            "fallback": None,
        }

        with patch.object(agent._query_executor, "run", return_value=exec_out):
            update = agent.query_executor_node(state, client=None)

        self.assertEqual(prior, [])
        self.assertEqual(len(update["failed_attempts"]), 1)
        self.assertEqual(update["failed_attempts"][0]["sparql"], _Q0)
        self.assertIn("0 results", update["failed_attempts"][0]["reason"])
        self.assertTrue(update["failed_attempts"][0]["tried_dbp_swap"])

    def test_query_executor_node_does_not_record_passing_attempt(self):
        state = {**_BASE_STATE, "sparql": _Q2, "failed_attempts": [{"sparql": _Q0, "reason": "SELECT returned 0 results", "tried_dbp_swap": True}]}
        exec_out = {
            "sparql": _Q2,
            "result": {"type": "select", "vars": ["uri"], "rows": [{"uri": "http://dbpedia.org/resource/Roughing_It"}], "total": 1},
            "attempts": 1,
            "fallback": None,
        }

        with patch.object(agent._query_executor, "run", return_value=exec_out):
            update = agent.query_executor_node(state, client=None)

        self.assertEqual(len(update["failed_attempts"]), 1)

    def test_retry_1_and_retry_2_prompts_differ_and_include_prior_queries_and_errors(self):
        prompts = []
        responses = iter([f"```sparql\n{_Q0}\n```", f"```sparql\n{_Q1}\n```", f"```sparql\n{_Q2}\n```"])

        def fake_chat(client, messages, model=None, max_tokens=None):
            prompts.append(messages[1]["content"])
            return next(responses)

        probe_ctx = "\nACTUAL DBpedia properties found via live probe:\n  - http://dbpedia.org/property/releaseDate\n"
        state = dict(_BASE_STATE)

        with patch.object(agent, "_chat", side_effect=fake_chat):
            # Attempt 0
            state.update(agent.query_builder_node(state, client=None))
            with patch.object(
                agent._query_executor,
                "run",
                return_value={
                    "sparql": _Q0,
                    "result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0},
                    "attempts": 2,
                    "fallback": None,
                },
            ):
                state.update(agent.query_executor_node(state, client=None))

            # Retry #1 (same probe_context)
            state["probe_context"] = probe_ctx
            state["validator_attempts"] = 1
            state.update(agent.query_builder_node(state, client=None))
            with patch.object(
                agent._query_executor,
                "run",
                return_value={
                    "sparql": _Q1,
                    "result": {"type": "error", "message": "HTTP 400: Bad Request"},
                    "attempts": 1,
                    "fallback": None,
                },
            ):
                state.update(agent.query_executor_node(state, client=None))

            # Retry #2 (identical probe_context, but now receives Attempt 2's error!)
            state["validator_attempts"] = 2
            state.update(agent.query_builder_node(state, client=None))

        self.assertEqual(len(prompts), 3)
        self.assertNotIn("Previous failed attempt(s)", prompts[0])
        self.assertIn("Attempt 1 failed", prompts[1])
        self.assertIn(_Q0, prompts[1])
        self.assertIn("automatic dbo->dbp swap also failed", prompts[1])
        # Retry #2 must NOT receive an identical prompt to Retry #1
        self.assertNotEqual(prompts[1], prompts[2])
        self.assertIn("Attempt 1 failed", prompts[2])
        self.assertIn("Attempt 2 failed", prompts[2])
        self.assertIn(_Q1, prompts[2])
        self.assertIn("HTTP 400: Bad Request", prompts[2])

    def test_answer_stream_propagates_failed_attempts_across_retries(self):
        prompts = []
        responses = iter([f"```sparql\n{_Q0}\n```", f"```sparql\n{_Q1}\n```", f"```sparql\n{_Q2}\n```"])

        def fake_chat(client, messages, model=None, max_tokens=None):
            prompts.append(messages[1]["content"])
            return next(responses)

        exec_results = iter([
            {"sparql": _Q0, "result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0}, "attempts": 2, "fallback": None},
            {"sparql": _Q1, "result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0}, "attempts": 1, "fallback": None},
            {"sparql": _Q2, "result": {"type": "select", "vars": ["uri"], "rows": [{"uri": "http://dbpedia.org/resource/Roughing_It"}], "total": 1}, "attempts": 1, "fallback": None},
        ])
        val_updates = iter([
            {"validator_action": "retry_query_builder", "validator_reason": "probe found props", "validator_attempts": 1, "probe_results": {}, "probe_context": "\nPROBE\n"},
            {"validator_action": "retry_query_builder", "validator_reason": "probe found props", "validator_attempts": 2, "probe_results": {}, "probe_context": "\nPROBE\n"},
            {"validator_action": "pass", "validator_reason": "good", "validator_attempts": 2, "probe_results": {}},
        ])

        inst = object.__new__(agent.KGQAAgent)
        inst.client = None
        inst.redis_el = None

        with patch.object(agent, "planner_node", return_value={k: _BASE_STATE[k] for k in ("entities", "concepts", "answer_type", "aggregator", "join_type", "has_type_filter", "num_hops")}), \
             patch.object(agent, "entity_linker_node", return_value={"linked_entities": _BASE_STATE["linked_entities"]}), \
             patch.object(agent, "ontology_explorer_node", return_value={"ontology_terms": _BASE_STATE["ontology_terms"]}), \
             patch.object(agent, "_chat", side_effect=fake_chat), \
             patch.object(agent._query_executor, "run", side_effect=lambda s: next(exec_results)), \
             patch.object(agent, "validator_node", side_effect=lambda st: {**st, **next(val_updates)}):
            events = list(inst.answer_stream(_BASE_STATE["question"], model="test-model"))

        self.assertEqual(len(prompts), 3)
        self.assertNotEqual(prompts[1], prompts[2])
        self.assertIn(_Q1, prompts[2])
        self.assertEqual(events[-1], ("done", {"query": _Q2}))

    @unittest.skipUnless(_HAS_LANGGRAPH, "langgraph not installed in this environment")
    def test_compiled_graph_propagates_failed_attempts_without_initial_key(self):
        prompts = []
        responses = iter([f"```sparql\n{_Q0}\n```", f"```sparql\n{_Q1}\n```", f"```sparql\n{_Q2}\n```"])

        def fake_chat(client, messages, model=None, max_tokens=None):
            prompts.append(messages[1]["content"])
            return next(responses)

        exec_results = iter([
            {"sparql": _Q0, "result": {"type": "select", "vars": ["uri"], "rows": [], "total": 0}, "attempts": 2, "fallback": None},
            {"sparql": _Q1, "result": {"type": "select", "vars": ["uri"], "rows": [{"count": "0"}], "total": 1}, "attempts": 1, "fallback": None},
            {"sparql": _Q2, "result": {"type": "select", "vars": ["uri"], "rows": [{"uri": "http://dbpedia.org/resource/Roughing_It"}], "total": 1}, "attempts": 1, "fallback": None},
        ])
        val_updates = iter([
            {"validator_action": "retry_query_builder", "validator_reason": "probe found props", "validator_attempts": 1, "probe_results": {}, "probe_context": "\nPROBE\n"},
            {"validator_action": "retry_query_builder", "validator_reason": "probe found props", "validator_attempts": 2, "probe_results": {}, "probe_context": "\nPROBE\n"},
            {"validator_action": "pass", "validator_reason": "good", "validator_attempts": 2, "probe_results": {}},
        ])

        with patch.object(agent, "_get_llm_client", return_value=None), \
             patch.object(agent, "planner_node", return_value={k: _BASE_STATE[k] for k in ("entities", "concepts", "answer_type", "aggregator", "join_type", "has_type_filter", "num_hops")}), \
             patch.object(agent, "entity_linker_node", return_value={"linked_entities": _BASE_STATE["linked_entities"]}), \
             patch.object(agent, "ontology_explorer_node", return_value={"ontology_terms": _BASE_STATE["ontology_terms"]}), \
             patch.object(agent, "_chat", side_effect=fake_chat), \
             patch.object(agent._query_executor, "run", side_effect=lambda s: next(exec_results)), \
             patch.object(agent, "validator_node", side_effect=lambda st: {**st, **next(val_updates)}):
            graph = agent.build_graph(redis_el=None, model="test-model")
            # Intentionally omit "failed_attempts" to match src/evaluate.py callers
            final_state = graph.invoke({
                "question": _BASE_STATE["question"],
                "model": "test-model",
                "validator_attempts": 0,
                "exec_attempts": 0,
                "probe_context": "",
                "probe_results": {},
                "num_hops": 1,
            })

        self.assertEqual(len(prompts), 3)
        self.assertNotEqual(prompts[1], prompts[2])
        self.assertIn("COUNT returned 0", prompts[2])
        self.assertEqual(final_state["sparql_final"], _Q2)
        self.assertEqual(len(final_state["failed_attempts"]), 2)


if __name__ == "__main__":
    unittest.main()
