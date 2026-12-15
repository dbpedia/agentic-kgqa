import unittest
from unittest import mock

from src import validator

ANDROID = "http://dbpedia.org/resource/Android_(operating_system)"
EMPTY_SELECT = {"type": "select", "vars": ["uri"], "rows": [], "total": 0}


def _state(sparql, exec_result=EMPTY_SELECT, concepts=("developer",)):
    return {
        "sparql_final": sparql,
        "exec_result": exec_result,
        "validator_attempts": 0,
        "concepts": list(concepts),
        "num_hops": 1,
        "linked_entities": {"Android": [{"uri": ANDROID, "score": 0.9, "source": "redis"}]},
    }


ANDROID_QUERY = f"SELECT DISTINCT ?uri WHERE {{ <{ANDROID}> <http://dbpedia.org/property/developer> ?uri . }}"


class ProbeErrorTests(unittest.TestCase):
    def test_failed_probes_do_not_rewrite_a_valid_uri(self):
        timed_out = {"type": "error", "message": "timed out"}
        with mock.patch.object(validator, "execute", return_value=timed_out):
            out = validator.validate(_state(ANDROID_QUERY))

        self.assertEqual(out["validator_action"], "give_up")
        self.assertIn("probe queries failed", out["validator_reason"])
        self.assertEqual(out["linked_entities"]["Android"][0]["uri"], ANDROID)

    def test_empty_probes_still_strip_disambiguation_suffix(self):
        with mock.patch.object(validator, "execute", return_value=EMPTY_SELECT):
            out = validator.validate(_state(ANDROID_QUERY))

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertEqual(
            out["linked_entities"]["Android"][0]["uri"],
            "http://dbpedia.org/resource/Android",
        )

    def test_partial_probe_failure_keeps_the_properties_found(self):
        other = "http://dbpedia.org/resource/Google"
        sparql = (
            f"SELECT DISTINCT ?uri WHERE {{ <{ANDROID}> <http://dbpedia.org/property/developer> ?uri . "
            f"<{other}> <http://dbpedia.org/property/developer> ?uri . }}"
        )
        found = {
            "type": "select",
            "vars": ["p", "o"],
            "rows": [{"p": "http://dbpedia.org/property/developer", "o": "Google"}],
            "total": 1,
        }

        def execute(query, timeout=40):
            if ANDROID in query:
                return {"type": "error", "message": "HTTP 503: Service Unavailable"}
            return found

        with mock.patch.object(validator, "execute", side_effect=execute):
            out = validator.validate(_state(sparql))

        self.assertEqual(out["validator_action"], "retry_query_builder")
        self.assertEqual(list(out["probe_results"]), [other])


class EndpointTimeoutTests(unittest.TestCase):
    def test_socket_timeout_message_gives_up_without_probing(self):
        # urllib reports a read timeout as "timed out", which "timeout" does not match.
        state = _state(ANDROID_QUERY, exec_result={"type": "error", "message": "timed out"})
        with mock.patch.object(validator, "execute") as execute:
            out = validator.validate(state)

        self.assertEqual(out["validator_action"], "give_up")
        self.assertIn("endpoint error", out["validator_reason"])
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
