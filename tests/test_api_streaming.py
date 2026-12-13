import unittest
from unittest.mock import patch

from src.api import _event_stream


class StreamingErrorTests(unittest.TestCase):

    @patch("src.api.agent")
    def test_streaming_error_is_sent_to_client(self, mock_agent):
        mock_agent.answer_stream.side_effect = Exception("API failed")

        events = list(_event_stream("Test question"))

        self.assertEqual(len(events), 1)
        self.assertIn("event: agent_error", events[0])
        self.assertIn("Please try again later", events[0])
    @patch("src.api.agent")
    def test_successful_events_are_forwarded(self, mock_agent):
        mock_agent.answer_stream.return_value = iter([
            ("step_start", {"step": "analyse"}),
            ("done", {"query": "SELECT * WHERE {?s ?p ?o}"})
        ])

        events = list(_event_stream("Test question"))

        self.assertEqual(len(events), 2)
        self.assertIn("event: step_start", events[0])
        self.assertIn("event: done", events[1])
if __name__ == "__main__":
    unittest.main()