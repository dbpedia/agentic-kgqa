import unittest
from unittest import mock

from src.agent import _disambiguate


def _client(reply):
    """Fake LLM client that always answers with the given text."""
    client = mock.Mock()
    message = mock.Mock(content=reply)
    client.chat.completions.create.return_value.choices = [mock.Mock(message=message)]
    return client


def _pick(client):
    """Return the candidate URIs in the order _disambiguate leaves them."""
    candidates = [
        {"uri": "Titanic", "score": 1.0},
        {"uri": "Titanic_(1997_film)", "score": 0.5},
    ]
    result = _disambiguate(client, "Who directed Titanic?", "Titanic", candidates)
    return [c["uri"] for c in result]


class DisambiguateTests(unittest.TestCase):
    def test_choice_is_used_however_the_number_is_formatted(self):
        for reply in ("2", " 2\n", "2.", "**2**", "Candidate 2"):
            with self.subTest(reply=reply):
                self.assertEqual(_pick(_client(reply)), ["Titanic_(1997_film)", "Titanic"])

    def test_unusable_reply_keeps_order_and_warns(self):
        for reply in ("", "the film", "0", "7"):
            with self.subTest(reply=reply):
                with self.assertLogs("src.agent", level="WARNING"):
                    self.assertEqual(_pick(_client(reply)), ["Titanic", "Titanic_(1997_film)"])

    def test_llm_error_keeps_order_and_warns(self):
        client = mock.Mock()
        client.chat.completions.create.side_effect = RuntimeError("API down")

        with self.assertLogs("src.agent", level="WARNING"):
            self.assertEqual(_pick(client), ["Titanic", "Titanic_(1997_film)"])


if __name__ == "__main__":
    unittest.main()
