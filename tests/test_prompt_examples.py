import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = ["benchmark/questions_db25.yaml", "benchmark/questions_db26.yml"]


def _normalise(text):
    return re.sub(r"\s+", " ", text.lower()).strip(" ?")


class PromptExamplesTests(unittest.TestCase):
    """Worked examples in the prompts must not be copies of benchmark questions.

    Only whole questions are matched; a reworded question is not caught.
    """

    def test_no_benchmark_question_is_copied_word_for_word(self):
        prompts = _normalise((ROOT / "src/agent.py").read_text(encoding="utf-8"))
        self.assertIn("example 1", prompts)
        found = []
        for path in BENCHMARKS:
            data = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
            for q in data["questions"]:
                if _normalise(q["question"]["en"]) in prompts:
                    found.append(f"{Path(path).stem} Q{q['id']}: {q['question']['en']}")
        self.assertEqual(found, [], "benchmark questions used as prompt examples")


if __name__ == "__main__":
    unittest.main()
