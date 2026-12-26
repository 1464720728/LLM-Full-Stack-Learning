"""Keep each standalone M18–M20 example executable from a fresh namespace."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import unittest

BOOK = Path(__file__).resolve().parents[1] / "books" / "03-model-architectures"


class ChapterExamples(unittest.TestCase):
    def run_chapter(self, name, observations):
        path = BOOK / name
        source = path.read_text(encoding="utf-8")
        examples = re.findall(r"^```python\n(.*?)^```", source, re.MULTILINE | re.DOTALL)
        self.assertGreaterEqual(len(examples), 10)
        output = io.StringIO()
        for index, snippet in enumerate(examples, start=1):
            with self.subTest(chapter=name, example=index), redirect_stdout(output):
                exec(compile(snippet, f"{name} example {index}", "exec"), {"__name__": "__main__"})
        for expected in observations:
            self.assertIn(expected, output.getvalue())

    def test_glm_history(self):
        self.run_chapter("18-loop-transformer.md",
                         ["78 106 26 54", "3840", "3072", "1092", "both requests match"])

    def test_msa2_index(self):
        self.run_chapter("19-minimax-msa2.md",
                         ["[1.157, 1.0]", "[0, 2, 3]", "(5, 2, 120, 30)"])

    def test_prediction_alignment(self):
        self.run_chapter("20-architecture-axes.md",
                         ["[None, 1, 0, 4]", "True False", "6 9 6 7 6"])
