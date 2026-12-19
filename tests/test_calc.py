import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from calc import gao


class CalcTests(unittest.TestCase):
    def test_batch_matches_individual_files_in_either_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            items = Path(tmp) / "items.txt"
            items.write_text("a\nb\nc\n", encoding="utf-8")
            first = Path(tmp) / "first.json"
            second = Path(tmp) / "second.json"
            first.write_text(json.dumps([{"predict": ["a"], "output": "a"}]))
            second.write_text(json.dumps([{"predict": ["unknown", "b", "a"], "output": "a"}]))

            def report(paths):
                with redirect_stdout(io.StringIO()) as output:
                    gao(paths, str(items))
                return output.getvalue()

            a, b = str(first), str(second)
            for left, right in [(a, a), (a, b), (b, a)]:
                with self.subTest(left=left, right=right):
                    self.assertEqual(report([left, right]), report(left) + report(right))
