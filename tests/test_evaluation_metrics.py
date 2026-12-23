"""SID metrics, catalog ambiguity and shard integrity checks."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from calc import evaluate_predictions, gao, read_catalog
from merge import merge


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.info = self.root / "info.txt"
        self.info.write_text("A\tfirst\t0\nB\tsecond\t1\nB\tthird\t2\nC\tfourth\t3\n")
        self.catalog = read_catalog(self.info)

    def test_ambiguous_hits_keep_denominator_and_invalid_beams_keep_rank(self):
        rows = [
            {"output": ' "A"\n', "predict": ["unknown", "A", "A"]},
            {"output": ["B\n"], "predict": ["B", "C", "invalid"]},
            {"output": "B", "predict": ["C", "A", "C"]},
        ]
        result = evaluate_predictions(rows, self.catalog)
        self.assertEqual(result["topk"], [1, 3])
        self.assertEqual(result["CC"], 2)
        self.assertEqual(result["ambiguous_targets"], 2)
        np.testing.assert_array_equal(result["ambiguous_hits"], [1, 1])
        np.testing.assert_allclose(result["HR"], [1 / 3, 2 / 3])
        np.testing.assert_allclose(result["NDCG"], [1 / 3, (1 + 1 / math.log2(3)) / 3])
        np.testing.assert_allclose(result["unambiguous_HR"], [0, 1 / 3])
        np.testing.assert_allclose(result["unambiguous_NDCG"], [0, 1 / math.log2(3) / 3])

    def test_unique_mode_and_full_suffix(self):
        with self.assertRaisesRegex(ValueError, "multiple items"):
            gao([], self.info, require_unique=True)
        self.info.write_text("<a><b><c><d_0>\tx\t0\n<a><b><c><d_1>\ty\t1\n")
        result = evaluate_predictions(
            [{"output": "<a><b><c><d_0>", "predict": ["<a><b><c><d_1>"]}],
            read_catalog(self.info.with_suffix("")),
        )
        self.assertEqual(result["ambiguous_targets"], 0)
        self.assertEqual(result["HR"].tolist(), [0.0])
        np.testing.assert_array_equal(result["HR"], result["unambiguous_HR"])

    def test_each_file_has_independent_beams_and_accumulators(self):
        paths = [self.root / "one.json", self.root / "two.json"]
        paths[0].write_text(json.dumps([{"output": "A", "predict": ["A"]}]))
        paths[1].write_text(json.dumps([{"output": "A", "predict": ["C", "B", "C"]}]))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            gao(paths, self.info)
        self.assertIn("[1]\nNDCG:\t[1.]", output.getvalue())
        self.assertIn("[1, 3]\nNDCG:\t[0. 0.]", output.getvalue())

    def test_bad_inputs_cannot_be_scored(self):
        for rows in ([], [{"predict": [], "output": "A"}], [{"predict": ["X"], "output": "X"}],
                     [{"predict": ["A"], "output": "A"}, {"predict": ["B", "A"], "output": "A"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate_predictions(rows, self.catalog)

    def test_truncated_worker_output_does_not_replace_existing_result(self):
        (self.root / "0.csv").write_text("id,title\n0,first\n1,second\n")
        (self.root / "0.json").write_text('[{"output": "A", "predict": ["A"]}]')
        result = self.root / "final.json"
        result.write_text("previous result")
        with self.assertRaisesRegex(ValueError, "Expected 2 prediction rows"):
            merge(self.root, result, [0], verify_counts=True)
        self.assertEqual(result.read_text(), "previous result")
