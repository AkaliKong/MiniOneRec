import unittest

import torch

from LogitProcessor import ConstrainedLogitsProcessor


class ConstrainedScoresTest(unittest.TestCase):
    def test_preserves_log_probabilities_across_batches_and_beams(self):
        def allowed(batch, prefix):
            if prefix == [1, 2, 3]:
                return [1, 3] if batch == 0 else [0, 2]
            return [prefix[-1]]

        processor = ConstrainedLogitsProcessor(allowed, num_beams=2, base_model="qwen")
        prompts = torch.tensor([[0, 1, 2, 3]] * 4)
        scores = torch.tensor([[10., 1., 0., 3.], [1., 1., 0., 3.],
                               [2., 4., 1., 0.], [1., 3., 5., 2.]])
        original = scores.clone()
        expected = scores.log_softmax(-1)
        first = torch.tensor([[True, False, True, False]] * 2 + [[False, True, False, True]] * 2)
        torch.testing.assert_close(processor(prompts, scores), expected.masked_fill(first, -torch.inf))

        next_ids = torch.tensor([[1], [3], [0], [2]])
        second = torch.arange(4) != next_ids
        ids = torch.cat([prompts, next_ids], dim=1)
        torch.testing.assert_close(processor(ids, scores), expected.masked_fill(second, -torch.inf))
        torch.testing.assert_close(scores, original)

    def test_dead_prefix_with_and_without_eos(self):
        scores = torch.tensor([[0., 2., 1.]])
        for eos in (None, 0):
            with self.subTest(eos=eos):
                processor = ConstrainedLogitsProcessor(
                    lambda batch, prefix: [], num_beams=1, base_model="qwen", eos_token_id=eos
                )
                with self.assertWarns(UserWarning):
                    result = processor(torch.tensor([[1, 2, 3]]), scores)
                expected = torch.full_like(scores, -torch.inf)
                if eos is not None:
                    expected[:, eos] = scores.log_softmax(-1)[:, eos]
                torch.testing.assert_close(result, expected)
