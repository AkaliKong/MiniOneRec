"""Regression tests for per-example targets, including a CPU-only GRPO batch."""

import csv
import json
import math
import pickle
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from trl import GRPOConfig

from data import SidDataset
from minionerec_trainer import ReReTrainer
from rl_utils import (
    build_rewards, build_rl_datasets, hierarchical_reward, ranking_reward,
    reward_dataset, rule_reward, sasrec_reward,
)


class RewardTests(unittest.TestCase):
    def test_shared_prompts_are_isolated_across_rows_tasks_and_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, targets in (("train", ["A", "B"]), ("valid", ["C", "D"])):
                with (root / split).open("w", newline="") as fp:
                    writer = csv.writer(fp)
                    writer.writerow(["history_item_title", "history_item_sid", "history_item_id", "item_sid"])
                    for idx, target in enumerate(targets):
                        writer.writerow(["['same']", "['same']", str([idx]), target])
            items = {key: {"title": "same", "description": "['same']"} for key in ("A", "B")}
            (root / "items").write_text(json.dumps(items))
            (root / "index").write_text(json.dumps({key: [key] for key in items}))
            legacy = SidDataset(root / "train")
            self.assertIn(legacy[0]["prompt"], legacy.prompt2history)
            self.assertFalse(hasattr(SidDataset(root / "train", legacy_lookups=False), "history2target"))
            train, valid = build_rl_datasets(
                root / "train", root / "valid", root / "items", root / "index", "test", -1, 42, "sasrec"
            )
            self.assertEqual(Counter(train["target"]), {"A\n": 4, "B\n": 4})
            self.assertEqual(Counter(valid["target"]), {"C\n": 1, "D\n": 1})
            self.assertEqual(len(set(train["prompt"])), 4)
            self.assertTrue(set(valid["prompt"]) <= set(train["prompt"]))
            for row in list(train) + list(valid):
                if row["history_ids"]:
                    self.assertEqual(row["history_ids"], [int(row["target"].strip() in {"B", "D"})])
            self.assertEqual(sum(bool(ids) for ids in train["history_ids"]), 4)

    def test_grouped_rewards_do_not_merge_identical_prompts(self):
        prompts = ["same"] * 6
        completions = ['"A"', "B", "A", "B", "A", "B"]
        targets = ["A\n"] * 2 + ["B\n"] * 2 + ["C\n"] * 2
        self.assertEqual(rule_reward(prompts, completions, targets), [1, 0, 0, 1, 0, 0])
        discount = 1 / math.log2(3)
        self.assertEqual(ranking_reward(2)(prompts, completions, targets),
                         [0, -discount / (1 + discount), -1 / (1 + discount), 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "complete generation groups"):
            ranking_reward(4)(prompts, completions, targets)
        with self.assertRaisesRegex(ValueError, "single example"):
            ranking_reward(2)(prompts[:2], completions[:2], ["A", "B"])
        with self.assertRaisesRegex(ValueError, "one reference"):
            rule_reward(prompts, completions, [])

    def test_semantic_embedding_and_gpr_rewards_follow_each_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = Path(tmp) / "catalog.txt"
            info.write_text("A\ta\t0\nB\tb\t1\nC\tc\t2\nC\td\t3\n")
            vectors = Path(tmp) / "vectors"
            vectors.write_bytes(pickle.dumps(torch.eye(4)))
            with patch("rl_utils.PartialState") as state:
                state.return_value.device = torch.device("cpu")
                semantic = build_rewards("semantic", 2, info, vectors, "")
            scores = semantic(["p"] * 4, ["A", "A", "C", "X"], ["A", "B", "C", "A"])
            self.assertEqual(scores.tolist(), [1.0, 0.0, 0.0, 0.0])
        first, second = "<a><b><c><d_0>", "<a><b><c><d_1>"
        hepo = hierarchical_reward({first, second, "[a][b][c]"})
        self.assertEqual(hepo(["p"] * 3, [first, first, "[a][x][c]"],
                              [first, second, "[a][b][c]"], [[]] * 3), [1.0, 0.5, 0.2])

    def test_sasrec_uses_item_ids_and_ignores_missing_histories(self):
        class Model:
            def forward_eval(self, seqs, lengths):
                self.inputs = (seqs.tolist(), lengths.tolist())
                return torch.tensor([0.1, 0.5, 0.3])  # SASRec squeezes a batch of one.

        model = Model()
        reward = sasrec_reward(model, {"A": 0, "B": 1, "C": 2}, 3, 2, "cpu")
        scores = reward(["p"] * 3, ["B", "A", "unknown"], ["A"] * 3, [[0, 1, 2], [], [0]])
        self.assertEqual(model.inputs, ([[1, 2]], [2]))
        self.assertEqual(scores.tolist(), [0.5, 0.0, 0.0])


class TrainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        vocab = {token: index for index, token in enumerate(
            ["[UNK]", "[EOS]", "[PAD]", "###", "Response", ":", "A", "B", "C", "D"]
        )}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
        )
        tok.save_pretrained(root)
        catalog = root / "info.txt"
        catalog.write_text("A\tFirst\t0\nB\tSecond\t1\nC\tThird\t2\nD\tFourth\t3\n")
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, eos_token_id=1, pad_token_id=2, bos_token_id=0,
        ))
        self.prompt = "### Response:\n"

        def split(values):
            return reward_dataset([[{"prompt": self.prompt, "completion": v + "\n"} for v in values]], seed=1)

        args = GRPOConfig(
            output_dir=str(root), use_cpu=True, bf16=False, report_to="none", num_generations=2,
            per_device_train_batch_size=4, per_device_eval_batch_size=4, max_completion_length=3,
            remove_unused_columns=True, gradient_checkpointing=False, disable_tqdm=True,
            max_steps=1, save_strategy="no", learning_rate=1e-4,
        )
        self.trainer = ReReTrainer(
            model=model, base_model=str(root), args=args, info_file=str(catalog),
            train_dataset=split("AB"), eval_dataset=split("CD"),
            reward_funcs=[rule_reward, ranking_reward(2)], beam_search=True,
            test_during_training=False,
        )

    def test_actual_sampler_generation_and_training_step(self):
        trainer = self.trainer
        for loader, labels in [(trainer.get_train_dataloader(), "AB"), (trainer.get_eval_dataloader(), "CD")]:
            batch = next(iter(loader))
            self.assertEqual([row["prompt"] for row in batch], [self.prompt] * 4)
            self.assertCountEqual([row["target"].strip() for row in batch], list(labels * 2))
            self.assertEqual(batch[0], batch[1])
            self.assertEqual(batch[2], batch[3])
        result = trainer.train()
        self.assertEqual(result.global_step, 1)
        self.assertTrue(math.isfinite(result.training_loss))
        self.assertTrue(math.isfinite(trainer.evaluate()["eval_loss"]))

    def test_add_gt_uses_group_boundaries_and_never_injects_into_validation(self):
        trainer = self.trainer
        trainer.add_gt = True
        trainer.beam_search = False
        # Distinct examples can share the same target, even within one batch.
        batch = [{"prompt": self.prompt, "target": "A\n"}] * 4

        def generate(ids, **kwargs):
            return torch.cat([ids, torch.full_like(ids[:, :1], 7)], dim=1)  # always predict B

        with patch.object(trainer.model, "generate", side_effect=generate):
            trainer.model.train()
            self.assertEqual(trainer._prepare_inputs(batch)["sliced_rewards"].gt(0).tolist(),
                             [False, True, False, True])
            trainer.model.eval()
            self.assertEqual(trainer._prepare_inputs(batch)["sliced_rewards"].tolist(), [0.0] * 4)

    def test_dynamic_sampling_selects_each_rows_target_only_during_training(self):
        trainer = self.trainer
        trainer.beam_search = False
        trainer.dynamic_sampling = True
        batch = [{"prompt": self.prompt, "target": t + "\n"} for t in "AABB"]

        def generate(ids, **kwargs):
            values = [8, 7, 6] * 2 if len(ids) == 6 else [8] * 4
            return torch.cat([ids, torch.tensor(values).view(-1, 1)], dim=1)

        with patch.object(trainer.model, "generate", side_effect=generate):
            trainer.model.train()
            inputs = trainer._prepare_inputs(batch)
            self.assertEqual(inputs["completion_ids"].flatten().tolist(), [6, 8, 7, 8])
            trainer.model.eval()
            inputs = trainer._prepare_inputs(batch)
            self.assertEqual(inputs["completion_ids"].flatten().tolist(), [8] * 4)

    def test_in_training_metrics_use_the_current_rows_targets(self):
        trainer = self.trainer
        trainer.test_during_training = True
        trainer.test_beam = 3
        batch = [{"prompt": self.prompt, "target": t + "\n"} for t in "AABB"]

        def generate(ids, generation_config, **kwargs):
            if generation_config is trainer.test_generation_config:
                self.assertFalse(kwargs["do_sample"])
                values = [6, 8, 9, 6, 7, 8]
            else:
                values = [6, 7, 6, 7]
            return torch.cat([ids.repeat_interleave(len(values) // len(ids), dim=0),
                              torch.tensor(values).view(-1, 1)], dim=1)

        with patch.object(trainer.model, "generate", side_effect=generate):
            trainer._prepare_inputs(batch)
        self.assertEqual(trainer._metrics["HR@3"], [1.0])
        self.assertAlmostEqual(trainer._metrics["NDCG@3"][0], (1 + 1 / math.log2(3)) / 2)
        self.assertNotIn("HR@5", trainer._metrics)
