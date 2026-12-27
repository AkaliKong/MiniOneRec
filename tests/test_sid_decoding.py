"""Exercise constrained SID generation with a context-sensitive tokenizer."""

import io
import json
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

import evaluate


def make_tokenizer():
    # A standalone header starts with one token for " ###". Inside the prompt
    # it starts with two tokens for "##" and "#".
    tokens = ["<unk>", "<s>", "</s>", "Ġ", "#", "Ġ#", "Ġ##", "Ġ###", "##", "Ċ", ":", "A", "B"]
    merges = [("Ġ", "#"), ("Ġ#", "#"), ("Ġ##", "#"), ("#", "#")]
    backend = Tokenizer(models.BPE(dict(zip(tokens, range(len(tokens)))), merges, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, add_prefix_space=True, bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    )


class SidDecodingTests(unittest.TestCase):
    def test_targets_include_the_newline_and_one_eos_without_bos(self):
        from LogitProcessor import SidPrefixConstraint

        tokenizer = make_tokenizer()
        constraint = SidPrefixConstraint(tokenizer, ["A\ta", "AB\tb", "AB\tduplicate"])
        for text in ["A\n", "AB\n"]:
            target = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            for i, token in enumerate(target):
                self.assertIn(token, constraint(0, target[:i]))
            self.assertEqual(constraint(0, target), [])
        self.assertEqual(constraint(1, [tokenizer.bos_token_id]), [])
        with self.assertRaisesRegex(ValueError, "Missing SID at line 2"):
            SidPrefixConstraint(tokenizer, ["A\ta", "\tmissing"])
        with self.assertRaisesRegex(ValueError, "Empty SID catalog"):
            SidPrefixConstraint(tokenizer, [])

    def test_beams_follow_catalog_even_when_response_header_tokenization_changes(self):
        tokenizer = make_tokenizer()
        self.assertEqual(tokenizer.tokenize("###"), ["Ġ###"])
        self.assertEqual(tokenizer.tokenize("\n\n###")[-2:], ["##", "#"])
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, bos_token_id=1, eos_token_id=2,
        ))
        catalog = io.StringIO("AA\tfirst\nAB\tsecond\nAA\tduplicate\n")
        rows = io.StringIO("history_item_sid,item_sid\n['AA'],AB\n['ABAB'],AA\n")
        output = io.StringIO()
        with (
            patch.object(evaluate, "device", "cpu"),
            patch.object(evaluate.AutoTokenizer, "from_pretrained", return_value=tokenizer),
            patch.object(evaluate.AutoModelForCausalLM, "from_pretrained", return_value=model),
            patch("evaluate.open", side_effect=[catalog, output]),
            patch.object(output, "close"),
        ):
            evaluate.main(base_model="llama-test", category="Books", test_data_path=rows,
                          batch_size=2, num_beams=2, max_new_tokens=6)
            predictions = json.loads(output.getvalue())
        self.assertEqual(len(predictions), 2)
        for row in predictions:
            self.assertCountEqual(row["predict"], ["AA", "AB"])


if __name__ == "__main__":
    unittest.main()
