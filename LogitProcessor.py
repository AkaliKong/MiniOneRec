import warnings
from typing import Callable, Iterable, List

import torch
from transformers.generation import LogitsProcessor
from transformers.utils import add_start_docstrings

from data import Tokenizer

LOGITS_PROCESSOR_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. [What are input IDs?](../glossary#input-ids)
        scores (`torch.FloatTensor` of shape `(batch_size, config.vocab_size)`):
            Prediction scores of a language modeling head. These can be logits for each vocabulary when not using beam
            search or log softmax for each vocabulary token when using beam search

    Return:
        `torch.FloatTensor` of shape `(batch_size, config.vocab_size)`: The processed prediction scores.

"""


class SidPrefixConstraint:
    """Allowed next tokens keyed only by the generated part of a semantic ID."""

    def __init__(self, tokenizer, catalog: Iterable[str]):
        encoder = Tokenizer(tokenizer)
        allowed = {}
        for line_no, line in enumerate(catalog, 1):
            # SidSFTDataset encodes the target separately from the prompt. A
            # standalone response header can tokenize differently in context.
            sid = line.split("\t", 1)[0].strip()
            if not sid:
                raise ValueError(f"Missing SID at line {line_no}")
            tokens = encoder.encode(sid + "\n", bos=False, eos=True)
            for i, token in enumerate(tokens):
                allowed.setdefault(tuple(tokens[:i]), set()).add(token)
        if not allowed:
            raise ValueError("Empty SID catalog")
        self.allowed = {prefix: sorted(ids) for prefix, ids in allowed.items()}

    def __call__(self, batch_id, input_ids):
        return self.allowed.get(tuple(input_ids), [])


class ConstrainedLogitsProcessor(LogitsProcessor):

    def __init__(
        self,
        prefix_allowed_tokens_fn: Callable[[int, List[int]], List[int]],
        num_beams: int,
        base_model: str = None,
        eos_token_id: int = None
    ):
        self._prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self._num_beams = num_beams
        self.count = 0
        self.base_model = base_model
        self.eos_token_id = eos_token_id
        # Only legacy callbacks keyed by the response header need prompt tokens.
        if self.base_model is None:
            self.prefix_index = 0
        elif self.base_model.lower().find("gpt2") > -1:
            self.prefix_index = 4
        else:
            self.prefix_index = 3

    
    @add_start_docstrings(LOGITS_PROCESSOR_INPUTS_DOCSTRING)
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores = torch.nn.functional.log_softmax(scores, dim=-1)
        mask = torch.full_like(scores, float('-inf'))
            
        for batch_id, beam_sent in enumerate(input_ids.view(-1, self._num_beams, input_ids.shape[-1])):
            for beam_id, sent in enumerate(beam_sent):
                length = self.count or self.prefix_index
                hash_key = sent[-length:].tolist() if length else []
                prefix_allowed_tokens = self._prefix_allowed_tokens_fn(batch_id, hash_key)

                if len(prefix_allowed_tokens) == 0:
                    warnings.warn(
                        f"No valid tokens found for hash_key {hash_key} at step {self.count}. "
                        f"This indicates the model generated an unexpected token. "
                    )
                    # Force EOS token to end invalid sequence
                    if self.eos_token_id is not None:
                        mask[batch_id * self._num_beams + beam_id, self.eos_token_id] = 0
                    continue 
                
                mask[batch_id * self._num_beams + beam_id, prefix_allowed_tokens] = 0

        self.count += 1

        scores = scores + mask
        return scores