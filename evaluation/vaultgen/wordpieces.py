"""MiniLM word-piece counting for the generation gate.

The retrieval harness embeds note bodies with all-MiniLM-L6-v2, whose
max_seq_length is 256 word-pieces; anything longer is silently truncated at
embedding time. Each note carries one concept per intra link, so a long body
could push past 256 and drop the very concepts the gate just accepted. That
failure would be invisible: the .md file would look complete and only the
embedding would be short.

The count uses the same tokenizer and arguments (add_special_tokens=True,
truncation=False) as the harness's truncation check in retrieval_harness.py.
"""

from __future__ import annotations

from functools import lru_cache

MINILM_MODEL = "all-MiniLM-L6-v2"

# all-MiniLM-L6-v2's max_seq_length; used if the model does not report one.
MAX_WORDPIECES = 256


@lru_cache(maxsize=1)
def _load() -> tuple[object, int]:
    from sentence_transformers import SentenceTransformer

    # CPU: only the tokenizer is used, and Ollama holds the GPU during generation.
    model = SentenceTransformer(MINILM_MODEL, device="cpu")
    limit = int(getattr(model, "max_seq_length", MAX_WORDPIECES) or MAX_WORDPIECES)
    return model[0].tokenizer, limit


def max_wordpieces() -> int:
    """The tokenizer's own limit, not this module's constant."""
    return _load()[1]


def count_wordpieces(text: str) -> int:
    """Word-pieces the harness would produce for `text`, special tokens
    included and truncation off -- identical call shape to the harness's
    truncation probe, so a count here equals a count there."""
    tokenizer, _ = _load()
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
