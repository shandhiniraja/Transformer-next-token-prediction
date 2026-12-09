"""Word-level tokenizer with a frequency-based vocabulary.

Pipeline:  raw text -> clean_text -> tokenize -> vocabulary -> integer IDs
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
NEWLINE_TOKEN = "<nl>"  # keeps the line structure of plays/poems
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, NEWLINE_TOKEN]

# A token is either a run of letters/digits/apostrophes (a word, e.g. "don't")
# (a leading apostrophe is allowed, e.g. "'tis"), or a single punctuation
# character, or our newline marker.
_TOKEN_PATTERN = re.compile(r"<nl>|'?[a-z0-9]+(?:'[a-z]+)*|[^\sa-z0-9]")


def clean_text(text: str) -> str:
    """Normalise raw text.

    - unify line endings (important for files edited on Windows)
    - lower-case
    - replace line breaks by the special <nl> token
    - collapse repeated spaces
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.lower()
    text = re.sub(r"\n+", " <nl> ", text)  # one marker per paragraph/line group
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Split cleaned text into word/punctuation tokens."""
    return _TOKEN_PATTERN.findall(text)


class Tokenizer:
    """Maps tokens <-> integer IDs."""

    def __init__(self, token_to_id: dict[str, int] | None = None):
        self.token_to_id: dict[str, int] = token_to_id or {}
        self.id_to_token: dict[int, str] = {i: t for t, i in self.token_to_id.items()}

    # ------------------------------------------------------------------ build
    @classmethod
    def build_from_tokens(
        cls, tokens: Iterable[str], max_vocab_size: int = 5000, min_freq: int = 2
    ) -> "Tokenizer":
        """Create a vocabulary from the most frequent tokens."""
        counts = Counter(tokens)
        vocab = list(SPECIAL_TOKENS)
        for token, freq in counts.most_common():
            if token in SPECIAL_TOKENS:
                continue
            if freq < min_freq or len(vocab) >= max_vocab_size:
                break
            vocab.append(token)
        return cls({tok: idx for idx, tok in enumerate(vocab)})

    # ----------------------------------------------------------------- basics
    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    def encode(self, text: str, clean: bool = True) -> list[int]:
        """Text -> list of token IDs (unknown words become <unk>)."""
        if clean:
            text = clean_text(text)
        return [self.token_to_id.get(tok, self.unk_id) for tok in tokenize(text)]

    def decode(self, ids: Iterable[int]) -> str:
        """List of token IDs -> readable text."""
        words = [self.id_to_token.get(int(i), UNK_TOKEN) for i in ids]
        return self.detokenize(words)

    @staticmethod
    def detokenize(tokens: list[str]) -> str:
        """Join tokens back into text with sensible spacing."""
        out: list[str] = []
        no_space_before = {".", ",", ";", ":", "!", "?", ")"}
        no_space_after = {"("}
        for tok in tokens:
            if tok == PAD_TOKEN:
                continue
            if tok == NEWLINE_TOKEN:
                out.append("\n")
                continue
            if not out or out[-1] == "\n" or out[-1] in no_space_after or tok in no_space_before:
                out.append(tok)
            else:
                out.append(" " + tok)
        return "".join(out)

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, int]:
        return dict(self.token_to_id)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.token_to_id, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Vocabulary file not found: {path}. Run `python train.py` first.")
        return cls(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    sample = "To be, or not to be: that is the question.\nWhether 'tis nobler..."
    tok = Tokenizer.build_from_tokens(tokenize(clean_text(sample)), min_freq=1)
    ids = tok.encode(sample)
    print("tokens:", tokenize(clean_text(sample)))
    print("ids   :", ids)
    print("text  :", tok.decode(ids))
