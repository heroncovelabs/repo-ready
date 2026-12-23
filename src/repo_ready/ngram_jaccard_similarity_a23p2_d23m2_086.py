"""Character and token n-gram sets with Jaccard similarity over normalized text.

Text is normalized with Unicode NFKC, case folding and whitespace collapsing
before n-grams are extracted, so equivalent inputs always yield identical
n-gram sets and scores.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Set

__all__ = [
    "char_jaccard",
    "char_ngrams",
    "jaccard",
    "normalize_text",
    "token_jaccard",
    "token_ngrams",
    "tokenize",
]

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"\w+")


def _require_text(text: object, name: str = "text") -> str:
    if not isinstance(text, str):
        raise TypeError(f"{name} must be a str, got {type(text).__name__}")
    return text


def _require_n(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return n


def normalize_text(text: str) -> str:
    """Return ``text`` NFKC-normalized, case-folded, with whitespace collapsed."""
    folded = unicodedata.normalize("NFKC", _require_text(text)).casefold()
    return _WHITESPACE_RE.sub(" ", folded).strip()


def tokenize(text: str) -> list[str]:
    """Split normalized ``text`` into word tokens, dropping punctuation."""
    return _TOKEN_RE.findall(normalize_text(text))


def char_ngrams(text: str, n: int = 3) -> frozenset[str]:
    """Return the set of character n-grams of normalized ``text``.

    Non-empty text shorter than ``n`` yields a single gram holding the whole
    text, so short inputs still compare meaningfully. Empty text yields an
    empty set.
    """
    size = _require_n(n)
    normalized = normalize_text(text)
    if not normalized:
        return frozenset()
    if len(normalized) < size:
        return frozenset({normalized})
    return frozenset(normalized[i : i + size] for i in range(len(normalized) - size + 1))


def token_ngrams(text: str, n: int = 1) -> frozenset[tuple[str, ...]]:
    """Return the set of token n-grams (as tuples) of normalized ``text``.

    Text with fewer than ``n`` tokens yields a single gram holding all tokens.
    Text without tokens yields an empty set.
    """
    size = _require_n(n)
    tokens = tokenize(text)
    if not tokens:
        return frozenset()
    if len(tokens) < size:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def jaccard(left: Set[object], right: Set[object]) -> float:
    """Return ``|left & right| / |left | right|``; two empty sets score 1.0."""
    for name, value in (("left", left), ("right", right)):
        if not isinstance(value, Set):
            raise TypeError(f"{name} must be a set, got {type(value).__name__}")
    union = len(left | right)
    if union == 0:
        return 1.0
    return len(left & right) / union


def char_jaccard(left: str, right: str, n: int = 3) -> float:
    """Return the Jaccard similarity of the character n-grams of two texts."""
    _require_text(left, "left")
    _require_text(right, "right")
    return jaccard(char_ngrams(left, n), char_ngrams(right, n))


def token_jaccard(left: str, right: str, n: int = 1) -> float:
    """Return the Jaccard similarity of the token n-grams of two texts."""
    _require_text(left, "left")
    _require_text(right, "right")
    return jaccard(token_ngrams(left, n), token_ngrams(right, n))
