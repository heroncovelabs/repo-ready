"""Character and token n-gram sets with Jaccard similarity over normalized text.

Text is normalized before n-grams are extracted:

- Unicode NFKC normalization (so full-width and compatibility characters
  compare equal to their canonical forms);
- case folding (``"Straße"`` and ``"STRASSE"`` normalize identically);
- every run of whitespace collapsed to a single space, with leading and
  trailing whitespace removed.

Tokens are maximal runs of word characters (``\\w+``) in the normalized text,
so punctuation never contributes to token n-grams.

When the normalized text (or token list) is non-empty but shorter than ``n``,
the whole text (or token tuple) is used as a single n-gram; this keeps short
distinct inputs from collapsing into identical empty sets.  Empty input yields
an empty set.

The Jaccard similarity of two sets is ``|A & B| / |A | B|``; two empty sets
are defined to be identical (``1.0``).  All functions are pure and use only
the standard library, so identical inputs always produce identical outputs.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Hashable, Set
from typing import TypeVar

__all__ = [
    "char_jaccard",
    "char_ngrams",
    "jaccard",
    "normalize_text",
    "sorted_ngrams",
    "token_jaccard",
    "token_ngrams",
    "tokenize",
]

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"\w+")

_GramT = TypeVar("_GramT", str, tuple[str, ...])


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _require_n(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return n


def normalize_text(text: str) -> str:
    """Return ``text`` NFKC-normalized, case-folded and whitespace-collapsed."""
    _require_text(text, "text")
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _WHITESPACE_RE.sub(" ", folded).strip()


def tokenize(text: str) -> list[str]:
    """Return the word tokens of the normalized ``text`` in order."""
    return _TOKEN_RE.findall(normalize_text(text))


def char_ngrams(text: str, n: int = 3) -> frozenset[str]:
    """Return the set of character n-grams of the normalized ``text``."""
    n = _require_n(n)
    normalized = normalize_text(text)
    if not normalized:
        return frozenset()
    if len(normalized) < n:
        return frozenset({normalized})
    return frozenset(normalized[i : i + n] for i in range(len(normalized) - n + 1))


def token_ngrams(text: str, n: int = 1) -> frozenset[tuple[str, ...]]:
    """Return the set of token n-grams (as tuples) of the normalized ``text``."""
    n = _require_n(n)
    tokens = tokenize(text)
    if not tokens:
        return frozenset()
    if len(tokens) < n:
        return frozenset({tuple(tokens)})
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def sorted_ngrams(ngrams: Set[_GramT]) -> list[_GramT]:
    """Return ``ngrams`` as a sorted list for deterministic display."""
    if not isinstance(ngrams, Set):
        raise TypeError(f"ngrams must be a set, got {type(ngrams).__name__}")
    return sorted(ngrams)


def jaccard(left: Set[Hashable], right: Set[Hashable]) -> float:
    """Return ``|left & right| / |left | right|``; two empty sets score ``1.0``."""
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
