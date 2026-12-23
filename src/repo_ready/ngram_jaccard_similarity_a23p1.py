"""Character and token n-gram sets with Jaccard similarity over normalized text.

Text is normalized before any n-grams are taken: Unicode NFKC normalization,
case folding, and collapsing every run of whitespace into a single space with
leading and trailing whitespace removed.  Tokens are the maximal runs of word
characters (``\\w+``) in the normalized text, so punctuation never forms part of
a token.

When a non-empty sequence is shorter than ``n`` the whole sequence becomes the
single n-gram, so short inputs still compare meaningfully instead of collapsing
to the empty set.  Empty input yields the empty set, and the Jaccard similarity
of two empty sets is defined as ``1.0`` (identical inputs always score ``1.0``).

All functions are pure and deterministic; invalid arguments raise ``TypeError``
or ``ValueError`` rather than being coerced.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Set

DEFAULT_CHAR_N = 3
DEFAULT_TOKEN_N = 1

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
    """Return ``text`` NFKC-normalized, case-folded and whitespace-collapsed."""
    folded = unicodedata.normalize("NFKC", _require_text(text)).casefold()
    return _WHITESPACE_RE.sub(" ", folded).strip()


def tokenize(text: str) -> tuple[str, ...]:
    """Return the word tokens of the normalized ``text`` in order."""
    return tuple(_TOKEN_RE.findall(normalize_text(text)))


def char_ngrams(text: str, n: int = DEFAULT_CHAR_N) -> frozenset[str]:
    """Return the set of character n-grams of the normalized ``text``."""
    size = _require_n(n)
    normalized = normalize_text(text)
    if not normalized:
        return frozenset()
    if len(normalized) < size:
        return frozenset({normalized})
    return frozenset(
        normalized[i : i + size] for i in range(len(normalized) - size + 1)
    )


def token_ngrams(text: str, n: int = DEFAULT_TOKEN_N) -> frozenset[tuple[str, ...]]:
    """Return the set of token n-grams (as tuples) of the normalized ``text``."""
    size = _require_n(n)
    tokens = tokenize(text)
    if not tokens:
        return frozenset()
    if len(tokens) < size:
        return frozenset({tokens})
    return frozenset(tokens[i : i + size] for i in range(len(tokens) - size + 1))


def jaccard(left: Set[object], right: Set[object]) -> float:
    """Return ``|left & right| / |left | right|``, or ``1.0`` if both are empty."""
    for name, value in (("left", left), ("right", right)):
        if not isinstance(value, Set):
            raise TypeError(f"{name} must be a set, got {type(value).__name__}")
    union = len(left | right)
    if union == 0:
        return 1.0
    return len(left & right) / union


def char_jaccard(left: str, right: str, n: int = DEFAULT_CHAR_N) -> float:
    """Return the Jaccard similarity of the character n-grams of two texts."""
    _require_text(left, "left")
    _require_text(right, "right")
    return jaccard(char_ngrams(left, n), char_ngrams(right, n))


def token_jaccard(left: str, right: str, n: int = DEFAULT_TOKEN_N) -> float:
    """Return the Jaccard similarity of the token n-grams of two texts."""
    _require_text(left, "left")
    _require_text(right, "right")
    return jaccard(token_ngrams(left, n), token_ngrams(right, n))
