"""Character and token n-gram sets with deterministic Jaccard similarity.

Pure standard library. Text is first normalized by ``normalize_text``:

- Unicode NFKC normalization,
- case folding (``str.casefold``),
- every run of whitespace collapsed to a single space and surrounding
  whitespace removed.

Character n-grams are taken over the normalized string. Token n-grams are taken
over the sequence of ``\\w+`` tokens of the normalized string, and are tuples of
token strings.

Jaccard similarity of two sets ``A`` and ``B`` is ``|A & B| / |A | B|``. When
both sets are empty the similarity is ``0.0`` (no evidence of similarity), so
that two empty texts are never reported as duplicates.

All functions are pure and deterministic: the same inputs always produce the
same outputs, independent of hash seeds or iteration order.
"""

from __future__ import annotations

import re
import unicodedata
from typing import AbstractSet, Hashable, Literal

__all__ = [
    "char_ngrams",
    "jaccard",
    "jaccard_similarity",
    "normalize_text",
    "token_ngrams",
    "tokenize",
]

Mode = Literal["char", "token"]

_TOKEN_RE = re.compile(r"\w+")
_MODES: tuple[str, ...] = ("char", "token")


def _validate_n(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return n


def _validate_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return text


def normalize_text(text: str) -> str:
    """Return ``text`` in canonical form: NFKC, casefolded, whitespace collapsed."""
    checked = _validate_text(text)
    folded = unicodedata.normalize("NFKC", checked).casefold()
    return " ".join(folded.split())


def tokenize(text: str) -> tuple[str, ...]:
    """Return the ``\\w+`` tokens of the normalized text, in order."""
    return tuple(_TOKEN_RE.findall(normalize_text(text)))


def char_ngrams(text: str, n: int) -> frozenset[str]:
    """Return the set of character n-grams of the normalized text.

    Text shorter than ``n`` characters yields an empty set.
    """
    size = _validate_n(n)
    normalized = normalize_text(text)
    return frozenset(
        normalized[i : i + size] for i in range(len(normalized) - size + 1)
    )


def token_ngrams(text: str, n: int) -> frozenset[tuple[str, ...]]:
    """Return the set of token n-grams (tuples of tokens) of the normalized text.

    Text with fewer than ``n`` tokens yields an empty set.
    """
    size = _validate_n(n)
    tokens = tokenize(text)
    return frozenset(
        tokens[i : i + size] for i in range(len(tokens) - size + 1)
    )


def jaccard(left: AbstractSet[Hashable], right: AbstractSet[Hashable]) -> float:
    """Return the Jaccard similarity of two sets; ``0.0`` when both are empty."""
    if not isinstance(left, (set, frozenset)):
        raise TypeError(f"left must be a set or frozenset, got {type(left).__name__}")
    if not isinstance(right, (set, frozenset)):
        raise TypeError(f"right must be a set or frozenset, got {type(right).__name__}")
    union_size = len(left | right)
    if union_size == 0:
        return 0.0
    return len(left & right) / union_size


def jaccard_similarity(
    text_a: str,
    text_b: str,
    *,
    mode: Mode = "char",
    n: int = 3,
) -> float:
    """Return the Jaccard similarity of two texts over their n-gram sets.

    ``mode`` selects ``"char"`` (character n-grams) or ``"token"`` (token
    n-grams). Raises ``ValueError`` for an unknown mode or ``n < 1`` and
    ``TypeError`` for non-string texts or a non-int ``n``.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    if mode == "char":
        return jaccard(char_ngrams(text_a, n), char_ngrams(text_b, n))
    return jaccard(token_ngrams(text_a, n), token_ngrams(text_b, n))
