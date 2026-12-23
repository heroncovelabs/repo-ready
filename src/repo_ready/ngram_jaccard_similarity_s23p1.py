"""Character and token n-gram sets with deterministic Jaccard similarity.

Pure standard library.  Text is normalized first with :func:`normalize_text`:
Unicode NFKC folding, case folding, and collapsing of all whitespace runs to a
single space with leading and trailing whitespace removed.

- :func:`char_ngrams` returns the set of substrings of length ``n`` of the
  normalized text.  Text shorter than ``n`` yields an empty set.
- :func:`token_ngrams` tokenizes the normalized text into word tokens (runs of
  Unicode word characters) and returns the set of ``n``-tuples of consecutive
  tokens.  Fewer than ``n`` tokens yields an empty set.
- :func:`jaccard` computes ``|A & B| / |A | B|`` for two sets.  Two empty sets
  are identical and score ``1.0``; an empty set against a non-empty one scores
  ``0.0``.
- :func:`jaccard_similarity` combines the above for two texts.

Invalid arguments (non-string text, non-integer or non-positive ``n``, unknown
``kind``, non-set inputs to :func:`jaccard`) raise :class:`ValueError`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Set

__all__ = [
    "KINDS",
    "char_ngrams",
    "jaccard",
    "jaccard_similarity",
    "normalize_text",
    "token_ngrams",
    "tokenize",
]

#: Supported n-gram kinds for :func:`jaccard_similarity`.
KINDS = ("char", "token")

_TOKEN_RE = re.compile(r"\w+")
_WHITESPACE_RE = re.compile(r"\s+")


def _check_text(text: object, field: str) -> str:
    if not isinstance(text, str):
        raise ValueError(f"{field} must be a string, got {type(text).__name__}")
    return text


def _check_n(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"n must be an integer, got {n!r}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    return n


def normalize_text(text: str) -> str:
    """Return ``text`` NFKC-normalized, case-folded and whitespace-collapsed.

    Raises :class:`ValueError` when ``text`` is not a string.
    """
    value = _check_text(text, "text")
    folded = unicodedata.normalize("NFKC", value).casefold()
    return _WHITESPACE_RE.sub(" ", folded).strip()


def tokenize(text: str) -> list[str]:
    """Return the word tokens of the normalized ``text``, in order."""
    return _TOKEN_RE.findall(normalize_text(text))


def char_ngrams(text: str, n: int) -> frozenset[str]:
    """Return the set of length-``n`` substrings of the normalized ``text``.

    Raises :class:`ValueError` for a non-string ``text`` or an ``n`` that is
    not a positive integer.
    """
    size = _check_n(n)
    normalized = normalize_text(text)
    if len(normalized) < size:
        return frozenset()
    return frozenset(normalized[i : i + size] for i in range(len(normalized) - size + 1))


def token_ngrams(text: str, n: int) -> frozenset[tuple[str, ...]]:
    """Return the set of ``n``-tuples of consecutive word tokens of ``text``.

    Raises :class:`ValueError` for a non-string ``text`` or an ``n`` that is
    not a positive integer.
    """
    size = _check_n(n)
    tokens = tokenize(text)
    if len(tokens) < size:
        return frozenset()
    return frozenset(tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def jaccard(left: Set[object], right: Set[object]) -> float:
    """Return the Jaccard similarity of two sets, in ``[0.0, 1.0]``.

    Two empty sets score ``1.0``; exactly one empty set scores ``0.0``.
    Raises :class:`ValueError` when either argument is not a set or frozenset.
    """
    if not isinstance(left, Set) or not isinstance(right, Set):
        raise ValueError("jaccard arguments must be sets")
    if not left and not right:
        return 1.0
    union = len(left | right)
    return len(left & right) / union


def jaccard_similarity(text_a: str, text_b: str, *, kind: str = "char", n: int = 3) -> float:
    """Return the Jaccard similarity of the ``n``-gram sets of two texts.

    ``kind`` is ``"char"`` for character n-grams or ``"token"`` for token
    n-grams.  Raises :class:`ValueError` for an unknown ``kind`` or invalid
    text or ``n`` values.
    """
    if kind == "char":
        grams = char_ngrams
    elif kind == "token":
        grams = token_ngrams
    else:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return jaccard(grams(text_a, n), grams(text_b, n))
