"""Character and token n-gram sets with deterministic Jaccard similarity.

Pure standard library.  Text is first normalized by :func:`normalize_text`:

- Unicode NFKC normalization, then :meth:`str.casefold`;
- every run of whitespace collapses to a single space and the ends are
  stripped.

:func:`char_ngrams` returns the set of length-``n`` substrings of the
normalized text.  :func:`token_ngrams` returns the set of length-``n`` tuples
of consecutive whitespace-separated tokens.  Texts shorter than ``n`` yield an
empty set.

:func:`jaccard` computes ``|A & B| / |A | B|``.  Two empty sets are identical,
so their similarity is ``1.0``; an empty set against a non-empty one scores
``0.0``.  :func:`text_jaccard` combines the pieces for two texts.

Invalid arguments raise :class:`ValueError` with a clear message.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Hashable, Set
from typing import TypeVar

__all__ = [
    "MODES",
    "char_ngrams",
    "jaccard",
    "normalize_text",
    "text_jaccard",
    "token_ngrams",
]

#: Supported comparison modes for :func:`text_jaccard`.
MODES = ("char", "token")

T = TypeVar("T", bound=Hashable)


def normalize_text(text: str) -> str:
    """Return ``text`` NFKC-normalized, casefolded and whitespace-collapsed.

    Raises :class:`ValueError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(folded.split())


def _validate_n(n: object) -> int:
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"n must be an integer, got {n!r}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    return n


def char_ngrams(text: str, n: int) -> frozenset[str]:
    """Return the set of character n-grams of the normalized ``text``.

    Raises :class:`ValueError` when ``text`` is not a string or ``n`` is not
    an integer of at least 1.
    """
    size = _validate_n(n)
    normalized = normalize_text(text)
    if len(normalized) < size:
        return frozenset()
    return frozenset(normalized[i : i + size] for i in range(len(normalized) - size + 1))


def token_ngrams(text: str, n: int) -> frozenset[tuple[str, ...]]:
    """Return the set of token n-grams of the normalized ``text``.

    Tokens are the whitespace-separated words of the normalized text.
    Raises :class:`ValueError` when ``text`` is not a string or ``n`` is not
    an integer of at least 1.
    """
    size = _validate_n(n)
    tokens = normalize_text(text).split()
    if len(tokens) < size:
        return frozenset()
    return frozenset(tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def jaccard(left: Set[T], right: Set[T]) -> float:
    """Return the Jaccard similarity of two sets, in ``[0.0, 1.0]``.

    Two empty sets score ``1.0``.  Raises :class:`ValueError` when either
    argument is not a set or frozenset.
    """
    if not isinstance(left, (set, frozenset)) or not isinstance(right, (set, frozenset)):
        raise ValueError("jaccard expects set or frozenset arguments")
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def text_jaccard(left: str, right: str, *, mode: str = "char", n: int = 3) -> float:
    """Return the n-gram Jaccard similarity of two texts.

    ``mode`` selects ``"char"`` (character n-grams) or ``"token"`` (token
    n-grams).  Raises :class:`ValueError` for an unknown mode, a non-string
    text or an invalid ``n``.
    """
    if mode == "char":
        return jaccard(char_ngrams(left, n), char_ngrams(right, n))
    if mode == "token":
        return jaccard(token_ngrams(left, n), token_ngrams(right, n))
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
