"""Character and token n-gram sets with deterministic Jaccard similarity.

Text is normalized (NFKC, casefolded, whitespace collapsed) before n-grams are
built.  Invalid inputs raise ``TypeError`` or ``ValueError``.  Standard library
only.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "char_ngrams",
    "char_jaccard",
    "jaccard",
    "normalize_text",
    "token_jaccard",
    "token_ngrams",
    "tokenize",
]

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+")


def _check_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be a str")


def _check_n(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an int")
    if n < 1:
        raise ValueError("n must be >= 1")


def normalize_text(text: str) -> str:
    """NFKC-normalize, casefold, collapse whitespace and strip."""
    _check_text(text)
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def tokenize(text: str) -> list[str]:
    """Split normalized text into word tokens (alphanumerics and ``_``)."""
    return _TOKEN.findall(normalize_text(text))


def char_ngrams(text: str, n: int = 3) -> frozenset[str]:
    """Set of character n-grams of the normalized text.

    Text shorter than ``n`` yields an empty set.
    """
    _check_n(n)
    norm = normalize_text(text)
    return frozenset(norm[i : i + n] for i in range(len(norm) - n + 1))


def token_ngrams(text: str, n: int = 1) -> frozenset[tuple[str, ...]]:
    """Set of token n-grams (tuples) of the normalized text."""
    _check_n(n)
    toks = tokenize(text)
    return frozenset(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))


def jaccard(a: frozenset | set, b: frozenset | set) -> float:
    """Jaccard similarity of two sets; two empty sets score 1.0."""
    if not isinstance(a, (set, frozenset)) or not isinstance(b, (set, frozenset)):
        raise TypeError("arguments must be sets")
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def char_jaccard(a: str, b: str, n: int = 3) -> float:
    """Jaccard similarity of character n-gram sets."""
    return jaccard(char_ngrams(a, n), char_ngrams(b, n))


def token_jaccard(a: str, b: str, n: int = 1) -> float:
    """Jaccard similarity of token n-gram sets."""
    return jaccard(token_ngrams(a, n), token_ngrams(b, n))
