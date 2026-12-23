"""Character and token n-gram sets with deterministic Jaccard similarity.

Text is normalized before n-grams are extracted: Unicode NFKC normalization,
case folding, and collapsing of every run of whitespace into a single space
with leading and trailing whitespace removed.

- ``char_ngrams`` returns the set of length-``n`` substrings of the normalized
  text.
- ``token_ngrams`` returns the set of length-``n`` tuples of whitespace-separated
  tokens of the normalized text.
- ``jaccard`` returns ``|A & B| / |A | B|`` for two sets; two empty sets are
  defined to have similarity ``1.0``.
- ``jaccard_similarity`` ties the steps together for two texts.

Texts shorter than ``n`` yield an empty set.  All results are exact and
independent of hash seed or iteration order.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Hashable, Set

CHAR = "char"
TOKEN = "token"

_KINDS = frozenset({CHAR, TOKEN})


def normalize_text(text: str) -> str:
    """Return ``text`` in canonical form for n-gram extraction.

    Applies NFKC normalization, case folding, and whitespace collapsing.
    Raises ``TypeError`` when ``text`` is not a ``str``.
    """
    _require_text(text)
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(folded.split())


def char_ngrams(text: str, n: int) -> frozenset[str]:
    """Return the set of character ``n``-grams of the normalized ``text``.

    Raises ``TypeError`` for a non-``str`` text and ``ValueError`` when ``n``
    is not a positive integer.
    """
    _require_n(n)
    normalized = normalize_text(text)
    return frozenset(normalized[i : i + n] for i in range(len(normalized) - n + 1))


def token_ngrams(text: str, n: int) -> frozenset[tuple[str, ...]]:
    """Return the set of token ``n``-grams of the normalized ``text``.

    Tokens are the whitespace-separated words of the normalized text.  Each
    n-gram is a tuple of ``n`` consecutive tokens.  Raises ``TypeError`` for a
    non-``str`` text and ``ValueError`` when ``n`` is not a positive integer.
    """
    _require_n(n)
    tokens = normalize_text(text).split()
    return frozenset(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def jaccard(a: Set[Hashable], b: Set[Hashable]) -> float:
    """Return the Jaccard similarity of two sets, in the range ``[0.0, 1.0]``.

    Two empty sets have similarity ``1.0``.  Raises ``TypeError`` when either
    argument is not a set (``frozenset`` or ``set``).
    """
    if not isinstance(a, Set) or not isinstance(b, Set):
        raise TypeError("jaccard arguments must be sets")
    union = len(a | b)
    if union == 0:
        return 1.0
    return len(a & b) / union


def jaccard_similarity(text_a: str, text_b: str, *, kind: str = CHAR, n: int = 3) -> float:
    """Return the Jaccard similarity of the ``n``-gram sets of two texts.

    ``kind`` selects ``"char"`` (character n-grams) or ``"token"`` (token
    n-grams).  Raises ``ValueError`` for an unknown ``kind`` or an invalid
    ``n``, and ``TypeError`` for non-``str`` texts.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {sorted(_KINDS)}")
    extract = char_ngrams if kind == CHAR else token_ngrams
    return jaccard(extract(text_a, n), extract(text_b, n))


def _require_text(text: object) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be a str")


def _require_n(n: object) -> None:
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("n must be an integer")
    if n < 1:
        raise ValueError("n must be at least 1")
