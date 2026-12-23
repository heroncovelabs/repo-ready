"""Bounded lowercase ASCII URL slugs with punctuation and stopwords removed.

``compact_slug`` turns free text into a slug such as ``"quick-brown-fox"``:

* text is folded to ASCII (accents are decomposed and the remainder dropped),
  lowercased, and split on every run of characters outside ``[a-z0-9]``, so
  punctuation and whitespace never survive;
* optional stopwords (see :data:`DEFAULT_STOPWORDS`) are removed when passed in;
* whole words are kept while the slug stays within ``max_length``.  A single
  word longer than ``max_length`` is cut to fit.  The result never has leading,
  trailing or doubled hyphens.

Output is deterministic and only the standard library is used.  Invalid
arguments raise ``ValueError``.  Text with no ASCII letters or digits left
after stopword removal yields an empty string.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

__all__ = [
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_STOPWORDS",
    "compact_slug",
]

DEFAULT_MAX_LENGTH = 60
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)
SEPARATOR = "-"

_WORD_RE = re.compile(r"[a-z0-9]+")


def compact_slug(
    text: str,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Iterable[str] | None = None,
) -> str:
    """Return a lowercase ASCII slug of ``text`` no longer than ``max_length``.

    ``stopwords`` is an optional iterable of words to drop (matched
    case-insensitively against whole words); ``None`` keeps every word.
    Use ``DEFAULT_STOPWORDS`` for the built-in English list.

    Raises ``ValueError`` when ``text`` is not a string, ``max_length`` is not
    an integer of at least 1, or ``stopwords`` contains a non-string.
    """
    _validate_max_length(max_length)
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    stop = _normalize_stopwords(stopwords)
    words = [word for word in _words(text) if word not in stop]
    return _fit(words, max_length)


def _validate_max_length(max_length: int) -> None:
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError("max_length must be an integer")
    if max_length < 1:
        raise ValueError("max_length must be at least 1")


def _normalize_stopwords(stopwords: Iterable[str] | None) -> frozenset[str]:
    if stopwords is None:
        return frozenset()
    if isinstance(stopwords, str):
        raise ValueError("stopwords must be an iterable of strings, not a string")
    normalized: set[str] = set()
    for word in stopwords:
        if not isinstance(word, str):
            raise ValueError("stopwords must contain only strings")
        normalized.update(_words(word))
    return frozenset(normalized)


def _words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return _WORD_RE.findall(folded.lower())


def _fit(words: list[str], max_length: int) -> str:
    kept: list[str] = []
    length = 0
    for word in words:
        added = len(word) if not kept else len(word) + len(SEPARATOR)
        if length + added > max_length:
            break
        kept.append(word)
        length += added
    if not kept and words:
        return words[0][:max_length]
    return SEPARATOR.join(kept)
