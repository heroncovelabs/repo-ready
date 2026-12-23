"""Bounded-length lowercase ASCII URL slugs with optional stopword removal.

Accents are folded to ASCII, punctuation separates words, words are joined
with single hyphens and the result never starts or ends with a hyphen.
Invalid input raises ``TypeError`` or ``ValueError``.  Standard library only.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional

__all__ = ["DEFAULT_MAX_LENGTH", "DEFAULT_STOPWORDS", "slugify"]

DEFAULT_MAX_LENGTH = 60
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {"a", "an", "and", "the", "of", "to", "in", "on", "for", "is", "at", "or"}
)

_NON_WORD = re.compile(r"[^a-z0-9]+")


def _words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text)
    ascii_text = folded.encode("ascii", "ignore").decode("ascii").lower()
    return [w for w in _NON_WORD.split(ascii_text) if w]


def slugify(
    text: str,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Optional[Iterable[str]] = None,
) -> str:
    """Return a slug of at most ``max_length`` characters.

    ``stopwords`` is an iterable of words to drop (case-insensitive); ``None``
    or empty keeps every word.  Raises ``ValueError`` if no slug characters
    remain.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError("max_length must be an int")
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    stop: frozenset[str] = frozenset()
    if stopwords is not None:
        if isinstance(stopwords, (str, bytes)):
            raise TypeError("stopwords must be an iterable of str, not a str")
        items = list(stopwords)
        for item in items:
            if not isinstance(item, str):
                raise TypeError("stopwords must contain only str")
        stop = frozenset(item.lower() for item in items)
    words = [w for w in _words(text) if w not in stop]
    slug = "-".join(words)[:max_length].rstrip("-")
    if not slug:
        raise ValueError("text produces an empty slug")
    return slug
