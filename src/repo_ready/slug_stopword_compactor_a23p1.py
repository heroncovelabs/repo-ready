"""Bounded-length lowercase ASCII URL slugs with optional stopword removal.

``slugify`` turns free text into a URL slug such as ``quick-brown-fox``:

* Accented letters are folded to ASCII via NFKD decomposition; characters with
  no ASCII equivalent are dropped.
* Apostrophes are removed so ``don't`` becomes ``dont``; every other run of
  non-alphanumeric characters acts as a single word boundary.
* Words found in ``stopwords`` (compared case-insensitively after the same
  ASCII folding) are dropped.  If *every* word is a stopword the unfiltered
  words are kept, so meaningful input never collapses to an empty slug.
* The slug is cut at a word boundary to at most ``max_length`` characters.  A
  first word longer than the limit is hard-truncated.  The result never starts
  or ends with a hyphen and never contains consecutive hyphens.

Input with no alphanumeric content yields ``""``.  Output depends only on the
arguments, so identical input always gives identical output.  Only the
standard library is used.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

__all__ = [
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_STOPWORDS",
    "slugify",
]

DEFAULT_MAX_LENGTH = 80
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

_APOSTROPHES_RE = re.compile(r"['’]")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    """Split ``text`` into lowercase ASCII alphanumeric words."""
    text = _APOSTROPHES_RE.sub("", text)
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return _WORD_RE.findall(folded.lower())


def _normalize_stopwords(stopwords: Iterable[str]) -> frozenset[str]:
    if isinstance(stopwords, (str, bytes)):
        raise TypeError("stopwords must be an iterable of strings, not a single string")
    try:
        items = list(stopwords)
    except TypeError:
        raise TypeError(
            f"stopwords must be an iterable of strings, got {type(stopwords).__name__}"
        ) from None
    normalized: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"stopwords must contain only strings, got {type(item).__name__}")
        words = _words(item)
        if len(words) != 1:
            raise ValueError(f"stopword must normalize to exactly one word: {item!r}")
        normalized.add(words[0])
    return frozenset(normalized)


def _truncate(words: list[str], max_length: int) -> str:
    slug = words[0][:max_length]
    for word in words[1:]:
        candidate = f"{slug}-{word}"
        if len(candidate) > max_length:
            break
        slug = candidate
    return slug


def slugify(
    text: str,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Iterable[str] | None = None,
) -> str:
    """Return a lowercase ASCII slug of ``text`` at most ``max_length`` long.

    ``stopwords`` is ``None`` (keep every word) or an iterable of single-word
    strings to drop, for example :data:`DEFAULT_STOPWORDS`.

    Raises ``TypeError`` if ``text`` is not a string, ``max_length`` is not an
    integer, or ``stopwords`` is not an iterable of strings.  Raises
    ``ValueError`` if ``max_length`` is less than 1 or a stopword does not
    normalize to exactly one word.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError(f"max_length must be an int, got {type(max_length).__name__}")
    if max_length < 1:
        raise ValueError(f"max_length must be at least 1, got {max_length}")
    blocked: frozenset[str] = frozenset() if stopwords is None else _normalize_stopwords(stopwords)

    words = _words(text)
    if not words:
        return ""
    kept = [word for word in words if word not in blocked]
    return _truncate(kept or words, max_length)
