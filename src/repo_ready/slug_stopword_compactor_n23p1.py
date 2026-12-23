"""Bounded-length lowercase ASCII URL slugs with optional stopword removal.

``compact_slug`` turns free text into words of ``a-z`` and ``0-9`` joined by
single hyphens:

* compatibility characters and accents are folded (``Café`` becomes ``cafe``);
* apostrophes are dropped, so ``don't`` stays one word (``dont``);
* every other character outside ``a-z0-9``, including non-ASCII letters with
  no ASCII decomposition, separates words;
* stopwords are removed only when the caller passes them, for example
  :data:`DEFAULT_STOPWORDS`;
* the result never exceeds ``max_length`` and never starts or ends with a
  hyphen.  Whole words are kept while they fit; only a first word that is
  longer than ``max_length`` on its own is cut.

The result is the empty string when no words remain.  Identical input always
yields identical output.  Only the standard library is used.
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

DEFAULT_MAX_LENGTH = 80
DEFAULT_STOPWORDS = frozenset(
    {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
)

_APOSTROPHES_RE = re.compile("['\u2018\u2019\u02bc]")
_WORD_RE = re.compile(r"[a-z0-9]+")


def compact_slug(
    text: str,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Iterable[str] = (),
) -> str:
    """Return a slug for ``text`` that is at most ``max_length`` characters.

    Each stopword is normalized like ``text`` and matched against whole words,
    so matching ignores case, accents and apostrophes.

    Raises ``ValueError`` when ``text`` is not a string, ``max_length`` is not
    a positive integer, ``stopwords`` is a single string, or a stopword is not
    a string holding exactly one word.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    excluded = _normalize_stopwords(stopwords)

    slug = ""
    for word in _words(text):
        if word in excluded:
            continue
        candidate = f"{slug}-{word}" if slug else word
        if len(candidate) > max_length:
            return slug or word[:max_length]
        slug = candidate
    return slug


def _words(text: str) -> list[str]:
    # Normalize again after case folding, which can reintroduce composed or
    # combining characters.
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKD", text).casefold())
    unmarked = "".join(c for c in folded if not unicodedata.category(c).startswith("M"))
    return _WORD_RE.findall(_APOSTROPHES_RE.sub("", unmarked))


def _normalize_stopwords(stopwords: Iterable[str]) -> frozenset[str]:
    if isinstance(stopwords, str):
        raise ValueError("stopwords must be an iterable of words, not a string")
    normalized = set()
    for stopword in stopwords:
        words = _words(stopword) if isinstance(stopword, str) else []
        if len(words) != 1:
            raise ValueError(f"stopword must be a single word: {stopword!r}")
        normalized.add(words[0])
    return frozenset(normalized)
