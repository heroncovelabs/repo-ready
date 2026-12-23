"""Build bounded-length lowercase ASCII URL slugs.

Pure standard library. ``compact_slug`` turns free text into a slug made of
``a-z`` and ``0-9`` words joined by single hyphens:

- Text is case-folded and compatibility-decomposed, and combining marks are
  dropped, so accented letters keep their base letter (``é`` becomes ``e``).
- Apostrophes are removed without splitting the word (``don't`` -> ``dont``).
- Every other character outside ``a-z0-9`` (punctuation, whitespace, symbols
  and letters with no ASCII decomposition) separates words.
- Words listed in the optional ``stopwords`` are removed.
- The result is at most ``max_length`` characters. Whole words are kept while
  they fit; only a first word that is too long on its own is cut mid-word.

The slug never starts or ends with a hyphen. It is empty when no words remain.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

__all__ = ["DEFAULT_MAX_LENGTH", "compact_slug"]

DEFAULT_MAX_LENGTH = 80

_APOSTROPHES_RE = re.compile("['\u2018\u2019\u02bc]")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    """Split ``text`` into lowercase ASCII words."""
    decomposed = unicodedata.normalize("NFKD", text)
    # Decompose again: case folding can introduce new composed characters.
    folded = unicodedata.normalize("NFKD", decomposed.casefold())
    unmarked = "".join(
        char for char in folded if not unicodedata.category(char).startswith("M")
    )
    return _WORD_RE.findall(_APOSTROPHES_RE.sub("", unmarked))


def _stopword_set(stopwords: Iterable[str]) -> set[str]:
    """Normalise ``stopwords`` the same way as the text being slugged."""
    if isinstance(stopwords, (str, bytes)):
        raise TypeError("stopwords must be an iterable of strings, not a single string")
    result: set[str] = set()
    for stopword in stopwords:
        if not isinstance(stopword, str):
            raise TypeError(f"stopword must be a string, got {type(stopword).__name__}")
        words = _words(stopword)
        if len(words) != 1:
            raise ValueError(f"stopword must contain exactly one word: {stopword!r}")
        result.add(words[0])
    return result


def compact_slug(
    text: str,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Iterable[str] | None = None,
) -> str:
    """Return a lowercase ASCII URL slug for ``text``.

    Args:
        text: The text to slug.
        max_length: Maximum length of the slug, at least 1.
        stopwords: Words to remove, matched as whole words after the same
            normalisation as ``text``. ``None`` removes nothing.

    Returns:
        The slug, or ``""`` when no words remain.

    Raises:
        TypeError: If ``text`` is not a string, ``max_length`` is not an
            integer, or ``stopwords`` is not an iterable of strings.
        ValueError: If ``max_length`` is less than 1, or a stopword does not
            contain exactly one word.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError(f"max_length must be an integer, got {type(max_length).__name__}")
    if max_length < 1:
        raise ValueError(f"max_length must be at least 1, got {max_length}")
    excluded = set() if stopwords is None else _stopword_set(stopwords)

    words = [word for word in _words(text) if word not in excluded]
    if not words:
        return ""
    slug = words[0][:max_length]
    for word in words[1:]:
        candidate = f"{slug}-{word}"
        if len(candidate) > max_length:
            break
        slug = candidate
    return slug
