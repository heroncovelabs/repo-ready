"""Bounded lowercase ASCII URL slug generation with optional stopword removal.

``make_slug`` converts arbitrary text into a URL slug: accents are folded to
ASCII, the result is lowercased, every run of characters outside ``[a-z0-9]``
(punctuation, whitespace, symbols) becomes a single hyphen, and the slug is
bounded to ``max_length`` characters without ever ending in a hyphen.  When a
collection of stopwords is supplied, matching words are dropped before the
slug is assembled.

Output is deterministic and only the standard library is used.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection

__all__ = [
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_STOPWORDS",
    "make_slug",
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

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SEPARATOR = "-"


def _fold_to_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return decomposed.encode("ascii", "ignore").decode("ascii")


def make_slug(
    text: str,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Collection[str] | None = None,
) -> str:
    """Return a lowercase ASCII slug of ``text`` no longer than ``max_length``.

    Args:
        text: Source text. Non-ASCII letters are folded (``"Café"`` -> ``"cafe"``)
            and characters with no ASCII equivalent are dropped.
        max_length: Maximum length of the returned slug; must be at least 1.
            Words are kept whole when possible; a single word longer than the
            limit is cut to fit.  The result never ends with a hyphen.
        stopwords: Words to drop, compared case-insensitively against whole
            words of ``text``.  ``None`` (the default) removes nothing; pass
            :data:`DEFAULT_STOPWORDS` for the built-in English list.

    Returns:
        The slug, or ``""`` when no ASCII letters or digits remain.

    Raises:
        TypeError: If ``text`` is not a ``str``, ``max_length`` is not an
            ``int`` (booleans are rejected), or ``stopwords`` contains a
            non-``str`` item.
        ValueError: If ``max_length`` is less than 1.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError(
            f"max_length must be an int, not {type(max_length).__name__}"
        )
    if max_length < 1:
        raise ValueError(f"max_length must be at least 1, got {max_length}")

    dropped: frozenset[str] = frozenset()
    if stopwords is not None:
        for word in stopwords:
            if not isinstance(word, str):
                raise TypeError(
                    f"stopwords must contain only str, found {type(word).__name__}"
                )
        dropped = frozenset(word.lower() for word in stopwords)

    tokens = _TOKEN_RE.findall(_fold_to_ascii(text).lower())
    if dropped:
        tokens = [token for token in tokens if token not in dropped]

    slug = ""
    for token in tokens:
        candidate = token if not slug else slug + _SEPARATOR + token
        if len(candidate) <= max_length:
            slug = candidate
            continue
        if not slug:
            slug = token[:max_length]
        break

    return slug.rstrip(_SEPARATOR)
