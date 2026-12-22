"""Generate bounded-length lowercase ASCII URL slugs.

:func:`slugify` turns arbitrary text into a URL slug: the text is Unicode
NFKD-normalized, non-ASCII characters are dropped, everything that is not a
letter or digit becomes a separator, the result is lowercased and joined with
single hyphens.  Optional stopwords are removed, and the slug is truncated to
a maximum length on a word boundary so it never ends with a hyphen.

The output is deterministic: the same input always yields the same slug, and
the result only ever contains ``[a-z0-9-]`` (or is empty).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

DEFAULT_MAX_LENGTH = 60
DEFAULT_SEPARATOR = "-"

#: Small English stopword set used when ``stopwords=True``.
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "in",
        "into",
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


class SlugError(ValueError):
    """Raised for invalid slug inputs."""


def _validate_text(text: str) -> str:
    if not isinstance(text, str):
        raise SlugError(f"text must be a string, got {type(text).__name__}")
    return text


def _validate_max_length(max_length: int) -> int:
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise SlugError(
            f"max_length must be an int, got {type(max_length).__name__}"
        )
    if max_length < 1:
        raise SlugError(f"max_length must be >= 1, got {max_length}")
    return max_length


def _validate_separator(separator: str) -> str:
    if not isinstance(separator, str):
        raise SlugError(
            f"separator must be a string, got {type(separator).__name__}"
        )
    if not separator:
        raise SlugError("separator must be a non-empty string")
    return separator


def _normalize_stopwords(stopwords: Iterable[str] | None) -> frozenset[str]:
    if stopwords is None:
        return frozenset()
    if isinstance(stopwords, str):
        raise SlugError("stopwords must be an iterable of strings, not a string")
    try:
        items = tuple(stopwords)
    except TypeError:
        raise SlugError("stopwords must be an iterable of strings") from None
    normalized: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            raise SlugError(
                f"stopwords must contain strings, got {type(item).__name__}"
            )
        word = item.strip().lower()
        if word:
            normalized.add(word)
    return frozenset(normalized)


def tokenize(text: str) -> tuple[str, ...]:
    """Return the lowercase ASCII alphanumeric tokens of ``text``.

    Accented characters are folded to their ASCII base (``"Café"`` ->
    ``"cafe"``); characters with no ASCII equivalent are dropped.  Raises
    :class:`SlugError` for non-strings.
    """
    _validate_text(text)
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    tokens: list[str] = []
    current: list[str] = []
    for char in ascii_text:
        if char.isalnum():
            current.append(char.lower())
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tuple(tokens)


def truncate_slug(
    slug: str,
    max_length: int = DEFAULT_MAX_LENGTH,
    separator: str = DEFAULT_SEPARATOR,
) -> str:
    """Truncate ``slug`` to at most ``max_length`` characters.

    Truncation happens on a word boundary when possible, so the result never
    ends with ``separator``.  A single word longer than ``max_length`` is cut
    hard.  Raises :class:`SlugError` for invalid arguments.
    """
    _validate_text(slug)
    _validate_max_length(max_length)
    _validate_separator(separator)
    if len(slug) <= max_length:
        return slug
    cut = slug[:max_length]
    if cut.endswith(separator):
        return cut.rstrip(separator)
    if separator in cut:
        head = cut.rsplit(separator, 1)[0].rstrip(separator)
        if head:
            return head
    return cut.rstrip(separator)


def slugify(
    text: str,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Iterable[str] | None = None,
    use_default_stopwords: bool = False,
    separator: str = DEFAULT_SEPARATOR,
) -> str:
    """Return a bounded-length lowercase ASCII slug for ``text``.

    ``stopwords`` is an optional iterable of extra words to drop;
    ``use_default_stopwords`` additionally drops :data:`DEFAULT_STOPWORDS`.
    Stopwords are matched case-insensitively against whole tokens.  The slug
    is truncated to ``max_length`` characters and never ends with
    ``separator``.  Text with no usable characters yields ``""``.

    Raises :class:`SlugError` for non-string text, a non-positive or
    non-integer ``max_length``, an empty ``separator``, or malformed
    ``stopwords``.
    """
    _validate_text(text)
    _validate_max_length(max_length)
    _validate_separator(separator)
    extra = _normalize_stopwords(stopwords)
    blocked = extra | DEFAULT_STOPWORDS if use_default_stopwords else extra

    tokens = [token for token in tokenize(text) if token not in blocked]
    slug = separator.join(tokens)
    return truncate_slug(slug, max_length=max_length, separator=separator)


def slugify_many(
    texts: Iterable[str],
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stopwords: Iterable[str] | None = None,
    use_default_stopwords: bool = False,
    separator: str = DEFAULT_SEPARATOR,
) -> tuple[str, ...]:
    """Return :func:`slugify` applied to each item of ``texts``, in order."""
    if isinstance(texts, str):
        raise SlugError("texts must be an iterable of strings, not a string")
    try:
        items = tuple(texts)
    except TypeError:
        raise SlugError("texts must be an iterable of strings") from None
    return tuple(
        slugify(
            item,
            max_length=max_length,
            stopwords=stopwords,
            use_default_stopwords=use_default_stopwords,
            separator=separator,
        )
        for item in items
    )
