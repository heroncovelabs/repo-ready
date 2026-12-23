"""Allocate unique, URL-safe, lowercase ASCII slugs.

:func:`slugify` turns text into a slug made of ``a-z`` and ``0-9`` words joined
by single hyphens.  Accented letters are reduced to their base letter through
Unicode NFKD decomposition; every other character outside ``a-z0-9`` (including
letters without a decomposition, such as ``ß``) separates words.

:class:`SlugAllocator` and :func:`allocate_slugs` keep slugs unique: the first
claim of a slug gets it unchanged and later claims get ``-2``, ``-3`` and so on,
using the lowest suffix that is still free.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_SEPARATORS = re.compile(r"[^a-z0-9]+")
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_FIRST_SUFFIX = 2


class SlugError(ValueError):
    """Raised for input that cannot be used to allocate a slug."""


def slugify(text: str) -> str:
    """Return the slug for ``text`` without any uniqueness suffix.

    Raises :class:`SlugError` if ``text`` is not a string or contains nothing
    that can appear in a slug.
    """
    if not isinstance(text, str):
        raise SlugError(f"text must be a string, got {type(text).__name__}")
    decomposed = unicodedata.normalize("NFKD", text)
    base = "".join(char for char in decomposed if not unicodedata.combining(char))
    slug = _SEPARATORS.sub("-", base.lower()).strip("-")
    if not slug:
        raise SlugError(f"text has no ASCII letters or digits: {text!r}")
    return slug


class SlugAllocator:
    """Hand out slugs that never repeat within one allocator."""

    def __init__(self, existing: Iterable[str] = ()) -> None:
        """Reserve the ``existing`` slugs so they are never allocated.

        Raises :class:`SlugError` if ``existing`` is not an iterable of valid
        slugs.  Repeated entries are allowed.
        """
        self._used: set[str] = set()
        self._next_suffix: dict[str, int] = {}
        for slug in _items(existing, "existing"):
            if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
                raise SlugError(f"existing entry is not a valid slug: {slug!r}")
            self._used.add(slug)

    def allocate(self, text: str) -> str:
        """Return a new unique slug for ``text`` and reserve it.

        Raises :class:`SlugError` as :func:`slugify` does; a failed call
        reserves nothing.
        """
        base = slugify(text)
        slug = base
        if slug in self._used:
            suffix = self._next_suffix.get(base, _FIRST_SUFFIX)
            while (slug := f"{base}-{suffix}") in self._used:
                suffix += 1
            self._next_suffix[base] = suffix + 1
        self._used.add(slug)
        return slug


def allocate_slugs(
    texts: Iterable[str], existing: Iterable[str] = ()
) -> tuple[str, ...]:
    """Return one unique slug per item of ``texts``, in input order.

    Raises :class:`SlugError` for invalid ``texts`` or ``existing`` values.
    """
    allocator = SlugAllocator(existing)
    return tuple(allocator.allocate(text) for text in _items(texts, "texts"))


def _items(values: Iterable[str], name: str) -> Iterable[str]:
    # A bare string is iterable but would be silently split into characters.
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise SlugError(f"{name} must be an iterable of strings")
    return values
