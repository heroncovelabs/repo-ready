"""Allocate unique URL-safe slugs with deterministic numeric suffixes.

:func:`slugify` turns arbitrary text into a lowercase ASCII slug made of
``a-z`` and ``0-9`` runs joined by single hyphens.  Accents are removed,
compatibility characters are folded (``ß`` becomes ``ss``) and every other
character, including letters with no ASCII form, separates words.

:class:`SlugAllocator` hands out each slug at most once: the first request for
a slug gets it unchanged and later collisions get ``-2``, ``-3`` and so on,
using the smallest suffix that is still free.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_SEPARATOR_RUN = re.compile(r"[^a-z0-9]+")
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_FIRST_SUFFIX = 2


class SlugError(ValueError):
    """Raised for input that cannot be turned into or used as a slug."""


def slugify(text: str) -> str:
    """Return the slug for ``text`` without considering collisions.

    Raises :class:`SlugError` if ``text`` is not a string or contains nothing
    that maps to an ASCII letter or digit.
    """
    if not isinstance(text, str):
        raise SlugError(f"text must be a string, got {type(text).__name__}")
    folded = unicodedata.normalize("NFKD", text).casefold()
    # Casefolding can introduce composed characters, so decompose once more.
    decomposed = unicodedata.normalize("NFKD", folded)
    unaccented = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    slug = _SEPARATOR_RUN.sub("-", unaccented).strip("-")
    if not slug:
        raise SlugError(f"text has no ASCII letters or digits: {text!r}")
    return slug


class SlugAllocator:
    """Allocate slugs that are unique among all those it has seen."""

    def __init__(self, existing: Iterable[str] = ()) -> None:
        """Reserve the ``existing`` slugs so they are never allocated.

        Duplicates are ignored.  Raises :class:`SlugError` if ``existing`` is
        not an iterable of well-formed slugs (a single string is rejected).
        """
        if isinstance(existing, (str, bytes)) or not isinstance(existing, Iterable):
            raise SlugError("existing must be an iterable of slugs")
        self._taken: set[str] = set()
        self._next_suffix: dict[str, int] = {}
        for slug in existing:
            if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
                raise SlugError(f"existing entry is not a valid slug: {slug!r}")
            self._taken.add(slug)

    def allocate(self, text: str) -> str:
        """Return a new unique slug for ``text`` and reserve it.

        Raises :class:`SlugError` as :func:`slugify` does; a failed call
        reserves nothing.
        """
        base = slugify(text)
        slug = base
        if slug in self._taken:
            # Slugs are never released, so lower suffixes stay taken.
            suffix = self._next_suffix.get(base, _FIRST_SUFFIX)
            while (slug := f"{base}-{suffix}") in self._taken:
                suffix += 1
            self._next_suffix[base] = suffix + 1
        self._taken.add(slug)
        return slug


def allocate_slugs(
    texts: Iterable[str], existing: Iterable[str] = ()
) -> tuple[str, ...]:
    """Return one unique slug per item of ``texts``, in input order.

    Slugs in ``existing`` are treated as already taken.  Raises
    :class:`SlugError` for invalid input, including a single string passed as
    ``texts``.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Iterable):
        raise SlugError("texts must be an iterable of strings")
    allocator = SlugAllocator(existing)
    return tuple(allocator.allocate(text) for text in texts)
