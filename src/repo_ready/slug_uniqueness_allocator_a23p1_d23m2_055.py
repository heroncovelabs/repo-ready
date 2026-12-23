"""Allocate URL-safe, lowercase ASCII slugs with deterministic numeric suffixes.

A slug matches ``^[a-z0-9]+(?:-[a-z0-9]+)*$``: lowercase ASCII letters and
digits, single hyphens between runs, no leading or trailing hyphen.

Collision rule: the first allocation of a base slug returns the base itself.
Each later allocation of the same base gets the smallest suffix ``-N`` with
``N >= 2`` that is not yet taken, so ``foo``, ``foo-2``, ``foo-3`` follow each
other in order. Reserved slugs take part in collisions too.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

__all__ = ["SlugAllocator", "slugify", "validate_slug"]

_SLUG_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def validate_slug(slug: str) -> str:
    """Return ``slug`` unchanged if it is a valid slug.

    Raises:
        TypeError: if ``slug`` is not a ``str``.
        ValueError: if ``slug`` is empty or contains anything other than
            lowercase ASCII letters, digits and single inner hyphens.
    """
    if not isinstance(slug, str):
        raise TypeError(f"slug must be a str, got {type(slug).__name__}")
    if slug == "":
        raise ValueError("slug must not be empty")
    if _SLUG_RE.fullmatch(slug) is None:
        raise ValueError(f"invalid slug: {slug!r}")
    return slug


def slugify(text: str) -> str:
    """Convert free text into a URL-safe lowercase ASCII slug.

    Accents are decomposed and stripped (``"Café"`` -> ``"cafe"``), every run of
    other characters becomes a single hyphen, and leading/trailing hyphens are
    removed.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        ValueError: if nothing usable remains (e.g. empty or only symbols).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    ascii_text = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    slug = _NON_ALNUM_RE.sub("-", ascii_text.lower()).strip("-")
    if slug == "":
        raise ValueError(f"text yields an empty slug: {text!r}")
    return slug


class SlugAllocator:
    """Hand out unique slugs, adding ``-N`` suffixes to resolve collisions.

    Args:
        reserved: slugs that are already in use. Each must be valid and unique.

    Raises:
        TypeError / ValueError: if a reserved slug is invalid or repeated.
    """

    def __init__(self, reserved: Iterable[str] = ()) -> None:
        self._taken: set[str] = set()
        for slug in reserved:
            self.reserve(slug)

    def __contains__(self, slug: object) -> bool:
        return slug in self._taken

    def __len__(self) -> int:
        return len(self._taken)

    def reserve(self, slug: str) -> str:
        """Mark a valid, not-yet-taken slug as used and return it.

        Raises:
            TypeError: if ``slug`` is not a ``str``.
            ValueError: if ``slug`` is invalid or already taken.
        """
        validate_slug(slug)
        if slug in self._taken:
            raise ValueError(f"slug already taken: {slug!r}")
        self._taken.add(slug)
        return slug

    def allocate(self, text: str) -> str:
        """Slugify ``text`` and return a slug not yet handed out or reserved.

        Raises:
            TypeError: if ``text`` is not a ``str``.
            ValueError: if ``text`` yields no usable slug. Nothing is reserved
                in that case.
        """
        base = slugify(text)
        candidate = base
        suffix = 2
        while candidate in self._taken:
            candidate = f"{base}-{suffix}"
            suffix += 1
        self._taken.add(candidate)
        return candidate
