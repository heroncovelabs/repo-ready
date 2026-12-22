"""Allocate unique URL-safe slugs with deterministic numeric suffixes.

A slug is one or more runs of ``a-z`` and ``0-9`` joined by single hyphens.
:func:`slugify` derives one from free text, and :class:`SlugAllocator` hands
out each slug at most once: the first request for ``report`` gets ``report``,
later ones get ``report-2``, ``report-3`` and so on, skipping anything already
taken.  Results depend only on the configuration and the order of calls.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

DEFAULT_FALLBACK = "item"

_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SEPARATORS = re.compile(r"[^a-z0-9]+")


class SlugError(ValueError):
    """Raised for invalid input or when no slug fits within ``max_length``."""


def slugify(text: str, *, max_length: int | None = None) -> str:
    """Return the slug form of ``text``, or ``""`` if nothing usable remains.

    Text is case-folded and compatibility-decomposed, and combining marks are
    removed (``"Crème"`` becomes ``"creme"``).  Every run of other characters
    outside ``a-z0-9``, including letters with no ASCII decomposition, becomes
    a single hyphen.  Leading and trailing hyphens are dropped, also after
    truncation to ``max_length``.
    """
    if not isinstance(text, str):
        raise SlugError(f"text must be a string, got {type(text).__name__}")
    _check_max_length(max_length)
    # Decompose on both sides of casefold: each step can expose work for the other.
    folded = unicodedata.normalize(
        "NFKD", unicodedata.normalize("NFKD", text).casefold()
    )
    plain = "".join(
        char for char in folded if not unicodedata.category(char).startswith("M")
    )
    slug = _SEPARATORS.sub("-", plain).strip("-")
    return slug[:max_length].rstrip("-")


class SlugAllocator:
    """Hand out slugs that are unique for the lifetime of the instance.

    ``reserved`` lists slugs that are already taken.  ``fallback`` is used for
    text that has no usable characters.  ``max_length`` bounds every allocated
    slug, suffix included, by shortening the part before the suffix.
    """

    def __init__(
        self,
        reserved: Iterable[str] = (),
        *,
        max_length: int | None = None,
        fallback: str = DEFAULT_FALLBACK,
    ) -> None:
        _check_max_length(max_length)
        _check_slug(fallback, "fallback")
        if max_length is not None and len(fallback) > max_length:
            raise SlugError(f"fallback {fallback!r} exceeds max_length {max_length}")
        if isinstance(reserved, str):
            raise SlugError("reserved must be an iterable of slugs, not a string")
        self._max_length = max_length
        self._fallback = fallback
        self._taken: set[str] = set()
        # Lowest suffix not yet tried per base; lower ones stay taken forever.
        self._next_suffix: dict[str, int] = {}
        for slug in reserved:
            self.reserve(slug)

    def __contains__(self, slug: object) -> bool:
        return slug in self._taken

    def reserve(self, slug: str) -> None:
        """Mark ``slug`` as taken; reserving it again has no effect.

        The value must already be a slug.  It is not rewritten, and it may be
        longer than ``max_length`` (for example, a slug issued under old rules).
        """
        _check_slug(slug, "reserved slug")
        self._taken.add(slug)

    def allocate(self, text: str) -> str:
        """Return a new slug for ``text`` and mark it as taken.

        Raises :class:`SlugError` if ``text`` is not a string or if
        ``max_length`` leaves no room for the next suffix.
        """
        base = slugify(text, max_length=self._max_length) or self._fallback
        candidate = base
        if candidate in self._taken:
            number = self._next_suffix.get(base, 2)
            candidate = self._suffixed(base, number)
            while candidate in self._taken:
                number += 1
                candidate = self._suffixed(base, number)
            self._next_suffix[base] = number + 1
        self._taken.add(candidate)
        return candidate

    def _suffixed(self, base: str, number: int) -> str:
        suffix = f"-{number}"
        if self._max_length is None:
            return base + suffix
        room = self._max_length - len(suffix)
        if room < 1:
            raise SlugError(
                f"no unique slug for {base!r} fits max_length {self._max_length}"
            )
        return base[:room].rstrip("-") + suffix


def allocate_slugs(
    texts: Iterable[str],
    *,
    reserved: Iterable[str] = (),
    max_length: int | None = None,
    fallback: str = DEFAULT_FALLBACK,
) -> tuple[str, ...]:
    """Return one unique slug per item of ``texts``, in input order."""
    if isinstance(texts, str):
        raise SlugError("texts must be an iterable of strings, not a string")
    allocator = SlugAllocator(reserved, max_length=max_length, fallback=fallback)
    return tuple(allocator.allocate(text) for text in texts)


def _check_max_length(max_length: int | None) -> None:
    if max_length is None:
        return
    if type(max_length) is not int or max_length < 1:
        raise SlugError(f"max_length must be a positive integer, got {max_length!r}")


def _check_slug(value: str, label: str) -> None:
    if not isinstance(value, str) or not _SLUG.fullmatch(value):
        raise SlugError(f"{label} is not a valid slug: {value!r}")
