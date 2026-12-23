"""Parse ``Accept-Language`` headers and pick the best supported locale.

The header grammar follows RFC 9110 section 12.5.4: a comma-separated list of
language ranges (RFC 4647 basic ranges or ``*``), each with an optional
``;q=`` weight between ``0`` and ``1`` with at most three decimals.  Empty
list elements are ignored; anything else that does not fit the grammar raises
:class:`AcceptLanguageError`.  Tags are compared case-insensitively.  When a
range is repeated, its first occurrence wins.

Selection
---------
Each supported locale takes its weight from the first of these that applies:

1. a range equal to the locale;
2. the longest range that is a prefix of it (``en`` covers ``en-US``);
3. a range with a positive weight that extends it (``en-US`` falls back to
   ``en``), preferring the highest weight, then the earliest range;
4. the ``*`` range.

A weight of ``0`` excludes a locale.  Exclusion only flows downwards:
``en-US;q=0`` does not exclude ``en``.  Acceptable locales are ranked by
weight, then header position of the matching range, then match kind (in the
order above), then position in ``supported``, so results are deterministic.

Only the Python standard library is used.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "AcceptLanguageError",
    "LanguagePreference",
    "parse_accept_language",
    "select_locale",
]

_TAG = r"[A-Za-z]{1,8}(?:-[A-Za-z0-9]{1,8})*"
_TAG_RE = re.compile(_TAG)
_ELEMENT_RE = re.compile(
    rf"(?P<range>\*|{_TAG})"
    r"(?:[ \t]*;[ \t]*[Qq]=(?P<q>0(?:\.[0-9]{0,3})?|1(?:\.0{0,3})?))?"
)

_EXACT, _PREFIX, _FALLBACK, _WILDCARD = range(4)


class AcceptLanguageError(ValueError):
    """Raised when an ``Accept-Language`` header is malformed."""


@dataclass(frozen=True)
class LanguagePreference:
    """One language range from a header and its weight."""

    language_range: str
    quality: float


def parse_accept_language(header: str) -> list[LanguagePreference]:
    """Parse ``header`` into preferences, highest weight first.

    Equal weights keep their header order.  Ranges keep the spelling used in
    the header, and ranges weighted ``0`` are included.  A blank header yields
    an empty list.

    Raises:
        TypeError: ``header`` is not a ``str``.
        AcceptLanguageError: an element does not match the grammar.
    """
    return sorted(_parse(header), key=lambda preference: -preference.quality)


def _parse(header: str) -> list[LanguagePreference]:
    """Return the distinct preferences of ``header`` in header order."""
    if not isinstance(header, str):
        raise TypeError(f"header must be a str, got {type(header).__name__}")
    preferences: list[LanguagePreference] = []
    seen: set[str] = set()
    for raw in header.split(","):
        element = raw.strip(" \t")
        if not element:
            continue
        match = _ELEMENT_RE.fullmatch(element)
        if match is None:
            raise AcceptLanguageError(f"invalid Accept-Language element: {element!r}")
        language_range = match["range"]
        if language_range.lower() in seen:
            continue
        seen.add(language_range.lower())
        quality = 1.0 if match["q"] is None else float(match["q"])
        preferences.append(LanguagePreference(language_range, quality))
    return preferences


def _supported_tags(supported: Iterable[str]) -> dict[str, str]:
    """Map lower-cased tags to the caller's first spelling, in caller order."""
    if isinstance(supported, (str, bytes)):
        raise TypeError("supported must be an iterable of tags, not a single string")
    tags: dict[str, str] = {}
    for tag in supported:
        if not isinstance(tag, str):
            raise TypeError(f"supported tags must be str, got {type(tag).__name__}")
        if _TAG_RE.fullmatch(tag) is None:
            raise ValueError(f"invalid supported language tag: {tag!r}")
        tags.setdefault(tag.lower(), tag)
    if not tags:
        raise ValueError("supported must contain at least one language tag")
    return tags


def _match(tag: str, ranges: dict[str, tuple[int, float]]) -> tuple[float, int, int] | None:
    """Return ``(quality, position, kind)`` for the lower-cased ``tag``.

    ``ranges`` maps each lower-cased range to ``(position, quality)``.
    """
    subtags = tag.split("-")
    for size in range(len(subtags), 0, -1):
        found = ranges.get("-".join(subtags[:size]))
        if found is not None:
            position, quality = found
            return quality, position, _EXACT if size == len(subtags) else _PREFIX

    extensions = [
        (-quality, position)
        for language_range, (position, quality) in ranges.items()
        if quality > 0 and language_range.startswith(tag + "-")
    ]
    if extensions:
        negated, position = min(extensions)
        return -negated, position, _FALLBACK

    if "*" in ranges:
        position, quality = ranges["*"]
        return quality, position, _WILDCARD
    return None


def select_locale(
    header: str | None,
    supported: Iterable[str],
    default: str | None = None,
) -> str | None:
    """Return the supported locale that best satisfies ``header``.

    Args:
        header: The ``Accept-Language`` value, or ``None`` when absent.
        supported: Language tags the application offers, in order of
            preference for breaking ties.
        default: Returned when the header is absent or blank, or accepts no
            supported locale.  It must be one of ``supported``; it is returned
            even if the header excludes it.

    Returns:
        The matching tag as spelled in ``supported``, else ``default``.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: ``supported`` is empty or holds an invalid tag, or
            ``default`` is not supported.
        AcceptLanguageError: ``header`` is malformed.
    """
    tags = _supported_tags(supported)
    if default is not None:
        if not isinstance(default, str):
            raise TypeError(f"default must be a str, got {type(default).__name__}")
        if default.lower() not in tags:
            raise ValueError(f"default is not a supported tag: {default!r}")
        default = tags[default.lower()]
    if header is None:
        return default

    ranges = {
        preference.language_range.lower(): (position, preference.quality)
        for position, preference in enumerate(_parse(header))
    }
    candidates = []
    for index, (lowered, tag) in enumerate(tags.items()):
        matched = _match(lowered, ranges)
        if matched is None:
            continue
        quality, position, kind = matched
        if quality > 0:
            candidates.append((-quality, position, kind, index, tag))
    return min(candidates)[-1] if candidates else default
