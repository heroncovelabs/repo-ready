"""Parse HTTP ``Accept-Language`` headers and pick the best supported locale.

Pure standard library.  :func:`parse_accept_language` turns a header such as
``"fr-CH, fr;q=0.9, en;q=0.8, *;q=0.5"`` into :class:`LanguageRange` items.
Tags are validated against a basic RFC 5646 shape (alphabetic primary subtag
of 1-8 letters, then alphanumeric subtags of 1-8 characters) and lowercased;
the wildcard ``*`` is allowed.  Each item may carry only a ``q`` weight in
``0..1`` with at most three decimals.  Empty list elements are skipped, as
RFC 9110 allows.

:func:`select_locale` matches the ranges against supported locales using
RFC 4647 basic filtering, case-insensitively:

- an exact range match is preferred over a prefix match (the range is a
  prefix of the locale, e.g. ``en`` matches ``en-US``), which is preferred over
  the wildcard ``*``;
- the locale's weight is the ``q`` of its most specific matching range, and
  the locale is excluded when that weight is ``0``;
- the winner has the highest weight, then the longest matching range, then the
  earliest position in the header, then the earliest position in the supported
  list, so the result is deterministic.

When nothing is acceptable, the injected ``default`` is returned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["LanguageRange", "parse_accept_language", "select_locale"]

WILDCARD = "*"

_TAG_RE = re.compile(r"[a-z]{1,8}(?:-[a-z0-9]{1,8})*")
_Q_RE = re.compile(r"0(?:\.[0-9]{0,3})?|1(?:\.0{0,3})?")


@dataclass(frozen=True)
class LanguageRange:
    """One parsed item of an Accept-Language header.

    ``tag`` is lowercase (or ``*``), ``quality`` is in ``0..1`` and
    ``position`` is the item's index among the non-empty header items.
    """

    tag: str
    quality: float
    position: int


def _check_tag(raw: str, context: str) -> str:
    tag = raw.strip().lower()
    if tag == WILDCARD:
        return tag
    if not _TAG_RE.fullmatch(tag):
        raise ValueError(f"invalid language tag in {context!r}: {raw!r}")
    return tag


def parse_accept_language(header: str) -> list[LanguageRange]:
    """Parse ``header`` into ranges in header order.

    An empty or blank header yields an empty list.  Raises :class:`ValueError`
    for a non-string header, a malformed tag, an unknown or repeated parameter,
    or a q-value that is not a number in ``0..1`` with at most three decimals.
    """
    if not isinstance(header, str):
        raise ValueError(f"Accept-Language must be a string, got {header!r}")
    ranges: list[LanguageRange] = []
    for item in header.split(","):
        if not item.strip():
            continue
        parts = [part.strip() for part in item.split(";")]
        tag = _check_tag(parts[0], item.strip())
        quality = 1.0
        seen_q = False
        for param in parts[1:]:
            name, sep, value = param.partition("=")
            if not sep or name.strip().lower() != "q":
                raise ValueError(f"unsupported parameter in {item.strip()!r}")
            if seen_q:
                raise ValueError(f"repeated q parameter in {item.strip()!r}")
            value = value.strip()
            if not _Q_RE.fullmatch(value):
                raise ValueError(f"invalid q-value {value!r} in {item.strip()!r}")
            quality = float(value)
            seen_q = True
        ranges.append(LanguageRange(tag=tag, quality=quality, position=len(ranges)))
    return ranges


def _normalise_supported(supported: Iterable[str]) -> list[tuple[str, str]]:
    locales: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in supported:
        if not isinstance(raw, str):
            raise ValueError(f"supported locale must be a string, got {raw!r}")
        lower = raw.strip().lower()
        if lower == WILDCARD or not _TAG_RE.fullmatch(lower):
            raise ValueError(f"invalid supported locale: {raw!r}")
        if lower in seen:
            continue
        seen.add(lower)
        locales.append((raw.strip(), lower))
    if not locales:
        raise ValueError("at least one supported locale is required")
    return locales


def _match(locale: str, ranges: list[LanguageRange]) -> tuple[float, int, int] | None:
    """Return ``(quality, length, position)`` of the most specific match."""
    candidates: list[tuple[int, float, int, int]] = []
    for r in ranges:
        if r.tag == locale:
            rank = 2
        elif r.tag == WILDCARD:
            rank = 0
        elif locale.startswith(r.tag + "-"):
            rank = 1
        else:
            continue
        candidates.append((rank, r.quality, len(r.tag), r.position))
    if not candidates:
        return None
    rank, quality, length, position = max(
        candidates, key=lambda c: (c[0], c[1], c[2], -c[3])
    )
    return quality, length, position


def select_locale(
    header: str, supported: Iterable[str], *, default: str | None = None
) -> str | None:
    """Return the supported locale that best matches ``header``.

    Supported locales are returned as given (first occurrence wins among
    case-insensitive duplicates).  Raises :class:`ValueError` for a malformed
    header or supported list, or an empty supported list.  Returns ``default``
    when no locale is acceptable.
    """
    locales = _normalise_supported(supported)
    ranges = parse_accept_language(header)
    best: tuple[tuple[float, int, int, int], str] | None = None
    for index, (original, lower) in enumerate(locales):
        match = _match(lower, ranges)
        if match is None:
            continue
        quality, length, position = match
        if quality <= 0:
            continue
        key = (-quality, -length, position, index)
        if best is None or key < best[0]:
            best = (key, original)
    return best[1] if best is not None else default
