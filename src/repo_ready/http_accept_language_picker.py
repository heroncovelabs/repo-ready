"""Pick a supported locale from an HTTP ``Accept-Language`` header.

Pure standard library. Parsing follows RFC 9110 section 12.5.4 and matching
follows the RFC 4647 "lookup" scheme, extended so that a short range such as
``en`` also selects a more specific locale such as ``en-GB``.

Parsing rules:

- Tags and the ``q`` parameter name are case-insensitive.
- A missing weight means ``q=1``.
- Malformed list elements (bad tag, bad or out-of-range weight, unknown
  parameter) are skipped; the rest of the header is still used.
- When a range is repeated, only its first occurrence counts.

Matching rules:

- Ranges are tried by descending weight. At equal weight, explicit ranges come
  before ``*`` and otherwise keep header order.
- Each range is tried as an exact match, then as a prefix of a supported locale
  (``en`` selects ``en-GB``), then truncated subtag by subtag (``en-US`` selects
  ``en``). Truncation never selects a sibling: ``en-US`` does not select
  ``en-GB``.
- For exact, prefix and ``*`` matches, the most specific range covering a
  locale sets its weight, so ``en, en-GB;q=0.1`` does not give ``en-GB`` the
  weight of ``en``.
- A locale whose most specific covering range has ``q=0`` is never selected by
  matching. The ``default`` is the caller's choice and is returned unfiltered.
- When several locales satisfy the same step, the one listed first in
  ``supported`` wins.

Supported locales may use ``_`` or ``-`` as separator and are returned exactly
as the caller spelled them.
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator, NamedTuple

__all__ = ["LanguagePreference", "parse_accept_language", "pick_locale"]

_RANGE_RE = re.compile(r"\*|[A-Za-z]{1,8}(?:-[A-Za-z0-9]{1,8})*")
_WEIGHT_RE = re.compile(r"[Qq]=(0(?:\.[0-9]{0,3})?|1(?:\.0{0,3})?)")
_OWS = " \t"


class LanguagePreference(NamedTuple):
    """One language range (lower-cased) and its weight from 0.0 to 1.0."""

    tag: str
    q: float


def parse_accept_language(header: str | None) -> list[LanguagePreference]:
    """Return the preferences in ``header``, most preferred first.

    Entries with ``q=0`` are kept (they mean "not acceptable") and sort last.
    ``None`` and an empty header give an empty list.
    """
    if header is None:
        return []
    weights: dict[str, float] = {}
    for element in header.split(","):
        parts = [part.strip(_OWS) for part in element.split(";")]
        if len(parts) > 2 or _RANGE_RE.fullmatch(parts[0]) is None:
            continue
        q = 1.0
        if len(parts) == 2:
            match = _WEIGHT_RE.fullmatch(parts[1])
            if match is None:
                continue
            q = float(match.group(1))
        weights.setdefault(parts[0].lower(), q)
    # The sort is stable, so equal keys keep their header order.
    ordered = sorted(weights.items(), key=lambda item: (-item[1], item[0] == "*"))
    return [LanguagePreference(tag, q) for tag, q in ordered]


def pick_locale(
    header: str | None,
    supported: Iterable[str],
    default: str | None = None,
) -> str | None:
    """Return the best locale in ``supported`` for ``header``, else ``default``.

    ``supported`` must be an ordered iterable of locale tags, most preferred by
    the server first; do not pass a ``set``, whose order is not stable.
    Raises ``TypeError`` when it is a single string and ``ValueError`` when an
    entry is not a well-formed locale tag.
    """
    locales = _index_supported(supported)
    preferences = parse_accept_language(header)
    weights = {preference.tag: preference.q for preference in preferences}

    # For each range, the first supported locale whose weight that range sets.
    governed: dict[str, str] = {}
    for tag, locale in locales.items():
        covering = _covering_range(tag, weights)
        if covering is not None:
            governed.setdefault(covering, locale)

    for tag, q in preferences:
        if q == 0:
            break
        if tag != "*" and tag in locales:
            return locales[tag]
        if tag in governed:
            return governed[tag]
        if tag == "*":
            continue
        for shorter in _truncations(tag):
            covering = _covering_range(shorter, weights)
            if shorter in locales and (covering is None or weights[covering] > 0):
                return locales[shorter]
    return default


def _index_supported(supported: Iterable[str]) -> dict[str, str]:
    """Map normalized tags to the caller's spelling, preserving order."""
    if isinstance(supported, str):
        raise TypeError("supported must be an iterable of locale tags, not a string")
    locales: dict[str, str] = {}
    for locale in supported:
        tag = locale.replace("_", "-") if isinstance(locale, str) else ""
        if tag == "*" or _RANGE_RE.fullmatch(tag) is None:
            raise ValueError(f"invalid supported locale: {locale!r}")
        locales.setdefault(tag.lower(), locale)
    return locales


def _truncations(tag: str) -> Iterator[str]:
    """Yield successively shorter forms of ``tag`` (RFC 4647 section 3.4)."""
    subtags = tag.split("-")[:-1]
    while subtags:
        # A single-character subtag only introduces what follows it.
        if len(subtags[-1]) > 1:
            yield "-".join(subtags)
        subtags.pop()


def _covering_range(tag: str, weights: dict[str, float]) -> str | None:
    """Return the most specific range in ``weights`` that covers ``tag``."""
    subtags = tag.split("-")
    for length in range(len(subtags), 0, -1):
        prefix = "-".join(subtags[:length])
        if prefix in weights:
            return prefix
    return "*" if "*" in weights else None
