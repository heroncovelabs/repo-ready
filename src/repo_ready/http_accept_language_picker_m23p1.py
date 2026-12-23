"""Parse HTTP ``Accept-Language`` headers and pick the best supported locale.

Parsing is fail-closed: empty items, malformed tags, unknown parameters and
invalid q-values raise :class:`AcceptLanguageError`.  Output is deterministic:
ranges are ordered by descending q, ties broken by header position.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Optional, Sequence

__all__ = ["AcceptLanguageError", "LanguageRange", "parse_accept_language", "pick_locale"]

_TAG_RE = re.compile(r"^(?:\*|[A-Za-z]{1,8}(?:-[A-Za-z0-9]{1,8})*)$")
_Q_RE = re.compile(r"^(?:0(?:\.[0-9]{0,3})?|1(?:\.0{0,3})?)$")


class AcceptLanguageError(ValueError):
    """Raised for malformed headers or invalid arguments."""


class LanguageRange(NamedTuple):
    tag: str
    q: float


def parse_accept_language(header: str) -> list[LanguageRange]:
    """Return ranges sorted by q descending, then header order.

    Tags are lower-cased; a repeated tag keeps its first position and highest q.
    Ranges with q=0 are kept (they mean "not acceptable").
    """
    if not isinstance(header, str):
        raise AcceptLanguageError("header must be a string")
    if not header.strip():
        raise AcceptLanguageError("header must not be empty")
    found: dict[str, float] = {}
    for item in header.split(","):
        parts = [p.strip() for p in item.split(";")]
        tag = parts[0]
        if not tag:
            raise AcceptLanguageError("empty language range")
        if not _TAG_RE.match(tag):
            raise AcceptLanguageError(f"invalid language range: {tag!r}")
        q = 1.0
        if len(parts) > 2:
            raise AcceptLanguageError(f"too many parameters in {item.strip()!r}")
        if len(parts) == 2:
            name, sep, value = parts[1].partition("=")
            if name.strip().lower() != "q" or not sep:
                raise AcceptLanguageError(f"unknown parameter: {parts[1]!r}")
            value = value.strip()
            if not _Q_RE.match(value):
                raise AcceptLanguageError(f"invalid q-value: {value!r}")
            q = float(value)
        key = tag.lower()
        if key not in found:
            found[key] = q
        else:
            found[key] = max(found[key], q)
    order = {t: i for i, t in enumerate(found)}
    return [
        LanguageRange(t, found[t])
        for t in sorted(found, key=lambda t: (-found[t], order[t]))
    ]


def pick_locale(
    header: str,
    supported: Sequence[str],
    default: Optional[str] = None,
) -> Optional[str]:
    """Pick the best supported locale for ``header``.

    Per range (best first): exact match, then a supported tag that extends the
    range (``en`` -> ``en-US``, first in ``supported`` order), then progressive
    truncation (``en-GB`` -> ``en``).  ``*`` matches the first supported locale
    not excluded by q=0.  Ranges with q=0 exclude matching locales.  Returns
    ``default`` if nothing matches.  The supported tag is returned as given.
    """
    if isinstance(supported, str) or not isinstance(supported, Sequence):
        raise AcceptLanguageError("supported must be a sequence of strings")
    cands: list[tuple[str, str]] = []
    for s in supported:
        if not isinstance(s, str) or not _TAG_RE.match(s) or s == "*":
            raise AcceptLanguageError(f"invalid supported locale: {s!r}")
        cands.append((s, s.lower()))
    ranges = parse_accept_language(header)
    banned = [r.tag for r in ranges if r.q == 0]

    def is_banned(low: str) -> bool:
        return any(
            b != "*" and (low == b or low.startswith(b + "-")) for b in banned
        )

    def match(tag: str) -> Optional[str]:
        if tag == "*":
            for orig, low in cands:
                if not is_banned(low):
                    return orig
            return None
        probe = tag
        while probe:
            for orig, low in cands:
                if low == probe and not is_banned(low):
                    return orig
            if probe == tag:
                for orig, low in cands:
                    if low.startswith(tag + "-") and not is_banned(low):
                        return orig
            probe = probe.rpartition("-")[0]
        return None

    for r in ranges:
        if r.q == 0:
            continue
        found = match(r.tag)
        if found is not None:
            return found
    return default
