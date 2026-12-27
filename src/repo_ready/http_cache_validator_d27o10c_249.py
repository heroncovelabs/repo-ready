"""RFC 9111 ``Cache-Control`` parser and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively.  Delta-seconds values (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be plain non-negative ASCII integers; any
other value is ignored and recorded in ``CacheControl.malformed`` instead of
raising.  ``parse_age`` applies the same rule to the ``Age`` header.

``freshness_lifetime`` picks the lifetime for a shared or private cache
(``s-maxage`` only applies to shared caches), ``current_age`` implements the
RFC 9111 section 4.2.3 age calculation, and ``decide_action`` returns one of
``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass``.  Only the
standard library is used and identical inputs always give identical results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = [
    "BYPASS",
    "CacheControl",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31 - 1

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``malformed`` lists the raw directive items whose delta-seconds value was
    missing, negative, or not an integer; they have no effect on the other
    fields.
    """

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: Tuple[str, ...] = ()


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if malformed.

    Surrounding whitespace and one pair of double quotes are allowed.  Values
    above :data:`MAX_DELTA_SECONDS` are clamped to it.
    """
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    if not re.fullmatch(r"[0-9]+", text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a ``Cache-Control`` header value.

    ``None`` or an empty string gives an empty :class:`CacheControl`.  Unknown
    directives are ignored.  A repeated delta-seconds directive keeps its
    first valid value.  Non-string input raises ``TypeError``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    fields = {}
    malformed = []
    for raw in header.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            field_name = _DELTA_DIRECTIVES[name]
            seconds = parse_delta_seconds(value) if sep else None
            if seconds is None:
                malformed.append(item)
            elif field_name not in fields:
                fields[field_name] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True

    return CacheControl(**fields, malformed=tuple(malformed))


def parse_age(header: Optional[str]) -> Optional[int]:
    """Parse an ``Age`` header value; ``None`` if absent or malformed."""
    return parse_delta_seconds(header)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds for a response.

    A shared cache uses ``s-maxage`` when present, which overrides
    ``max-age``.  A private cache ignores ``s-maxage``.  Without either
    directive the lifetime is ``0``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    age: Optional[int],
    date: Optional[float],
    response_time: float,
    now: float,
) -> float:
    """Return the current age of a stored response in seconds.

    Follows RFC 9111 section 4.2.3.  ``age`` is the parsed ``Age`` header,
    ``date`` is the origin ``Date`` as epoch seconds, ``response_time`` is
    when the response was received and ``now`` is the current time.  Negative
    intervals from clock skew are clamped to zero.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    corrected_initial_age = max(apparent_age, float(age or 0))
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    freshness: int,
    age: float,
) -> str:
    """Return the cache action for a stored or incoming response.

    Precedence:

    1. ``no-store`` on the request or response, or ``private`` on a response
       seen by a shared cache, gives ``bypass``.
    2. ``no-cache`` on the request or response gives ``revalidate``.
    3. Age below the freshness lifetime gives ``store_fresh``.
    4. Staleness (age minus freshness) within ``stale-while-revalidate``
       gives ``serve_stale``.
    5. Anything else gives ``revalidate``.
    """
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    if age < freshness:
        return STORE_FRESH
    staleness = age - freshness
    if (
        response.stale_while_revalidate is not None
        and staleness <= response.stale_while_revalidate
    ):
        return SERVE_STALE
    return REVALIDATE
