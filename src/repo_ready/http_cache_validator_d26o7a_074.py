"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record.  Directive names are matched case-insensitively.
Malformed delta-seconds values (negative, non-integer, empty) are dropped to
``None`` and recorded in ``CacheControl.malformed`` instead of raising.

``current_age`` implements the age calculation of RFC 9111 section 4.2.3 and
``decide_action`` returns one of the deterministic actions in
:data:`ACTIONS` for a shared or private cache.  Only the standard library is
used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

__all__ = [
    "ACTIONS",
    "BYPASS",
    "CacheControl",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "current_age",
    "decide_action",
    "freshness_lifetime",
    "parse_age",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

_DELTA_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.  Delta-seconds values are ints or None."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: Tuple[str, ...] = field(default_factory=tuple)


def _split_directives(header: str) -> list:
    """Split on commas that are not inside a quoted-string."""
    parts = []
    current = []
    in_quotes = False
    for ch in header:
        if ch == '"':
            in_quotes = not in_quotes
        if ch == "," and not in_quotes:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def parse_age(value: Optional[str]) -> Optional[int]:
    """Return a non-negative integer for a delta-seconds value, else ``None``."""
    if value is None:
        return None
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return int(text)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value (request or response).

    ``None`` or an empty string yields the default record.  Unknown directives
    are ignored.  Invalid delta-seconds values are reported in ``malformed``.
    """
    if header is None:
        return CacheControl()
    if not isinstance(header, str):
        raise TypeError("Cache-Control header must be a str or None")

    values = {}
    flags = set()
    malformed = []
    for raw in _split_directives(header):
        part = raw.strip()
        if not part:
            continue
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        value = _unquote(value.strip()) if sep else ""
        if name in _DELTA_SECONDS_DIRECTIVES:
            seconds = parse_age(value)
            if seconds is None:
                malformed.append(name)
            elif name not in values:
                values[name] = seconds
        elif name in ("no-cache", "private"):
            flags.add(name)
        elif name in ("no-store", "must-revalidate", "public", "immutable"):
            flags.add(name)

    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, shared: bool) -> int:
    """Return the freshness lifetime in seconds (0 when none is declared).

    A shared cache uses ``s-maxage`` in preference to ``max-age``; a private
    cache ignores ``s-maxage``.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    return response.max_age or 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date: Optional[float] = None,
    age_value: Optional[str] = None,
) -> float:
    """Return the current age in seconds per RFC 9111 section 4.2.3.

    ``date`` is the Date header as epoch seconds (defaults to
    ``response_time``).  ``age_value`` is the raw Age header; an invalid value
    is treated as 0.
    """
    if date is None:
        date = response_time
    apparent_age = max(0.0, response_time - date)
    parsed_age = parse_age(age_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (parsed_age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    age: float,
    shared: bool,
) -> str:
    """Return the cache action for a response of the given age.

    Precedence: ``no-store`` on either side, or a ``private`` response in a
    shared cache, gives ``bypass``.  Then ``no-cache`` gives ``revalidate``.
    A response within its freshness lifetime (and the request ``max-age``
    limit) gives ``store_fresh``.  A stale response still inside its
    ``stale-while-revalidate`` window gives ``serve_stale``.  Anything else
    gives ``revalidate``.
    """
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(response, shared)
    if request.max_age is not None and age > request.max_age:
        fresh = False
    else:
        fresh = age < lifetime
    if fresh:
        return STORE_FRESH

    swr = response.stale_while_revalidate
    if (
        swr is not None
        and not response.must_revalidate
        and age - lifetime <= swr
    ):
        return SERVE_STALE
    return REVALIDATE
