"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record. Directive names are matched case-insensitively,
the first occurrence of a repeated directive wins, and unknown directives are
ignored. Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be non-negative integers (RFC 9111 section 1.2.2); anything else, such as
``-5``, ``1.5`` or a missing value, is never raised as an error but recorded in
:attr:`CacheControl.malformed` and treated as absent.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. ``decide`` combines them into one of four deterministic actions:

- ``bypass``: ``no-store`` on the request or response, or a ``private``
  response seen by a shared cache;
- ``revalidate``: ``no-cache`` on the request or response, or a stale response;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window;
- ``store_fresh``: a fresh response that may be served from the cache.

A malformed ``max-age`` (or ``s-maxage`` for shared caches) on the response
makes it stale, so it is revalidated rather than trusted. Field-qualified
``private="..."`` and ``no-cache="..."`` forms are handled conservatively as
their unqualified forms. ``immutable`` is parsed and exposed for callers but
does not change the decision, since it only affects client reloads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: values beyond 2^31 are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif char == "\\" and in_quotes:
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` if it is not valid."""
    if value is None:
        return None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; never raises on bad input."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value)
            if seconds is None:
                malformed.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    ``s-maxage`` overrides ``max-age`` for shared caches, and ``max-age``
    overrides ``Expires - Date`` (both given as epoch seconds). A malformed
    governing directive yields 0, i.e. the response is stale.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if date is not None and expires is not None:
        return min(max(0, int(expires - date)), MAX_DELTA_SECONDS)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: float | None = None,
    age: int = 0,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    ``date`` is the Date header and ``age`` the Age header value; times are
    epoch seconds. A missing Date is treated as equal to ``response_time``.
    """
    date_value = response_time if date is None else date
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = max(0, age) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    age: float,
    date: float | None = None,
    expires: float | None = None,
) -> str:
    """Return the cache action for a stored response of the given ``age``."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if request.no_cache or response.no_cache:
        return REVALIDATE
    lifetime = freshness_lifetime(
        response, shared=shared, date=date, expires=expires
    )
    acceptable = request.max_age is None or age <= request.max_age
    if age < lifetime and acceptable:
        return STORE_FRESH
    window = response.stale_while_revalidate
    if window is not None and acceptable and age < lifetime + window:
        return SERVE_STALE
    return REVALIDATE
