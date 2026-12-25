"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The parser understands the directives relevant to freshness decisions
(``max-age``, ``s-maxage``, ``no-cache``, ``no-store``,
``stale-while-revalidate``, ``immutable``, ``private`` and ``public``).
Directive names are matched case-insensitively and unknown directives are
ignored. Malformed delta-seconds values (negative, non-integer, missing) never
raise: the directive is left unset and its name is recorded in
``CacheControl.malformed``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than 2**31 are sent as 2**31.
MAX_DELTA_SECONDS = 2**31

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
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list:
    """Split a header on commas that are not inside a quoted string."""
    parts = []
    current = []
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


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return a non-negative integer for a delta-seconds value, else ``None``."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1].strip()
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a request or response Cache-Control header value.

    When a directive appears more than once, the first occurrence wins
    (RFC 9111 section 4.2.1).
    """
    fields: dict = {}
    malformed = []
    for directive in _split_directives(header or ""):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            attr = _DELTA_DIRECTIVES[name]
            if attr in fields or name in malformed:
                continue
            seconds = parse_delta_seconds(raw_value if has_value else None)
            if seconds is None:
                malformed.append(name)
            else:
                fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(malformed=tuple(malformed), **fields)


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``. A malformed value for
    the governing directive makes the response stale (lifetime 0).
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: Optional[float] = None,
    age_value: Optional[int] = None,
) -> int:
    """Compute the current age in seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch. ``date_value`` defaults to
    ``response_time`` and ``age_value`` (the parsed Age header) to 0.
    """
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose a deterministic cache action for a stored response.

    Precedence: ``no-store`` (request or response) and ``private`` responses
    in shared caches bypass the cache; ``no-cache`` forces revalidation; a
    fresh response is served unless the request ``max-age`` is exceeded
    (ignored for ``immutable`` responses); a stale response within its
    ``stale-while-revalidate`` window is served stale; otherwise revalidate.
    """
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache or request.no_cache:
        return result(REVALIDATE, "no-cache")
    if age < lifetime:
        if (
            request.max_age is not None
            and age > request.max_age
            and not response.immutable
        ):
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
