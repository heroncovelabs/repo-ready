"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

:func:`parse_cache_control` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl`.  Directive names are matched
case-insensitively, unknown directives are ignored, the first occurrence of a
repeated directive wins and quoted values are unquoted (RFC 9111 §5.2).

Age directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
``delta-seconds``: a non-negative integer.  Negative, fractional, empty or
otherwise non-numeric values never raise; the directive value is left as
``None`` and its name is recorded in :attr:`CacheControl.malformed`.  A
response whose applicable lifetime directive is malformed is treated as stale
(RFC 9111 §4.2.1).  Values above 2**31 are capped to 2**31 (§1.2.2).

:func:`freshness_lifetime` and :func:`current_age` follow RFC 9111 §4.2.1 and
§4.2.3; :func:`decide` combines them into a deterministic :class:`CacheAction`
for a shared or private cache.  Heuristic freshness and ``Expires`` are out of
scope: without an explicit lifetime a response is stale.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

DELTA_SECONDS_CAP = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


class CacheAction(str, enum.Enum):
    """What a cache should do with a stored response for a request."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives relevant to caching decisions."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not valid."""
    if value is None:
        return None
    value = value.strip()
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), DELTA_SECONDS_CAP)


def _split_directives(header: str) -> list[str]:
    """Split a field value on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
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


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; never raises on bad input."""
    ages: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, has_value, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _AGE_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if has_value else None
            if seconds is None:
                malformed.append(name)
            ages[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as private="Set-Cookie" are treated as the
            # unqualified directive, which is the conservative reading.
            flags.add(name)
    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 §4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``.  A malformed
    applicable directive yields ``0`` so the response is treated as stale.
    """
    candidates = [("s-maxage", response.s_maxage)] if shared else []
    candidates.append(("max-age", response.max_age))
    for name, seconds in candidates:
        if name in response.malformed:
            return 0
        if seconds is not None:
            return seconds
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_value: int | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 §4.2.3).

    Times are seconds since the epoch.  ``age_value`` is the parsed ``Age``
    header; ``None`` (absent or malformed) counts as ``0``.
    """
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    age: float,
    *,
    shared: bool,
) -> CacheAction:
    """Return the cache action for a stored ``response`` of ``age`` seconds.

    Rules are applied in order, so the result is deterministic:

    1. ``no-store`` on either message, or ``private`` in a shared cache,
       bypasses the cache.
    2. A response ``no-cache`` always requires revalidation.
    3. A request ``no-cache`` or a request ``max-age`` below ``age`` requires
       revalidation, unless the response is fresh and ``immutable``
       (RFC 8246 §2.1).
    4. A fresh response is served as ``store_fresh``.
    5. A stale response within its ``stale-while-revalidate`` window is
       served stale (RFC 5861 §3); otherwise it is revalidated.
    """
    if request.no_store or response.no_store or (shared and response.private):
        return CacheAction.BYPASS
    if response.no_cache:
        return CacheAction.REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    fresh = age < lifetime
    request_wants_revalidation = request.no_cache or (
        request.max_age is not None and age > request.max_age
    )
    if request_wants_revalidation and not (fresh and response.immutable):
        return CacheAction.REVALIDATE
    if fresh:
        return CacheAction.STORE_FRESH

    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return CacheAction.SERVE_STALE
    return CacheAction.REVALIDATE
