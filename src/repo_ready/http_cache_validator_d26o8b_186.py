"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a ``CacheControl`` value.  Directive names are matched
case-insensitively, quoted arguments (``private="Set-Cookie, X-Id"``) are kept
intact, and the first occurrence of a repeated directive wins (RFC 9111
section 4.2.1).  Delta-second directives (``max-age``, ``s-maxage``,
``stale-while-revalidate``) that are missing, negative or non-integer are
never raised: they are left unset and their names recorded in ``invalid``.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3.  ``decide`` maps parsed directives plus age/lifetime to one of four
deterministic ``CacheAction`` values for a shared or private cache, and
``evaluate`` combines all steps for raw header strings.

All times are plain numbers of seconds (for example POSIX timestamps), so
results are deterministic and independent of the wall clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# RFC 9111 section 1.2.2: delta-seconds overflowing 2^31 are clamped to it.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


class CacheAction(str, Enum):
    """What a cache should do with a stored response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; unset delta values are ``None``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of ``evaluate``: the action plus the figures behind it."""

    action: CacheAction
    freshness_lifetime: float
    current_age: float
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quote = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quote and char == "\\":
            escaped = True
        elif char == '"':
            in_quote = not in_quote
        elif char == "," and not in_quote:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; unknown directives are ignored."""
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for part in _split_directives(header or ""):
        name, has_value, raw_value = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            if name in deltas:
                continue
            value = parse_delta_seconds(raw_value) if has_value else None
            deltas[name] = value
            if value is None:
                invalid.add(name)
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
        invalid=frozenset(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1).

    A malformed directive that would otherwise apply makes the response stale
    (lifetime 0).  No heuristic freshness is applied.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.invalid:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.invalid:
        return 0
    if expires is not None and date is not None:
        return max(0.0, expires - date)
    return 0


def current_age(
    *,
    age_header: str | None,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the response's current age in seconds (RFC 9111 4.2.3).

    Only the first member of a list-valued Age header is used, and an invalid
    one is ignored (RFC 9111 section 5.1).
    """
    first_age = (age_header or "").split(",")[0]
    age_value = parse_delta_seconds(first_age) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: float,
    lifetime: float,
) -> tuple[CacheAction, str]:
    """Choose a ``CacheAction`` and a short reason, in RFC precedence order."""
    if request.no_store or response.no_store:
        return CacheAction.BYPASS, "no-store"
    if shared and response.private:
        return CacheAction.BYPASS, "private response in shared cache"
    if request.no_cache or response.no_cache:
        return CacheAction.REVALIDATE, "no-cache"
    if age < lifetime:
        # RFC 8246: an immutable response is not revalidated while fresh.
        if (
            request.max_age is not None
            and age > request.max_age
            and not response.immutable
        ):
            return CacheAction.REVALIDATE, "older than request max-age"
        return CacheAction.STORE_FRESH, "fresh"
    # RFC 9111 5.2.2.10: s-maxage implies proxy-revalidate in shared caches.
    if shared and response.s_maxage is not None:
        return CacheAction.REVALIDATE, "stale; s-maxage forbids serving stale"
    window = response.stale_while_revalidate
    if window is not None and age - lifetime <= window:
        return CacheAction.SERVE_STALE, "within stale-while-revalidate"
    return CacheAction.REVALIDATE, "stale"


def evaluate(
    response_header: str | None,
    request_header: str | None = None,
    *,
    shared: bool,
    age: float,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Parse both headers and decide what a cache should do."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    action, reason = decide(request, response, shared=shared, age=age, lifetime=lifetime)
    return CacheDecision(
        action=action, freshness_lifetime=lifetime, current_age=age, reason=reason
    )
