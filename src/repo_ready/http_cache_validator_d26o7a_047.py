"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record. Directive names are matched
case-insensitively, quoted arguments are honoured, and only the first
occurrence of a directive counts. Delta-seconds arguments (``max-age``,
``s-maxage``, ``stale-while-revalidate``) must be non-negative integers;
anything else (negative, fractional, missing, non-numeric) is recorded in
``CacheControl.invalid`` instead of raising.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. ``decide_cache_action`` combines a request and a response header into
one deterministic action:

- ``bypass``: ``no-store`` on either side, or ``private`` in a shared cache;
- ``revalidate``: ``no-cache`` on either side, a stale response outside its
  ``stale-while-revalidate`` window, or a request ``max-age`` the stored
  response is older than (ignored for fresh ``immutable`` responses);
- ``serve_stale``: a stale response within ``stale-while-revalidate``;
- ``store_fresh``: a fresh response that may be served from cache.

A malformed response freshness directive makes the response stale, as RFC 9111
section 4.2.1 encourages; malformed request directives are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: larger delta-seconds values are capped at 2^31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or invalid."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()
    extensions: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action plus the numbers and reasons behind it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...]

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if malformed."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value without ever raising on bad input."""
    if not header:
        return CacheControl()
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    extensions: dict[str, str | None] = {}
    seen: set[str] = set()
    for directive in _split_directives(header):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        value = raw_value.strip() if sep else None
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        else:
            extensions[name] = value
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
        extensions=extensions,
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``s-maxage`` wins in shared caches, then ``max-age``, then
    ``expires - date`` (both as epoch seconds). No heuristic freshness is
    applied, so a response without explicit freshness has a lifetime of 0.
    """
    if shared and "s-maxage" in response.invalid:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    A malformed ``Age`` header is treated as absent.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request_header: str | None,
    response_header: str | None,
    *,
    age: int,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given ``age``."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    age = max(0, age)
    reasons = [f"invalid request directive: {name}" for name in request.invalid]
    reasons += [f"invalid response directive: {name}" for name in response.invalid]

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache requires validation")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires validation")
    if age < lifetime:
        too_old = request.max_age is not None and age > request.max_age
        if too_old and not response.immutable:
            return decision(REVALIDATE, "response older than request max-age")
        return decision(STORE_FRESH, f"fresh for {lifetime - age} more seconds")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, f"stale by {staleness} seconds")
