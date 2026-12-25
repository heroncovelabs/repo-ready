"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
delta-seconds values that are missing, negative or not integers are recorded
in ``CacheControl.malformed`` instead of raising.

``freshness_lifetime`` (RFC 9111 section 4.2.1) and ``current_age`` (section
4.2.3) compute the two quantities a cache compares, and ``decide`` folds them
into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by
  a shared cache; the response must not be stored or served from cache;
- ``store_fresh``: the stored response is fresh and may be served as-is;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``revalidate``: the response must be validated with the origin first.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
    "must-revalidate": "must_revalidate",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed.

    Qualified ``private="..."`` and ``no-cache="..."`` forms are treated as
    their unqualified counterparts, which is the conservative reading.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if invalid."""
    if value is None:
        return None
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1]
    if not text or not (text.isascii() and text.isdigit()):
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
    """Parse a Cache-Control header value; never raises on malformed input."""
    fields: dict[str, object] = {}
    malformed: list[str] = []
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
    return CacheControl(**fields, malformed=tuple(malformed))  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the explicit freshness lifetime in seconds (RFC 9111 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``. A malformed
    directive that would have applied makes the response stale (lifetime 0),
    as does the absence of any explicit freshness information.
    """
    candidates = [("s-maxage", response.s_maxage)] if shared else []
    candidates.append(("max-age", response.max_age))
    for name, seconds in candidates:
        if seconds is not None:
            return seconds
        if name in response.malformed:
            return 0
    return 0


def current_age(
    *,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 4.2.3).

    All times are seconds since the epoch. An invalid ``Age`` header value is
    ignored, as RFC 9111 section 5.1 requires.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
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
    """Choose the cache action for a stored ``response`` of the given ``age``."""
    lifetime = freshness_lifetime(response, shared=shared)

    def verdict(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return verdict(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return verdict(BYPASS, "private response cannot be used by a shared cache")
    if response.no_cache:
        return verdict(REVALIDATE, "response no-cache requires validation")
    if request.no_cache:
        return verdict(REVALIDATE, "request no-cache requires validation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return verdict(STORE_FRESH, "immutable response is fresh")
    if request.max_age is not None and age > request.max_age:
        return verdict(REVALIDATE, "older than the request max-age")
    if fresh:
        return verdict(STORE_FRESH, "response is fresh")
    if response.must_revalidate:
        return verdict(REVALIDATE, "stale and must-revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return verdict(SERVE_STALE, "stale within stale-while-revalidate window")
    return verdict(REVALIDATE, "response is stale")
