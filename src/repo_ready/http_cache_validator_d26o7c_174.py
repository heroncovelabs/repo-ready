"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` record. Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins, and
quoted values are unquoted. Malformed delta-seconds values (negative,
non-integer, empty or missing) never raise: the directive is dropped and its
name is listed in ``CacheControl.invalid``.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3, and ``decide_cache_action`` folds them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by a
  shared cache; ``no-store`` takes precedence over every other directive;
- ``revalidate``: ``no-cache`` on either side, the response is stale, or the
  request's ``max-age`` is exceeded;
- ``serve_stale``: the response is stale but still inside its
  ``stale-while-revalidate`` window (RFC 5861);
- ``store_fresh``: the stored response is fresh and may be served as is.

Only Cache-Control is considered: ``Expires`` and heuristic freshness are out
of scope, so a response without an explicit lifetime is treated as stale.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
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

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2**31.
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
}


@dataclass(frozen=True)
class CacheControl:
    """Recognised Cache-Control directives; ``None`` means absent or invalid."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    action: str
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, returning ``None`` if malformed."""
    if value is None:
        return None
    value = value.strip()
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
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
        return value[1:-1]
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value)) if sep else None
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name qualified forms (no-cache="Set-Cookie") are treated as
            # unqualified, which RFC 9111 permits and is the stricter choice.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. An invalid ``max-age`` makes the response stale.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    age_header: str | None,
    date: float,
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """Return the current age in whole seconds (RFC 9111 4.2.3).

    ``date``, ``request_time``, ``response_time`` and ``now`` are timestamps
    in seconds. A malformed ``Age`` header is ignored.
    """
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide_cache_action(
    request: CacheControl,
    response: CacheControl,
    age: int,
    *,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache should handle ``request`` given a stored ``response``."""
    lifetime = freshness_lifetime(response, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return decision(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return decision(BYPASS, "private response cannot be stored by a shared cache")
    if request.no_cache or response.no_cache:
        return decision(REVALIDATE, "no-cache requires revalidation")
    if age < lifetime:
        # Immutable fresh responses are not revalidated on reload (RFC 8246).
        if request.max_age is not None and age > request.max_age and not response.immutable:
            return decision(REVALIDATE, "age exceeds request max-age")
        return decision(STORE_FRESH, "response is fresh")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return decision(SERVE_STALE, "stale within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
