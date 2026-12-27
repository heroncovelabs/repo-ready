"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
quoted strings may contain commas, and unknown directives are ignored.  Age
directives (``max-age``, ``s-maxage``, ``stale-while-revalidate``) must be
non-negative integers; anything else (negative, fractional, empty, repeated)
is recorded in ``CacheControl.malformed`` instead of raising.

``current_age`` implements the age calculation of RFC 9111 section 4.2.3,
``freshness_lifetime`` the lifetime selection of section 4.2.1, and
``decide`` folds both into one deterministic action:

- ``bypass``: ``no-store`` on either message, or a ``private`` response in a
  shared cache; the response must not be stored or reused;
- ``revalidate``: ``no-cache``, a request ``max-age`` the response is older
  than, or a stale response that cannot be served stale;
- ``serve_stale``: a stale response still inside its
  ``stale-while-revalidate`` window (serve it and refresh in the background);
- ``store_fresh``: the response is fresh and may be stored and reused.

All times are integer or float seconds (for example Unix timestamps), so
identical inputs always yield identical decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BYPASS",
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

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
_MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Age directives are ``None`` when absent or malformed; the names of
    malformed directives are listed in ``malformed`` (sorted, lower case).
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
    """What a cache should do with a response, and why."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Parse an RFC 9111 delta-seconds value, or return ``None`` if invalid.

    Only ASCII digits are accepted (optionally inside double quotes), so
    negative, fractional and empty values are rejected.  Huge values are
    capped at 2**31.
    """
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value."""
    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: set[str] = set()
    for directive in _split_directives(header or ""):
        name, _, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(raw_value) if raw_value else None
            # RFC 9111 section 4.2.1: a repeated directive makes it invalid.
            if seconds is None or name in deltas:
                malformed.add(name)
                seconds = None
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
        must_revalidate="must-revalidate" in flags,
        malformed=tuple(sorted(malformed)),
    )


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: str | int | None = None,
) -> int:
    """Return the current age in whole seconds (RFC 9111 section 4.2.3).

    ``age_value`` is the raw ``Age`` header (or an int); an invalid value is
    ignored, as is a missing ``Date``.
    """
    if isinstance(age_value, int):
        age = max(age_value, 0)
    else:
        age = parse_delta_seconds(age_value) or 0
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date_value: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``; any cache then uses ``max-age`` and
    finally ``Expires - Date``.  A malformed directive that would have been
    used makes the response stale (lifetime 0), as section 4.2.1 advises.
    No heuristic freshness is applied.
    """
    if shared:
        if response.s_maxage is not None:
            return response.s_maxage
        if "s-maxage" in response.malformed:
            return 0
    if response.max_age is not None:
        return response.max_age
    if "max-age" in response.malformed:
        return 0
    if expires is not None and date_value is not None:
        return max(0, int(expires - date_value))
    return 0


def decide(
    response: CacheControl,
    request: CacheControl | None = None,
    *,
    shared: bool,
    age: int,
    date_value: float | None = None,
    expires: float | None = None,
) -> CacheDecision:
    """Choose the cache action for ``response`` when it is ``age`` seconds old.

    ``age`` is normally the result of :func:`current_age`.

    Precedence: ``no-store`` beats everything, then ``private`` in a shared
    cache, then ``no-cache``, then freshness.  An ``immutable`` response that
    is still fresh ignores a request ``no-cache`` (RFC 8246).
    """
    request = request or CacheControl()
    lifetime = freshness_lifetime(
        response, shared=shared, date_value=date_value, expires=expires
    )
    age = max(age, 0)
    fresh = lifetime > age

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache and not (fresh and response.immutable):
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")
    swr = response.stale_while_revalidate
    if swr is not None and not response.must_revalidate and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
