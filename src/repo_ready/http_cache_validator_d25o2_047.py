"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively, the first occurrence of a repeated directive wins,
unknown directives are ignored, and quoted-string arguments are accepted.

Age-like arguments (``max-age``, ``s-maxage``, ``stale-while-revalidate``)
must be ``delta-seconds`` (RFC 9111 section 1.2.2): one or more ASCII
digits.  Negative, fractional, empty or otherwise malformed values never
raise; the directive is recorded in :attr:`CacheControl.invalid` and its value
left as ``None``.  Values too large to represent are clamped to
:data:`DELTA_SECONDS_MAX`.

``freshness_lifetime`` and ``current_age`` follow sections 4.2.1 and 4.2.3,
and ``decide_cache_action`` folds them into one of four actions:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache;
- ``revalidate``: the stored response may not be used without validation;
- ``serve_stale``: the response is stale but within its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``store_fresh``: the response is fresh and may be served as is.

Only the Python standard library is used and no clock is read, so identical
inputs always yield identical decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "DELTA_SECONDS_MAX",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_age_header",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: overly large delta-seconds are treated as 2^31.
DELTA_SECONDS_MAX = 2**31

_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "immutable",
    "private",
    "public",
    "must-revalidate",
    "proxy-revalidate",
)


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives.

    Seconds-valued fields are ``None`` when the directive is absent or
    malformed; malformed directive names are listed in ``invalid``.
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
    proxy_revalidate: bool = False
    invalid: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action` with the reason for it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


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


def _parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not (value.isascii() and value.isdigit()):
        return None
    return min(int(value), DELTA_SECONDS_MAX)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means no header."""
    if not header:
        return CacheControl()
    seconds: dict[str, int | None] = {}
    flags: set[str] = set()
    invalid: set[str] = set()
    for directive in _split_directives(header):
        name, sep, value = directive.partition("=")
        name = name.strip().lower()
        if name in seconds or name in flags:
            continue
        if name in _SECONDS_DIRECTIVES:
            parsed = _parse_delta_seconds(value if sep else None)
            seconds[name] = parsed
            if parsed is None:
                invalid.add(name)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=seconds.get("max-age"),
        s_maxage=seconds.get("s-maxage"),
        stale_while_revalidate=seconds.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid=frozenset(invalid),
    )


def parse_age_header(header: str | None) -> int | None:
    """Parse an ``Age`` header value; malformed values yield ``None``."""
    return _parse_delta_seconds(header)


def freshness_lifetime(
    response: CacheControl, *, shared: bool, expires_delta: int | None = None
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``.  ``expires_delta`` (``Expires`` minus ``Date``) is the
    fallback.  Invalid freshness information makes the response stale, and no
    heuristic freshness is applied.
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
    if expires_delta is not None:
        return max(0, expires_delta)
    return 0


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: float | None = None,
    age_value: int | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  A missing ``Date`` falls back to
    ``response_time``; a missing or malformed ``Age`` counts as zero.
    """
    if date_value is None:
        date_value = response_time
    apparent_age = max(0.0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = now - response_time
    return max(0, int(corrected_initial_age + resident_time))


def decide_cache_action(
    response_header: str | None,
    *,
    age: int,
    shared: bool,
    request_header: str | None = None,
    expires_delta: int | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response of the given age.

    Checks run in a fixed order so ``no-store`` always takes precedence,
    followed by ``private`` (shared caches only) and response ``no-cache``.
    A fresh ``immutable`` response is served without honouring request
    ``no-cache``/``max-age`` (RFC 8246).
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, expires_delta=expires_delta)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return decision(BYPASS, "no-store directive present")
    if shared and response.private:
        return decision(BYPASS, "private response in a shared cache")
    if response.no_cache:
        return decision(REVALIDATE, "response no-cache requires validation")

    fresh = lifetime > age
    if fresh and response.immutable:
        return decision(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return decision(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return decision(STORE_FRESH, "response is fresh")

    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    window = response.stale_while_revalidate
    if window is not None and not must_revalidate and age - lifetime <= window:
        return decision(SERVE_STALE, "within stale-while-revalidate window")
    return decision(REVALIDATE, "response is stale")
