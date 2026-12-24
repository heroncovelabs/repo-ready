"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl` value.  Directive names are matched
case-insensitively, arguments may be tokens or quoted strings, and malformed
delta-seconds arguments (negative, non-integer or missing) are never raised as
errors: the directive is ignored and its name is recorded in
``CacheControl.invalid``.  Following RFC 9111 section 4.2.1, a response whose
freshness directives are invalid is treated as stale and must be revalidated.

``freshness_lifetime`` and ``current_age`` implement sections 4.2.1 and 4.2.3,
and ``decide`` combines them into one of the deterministic actions
``store_fresh``, ``revalidate``, ``serve_stale`` or ``bypass`` for either a
shared or a private cache.  All times are integer seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "must-revalidate",
        "proxy-revalidate",
        "immutable",
        "private",
        "public",
    }
)


@dataclass(frozen=True)
class CacheControl:
    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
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
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if escaped or char != "\\":
                result.append(char)
                escaped = False
            else:
                escaped = True
        return "".join(result)
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; ``None`` means absent."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for directive in _split_directives(header or ""):
        name, sep, raw_value = directive.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            value = _unquote(raw_value.strip()) if sep else None
            seconds = parse_delta_seconds(value)
            # Conflicting duplicates are invalid (RFC 9111 section 4.2.1).
            if seconds is None or deltas.get(name, seconds) != seconds:
                if name not in invalid:
                    invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Field-name arguments (e.g. no-cache="Set-Cookie") are treated
            # conservatively as the unqualified directive.
            flags.add(name)
    for name in invalid:
        deltas.pop(name, None)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def parse_age(header: str | None) -> int | None:
    """Parse an ``Age`` header value, returning ``None`` when malformed."""
    return parse_delta_seconds(header)


def _has_invalid_freshness(response: CacheControl, *, shared: bool) -> bool:
    relevant = {"max-age", "s-maxage"} if shared else {"max-age"}
    return any(name in relevant for name in response.invalid)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date_value: int | None = None,
    expires_value: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    Shared caches prefer ``s-maxage`` over ``max-age``; both override
    ``Expires``.  Invalid freshness information yields a lifetime of zero.
    No heuristic freshness is applied.
    """
    if _has_invalid_freshness(response, shared=shared):
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if date_value is not None and expires_value is not None:
        return max(0, expires_value - date_value)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3)."""
    apparent_age = 0
    if date_value is not None:
        apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = (age_value or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    date_value: int | None = None,
    expires_value: int | None = None,
) -> CacheDecision:
    """Choose how a cache should handle a stored response of the given age."""
    lifetime = freshness_lifetime(
        response, shared=shared, date_value=date_value, expires_value=expires_value
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if request.no_store or response.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if _has_invalid_freshness(response, shared=shared):
        return result(REVALIDATE, "invalid freshness directive")
    if request.no_cache or response.no_cache:
        return result(REVALIDATE, "no-cache")

    if age < lifetime:
        # Immutable responses ignore a client's max-age reload constraint.
        if (
            request.max_age is not None
            and age > request.max_age
            and not response.immutable
        ):
            return result(REVALIDATE, "older than request max-age")
        return result(STORE_FRESH, "fresh")

    must_revalidate = response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    )
    if must_revalidate:
        return result(REVALIDATE, "stale and must revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
