"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The parser understands the request and response directives that drive a
cache's storage and reuse decisions (``max-age``, ``s-maxage``, ``no-cache``,
``no-store``, ``must-revalidate``, ``proxy-revalidate``, ``private``,
``public``, plus the ``stale-while-revalidate`` (RFC 5861) and ``immutable``
(RFC 8246) extensions). Directive names are matched case-insensitively and
unrecognised directives are ignored, as RFC 9111 section 5.2 requires.

Malformed delta-seconds values (negative, fractional, non-numeric or missing)
never raise. They are recorded in ``CacheControl.malformed`` and treated as
``0``, which is the most restrictive reading: a malformed ``max-age`` makes the
response stale (RFC 9111 section 4.2.1) and a malformed
``stale-while-revalidate`` allows no stale reuse.

All times are integer seconds (e.g. Unix timestamps) so decisions are
deterministic and independent of the wall clock.
"""

from __future__ import annotations

from dataclasses import dataclass

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds larger than 2^31 are capped.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
    "immutable": "immutable",
    "private": "private",
    "public": "public",
}


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; malformed delta values are ``0``."""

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
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of evaluating a stored response against a request."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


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
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        inner = value[1:-1]
        result: list[str] = []
        escaped = False
        for char in inner:
            if char == "\\" and not escaped:
                escaped = True
                continue
            result.append(char)
            escaped = False
        return "".join(result)
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer, or ``None`` if *value* is malformed."""
    if value is None:
        return None
    text = _unquote(value.strip())
    if not text.isascii() or not text.isdigit():
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control field value.

    The first occurrence of a repeated directive wins (RFC 9111 section 4.2.1).
    """
    fields: dict[str, object] = {}
    malformed: list[str] = []
    for raw in _split_directives(header or ""):
        name, sep, value = raw.strip().partition("=")
        name = name.strip().lower()
        if not name:
            continue
        if name in _FLAG_DIRECTIVES:
            # Qualified forms such as no-cache="Set-Cookie" are handled as the
            # unqualified directive, which RFC 9111 sections 5.2.2.4/5.2.2.7 permit.
            fields.setdefault(_FLAG_DIRECTIVES[name], True)
        elif name in _DELTA_DIRECTIVES:
            attr = _DELTA_DIRECTIVES[name]
            if attr in fields:
                continue
            seconds = parse_delta_seconds(value if sep else None)
            if seconds is None:
                malformed.append(name)
                seconds = 0
            fields[attr] = seconds
    return CacheControl(malformed=tuple(malformed), **fields)  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Compute the freshness lifetime per RFC 9111 section 4.2.1.

    ``s-maxage`` overrides ``max-age`` in shared caches only; otherwise
    ``Expires - Date`` is used. No heuristic freshness is applied.
    """
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    now: int,
    response_time: int,
    request_time: int | None = None,
    date: int | None = None,
    age_value: int = 0,
) -> int:
    """Compute the current age per RFC 9111 section 4.2.3."""
    if request_time is None:
        request_time = response_time
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    response_header: str | None,
    *,
    now: int,
    response_time: int,
    shared: bool = False,
    request_header: str | None = None,
    request_time: int | None = None,
    date: int | None = None,
    expires: int | None = None,
    age_header: str | None = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a request.

    Precedence: ``no-store`` (or ``private`` in a shared cache) bypasses the
    cache; ``no-cache`` forces revalidation; request constraints apply next
    (``immutable`` exempts fresh responses); a stale response is served while
    revalidating only within ``stale-while-revalidate`` and when no
    revalidation directive prohibits it (RFC 9111 section 4.2.4).
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    # An invalid Age value is ignored (RFC 9111 section 5.1).
    age_value = parse_delta_seconds(age_header) or 0

    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        now=now,
        response_time=response_time,
        request_time=request_time,
        date=date,
        age_value=age_value,
    )

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = lifetime > age
    if not (fresh and response.immutable):
        if request.no_cache:
            return result(REVALIDATE, "request no-cache")
        if request.max_age is not None and age > request.max_age:
            return result(REVALIDATE, "request max-age exceeded")
    if fresh:
        return result(STORE_FRESH, "fresh")

    if response.must_revalidate:
        return result(REVALIDATE, "stale with must-revalidate")
    if shared and (response.proxy_revalidate or response.s_maxage is not None):
        return result(REVALIDATE, "stale with proxy-revalidate semantics")
    window = response.stale_while_revalidate
    if window and age - lifetime <= window:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")
