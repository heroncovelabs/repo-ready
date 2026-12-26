"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` header
into a :class:`CacheControl`.  Directive names are matched case-insensitively,
commas inside quoted strings are respected, and when a directive repeats the
first occurrence wins (RFC 9111 section 4.2.1).  Delta-seconds arguments that
are missing, negative or not an integer never raise: the directive is left
unset and its name is recorded in :attr:`CacheControl.malformed`.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3.  ``evaluate_cache`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response seen by
  a shared cache; the response must not be stored or reused;
- ``revalidate``: the stored response must be validated with the origin
  (``no-cache``, invalid freshness information, too old for the request, or
  stale with no usable ``stale-while-revalidate`` window);
- ``serve_stale``: stale, but within ``stale-while-revalidate`` and not
  forbidden by ``must-revalidate`` / ``proxy-revalidate`` / ``s-maxage``;
- ``store_fresh``: fresh, so it may be served from cache as is.

Qualified ``no-cache="field"`` and ``private="field"`` forms are treated like
their unqualified forms, which is the conservative reading.  ``immutable``
(RFC 8246) lets a fresh response ignore a request ``max-age`` reload check.
Times are integer seconds since the epoch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: oversized delta-seconds are capped at 2**31.
_DELTA_SECONDS_MAX = 2**31

_DELTA_DIRECTIVES: dict[str, str] = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
}
_FLAG_DIRECTIVES: dict[str, str] = {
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
    """Parsed Cache-Control directives; unknown directives are ignored."""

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
    """The action a cache should take, with the numbers that led to it."""

    action: str
    freshness_lifetime: int
    current_age: int
    reasons: tuple[str, ...] = field(default_factory=tuple)


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a delta-seconds value, or ``None`` if it is not a valid one."""
    if value is None:
        return None
    text = value.strip()
    if not text or not text.isascii() or not text.isdigit():
        return None
    return min(int(text), _DELTA_SECONDS_MAX)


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
    return parts


def _unquote(value: str) -> str:
    value = value.strip()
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


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value; ``None`` or blank yields defaults."""
    if not header:
        return CacheControl()
    values: dict[str, object] = {}
    seen: set[str] = set()
    malformed: list[str] = []
    for part in _split_directives(header):
        name, sep, raw = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            delta = parse_delta_seconds(_unquote(raw) if sep else None)
            if delta is None:
                malformed.append(name)
            else:
                values[_DELTA_DIRECTIVES[name]] = delta
        elif name in _FLAG_DIRECTIVES:
            values[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**values, malformed=tuple(malformed))  # type: ignore[arg-type]


def _check_time(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer number of seconds")
    return value


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``, then ``max-age``, then
    ``Expires - Date``.  A malformed directive that would have been used
    makes the response stale (lifetime 0); no heuristic freshness is applied.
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
    if expires is not None and date is not None:
        return max(0, _check_time(expires, "expires") - _check_time(date, "date"))
    return 0


def current_age(
    *,
    date: int,
    request_time: int,
    response_time: int,
    now: int,
    age_value: int = 0,
) -> int:
    """Current age in seconds (RFC 9111 section 4.2.3).

    Clock skew that would make an interval negative is clamped to zero.
    """
    date = _check_time(date, "date")
    request_time = _check_time(request_time, "request_time")
    response_time = _check_time(response_time, "response_time")
    now = _check_time(now, "now")
    age_value = _check_time(age_value, "age_value")
    apparent_age = max(0, response_time - date)
    response_delay = max(0, response_time - request_time)
    corrected_age_value = max(0, age_value) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def _freshness_is_invalid(response: CacheControl, shared: bool) -> bool:
    if shared and response.s_maxage is not None:
        return False
    if shared and "s-maxage" in response.malformed:
        return True
    return response.max_age is None and "max-age" in response.malformed


def evaluate_cache(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    date: int,
    request_time: int,
    response_time: int,
    now: int,
    age_header: str | None = None,
    expires: int | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache should handle a stored response.

    Precedence: ``bypass`` beats ``revalidate``, which beats serving from
    cache; an invalid ``Age`` header is ignored (treated as 0).
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    reasons = [f"malformed request directive: {name}" for name in request.malformed]
    reasons += [f"malformed response directive: {name}" for name in response.malformed]

    age_value = parse_delta_seconds(age_header)
    if age_header is not None and age_value is None:
        reasons.append("malformed Age header ignored")
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        date=date,
        request_time=request_time,
        response_time=response_time,
        now=now,
        age_value=age_value or 0,
    )

    def decide(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, tuple(reasons + [reason]))

    if request.no_store or response.no_store:
        return decide(BYPASS, "no-store forbids storing the response")
    if shared and response.private:
        return decide(BYPASS, "private response cannot be stored by a shared cache")
    if _freshness_is_invalid(response, shared):
        return decide(REVALIDATE, "invalid freshness information treated as stale")
    if response.no_cache:
        return decide(REVALIDATE, "response no-cache requires validation")
    if request.no_cache:
        return decide(REVALIDATE, "request no-cache requires validation")

    if lifetime > age:
        if request.max_age is not None and age > request.max_age and not response.immutable:
            return decide(REVALIDATE, "response is older than request max-age")
        return decide(STORE_FRESH, "response is fresh")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is None or staleness > window:
        return decide(REVALIDATE, "response is stale")
    if response.must_revalidate:
        return decide(REVALIDATE, "must-revalidate forbids serving stale")
    if shared and (response.proxy_revalidate or response.s_maxage is not None):
        return decide(REVALIDATE, "shared cache may not serve this response stale")
    return decide(SERVE_STALE, "stale within stale-while-revalidate window")
