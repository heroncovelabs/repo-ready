"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

Directive names are matched case-insensitively. Malformed delta-seconds values
(negative, fractional, non-numeric or missing) never raise: the directive is
recorded in ``CacheControl.invalid`` and treated as ``0``, the most
conservative reading, so the response is considered stale rather than fresh.
"""

from __future__ import annotations

import dataclasses
import enum
import re

# RFC 9111 section 1.2.2: delta-seconds too large to represent are capped here.
MAX_DELTA_SECONDS = 2147483648

_DELTA_SECONDS = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = {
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


class CacheAction(str, enum.Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclasses.dataclass(frozen=True)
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


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    action: CacheAction
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
    items: list[str] = []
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
            items.append("".join(current))
            current = []
            continue
        current.append(char)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response Cache-Control header value."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    for item in _split_directives(header or ""):
        name, sep, raw_value = item.partition("=")
        name = name.strip().lower()
        value = raw_value if sep else None
        if name in _AGE_DIRECTIVES:
            attr = _AGE_DIRECTIVES[name]
            if attr in fields:
                continue  # RFC 9111 section 4.2.1: use the first occurrence.
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
                seconds = 0
            fields[attr] = seconds
        elif name in _FLAG_DIRECTIVES:
            # Qualified forms such as private="Set-Cookie" apply to the whole response.
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(invalid=tuple(invalid), **fields)  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl, *, shared: bool, expires_lifetime: int | None = None
) -> int:
    """RFC 9111 section 4.2.1: s-maxage (shared only), then max-age, then Expires."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    if expires_lifetime is not None:
        return max(0, expires_lifetime)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_header: str | None = None,
) -> int:
    """RFC 9111 section 4.2.3 current_age; times are epoch seconds."""
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date_value) if date_value is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: int,
    expires_lifetime: int | None = None,
) -> CacheDecision:
    """Choose a deterministic cache action for a stored response."""
    lifetime = freshness_lifetime(response, shared=shared, expires_lifetime=expires_lifetime)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(CacheAction.STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(CacheAction.REVALIDATE, "older than request max-age")
    if fresh:
        return result(CacheAction.STORE_FRESH, "fresh")

    # RFC 9111 section 5.2.2.10: s-maxage implies proxy-revalidate.
    proxy_revalidate = response.proxy_revalidate or response.s_maxage is not None
    if response.must_revalidate or (shared and proxy_revalidate):
        return result(CacheAction.REVALIDATE, "stale and revalidation required")
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")
