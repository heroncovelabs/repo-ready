"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The parser is lenient: directive names are matched case-insensitively,
unknown directives are ignored, and malformed delta-seconds values (negative,
non-integer, missing) are recorded in ``CacheControl.invalid`` instead of
raising.  Following RFC 9111 section 4.2.1, a response whose freshness
information is invalid is treated as stale.
"""

from __future__ import annotations

import dataclasses
import enum
from typing import Optional

# RFC 9111 section 1.2.2: values too large to represent are capped here.
DELTA_SECONDS_MAX = 2147483648

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "must-revalidate", "immutable", "private", "public")


class CacheAction(str, enum.Enum):
    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclasses.dataclass(frozen=True)
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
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


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value, or None if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), DELTA_SECONDS_MAX)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted-string."""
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


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a request or response Cache-Control field value."""
    deltas: dict[str, Optional[int]] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    for part in _split_directives(header or ""):
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value if sep else None)
            if seconds is None:
                invalid.append(part.strip())
            # RFC 9111 section 4.2.1: use the first occurrence of a directive.
            deltas.setdefault(name, seconds)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        must_revalidate="must-revalidate" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def _has_invalid(cc: CacheControl, directive: str) -> bool:
    return any(entry.partition("=")[0].strip().lower() == directive for entry in cc.invalid)


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: Optional[int] = None,
    expires: Optional[int] = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``date`` and ``expires`` are the response's Date and Expires header values
    as epoch seconds.  Without explicit freshness information the lifetime is 0.
    """
    if shared and (response.s_maxage is not None or _has_invalid(response, "s-maxage")):
        return response.s_maxage or 0
    if response.max_age is not None or _has_invalid(response, "max-age"):
        return response.max_age or 0
    if date is not None and expires is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: Optional[int] = None,
    age_header: Optional[str] = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    All times are epoch seconds.  A missing Date is taken to be the response
    time; a missing or malformed Age header counts as 0.
    """
    date_value = response_time if date is None else date
    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date_value)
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
    date: Optional[int] = None,
    expires: Optional[int] = None,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a request.

    Rules are applied in a fixed order so the result is deterministic:
    no-store (either side) and ``private`` in a shared cache bypass the cache;
    a fresh ``immutable`` response is served even if the request asks for
    revalidation; ``no-cache`` and an exceeded request ``max-age`` force
    revalidation; otherwise fresh responses are served, and stale ones are
    served within ``stale-while-revalidate`` unless ``must-revalidate`` is set.
    """
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if request.no_store or response.no_store:
        return result(CacheAction.BYPASS, "no-store")
    if shared and response.private:
        return result(CacheAction.BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(CacheAction.REVALIDATE, "response no-cache")
    is_fresh = age < lifetime
    if is_fresh and response.immutable:
        return result(CacheAction.STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(CacheAction.REVALIDATE, "request no-cache")
    if _has_invalid(request, "max-age") or (request.max_age is not None and age > request.max_age):
        return result(CacheAction.REVALIDATE, "request max-age exceeded")
    if is_fresh:
        return result(CacheAction.STORE_FRESH, "fresh")
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window and not response.must_revalidate:
        return result(CacheAction.SERVE_STALE, "within stale-while-revalidate")
    return result(CacheAction.REVALIDATE, "stale")


def evaluate(
    request_header: Optional[str],
    response_header: Optional[str],
    *,
    shared: bool,
    age: int,
    date: Optional[int] = None,
    expires: Optional[int] = None,
) -> CacheDecision:
    """Parse both Cache-Control headers and return the cache decision."""
    return decide(
        parse_cache_control(request_header),
        parse_cache_control(response_header),
        shared=shared,
        age=age,
        date=date,
        expires=expires,
    )
