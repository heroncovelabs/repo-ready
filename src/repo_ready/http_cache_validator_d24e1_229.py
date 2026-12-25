"""RFC 9111 Cache-Control parsing and freshness/revalidation decisions.

The parser turns request or response ``Cache-Control`` header values into a
:class:`CacheControl` record. Directive names are matched case-insensitively
and arguments may be tokens or quoted strings. Delta-seconds arguments that
are not plain non-negative integers are recorded in ``CacheControl.invalid``
instead of raising, and the decision engine treats a response with invalid
freshness information as stale (RFC 9111 section 4.2.1).

:func:`decide` combines the parsed directives with the response's current age
(see :func:`current_age`) and returns one of four deterministic actions:

* ``bypass``      - the response must not be stored or served from cache;
* ``store_fresh`` - the stored response is fresh and may be served as is;
* ``revalidate``  - the stored response must be validated with the origin;
* ``serve_stale`` - the stale response may be served while revalidating in
  the background (``stale-while-revalidate``, RFC 5861).
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

BYPASS = "bypass"
STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"

# RFC 9111 section 1.2.2: values larger than 2**31 are treated as 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "proxy-revalidate",
    "immutable",
    "private",
    "public",
)


@dataclasses.dataclass(frozen=True)
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    # Names of delta-seconds directives whose argument was malformed.
    invalid: Tuple[str, ...] = ()
    # Directives this module does not interpret, keyed by lowercase name.
    extensions: Tuple[Tuple[str, Optional[str]], ...] = ()


@dataclasses.dataclass(frozen=True)
class CacheDecision:
    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def parse_delta_seconds(value: Optional[str]) -> Optional[int]:
    """Return the delta-seconds value, or None when it is malformed."""
    if value is None:
        return None
    value = _unquote(value.strip())
    if not value or not value.isascii() or not value.isdigit():
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: Optional[str]) -> CacheControl:
    """Parse a Cache-Control header value; the first occurrence of a directive wins."""
    fields: Dict[str, object] = {}
    invalid = []
    extensions = []
    seen = set()
    for item in _split_directives(header or ""):
        name, sep, raw_value = item.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        value = raw_value.strip() if sep else None
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.append(name)
            else:
                fields[name.replace("-", "_")] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[name.replace("-", "_")] = True
        else:
            extensions.append((name, _unquote(value) if value is not None else None))
    return CacheControl(invalid=tuple(invalid), extensions=tuple(extensions), **fields)


def parse_age(value: Optional[str]) -> int:
    """Parse an Age header value; malformed values count as zero."""
    seconds = parse_delta_seconds(value)
    return 0 if seconds is None else seconds


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds per RFC 9111 section 4.2.1.

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. Invalid or missing freshness information yields zero.
    """
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid or response.max_age is None:
        return 0
    return response.max_age


def current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date_value: Optional[float] = None,
    age_value: int = 0,
) -> int:
    """Current age in seconds per RFC 9111 section 4.2.3."""
    apparent_age = 0.0
    if date_value is not None:
        apparent_age = max(0.0, response_time - date_value)
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    response: CacheControl,
    request: Optional[CacheControl] = None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Choose the cache action for a stored response of the given current age."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)
    age = max(0, age)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "fresh immutable response")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "older than request max-age")
    if fresh:
        return result(STORE_FRESH, "fresh")

    # s-maxage implies proxy-revalidate (RFC 9111 section 5.2.2.10).
    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return result(REVALIDATE, "stale and must revalidate")
    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return result(SERVE_STALE, "within stale-while-revalidate")
    return result(REVALIDATE, "stale")


def _split_directives(header: str):
    """Split on commas that are not inside quoted strings."""
    item = []
    in_quotes = escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            yield "".join(item)
            item = []
            continue
        item.append(char)
    yield "".join(item)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value
