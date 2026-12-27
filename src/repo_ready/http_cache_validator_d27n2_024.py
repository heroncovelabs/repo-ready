"""Cache-Control parsing and freshness decisions for a matched HTTP response.

The caller handles cache keys, Vary, methods, status codes, and HTTP I/O.
This module uses explicit freshness only; it does not assign heuristic TTLs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import Literal

__all__ = ["CacheControl", "CacheDecision", "evaluate_cache", "parse_cache_control"]

_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_DIGITS = re.compile(r"[0-9]+")
_INVALID_FIELD_CHAR = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
_DELTA_LIMIT = 2**31

_AGE_DIRECTIVES = (
    ("max-age", "max_age"),
    ("s-maxage", "s_maxage"),
    ("stale-while-revalidate", "stale_while_revalidate"),
    ("min-fresh", "min_fresh"),
    ("max-stale", "max_stale"),
)

@dataclass(frozen=True)
class CacheControl:
    """Parsed directives; missing or rejected delta-seconds are ``None``.

    ``invalid_age_directives`` contains lowercase names of malformed or repeated
    age directives. ``malformed`` marks an unsafe field boundary (an unclosed
    quote or an illegal control character). Unknown directives are ignored.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    min_fresh: int | None = None
    max_stale: int | None = None
    unlimited_max_stale: bool = False
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    invalid_age_directives: tuple[str, ...] = ()
    malformed: bool = False

@dataclass(frozen=True)
class CacheDecision:
    """Cache action and its timing inputs in seconds.

    ``store_fresh`` permits storing or reusing the fresh response. ``revalidate``
    requires successful validation or a fresh fetch before reuse. ``serve_stale``
    permits immediate stale reuse; ``background_revalidation`` indicates that
    stale-while-revalidate supplied the permission. ``bypass`` means not to use
    this response through the cache for this transaction.
    """

    action: Literal["store_fresh", "revalidate", "serve_stale", "bypass"]
    freshness_lifetime: float
    current_age: float
    background_revalidation: bool = False

def _split_directives(value: str) -> tuple[list[str], bool]:
    """Find list separators without splitting commas inside quoted values."""
    members: list[str] = []
    start = 0
    quoted = escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            members.append(value[start:index])
            start = index + 1
    if not quoted:
        members.append(value[start:])
    return members, quoted

def _delta_seconds(value: str) -> int | None:
    if not _DIGITS.fullmatch(value):
        return None
    # Bound conversion before calling int, including on very long inputs.
    digits = value.lstrip("0")
    if len(digits) > 10:
        return _DELTA_LIMIT
    return min(int(digits or "0"), _DELTA_LIMIT)

def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a Cache-Control field value from either a request or a response.

    Comma-separated field lines may be combined before calling. Quoted numeric
    arguments are accepted. A repeated numeric directive is rejected rather
    than choosing a value. Qualified ``private`` and ``no-cache`` restrict the
    entire response because this engine cannot remove individual fields.
    """
    if value is None:
        return CacheControl()
    if not isinstance(value, str):
        raise TypeError("Cache-Control must be text or None")
    if _INVALID_FIELD_CHAR.search(value):
        return CacheControl(malformed=True)

    members, malformed = _split_directives(value)
    arguments: dict[str, list[str | None]] = {}
    for member in members:
        name, equals, arg = member.partition("=")
        name = name.strip(" \t").lower()
        if _TOKEN.fullmatch(name):
            arguments.setdefault(name, []).append(arg.strip(" \t") if equals else None)

    ages: dict[str, int | None] = {}
    invalid: list[str] = []
    unlimited = False
    for name, field in _AGE_DIRECTIVES:
        values = arguments.get(name)
        if not values:
            continue
        if len(values) == 1:
            argument = values[0]
            if name == "max-stale" and argument is None:
                unlimited = True
                continue
            if argument is not None:
                if len(argument) >= 2 and argument.startswith('"') and argument.endswith('"'):
                    argument = argument[1:-1]
                seconds = _delta_seconds(argument)
                if seconds is not None:
                    ages[field] = seconds
                    continue
        invalid.append(name)

    return CacheControl(
        **ages,
        unlimited_max_stale=unlimited,
        no_cache="no-cache" in arguments,
        no_store="no-store" in arguments,
        immutable=arguments.get("immutable") == [None],
        private="private" in arguments,
        public=arguments.get("public") == [None],
        must_revalidate="must-revalidate" in arguments,
        proxy_revalidate="proxy-revalidate" in arguments,
        invalid_age_directives=tuple(sorted(invalid)),
        malformed=malformed,
    )

def _header(headers: Mapping[str, str], name: str) -> str | None:
    values = [value for key, value in headers.items() if key.lower() == name]
    return ", ".join(values) if values else None

def _http_date(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return date.timestamp()
    except (ValueError, OverflowError, OSError):
        return None

def _freshness_lifetime(
    control: CacheControl,
    shared: bool,
    expires: float | None,
    date: float,
) -> tuple[float, bool]:
    invalid = control.invalid_age_directives
    if shared:
        if "s-maxage" in invalid:
            return 0.0, False
        if control.s_maxage is not None:
            return float(control.s_maxage), True
    if "max-age" in invalid:
        return 0.0, False
    if control.max_age is not None:
        return float(control.max_age), True
    return (max(0.0, expires - date) if expires is not None else 0.0), True

def evaluate_cache(
    request_headers: Mapping[str, str],
    response_headers: Mapping[str, str],
    *,
    request_time: float,
    response_time: float,
    now: float,
    shared: bool = True,
) -> CacheDecision:
    """Evaluate the response using case-insensitive HTTP header names.

    Times are Unix seconds: the upstream request's send time, the response's
    receipt time, and the decision time. In a shared cache, s-maxage overrides
    max-age and Expires and precludes stale reuse. The request's max-age and
    min-fresh constrain reuse but do not redefine the response's lifetime.
    As a conservative policy, request no-store bypasses even an existing entry.
    Immutable never overrides an explicit request to revalidate.
    """
    if not all(isfinite(t) for t in (request_time, response_time, now)):
        raise ValueError("cache timestamps must be finite")
    if not request_time <= response_time <= now:
        raise ValueError("timestamps must satisfy request_time <= response_time <= now")

    request = parse_cache_control(_header(request_headers, "cache-control"))
    response = parse_cache_control(_header(response_headers, "cache-control"))
    date = _http_date(_header(response_headers, "date"))
    if date is None:
        date = response_time
    expires = _http_date(_header(response_headers, "expires"))
    lifetime, valid_lifetime = _freshness_lifetime(response, shared, expires, date)

    age_header = _header(response_headers, "age")
    age_value = 0 if age_header is None else _delta_seconds(age_header.strip(" \t"))
    apparent_age = max(0.0, response_time - date)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, (age_value or 0) + response_delay)
    age = corrected_initial_age + (now - response_time)

    if request.no_store or response.no_store or request.malformed or response.malformed:
        return CacheDecision("bypass", lifetime, age)
    if shared and response.private:
        return CacheDecision("bypass", lifetime, age)
    if shared and _header(request_headers, "authorization") is not None:
        if not (response.public or response.must_revalidate or response.s_maxage is not None):
            return CacheDecision("bypass", lifetime, age)

    if (
        request.no_cache
        or response.no_cache
        or age_value is None
        or not valid_lifetime
        or "max-age" in request.invalid_age_directives
        or "min-fresh" in request.invalid_age_directives
        or (request.max_age is not None and age > request.max_age)
        or (request.min_fresh is not None and lifetime - age < request.min_fresh)
    ):
        return CacheDecision("revalidate", lifetime, age)
    if age < lifetime:
        return CacheDecision("store_fresh", lifetime, age)

    if not response.must_revalidate and not (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        staleness = age - lifetime
        window = response.stale_while_revalidate
        if window is not None and 0 < window and staleness <= window:
            return CacheDecision("serve_stale", lifetime, age, background_revalidation=True)
        if request.unlimited_max_stale or (
            request.max_stale is not None and staleness <= request.max_stale
        ):
            return CacheDecision("serve_stale", lifetime, age)
    return CacheDecision("revalidate", lifetime, age)
