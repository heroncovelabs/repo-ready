"""Cache-Control parsing and reuse decisions for an otherwise eligible response.

The caller handles cache keys, methods, status codes, Authorization, and Vary.
This module uses explicit freshness information only; it does not assign
heuristic lifetimes or perform network requests.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
import re
from typing import Literal

CacheAction = Literal["store_fresh", "revalidate", "serve_stale", "bypass"]
CacheControlHeader = str | Iterable[str] | None

_MAX_DELTA_SECONDS = 2**31
_DELTA_LIMIT = str(_MAX_DELTA_SECONDS)
_DELTA_PATTERN = re.compile(r"[0-9]+")
_AGE_DIRECTIVES = frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "immutable",
        "private",
        "public",
        "must-revalidate",
        "proxy-revalidate",
    }
)

@dataclass(frozen=True)
class CacheControl:
    """Parsed directives, with invalid or duplicate age values recorded separately."""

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
    invalid_age_directives: frozenset[str] = frozenset()
    malformed: bool = False

@dataclass(frozen=True)
class CacheDecision:
    """Decision plus the response's freshness lifetime and current age in seconds."""

    action: CacheAction
    freshness_lifetime: float
    current_age: float

def _members(value: str) -> Iterator[tuple[str, bool]]:
    """Split a header list without splitting commas inside quoted strings."""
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
            yield value[start:index], True
            start = index + 1
    yield value[start:], not quoted

def _delta_seconds(value: str) -> int | None:
    if _DELTA_PATTERN.fullmatch(value) is None:
        return None
    digits = value.lstrip("0") or "0"
    if len(digits) > len(_DELTA_LIMIT) or (
        len(digits) == len(_DELTA_LIMIT) and digits > _DELTA_LIMIT
    ):
        return _MAX_DELTA_SECONDS
    return int(digits)

def parse_cache_control(header: CacheControlHeader) -> CacheControl:
    """Parse one Cache-Control field value or an iterable of repeated values.

    Unknown directives are ignored. Quoted decimal arguments are accepted.
    Qualified ``private`` and ``no-cache`` are treated conservatively as
    applying to the whole response, since this engine does not strip fields.
    """
    fields = () if header is None else (header,) if isinstance(header, str) else header
    ages: dict[str, int] = {}
    seen_ages: set[str] = set()
    invalid_ages: set[str] = set()
    flags: set[str] = set()
    malformed = False

    for field in fields:
        for member, balanced in _members(field):
            name, separator, argument = member.strip(" \t").partition("=")
            name = name.strip(" \t").lower()
            if not balanced:
                malformed = True
            if name in _FLAG_DIRECTIVES:
                flags.add(name)
            elif name in _AGE_DIRECTIVES:
                value = argument.strip(" \t")
                if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
                    value = value[1:-1]
                age = _delta_seconds(value) if separator and balanced else None
                if age is None or name in seen_ages:
                    invalid_ages.add(name)
                    ages.pop(name, None)
                else:
                    ages[name] = age
                seen_ages.add(name)

    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        invalid_age_directives=frozenset(invalid_ages),
        malformed=malformed,
    )

def _http_timestamp(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return date.timestamp()
    except (ValueError, TypeError, OverflowError, OSError):
        return None

def compute_current_age(
    *,
    request_time: float,
    response_time: float,
    now: float,
    date: str | None = None,
    age: int | str | None = None,
) -> float:
    """Compute RFC 9111 current age using timestamps in Unix seconds.

    ``request_time`` and ``response_time`` refer to the original upstream
    exchange. An absent or invalid Age field contributes zero seconds.
    """
    date_value = _http_timestamp(date)
    apparent_age = max(0.0, response_time - date_value) if date_value is not None else 0.0
    if isinstance(age, str):
        age_value = _delta_seconds(age.strip(" \t")) or 0
    elif isinstance(age, int):
        age_value = min(max(age, 0), _MAX_DELTA_SECONDS)
    else:
        age_value = 0
    response_delay = max(0.0, response_time - request_time)
    resident_time = max(0.0, now - response_time)
    return max(apparent_age, age_value + response_delay) + resident_time

def _freshness_limit(response: CacheControl, shared: bool) -> tuple[int | None, bool]:
    """Return the selected max-age value and whether that limit is invalid."""
    if shared and (
        response.s_maxage is not None or "s-maxage" in response.invalid_age_directives
    ):
        return response.s_maxage, "s-maxage" in response.invalid_age_directives
    return response.max_age, "max-age" in response.invalid_age_directives

def compute_freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool = False,
    response_time: float = 0.0,
    date: str | None = None,
    expires: str | None = None,
) -> float:
    """Use s-maxage (shared only), max-age, or Expires, in that order."""
    limit, invalid = _freshness_limit(response, shared)
    if invalid:
        return 0.0
    if limit is not None:
        return float(limit)
    expires_value = _http_timestamp(expires)
    if expires_value is None:
        return 0.0
    date_value = _http_timestamp(date)
    origin = response_time if date_value is None else date_value
    return max(0.0, expires_value - origin)

def evaluate_cache(
    request_cache_control: CacheControlHeader = None,
    response_cache_control: CacheControlHeader = None,
    *,
    shared: bool = False,
    request_time: float,
    response_time: float,
    now: float,
    date: str | None = None,
    age: int | str | None = None,
    expires: str | None = None,
) -> CacheDecision:
    """Decide whether to store/reuse, revalidate, serve stale, or bypass.

    ``revalidate`` requires a successful upstream check before reuse.
    ``serve_stale`` permits reuse while revalidation proceeds in the background.
    This storage-oriented policy bypasses on request no-store; RFC 9111 does
    not require invalidating an already stored response in that case.
    ``immutable`` does not extend freshness or override explicit constraints.
    """
    request = parse_cache_control(request_cache_control)
    response = parse_cache_control(response_cache_control)
    lifetime = compute_freshness_lifetime(
        response, shared=shared, response_time=response_time, date=date, expires=expires
    )
    current_age = compute_current_age(
        request_time=request_time, response_time=response_time, now=now, date=date, age=age
    )
    _, invalid_lifetime = _freshness_limit(response, shared)
    action: CacheAction
    if (
        request.no_store
        or response.no_store
        or (shared and response.private)
        or request.malformed
        or response.malformed
    ):
        action = "bypass"
    elif (
        request.no_cache
        or response.no_cache
        or invalid_lifetime
        or "max-age" in request.invalid_age_directives
        or (request.max_age is not None and current_age > request.max_age)
    ):
        action = "revalidate"
    elif current_age < lifetime:
        action = "store_fresh"
    elif (
        not response.must_revalidate
        and not (shared and (response.proxy_revalidate or response.s_maxage is not None))
        and response.stale_while_revalidate is not None
        and current_age < lifetime + response.stale_while_revalidate
    ):
        action = "serve_stale"
    else:
        action = "revalidate"
    return CacheDecision(action, lifetime, current_age)
