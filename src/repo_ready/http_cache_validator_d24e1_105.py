"""Parse HTTP ``Cache-Control`` fields and decide how a cache may reuse a response.

Pure standard library, following RFC 9111 plus the ``stale-while-revalidate``
(RFC 5861) and ``immutable`` (RFC 8246) extensions.

* :func:`parse_cache_control` parses a request or response field value.
* :func:`compute_freshness_lifetime` and :func:`compute_current_age` implement
  sections 4.2.1 and 4.2.3.
* :func:`decide_cache_action` combines them into one of :data:`ACTIONS`:

  - ``store_fresh``: the response may be stored and is reusable as is;
  - ``revalidate``: it may be stored but must be validated before reuse;
  - ``serve_stale``: it is stale, but may still be served (while revalidating
    in the background, or because the request accepts stale responses);
  - ``bypass``: this cache must neither store nor reuse it.

Malformed header text never raises.  A malformed delta-seconds argument is
rejected and its directive name listed in :attr:`CacheControl.invalid`; a
response whose applicable lifetime directive was rejected has no usable
freshness information and is revalidated.  Ambiguity is resolved towards less
caching: the qualified forms ``private="field"`` and ``no-cache="field"`` are
treated like the unqualified ones, as section 5.2.2 allows.

The clock is never read; callers pass every time, so decisions are deterministic.
Method and status cacheability, ``Vary`` matching, heuristic freshness and
``only-if-cached`` are left to the caller.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTIONS",
    "BYPASS",
    "MAX_DELTA_SECONDS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_cache_action",
    "parse_cache_control",
    "parse_delta_seconds",
    "parse_http_date",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"
ACTIONS: tuple[str, ...] = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Larger delta-seconds values are clamped to this (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

_FLAG_DIRECTIVES = frozenset(
    {
        "immutable",
        "must-revalidate",
        "no-cache",
        "no-store",
        "private",
        "proxy-revalidate",
        "public",
    }
)
_SECONDS_DIRECTIVES = frozenset(
    {"max-age", "max-stale", "min-fresh", "s-maxage", "stale-while-revalidate"}
)

# One list member.  Commas inside a closed quoted-string do not split; an
# unterminated quote is an ordinary character, so it cannot hide directives
# such as no-store that follow it.
_MEMBER = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,])+', re.DOTALL)
_DIGITS = re.compile(r"[0-9]+")

HeaderValue = str | Iterable[str] | None


@dataclass(frozen=True)
class CacheControl:
    """Parsed directives of a request or response ``Cache-Control`` field.

    Seconds are ``None`` when absent or rejected.  ``max_stale_any`` is set by
    ``max-stale`` without an argument.  ``invalid`` names the directives whose
    argument was rejected, in field order.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    max_stale_any: bool = False
    min_fresh: int | None = None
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
    """A cache action, why it was chosen, and the numbers behind it.

    ``freshness_lifetime`` is ``None`` when the response carries no usable
    explicit freshness information.
    """

    action: str
    reason: str
    freshness_lifetime: float | None
    current_age: float


def parse_delta_seconds(value: str) -> int | None:
    """Return non-negative integer seconds, or ``None`` if ``value`` is malformed.

    Only ASCII digits are accepted: no sign, fraction or whitespace.
    """
    if not _DIGITS.fullmatch(value):
        return None
    digits = value.lstrip("0")
    # Checking the length first avoids int()'s limit on very long strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits or "0"), MAX_DELTA_SECONDS)


def parse_http_date(value: str) -> float | None:
    """Return the POSIX timestamp of an HTTP date, or ``None`` if malformed."""
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (IndexError, OverflowError, TypeError, ValueError):
        return None


def parse_cache_control(value: HeaderValue) -> CacheControl:
    """Parse a ``Cache-Control`` value, or an iterable of repeated field lines.

    Directive names are case-insensitive and unknown ones are ignored.  When a
    directive with a seconds argument is repeated, its first occurrence counts.
    """
    fields: dict[str, int | bool] = {}
    seen: set[str] = set()
    invalid: list[str] = []
    for line in _lines(value):
        for member in _MEMBER.findall(line):
            raw_name, separator, argument = member.strip().partition("=")
            name = raw_name.strip().lower()
            attribute = name.replace("-", "_")
            if name in _FLAG_DIRECTIVES:
                fields[attribute] = True
            elif name in _SECONDS_DIRECTIVES and name not in seen:
                seen.add(name)
                if name == "max-stale" and not separator:
                    fields["max_stale_any"] = True
                    continue
                if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                    argument = argument[1:-1]
                seconds = parse_delta_seconds(argument)
                # Whitespace before "=" is not valid directive syntax either.
                if seconds is None or raw_name != raw_name.rstrip():
                    invalid.append(name)
                else:
                    fields[attribute] = seconds
    return CacheControl(**fields, invalid=tuple(invalid))


def compute_freshness_lifetime(
    cache_control: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> float | None:
    """Return the response's explicit freshness lifetime in seconds.

    The first applicable source wins: ``s-maxage`` (shared caches only),
    ``max-age``, then ``expires - date`` (POSIX timestamps).  If that source was
    malformed, or none is present, the result is ``None``.
    """
    if shared and _has_s_maxage(cache_control):
        return cache_control.s_maxage
    if cache_control.max_age is not None or "max-age" in cache_control.invalid:
        return cache_control.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return None


def compute_current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date: float | None = None,
    age: int = 0,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    ``age`` is the received ``Age`` value and ``date`` the origin's ``Date``.
    Negative intervals caused by clock skew count as zero.
    """
    apparent_age = 0 if date is None else max(0, response_time - date)
    corrected_age = age + max(0, response_time - request_time)
    resident_time = max(0, now - response_time)
    return max(apparent_age, corrected_age) + resident_time


def decide_cache_action(
    response_headers: Mapping[str, HeaderValue],
    *,
    now: float,
    request_time: float,
    response_time: float,
    shared: bool,
    request_headers: Mapping[str, HeaderValue] | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache may do with a response.

    ``request_time`` and ``response_time`` are when the stored response was
    requested and received; all times are POSIX timestamps.  Header names are
    case-insensitive.

    ``no-store`` outranks everything, then ``private`` (shared caches), then
    ``no-cache``.  In a shared cache ``s-maxage`` also implies
    ``proxy-revalidate``, so it disables ``stale-while-revalidate`` there.  A
    fresh ``immutable`` response ignores the request's ``max-age``, which
    browsers send on reload, but still honours its ``no-cache``.
    """
    request_headers = request_headers or {}
    response = parse_cache_control(_header(response_headers, "cache-control"))
    request = parse_cache_control(_header(request_headers, "cache-control"))

    date = _first_date(response_headers, "date")
    if date is None:
        date = response_time
    expires = None
    if _header(response_headers, "expires"):
        expires = _first_date(response_headers, "expires")
        if expires is None:
            expires = date  # An invalid Expires means "already expired".
    lifetime = compute_freshness_lifetime(response, shared=shared, date=date, expires=expires)
    current_age = compute_current_age(
        now=now,
        request_time=request_time,
        response_time=response_time,
        date=date,
        age=_age_value(response_headers),
    )
    authorized = bool(_header(request_headers, "authorization"))
    action, reason = _choose(request, response, lifetime, current_age, shared, authorized)
    return CacheDecision(action, reason, lifetime, current_age)


def _choose(
    request: CacheControl,
    response: CacheControl,
    lifetime: float | None,
    age: float,
    shared: bool,
    authorized: bool,
) -> tuple[str, str]:
    if response.no_store:
        return BYPASS, "response no-store"
    if request.no_store:
        return BYPASS, "request no-store"
    if shared and response.private:
        return BYPASS, "private response in shared cache"
    if shared and authorized:
        # RFC 9111 section 3.5.
        if not (response.public or response.must_revalidate or response.s_maxage is not None):
            return BYPASS, "authorized request in shared cache"

    if response.no_cache:
        return REVALIDATE, "response no-cache"
    if request.no_cache:
        return REVALIDATE, "request no-cache"
    if lifetime is None:
        return REVALIDATE, "no usable freshness information"

    fresh = lifetime > age
    if request.max_age is not None and age > request.max_age:
        if not (fresh and response.immutable):
            return REVALIDATE, "request max-age exceeded"
    if request.min_fresh is not None and lifetime - age < request.min_fresh:
        return REVALIDATE, "request min-fresh not met"
    if fresh:
        return STORE_FRESH, "fresh"

    if response.must_revalidate:
        return REVALIDATE, "stale with must-revalidate"
    if shared and (response.proxy_revalidate or _has_s_maxage(response)):
        return REVALIDATE, "stale with proxy-revalidate or s-maxage"
    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return SERVE_STALE, "within stale-while-revalidate"
    if request.max_stale_any or (request.max_stale is not None and staleness <= request.max_stale):
        return SERVE_STALE, "allowed by request max-stale"
    return REVALIDATE, "stale"


def _has_s_maxage(cache_control: CacheControl) -> bool:
    return cache_control.s_maxage is not None or "s-maxage" in cache_control.invalid


def _lines(value: HeaderValue) -> list[str]:
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def _header(headers: Mapping[str, HeaderValue], name: str) -> list[str]:
    return [line for key, value in headers.items() if key.lower() == name for line in _lines(value)]


def _first_date(headers: Mapping[str, HeaderValue], name: str) -> float | None:
    lines = _header(headers, name)
    return parse_http_date(lines[0]) if lines else None


def _age_value(headers: Mapping[str, HeaderValue]) -> int:
    """Return the first ``Age`` member; section 5.1 says to ignore a malformed one."""
    lines = _header(headers, "age")
    if not lines:
        return 0
    return parse_delta_seconds(lines[0].split(",")[0].strip()) or 0
