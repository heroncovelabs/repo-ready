"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

Implements the parts of RFC 9111 (HTTP Caching) and RFC 8246 (``immutable``)
needed to answer "may this stored response be used for this request?":

* :func:`parse_cache_control` turns a request or response ``Cache-Control``
  header value into a :class:`CacheControl`.  Directive names are matched
  case-insensitively and quoted argument values are accepted (RFC 9111
  section 5.2).  When a directive is repeated the first occurrence wins.
* :func:`freshness_lifetime` implements section 4.2.1: ``s-maxage`` (shared
  caches only), then ``max-age``, then ``Expires`` minus ``Date``.  No
  heuristic freshness is applied.
* :func:`current_age` implements the age calculation of section 4.2.3.
* :func:`decide` combines both into one of four deterministic actions:

  ``bypass``
      The response must not be stored or served from cache.
  ``store_fresh``
      The response is fresh and may be served without contacting the origin.
  ``serve_stale``
      The response is stale but within its ``stale-while-revalidate`` window;
      serve it and revalidate in the background (RFC 5861).
  ``revalidate``
      The response must be validated with the origin before it is used.

Delta-seconds arguments (``max-age``, ``s-maxage``, ``stale-while-revalidate``
and the ``Age`` header) must be non-negative integers.  Malformed values such
as ``-1``, ``1.5`` or ``abc`` never raise: the directive is listed in
:attr:`CacheControl.invalid` and, as section 4.2.1 recommends, a response
whose applicable freshness directive is invalid is treated as stale.  Values
larger than 2**31 are clamped to 2**31 (section 1.2.2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "CacheAction",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

CacheAction = Literal["store_fresh", "revalidate", "serve_stale", "bypass"]

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_MAX_DELTA_SECONDS = 2**31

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
    """Directives recognised in one ``Cache-Control`` header value.

    Field-name arguments of ``private`` and ``no-cache`` are ignored; the
    directive then applies to the whole response.  ``invalid`` lists the
    names of delta-seconds directives whose argument was malformed.
    """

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
    """Outcome of :func:`decide`, with the numbers it was based on."""

    action: CacheAction
    reason: str
    freshness_lifetime: int
    current_age: int


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if not _DELTA_SECONDS_RE.fullmatch(value):
        return None
    return min(int(value), _MAX_DELTA_SECONDS)


def _split_directives(header: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = escaped = False
    for ch in header:
        if escaped:
            escaped = False
        elif in_quotes and ch == "\\":
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` header value; unknown directives are ignored."""
    fields: dict[str, object] = {}
    invalid: list[str] = []
    seen: set[str] = set()
    for directive in _split_directives(header or ""):
        raw_name, has_value, raw_value = directive.partition("=")
        name = raw_name.strip().lower()
        if name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(_unquote(raw_value.strip())) if has_value else None
            if seconds is None:
                invalid.append(name)
            else:
                fields[_DELTA_DIRECTIVES[name]] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[_FLAG_DIRECTIVES[name]] = True
    return CacheControl(**fields, invalid=tuple(invalid))  # type: ignore[arg-type]


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: float | None = None,
    expires: float | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    ``date`` and ``expires`` are the ``Date`` and ``Expires`` header values
    as epoch seconds.  A malformed applicable directive yields ``0``.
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
    if date is not None and expires is not None:
        return max(0, int(expires - date))
    return 0


def current_age(
    *,
    now: float,
    request_time: float,
    response_time: float,
    date: float | None = None,
    age: int | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    All times are epoch seconds: ``request_time`` when the request was sent,
    ``response_time`` when the response was received, ``date`` the ``Date``
    header and ``age`` the parsed ``Age`` header.
    """
    apparent_age = max(0.0, response_time - date) if date is not None else 0.0
    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = (age or 0) + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def decide(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    now: float,
    request_time: float | None = None,
    response_time: float | None = None,
    date: float | None = None,
    expires: float | None = None,
    age_header: str | None = None,
    authorized: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle a stored response for a request.

    ``shared`` selects shared (proxy/CDN) or private (browser) cache rules.
    ``response_time`` defaults to ``now`` and ``request_time`` to
    ``response_time``.  ``authorized`` marks a request carrying an
    ``Authorization`` header (section 3.5).  A malformed ``Age`` header is
    ignored.
    """
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    if response_time is None:
        response_time = now
    if request_time is None:
        request_time = response_time
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age = current_age(
        now=now,
        request_time=request_time,
        response_time=response_time,
        date=date,
        age=parse_delta_seconds(age_header),
    )

    def result(action: CacheAction, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return result("bypass", "no-store")
    if shared and response.private:
        return result("bypass", "private response in shared cache")
    if (
        shared
        and authorized
        and not (response.public or response.must_revalidate or response.s_maxage is not None)
    ):
        return result("bypass", "authorized request without public, must-revalidate or s-maxage")
    if response.no_cache:
        return result("revalidate", "response no-cache")

    fresh = lifetime > age
    if fresh and response.immutable:
        return result("store_fresh", "fresh immutable response")
    if request.no_cache:
        return result("revalidate", "request no-cache")
    if request.max_age is not None and age > request.max_age:
        return result("revalidate", "older than request max-age")
    if fresh:
        return result("store_fresh", "fresh")

    if response.must_revalidate or (
        shared and (response.proxy_revalidate or response.s_maxage is not None)
    ):
        return result("revalidate", "stale and must be revalidated")
    staleness = age - lifetime
    if response.stale_while_revalidate is not None and staleness <= response.stale_while_revalidate:
        return result("serve_stale", "within stale-while-revalidate window")
    return result("revalidate", "stale")
