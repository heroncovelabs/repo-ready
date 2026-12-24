"""Parse HTTP ``Cache-Control`` and decide how a cache may use a response.

Pure standard library implementation of the RFC 9111 freshness model, plus
``stale-while-revalidate`` (RFC 5861) and ``immutable`` (RFC 8246).  No clock
is read: callers pass every time as seconds since the epoch, so the same
inputs always give the same decision.

Headers
-------
Headers are a mapping of field name (any case) to a string, or to a list of
strings for a field sent on several lines.  :func:`parse_cache_control` never
raises on malformed text:

- directive names are case-insensitive, unknown directives are ignored, and
  the first of several valid duplicates wins;
- ages must be non-negative ASCII integers, optionally quoted, and are capped
  at :data:`MAX_DELTA_SECONDS`;
- a directive with a negative, non-integer or missing age has the value
  ``None`` and is named in :attr:`CacheControl.malformed`;
- the qualified forms ``no-cache="field"`` and ``private="field"`` are
  treated as the stricter unqualified directives, as RFC 9111 permits.

Actions
-------
:func:`decide_cache_action` returns one of :data:`ACTIONS`:

- ``bypass``: the response must not be stored or reused;
- ``store_fresh``: it may be stored and served without validation;
- ``serve_stale``: it is stale but may be served, because of
  ``stale-while-revalidate`` or the request's ``max-stale``;
- ``revalidate``: it may be stored but must be validated before being served.

A response whose applicable age directive is malformed is considered stale
and is always revalidated.  ``must-revalidate``, and in a shared cache
``proxy-revalidate`` and ``s-maxage``, prohibit serving stale (RFC 9111
section 4.2.4), even alongside ``stale-while-revalidate``.

Matching ``Vary`` and answering 504 for an ``only-if-cached`` request that
cannot be served from the cache are left to the caller.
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
    "Freshness",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

#: Every action :func:`decide_cache_action` can return.
ACTIONS = (STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS)

#: Larger ages are capped to this value (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

#: Heuristic freshness: a tenth of the time since modification, up to a day.
_HEURISTIC_DIVISOR = 10
_HEURISTIC_LIMIT = 86400

#: Status codes cacheable without explicit freshness (RFC 9110 section 15.1),
#: except 206, since partial responses are not supported.
_HEURISTIC_STATUSES = frozenset({200, 203, 204, 300, 301, 308, 404, 405, 410, 414, 501})
_UNSTORABLE_STATUSES = frozenset({206, 304})

_AGE_DIRECTIVES = frozenset(
    {"max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"}
)
_FLAG_DIRECTIVES = frozenset(
    {
        "no-cache",
        "no-store",
        "private",
        "public",
        "immutable",
        "must-revalidate",
        "proxy-revalidate",
        "only-if-cached",
    }
)

# A comma-separated member; commas inside a quoted argument do not split it.
# An unterminated quote is an ordinary character, so it cannot hide the
# directives that follow it.
_MEMBER = re.compile(r'(?:(?<==)"(?:[^"\\]|\\.)*"|[^,])+', re.DOTALL)
_NAME = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_DELTA_ARGUMENT = re.compile(r'=(?:([0-9]+)|"([0-9]+)")')
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed request or response directives."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    #: ``MAX_DELTA_SECONDS`` when sent without a value: any staleness is fine.
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    only_if_cached: bool = False
    #: Names of rejected age directives, and members without a valid name.
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class Freshness:
    """A freshness lifetime in seconds and where it came from.

    ``source`` is ``s-maxage``, ``max-age``, ``expires``, ``heuristic``,
    ``none`` (no freshness information) or ``invalid`` (malformed age).
    """

    lifetime: float
    source: str


@dataclass(frozen=True)
class CacheDecision:
    """The action to take, why, and the values it was based on."""

    action: str
    reason: str
    freshness_lifetime: float
    current_age: float
    #: True when the stale response must also be refreshed in the background.
    background_revalidate: bool = False


def _delta_seconds(digits: str) -> int:
    significant = digits.lstrip("0")
    # Checked first because int() raises on extremely long digit strings.
    if len(significant) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(significant or "0"), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` value, or the values of repeated headers."""
    lines = () if header is None else (header,) if isinstance(header, str) else header
    ages: dict[str, int] = {}
    flags: set[str] = set()
    malformed: list[str] = []

    for line in lines:
        for raw_member in _MEMBER.findall(line):
            member = raw_member.strip()
            if not member:
                continue
            raw_name = member.partition("=")[0].rstrip()
            if not _NAME.fullmatch(raw_name):
                malformed.append(member)
                continue
            name = raw_name.lower()
            argument = member[len(raw_name) :]
            if name in _FLAG_DIRECTIVES:
                flags.add(name)
            elif name in _AGE_DIRECTIVES:
                match = _DELTA_ARGUMENT.fullmatch(argument)
                if match:
                    ages.setdefault(name, _delta_seconds(match[1] or match[2]))
                elif name == "max-stale" and not argument:
                    ages.setdefault(name, MAX_DELTA_SECONDS)
                else:
                    malformed.append(name)

    # One malformed occurrence makes the whole directive untrustworthy.
    values = {name: age for name, age in ages.items() if name not in malformed}
    return CacheControl(
        max_age=values.get("max-age"),
        s_maxage=values.get("s-maxage"),
        stale_while_revalidate=values.get("stale-while-revalidate"),
        max_stale=values.get("max-stale"),
        min_fresh=values.get("min-fresh"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        private="private" in flags,
        public="public" in flags,
        immutable="immutable" in flags,
        must_revalidate="must-revalidate" in flags,
        proxy_revalidate="proxy-revalidate" in flags,
        only_if_cached="only-if-cached" in flags,
        malformed=tuple(dict.fromkeys(malformed)),
    )


_Headers = Mapping[str, str | Iterable[str]]


def _field_lines(headers: _Headers | None, name: str) -> list[str]:
    lines: list[str] = []
    for key, value in (headers or {}).items():
        if key.lower() == name:
            lines.extend((value,) if isinstance(value, str) else value)
    return lines


def _http_date(lines: list[str]) -> float | None:
    """Return the epoch seconds of a single HTTP date, or None if invalid."""
    if len(lines) != 1:
        return None
    try:
        parsed = parsedate_to_datetime(lines[0])
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def freshness_lifetime(
    response_headers: _Headers,
    *,
    shared: bool,
    response_time: float,
    status: int = 200,
) -> Freshness:
    """Return the freshness lifetime of a response (RFC 9111 section 4.2.1).

    The first applicable of ``s-maxage`` (shared caches only), ``max-age``,
    ``Expires`` and the ``Last-Modified`` heuristic is used.  A malformed
    applicable directive or ``Expires`` gives a lifetime of zero.
    ``response_time`` stands in for a missing or invalid ``Date``.
    """
    control = parse_cache_control(_field_lines(response_headers, "cache-control"))
    candidates = [("max-age", control.max_age)]
    if shared:
        candidates.insert(0, ("s-maxage", control.s_maxage))
    for name, age in candidates:
        if name in control.malformed:
            return Freshness(0, "invalid")
        if age is not None:
            return Freshness(age, name)

    date = _http_date(_field_lines(response_headers, "date"))
    if date is None:
        date = response_time

    expires_lines = _field_lines(response_headers, "expires")
    if expires_lines:
        expires = _http_date(expires_lines)
        # An invalid date, notably "0", means already expired.
        lifetime = 0 if expires is None else expires - date
        return Freshness(min(max(0, lifetime), MAX_DELTA_SECONDS), "expires")

    modified = _http_date(_field_lines(response_headers, "last-modified"))
    if modified is not None and (control.public or status in _HEURISTIC_STATUSES):
        lifetime = max(0, date - modified) / _HEURISTIC_DIVISOR
        return Freshness(min(lifetime, _HEURISTIC_LIMIT), "heuristic")
    return Freshness(0, "none")


def current_age(
    response_headers: _Headers,
    *,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age of a response (RFC 9111 section 4.2.3).

    ``request_time`` and ``response_time`` are when the stored response was
    requested and received.  Invalid ``Age`` and ``Date`` fields are ignored,
    and clock skew never makes an age negative.
    """
    age_value = 0
    age_lines = _field_lines(response_headers, "age")
    if age_lines:
        # Only the first member of a list counts (RFC 9111 section 5.1).
        first = age_lines[0].split(",")[0].strip()
        if _DIGITS.fullmatch(first):
            age_value = _delta_seconds(first)

    date = _http_date(_field_lines(response_headers, "date"))
    apparent_age = 0 if date is None else max(0, response_time - date)
    corrected_age = age_value + max(0, response_time - request_time)
    return max(apparent_age, corrected_age) + max(0, now - response_time)


def _bypass_reason(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    method: str,
    status: int,
    authorized: bool,
    has_expires: bool,
) -> str | None:
    """Return why the response must not be stored, or None if it may be."""
    if response.no_store:
        return "response no-store"
    if request.no_store:
        return "request no-store"
    if method.upper() not in {"GET", "HEAD"}:
        return "method not cacheable"
    if status < 200 or status in _UNSTORABLE_STATUSES:
        return "status not cacheable"
    if shared and response.private:
        return "private response in shared cache"
    if (
        shared
        and authorized
        and not (response.public or response.must_revalidate or response.s_maxage is not None)
    ):
        return "authorized request in shared cache"
    explicit = (
        response.public
        or response.private
        or response.max_age is not None
        or (shared and response.s_maxage is not None)
        or has_expires
    )
    if not explicit and status not in _HEURISTIC_STATUSES:
        return "status not cacheable without explicit freshness"
    return None


def decide_cache_action(
    request_headers: _Headers | None,
    response_headers: _Headers,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
    method: str = "GET",
    status: int = 200,
) -> CacheDecision:
    """Decide what a shared or private cache may do with a response at ``now``.

    ``request_headers`` are those of the request being answered.  Directives
    are applied from most to least restrictive: storage prohibitions, then
    mandatory validation, then freshness, then permission to serve stale.
    """
    request = parse_cache_control(_field_lines(request_headers, "cache-control"))
    response = parse_cache_control(_field_lines(response_headers, "cache-control"))
    freshness = freshness_lifetime(
        response_headers, shared=shared, response_time=response_time, status=status
    )
    lifetime = freshness.lifetime
    age = current_age(
        response_headers, request_time=request_time, response_time=response_time, now=now
    )

    def decision(action: str, reason: str, background: bool = False) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age, background)

    bypass = _bypass_reason(
        request,
        response,
        shared=shared,
        method=method,
        status=status,
        authorized=bool(_field_lines(request_headers, "authorization")),
        has_expires=bool(_field_lines(response_headers, "expires")),
    )
    if bypass is not None:
        return decision(BYPASS, bypass)

    if response.no_cache:
        return decision(REVALIDATE, "response no-cache")
    if request.no_cache:
        return decision(REVALIDATE, "request no-cache")
    if freshness.source == "invalid":
        return decision(REVALIDATE, "malformed response freshness")
    if "max-age" in request.malformed or "min-fresh" in request.malformed:
        return decision(REVALIDATE, "malformed request freshness")

    fresh = lifetime > age
    # Browsers send max-age=0 on reload; immutable tells them not to validate.
    skip_reload = fresh and response.immutable and not shared and request.max_age == 0
    if request.max_age is not None and age > request.max_age and not skip_reload:
        return decision(REVALIDATE, "request max-age exceeded")
    if request.min_fresh is not None and lifetime - age < request.min_fresh:
        return decision(REVALIDATE, "request min-fresh not met")
    if fresh:
        return decision(STORE_FRESH, "fresh")

    if response.must_revalidate:
        return decision(REVALIDATE, "stale with must-revalidate")
    if shared and response.proxy_revalidate:
        return decision(REVALIDATE, "stale with proxy-revalidate")
    if shared and response.s_maxage is not None:
        return decision(REVALIDATE, "stale with s-maxage")

    staleness = age - lifetime
    window = response.stale_while_revalidate
    if window and staleness <= window:
        return decision(SERVE_STALE, "within stale-while-revalidate", True)
    if request.max_stale is not None and (
        request.max_stale == MAX_DELTA_SECONDS or staleness <= request.max_stale
    ):
        return decision(SERVE_STALE, "within request max-stale")
    return decision(REVALIDATE, "stale")
