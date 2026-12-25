"""Parse HTTP ``Cache-Control`` headers and decide how a cache may use a response.

:func:`parse_cache_control` turns a request or response header into a
:class:`CacheControl`.  :func:`decide_cache_action` combines both messages
with the clock and returns one of four RFC 9111 outcomes:

* ``store_fresh`` - the response may be stored and served without validation,
* ``serve_stale`` - it is stale, but may be served (revalidate in background
  when ``stale-while-revalidate`` allowed it),
* ``revalidate`` - it may be stored, but must be validated before being served,
* ``bypass`` - this cache must neither store nor reuse it.

Malformed input never raises.  A malformed ``max-age`` or ``s-maxage`` makes
the response stale instead of silently falling back to a weaker directive.
Qualified ``no-cache="..."`` and ``private="..."`` are treated like their
unqualified forms, which RFC 9111 permits and which is always safe.

Heuristic freshness is not applied: a response without explicit expiration
has a lifetime of zero.  Checking the method, status code, ``Vary`` and
``only-if-cached`` is left to the caller.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from enum import Enum

# RFC 9111 section 1.2.2: larger delta-seconds values are clamped to 2^31.
MAX_DELTA_SECONDS = 2**31

Headers = Mapping[str, str] | Iterable[tuple[str, str]]

# A quoted argument may contain commas.  An unterminated quote is an ordinary
# character, so it cannot swallow the directives that follow it.
_MEMBER = re.compile(r'(?:=[ \t]*"(?:[^"\\]|\\.)*"|[^,])+')
_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')
_DIGITS = re.compile(r"[0-9]+")

_FLAG_DIRECTIVES = {
    "no-cache": "no_cache",
    "no-store": "no_store",
    "private": "private",
    "public": "public",
    "immutable": "immutable",
    "must-revalidate": "must_revalidate",
    "proxy-revalidate": "proxy_revalidate",
}
_DELTA_DIRECTIVES = {
    "max-age": "max_age",
    "s-maxage": "s_maxage",
    "stale-while-revalidate": "stale_while_revalidate",
    "max-stale": "max_stale",
    "min-fresh": "min_fresh",
}


class CacheAction(str, Enum):
    """What a cache should do with a response."""

    STORE_FRESH = "store_fresh"
    REVALIDATE = "revalidate"
    SERVE_STALE = "serve_stale"
    BYPASS = "bypass"


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives of one request or response.

    Durations are seconds, or ``None`` when absent or malformed.
    ``malformed`` keeps the text of each rejected member in header order and
    ``rejected`` the names of duration directives with a malformed value.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    max_stale: int | None = None
    min_fresh: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    must_revalidate: bool = False
    proxy_revalidate: bool = False
    malformed: tuple[str, ...] = ()
    rejected: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen action, why it was chosen, and the numbers behind it."""

    action: CacheAction
    reason: str
    freshness_lifetime: float
    current_age: float

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action.value,
            "reason": self.reason,
            "freshness_lifetime": self.freshness_lifetime,
            "current_age": self.current_age,
        }


def parse_delta_seconds(value: str | None) -> int | None:
    """Return a non-negative integer number of seconds, or ``None`` if malformed.

    Only ASCII digits are accepted, so signs and fractions are rejected.
    Values above :data:`MAX_DELTA_SECONDS` are clamped to it.
    """
    if value is None or not _DIGITS.fullmatch(value):
        return None
    digits = value.lstrip("0") or "0"
    # Compare lengths first: int() refuses extremely long digit strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` value case-insensitively.

    Unknown directives are ignored.  The first of several valid duplicates
    wins, but one malformed duplicate rejects that duration directive.
    """
    values: dict[str, int] = {}
    flags: dict[str, bool] = {}
    malformed: list[str] = []
    rejected: set[str] = set()
    for match in _MEMBER.finditer(header or ""):
        member = match.group().strip()
        if not member:
            continue
        raw_name, separator, raw_value = member.partition("=")
        name = raw_name.strip().lower()
        if not _TOKEN.fullmatch(name):
            malformed.append(member)
        elif name in _FLAG_DIRECTIVES:
            flags[_FLAG_DIRECTIVES[name]] = True
        elif name in _DELTA_DIRECTIVES:
            if name == "max-stale" and not separator:
                # Without an argument any staleness is acceptable.
                seconds: int | None = MAX_DELTA_SECONDS
            else:
                seconds = parse_delta_seconds(_unquote(raw_value.strip()))
            if seconds is None:
                malformed.append(member)
                rejected.add(name)
            else:
                values.setdefault(_DELTA_DIRECTIVES[name], seconds)
    for name in rejected:
        values.pop(_DELTA_DIRECTIVES[name], None)
    return CacheControl(
        **values, **flags, malformed=tuple(malformed), rejected=frozenset(rejected)
    )


def compute_freshness_lifetime(
    response_headers: Headers, *, shared: bool, response_time: float | None = None
) -> float:
    """Return the response's explicit freshness lifetime in seconds.

    Precedence is ``s-maxage`` (shared caches only), ``max-age``, then
    ``Expires`` minus ``Date``.  ``response_time`` (Unix time) stands in for a
    missing ``Date``.  Missing or malformed expiration yields 0.
    """
    headers = _collect_headers(response_headers)
    return _freshness_lifetime(headers, _cache_control(headers), shared, response_time)


def compute_current_age(
    response_headers: Headers,
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
) -> float:
    """Return the response's current age per RFC 9111 section 4.2.3.

    Times are Unix seconds; ``request_time`` defaults to ``response_time``.
    Malformed ``Age`` and ``Date`` fields are ignored, and clock skew never
    produces a negative age.
    """
    return _current_age(_collect_headers(response_headers), now, response_time, request_time)


def decide_cache_action(
    request_headers: Headers,
    response_headers: Headers,
    *,
    shared: bool,
    now: float,
    response_time: float,
    request_time: float | None = None,
) -> CacheDecision:
    """Decide how a shared or private cache may use a response for a request.

    ``response_time`` and ``request_time`` are when the response was received
    and its request sent, as Unix seconds.  The result depends only on the
    arguments.
    """
    request_fields = _collect_headers(request_headers)
    response_fields = _collect_headers(response_headers)
    request = _cache_control(request_fields)
    response = _cache_control(response_fields)
    lifetime = _freshness_lifetime(response_fields, response, shared, response_time)
    age = _current_age(response_fields, now, response_time, request_time)
    authorized = "authorization" in request_fields
    action, reason = _choose_action(request, response, shared, authorized, lifetime, age)
    return CacheDecision(action, reason, lifetime, age)


def _choose_action(
    request: CacheControl,
    response: CacheControl,
    shared: bool,
    authorized: bool,
    lifetime: float,
    age: float,
) -> tuple[CacheAction, str]:
    if response.no_store:
        return CacheAction.BYPASS, "response no-store"
    if request.no_store:
        return CacheAction.BYPASS, "request no-store"
    if shared and response.private:
        return CacheAction.BYPASS, "private response in shared cache"
    if shared and authorized and not (
        response.public or response.must_revalidate or response.s_maxage is not None
    ):
        return CacheAction.BYPASS, "authorized request in shared cache"

    if response.no_cache:
        return CacheAction.REVALIDATE, "response no-cache"
    if request.no_cache:
        return CacheAction.REVALIDATE, "request no-cache"
    if "max-age" in response.rejected and (not shared or response.s_maxage is None):
        return CacheAction.REVALIDATE, "malformed response max-age"
    if shared and "s-maxage" in response.rejected:
        return CacheAction.REVALIDATE, "malformed response s-maxage"
    if "min-fresh" in request.rejected:
        return CacheAction.REVALIDATE, "malformed request min-fresh"
    if request.min_fresh is not None and lifetime - age < request.min_fresh:
        return CacheAction.REVALIDATE, "request min-fresh not satisfied"

    fresh = lifetime > age
    # RFC 8246: an ordinary reload (request max-age=0) does not revalidate a
    # fresh immutable response; only request no-cache does.
    if not (fresh and response.immutable):
        if "max-age" in request.rejected:
            return CacheAction.REVALIDATE, "malformed request max-age"
        if request.max_age is not None and age > request.max_age:
            return CacheAction.REVALIDATE, "request max-age exceeded"
    if fresh:
        return CacheAction.STORE_FRESH, "fresh"

    if response.must_revalidate:
        return CacheAction.REVALIDATE, "stale with must-revalidate"
    if shared and response.proxy_revalidate:
        return CacheAction.REVALIDATE, "stale with proxy-revalidate"
    if shared and response.s_maxage is not None:
        # RFC 9111 section 5.2.2.10: s-maxage implies proxy-revalidate, so it
        # also overrides stale-while-revalidate and max-stale.
        return CacheAction.REVALIDATE, "stale with s-maxage"
    staleness = age - lifetime
    if request.max_stale is not None:
        # The client's limit also caps a longer stale-while-revalidate window.
        if staleness <= request.max_stale:
            return CacheAction.SERVE_STALE, "request max-stale"
        return CacheAction.REVALIDATE, "request max-stale exceeded"
    if request.max_age is not None:
        # RFC 9111 section 5.2.1.1: max-age alone refuses stale responses.
        return CacheAction.REVALIDATE, "request max-age refuses stale"
    window = response.stale_while_revalidate
    if window is not None and staleness <= window:
        return CacheAction.SERVE_STALE, "stale-while-revalidate"
    return CacheAction.REVALIDATE, "stale"


def _freshness_lifetime(
    headers: dict[str, list[str]],
    response: CacheControl,
    shared: bool,
    response_time: float | None,
) -> float:
    if shared:
        if "s-maxage" in response.rejected:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.rejected:
        return 0
    if response.max_age is not None:
        return response.max_age
    expires = _http_date(headers, "expires")
    date = _http_date(headers, "date")
    if date is None:
        date = response_time
    if expires is None or date is None:
        return 0
    return max(0, expires - date)


def _current_age(
    headers: dict[str, list[str]],
    now: float,
    response_time: float,
    request_time: float | None,
) -> float:
    # RFC 9111 section 5.1: use the first Age member, ignore it if invalid.
    age_value = parse_delta_seconds(headers.get("age", [""])[0].split(",")[0].strip()) or 0
    date = _http_date(headers, "date")
    apparent_age = 0 if date is None else max(0, response_time - date)
    response_delay = 0 if request_time is None else max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    return corrected_initial_age + max(0, now - response_time)


def _collect_headers(headers: Headers) -> dict[str, list[str]]:
    pairs = headers.items() if isinstance(headers, Mapping) else headers
    collected: dict[str, list[str]] = {}
    for name, value in pairs:
        collected.setdefault(name.strip().lower(), []).append(value)
    return collected


def _cache_control(headers: dict[str, list[str]]) -> CacheControl:
    return parse_cache_control(", ".join(headers.get("cache-control", [])))


def _http_date(headers: dict[str, list[str]], name: str) -> float | None:
    if name not in headers:
        return None
    try:
        parsed = parsedate_to_datetime(headers[name][0])
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (IndexError, OverflowError, TypeError, ValueError):
        return None


def _unquote(value: str) -> str:
    match = _QUOTED.fullmatch(value)
    return re.sub(r"\\(.)", r"\1", match.group(1)) if match else value
