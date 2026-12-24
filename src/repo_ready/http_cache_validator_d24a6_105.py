"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

Pure standard library and deterministic: nothing here reads the clock or the
network.  :func:`parse_cache_control` reads request or response
``Cache-Control`` field values and :func:`evaluate_cache` turns a stored (or
just received) response into one of four actions for a shared or private
cache:

``store_fresh``
    The response may be stored and reused without contacting the origin.
``serve_stale``
    The response is stale but may be served, because of
    ``stale-while-revalidate`` (RFC 5861, revalidate in the background) or the
    request's ``max-stale``.
``revalidate``
    The response may be stored but must be validated with the origin before
    this request can use it.
``bypass``
    The cache must not store the response or answer this request with it.

Malformed input never raises.  An invalid ``max-age``, ``s-maxage`` or
``Expires`` makes the response stale; other invalid arguments grant nothing;
an invalid ``Age`` field is ignored (RFC 9111, section 5.1).  Qualified
``private="..."`` and ``no-cache="..."`` are treated as unqualified, which is
the conservative reading.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111, section 1.2.2: larger delta-seconds values are treated as 2**31.
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = frozenset(
    {
        "max-age",
        "s-maxage",
        "max-stale",
        "min-fresh",
        "stale-while-revalidate",
        "stale-if-error",
    }
)
# RFC 9110, section 15.1.
_HEURISTIC_STATUSES = frozenset(
    {200, 203, 204, 206, 300, 301, 308, 404, 405, 410, 414, 501}
)
_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_DIGITS = re.compile(r"[0-9]+")
_MEMBER = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*")*')


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``directives`` holds ``(lower-case name, argument or None)`` pairs in field
    order.  ``invalid`` names delta-seconds directives whose argument is
    malformed or conflicts between occurrences.  ``malformed`` lists list
    members that could not be read as directives at all.
    """

    directives: tuple[tuple[str, str | None], ...] = ()
    invalid: frozenset[str] = frozenset()
    malformed: tuple[str, ...] = ()

    def has(self, name: str) -> bool:
        """Return whether the directive is present, valid or not."""
        name = name.lower()
        return any(key == name for key, _ in self.directives)

    def seconds(self, name: str) -> int | None:
        """Return a delta-seconds argument, or ``None`` if absent or invalid."""
        name = name.lower()
        if name in self.invalid:
            return None
        for key, value in self.directives:
            if key == name:
                return _delta_seconds(value)
        return None


@dataclass(frozen=True)
class CacheDecision:
    """The outcome of :func:`evaluate_cache`; times are whole seconds.

    ``storable`` says whether the cache may keep the response.
    ``gateway_timeout`` is set when the request said ``only-if-cached`` and no
    stored response can be used, so the cache should answer 504.
    """

    action: str
    reason: str
    storable: bool
    freshness_lifetime: int
    current_age: int
    gateway_timeout: bool = False

    @property
    def is_fresh(self) -> bool:
        return self.freshness_lifetime > self.current_age


def _delta_seconds(value: str | None) -> int | None:
    if value is None or not _DIGITS.fullmatch(value):
        return None
    digits = value.lstrip("0") or "0"
    if len(digits) > 10:  # also keeps int() away from enormous strings
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def _split_members(text: str) -> list[str]:
    """Split a list field on commas that are not inside a quoted string."""
    members = []
    position = 0
    while position <= len(text):
        end = _MEMBER.match(text, position).end()
        if end < len(text) and text[end] == '"':
            # Unterminated quote: split the rest plainly so that it cannot
            # swallow later directives such as no-store.
            members.extend(text[position:].split(","))
            break
        members.append(text[position:end])
        position = end + 1
    return members


def _field_lines(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [line for line in value if isinstance(line, str)]


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse one ``Cache-Control`` value, or several field lines of it.

    Directive names are case-insensitive.  Token and quoted-string arguments
    are both accepted.
    """
    directives: list[tuple[str, str | None]] = []
    malformed: list[str] = []
    invalid: set[str] = set()
    seen: dict[str, int | None] = {}
    for line in _field_lines(value):
        for member in _split_members(line):
            member = member.strip(" \t")
            if not member:
                continue
            name, equals, argument = member.partition("=")
            spaced = name != name.rstrip(" \t") or argument != argument.lstrip(" \t")
            name = name.rstrip(" \t")
            argument = argument.lstrip(" \t")
            if not _TOKEN.fullmatch(name):
                malformed.append(member)
                continue
            name = name.lower()
            if len(argument) >= 2 and argument[0] == argument[-1] == '"':
                argument = re.sub(r"\\(.)", r"\1", argument[1:-1])
            parsed_argument = argument if equals else None
            directives.append((name, parsed_argument))
            if name not in _DELTA_DIRECTIVES:
                continue
            seconds = _delta_seconds(parsed_argument)
            # A bare max-stale is valid and means "any staleness".
            bare_max_stale = name == "max-stale" and not equals
            if spaced or (seconds is None and not bare_max_stale):
                invalid.add(name)
            if name in seen and seen[name] != seconds:
                invalid.add(name)
            seen[name] = seconds
    return CacheControl(tuple(directives), frozenset(invalid), tuple(malformed))


def _headers(headers: Mapping[str, str | Iterable[str]] | None) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for name, value in (headers or {}).items():
        result.setdefault(name.lower(), []).extend(_field_lines(value))
    return result


def _http_date(lines: list[str]) -> float | None:
    if not lines:
        return None
    try:
        parsed = parsedate_to_datetime(lines[0].strip())
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def _current_age(
    headers: dict[str, list[str]],
    request_time: float,
    response_time: float,
    now: float,
) -> int:
    """RFC 9111, section 4.2.3."""
    lines = headers.get("age")
    first = lines[0].split(",")[0].strip(" \t") if lines else None
    age_value = _delta_seconds(first) or 0
    date_value = _http_date(headers.get("date", []))
    apparent_age = 0 if date_value is None else max(0, response_time - date_value)
    corrected_age = age_value + max(0, response_time - request_time)
    resident_time = max(0, now - response_time)
    age = max(apparent_age, corrected_age) + resident_time
    return min(math.floor(age), MAX_DELTA_SECONDS)


def _freshness_lifetime(
    headers: dict[str, list[str]],
    control: CacheControl,
    shared: bool,
    status: int,
    response_time: float,
) -> int:
    """RFC 9111, sections 4.2.1 and 4.2.2."""
    for name in ("s-maxage", "max-age") if shared else ("max-age",):
        if control.has(name):
            return control.seconds(name) or 0
    date_value = _http_date(headers.get("date", []))
    if date_value is None:
        date_value = response_time
    if "expires" in headers:
        expires = _http_date(headers["expires"])
        lifetime = 0 if expires is None else expires - date_value
    else:
        modified = _http_date(headers.get("last-modified", []))
        heuristic = status in _HEURISTIC_STATUSES or control.has("public")
        if modified is None or not heuristic:
            return 0
        lifetime = (date_value - modified) / 10
    return min(max(0, math.floor(lifetime)), MAX_DELTA_SECONDS)


def _not_storable_reason(
    headers: dict[str, list[str]],
    request_headers: dict[str, list[str]],
    control: CacheControl,
    request: CacheControl,
    shared: bool,
    method: str,
    status: int,
) -> str | None:
    """RFC 9111, section 3."""
    if method not in ("GET", "HEAD"):
        return "method-not-cacheable"
    # Partial and 304 responses need combining logic that is out of scope.
    if not 200 <= status <= 599 or status in (206, 304):
        return "status-not-cacheable"
    if request.has("no-store"):
        return "request-no-store"
    understood = status in _HEURISTIC_STATUSES
    if control.has("must-understand"):
        if not understood:
            return "must-understand-unknown-status"
    elif control.has("no-store"):
        return "response-no-store"
    if shared and control.has("private"):
        return "private-response-in-shared-cache"
    if (
        shared
        and "authorization" in request_headers
        and not any(map(control.has, ("public", "s-maxage", "must-revalidate")))
    ):
        return "authorization-in-shared-cache"
    explicit = (
        control.has("public")
        or control.has("max-age")
        or "expires" in headers
        or (control.has("s-maxage") if shared else control.has("private"))
    )
    if not explicit and not understood:
        return "no-cacheability-information"
    return None


def evaluate_cache(
    response_headers: Mapping[str, str | Iterable[str]],
    *,
    shared: bool,
    now: float,
    response_time: float | None = None,
    request_time: float | None = None,
    request_headers: Mapping[str, str | Iterable[str]] | None = None,
    method: str = "GET",
    status: int = 200,
) -> CacheDecision:
    """Decide how a cache may use a response for the current request.

    Times are POSIX seconds.  ``request_time`` and ``response_time`` are when
    the origin request was sent and its response received; they default to
    ``response_time`` and ``now``.  ``request_headers``, ``method`` and
    ``status`` describe the current request and the response.  Matching the
    request to the stored response (URI and ``Vary`` fields) is the caller's
    job, except that ``Vary: *`` always requires revalidation.
    """
    if response_time is None:
        response_time = now
    if request_time is None:
        request_time = response_time
    headers = _headers(response_headers)
    asked = _headers(request_headers)
    control = parse_cache_control(headers.get("cache-control"))
    request = parse_cache_control(asked.get("cache-control"))
    age = _current_age(headers, request_time, response_time, now)
    lifetime = _freshness_lifetime(headers, control, shared, status, response_time)
    reason = _not_storable_reason(
        headers, asked, control, request, shared, method.upper(), status
    )
    storable = reason is None
    if storable:
        action, reason = _reuse(
            headers, asked, control, request, shared, lifetime, age
        )
    else:
        action = BYPASS
    return CacheDecision(
        action=action,
        reason=reason,
        storable=storable,
        freshness_lifetime=lifetime,
        current_age=age,
        gateway_timeout=request.has("only-if-cached")
        and action in (REVALIDATE, BYPASS),
    )


def _reuse(
    headers: dict[str, list[str]],
    request_headers: dict[str, list[str]],
    control: CacheControl,
    request: CacheControl,
    shared: bool,
    lifetime: int,
    age: int,
) -> tuple[str, str]:
    """RFC 9111, section 4: may a storable response be used as it is?"""
    if control.has("no-cache"):
        return REVALIDATE, "response-no-cache"
    if any("*" in line for line in headers.get("vary", [])):
        return REVALIDATE, "vary-any"
    pragma_no_cache = "cache-control" not in request_headers and any(
        "no-cache" in line.lower() for line in request_headers.get("pragma", [])
    )
    if request.has("no-cache") or pragma_no_cache:
        return REVALIDATE, "request-no-cache"

    fresh = lifetime > age
    max_age = request.seconds("max-age")
    if max_age is not None and age > max_age:
        # RFC 8246: a reload (max-age=0) need not revalidate a fresh immutable
        # response in a private cache.
        reload = max_age == 0 and not shared and control.has("immutable")
        if not (reload and fresh):
            return REVALIDATE, "request-max-age"
    min_fresh = request.seconds("min-fresh")
    if min_fresh is not None and lifetime - age < min_fresh:
        return REVALIDATE, "request-min-fresh"
    if fresh:
        return STORE_FRESH, "fresh"

    if control.has("must-revalidate") or (
        shared and (control.has("proxy-revalidate") or control.has("s-maxage"))
    ):
        return REVALIDATE, "stale-must-revalidate"
    if min_fresh is not None:
        return REVALIDATE, "request-min-fresh"
    # Invalid freshness information grants no stale reuse either.
    if control.invalid & {"max-age", "s-maxage"}:
        return REVALIDATE, "invalid-freshness"
    staleness = age - lifetime
    if request.has("max-stale") and "max-stale" not in request.invalid:
        max_stale = request.seconds("max-stale")
        if max_stale is None or staleness <= max_stale:
            return SERVE_STALE, "request-max-stale"
    # A request max-age without max-stale means stale responses are unwanted.
    window = control.seconds("stale-while-revalidate")
    if max_age is None and window and staleness <= window:
        return SERVE_STALE, "stale-while-revalidate"
    return REVALIDATE, "stale"
