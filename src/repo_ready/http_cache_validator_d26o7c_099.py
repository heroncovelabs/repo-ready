"""Parse ``Cache-Control`` and decide what an HTTP cache may do (RFC 9111).

Pure standard library.  :func:`parse_cache_control` reads a request or
response ``Cache-Control`` value, :func:`compute_freshness_lifetime` and
:func:`compute_current_age` apply RFC 9111 sections 4.2.1 and 4.2.3, and
:func:`decide_cache_action` returns one of :data:`ACTIONS`:

``bypass``
    The cache must not use or store the response: ``no-store`` on either side
    (which takes precedence over everything else), ``private`` for a shared
    cache, or a request with ``Authorization`` to a shared cache when the
    response has none of ``public``, ``s-maxage`` or ``must-revalidate``.
``revalidate``
    The response must be checked with the origin before it is used.
``store_fresh``
    The response is fresh and may be stored and served.
``serve_stale``
    The response is stale but inside its ``stale-while-revalidate`` window
    (RFC 5861): serve it while revalidating.  The window is
    ``lifetime <= age < lifetime + stale-while-revalidate``.

Headers are mappings whose names are matched case-insensitively and whose
values are a string or a sequence of strings (one per header line).  Times are
seconds since the epoch and are always supplied by the caller; no clock is
read.

A numeric directive whose value is not a non-negative integer is rejected: it
is treated as absent and its name is listed in :attr:`CacheControl.invalid`.
When a directive is repeated, its first occurrence wins.  No heuristic
freshness is applied.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "compute_current_age",
    "compute_freshness_lifetime",
    "decide_cache_action",
    "parse_cache_control",
]

#: The possible cache actions.
ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")

#: Larger delta-seconds values are read as this one (RFC 9111 section 1.2.2).
MAX_DELTA_SECONDS = 2**31

HeaderValue = str | Sequence[str]
Headers = Mapping[str, HeaderValue]

_NUMERIC = ("max-age", "s-maxage", "stale-while-revalidate")

# A list member: commas inside a complete quoted string do not split it, while
# an unterminated quote is an ordinary character so it cannot hide directives.
_MEMBER = re.compile(r'(?:"(?:\\.|[^"\\])*"|[^,"]|")+')
_DIGITS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """The directives of one ``Cache-Control`` field."""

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
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """What the cache should do, and the numbers behind it."""

    action: str
    reason: str
    freshness_lifetime: int
    current_age: float


def _lines(value: object) -> list[str]:
    """Return a header value as a list of header lines."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and all(isinstance(line, str) for line in value):
        return list(value)
    raise TypeError("header value must be a string or a sequence of strings")


def _header(headers: Headers, name: str) -> list[str]:
    """Return every line of the header ``name`` (lower case) in ``headers``."""
    if not isinstance(headers, Mapping):
        raise TypeError("headers must be a mapping")
    lines: list[str] = []
    for key, value in headers.items():
        if not isinstance(key, str):
            raise TypeError("header names must be strings")
        if key.lower() == name:
            lines.extend(_lines(value))
    return lines


def _delta_seconds(text: str) -> int | None:
    """Return ``text`` as delta-seconds, or ``None`` when it is malformed."""
    if not _DIGITS.fullmatch(text):
        return None
    digits = text.lstrip("0") or "0"
    # The length check keeps int() away from arbitrarily long strings.
    if len(digits) > len(str(MAX_DELTA_SECONDS)):
        return MAX_DELTA_SECONDS
    return min(int(digits), MAX_DELTA_SECONDS)


def parse_cache_control(value: HeaderValue | None) -> CacheControl:
    """Parse a request or response ``Cache-Control`` value.

    Directive names are case-insensitive, numeric values may be quoted and
    unknown directives are ignored.  The field-name forms of ``no-cache`` and
    ``private`` are treated as the unqualified directives.

    Raises:
        TypeError: ``value`` is not ``None``, a string or a sequence of strings.
    """
    found: dict[str, str | None] = {}
    for line in _lines(value):
        for member in _MEMBER.findall(line):
            name, equals, argument = member.strip().partition("=")
            name = name.strip().lower()
            if name:
                found.setdefault(name, argument if equals else None)

    numbers: dict[str, int | None] = {}
    invalid: list[str] = []
    for name in _NUMERIC:
        if name not in found:
            continue
        argument = found[name] or ""
        if len(argument) >= 2 and argument[0] == argument[-1] == '"':
            argument = argument[1:-1]
        numbers[name] = _delta_seconds(argument)
        if numbers[name] is None:
            invalid.append(name)

    return CacheControl(
        max_age=numbers.get("max-age"),
        s_maxage=numbers.get("s-maxage"),
        stale_while_revalidate=numbers.get("stale-while-revalidate"),
        no_cache="no-cache" in found,
        no_store="no-store" in found,
        immutable="immutable" in found,
        private="private" in found,
        public="public" in found,
        must_revalidate="must-revalidate" in found,
        proxy_revalidate="proxy-revalidate" in found,
        invalid=tuple(invalid),
    )


def _check_time(name: str, value: object) -> None:
    """Require ``value`` to be a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _http_date(lines: list[str]) -> float | None:
    """Return the first line as epoch seconds, or ``None`` if unreadable."""
    if not lines:
        return None
    try:
        parsed = parsedate_to_datetime(lines[0].strip())
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def compute_freshness_lifetime(
    response_headers: Headers,
    *,
    shared: bool,
    response_time: float | None = None,
) -> int:
    """Return how many seconds the response stays fresh.

    The first available source is used: ``s-maxage`` (shared caches only),
    ``max-age``, then ``Expires`` minus ``Date`` (``response_time`` stands in
    for a missing or unreadable ``Date``).  The result is 0 when there is no
    usable source, including an unreadable ``Expires``.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: ``response_time`` is not finite.
    """
    if not isinstance(shared, bool):
        raise TypeError("shared must be a bool")
    if response_time is not None:
        _check_time("response_time", response_time)
    control = parse_cache_control(_header(response_headers, "cache-control"))
    if shared and control.s_maxage is not None:
        return control.s_maxage
    if control.max_age is not None:
        return control.max_age
    expires = _http_date(_header(response_headers, "expires"))
    date = _http_date(_header(response_headers, "date"))
    if date is None:
        date = response_time
    if expires is None or date is None:
        return 0
    return min(max(0, int(expires - date)), MAX_DELTA_SECONDS)


def compute_current_age(
    response_headers: Headers,
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
) -> float:
    """Return the age of a stored response in seconds (RFC 9111 4.2.3).

    ``request_time`` defaults to ``response_time``.  A malformed ``Age`` or
    ``Date`` header is ignored, and negative intervals count as 0.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: a time is not finite.
    """
    _check_time("now", now)
    _check_time("response_time", response_time)
    if request_time is None:
        request_time = response_time
    _check_time("request_time", request_time)

    age_lines = _header(response_headers, "age")
    # Only the first member of a list-valued Age counts (section 5.1).
    age_text = age_lines[0].split(",")[0].strip() if age_lines else ""
    age_value = _delta_seconds(age_text) or 0
    date = _http_date(_header(response_headers, "date"))
    apparent_age = 0.0 if date is None else max(0.0, response_time - date)
    corrected_age = age_value + max(0.0, response_time - request_time)
    resident_time = max(0.0, now - response_time)
    return float(max(apparent_age, corrected_age) + resident_time)


def decide_cache_action(
    response_headers: Headers,
    request_headers: Headers | None = None,
    *,
    shared: bool,
    now: float,
    response_time: float,
    request_time: float | None = None,
) -> CacheDecision:
    """Decide what a shared or private cache should do with a response.

    A request ``no-cache`` or an exceeded request ``max-age`` forces
    revalidation, and a request ``max-age`` also rules out stale responses.
    The exception is a fresh ``immutable`` response in a private cache, which
    is not revalidated for ``max-age=0`` (an ordinary reload, RFC 8246).
    Stale responses are never served under ``must-revalidate``, nor by a
    shared cache under ``proxy-revalidate`` or ``s-maxage``.

    Raises:
        TypeError: an argument has the wrong type.
        ValueError: a time is not finite.
    """
    request_headers = {} if request_headers is None else request_headers
    lifetime = compute_freshness_lifetime(
        response_headers, shared=shared, response_time=response_time
    )
    age = compute_current_age(
        response_headers,
        now=now,
        response_time=response_time,
        request_time=request_time,
    )
    response = parse_cache_control(_header(response_headers, "cache-control"))
    request = parse_cache_control(_header(request_headers, "cache-control"))
    authorized = bool(_header(request_headers, "authorization"))
    fresh = age < lifetime

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if response.no_store or request.no_store:
        return decision("bypass", "no-store")
    if shared and response.private:
        return decision("bypass", "private response in a shared cache")
    if (
        shared
        and authorized
        and not (response.public or response.must_revalidate)
        and response.s_maxage is None
    ):
        return decision("bypass", "authorized request in a shared cache")
    if response.no_cache or request.no_cache:
        return decision("revalidate", "no-cache")
    immutable_reload = (
        not shared and fresh and response.immutable and request.max_age == 0
    )
    if request.max_age is not None and age > request.max_age and not immutable_reload:
        return decision("revalidate", "request max-age exceeded")
    if fresh:
        return decision("store_fresh", "fresh")
    forbids_stale = (
        response.must_revalidate
        or request.max_age is not None
        or (shared and (response.proxy_revalidate or response.s_maxage is not None))
    )
    window = response.stale_while_revalidate
    if not forbids_stale and window is not None and age - lifetime < window:
        return decision("serve_stale", "within stale-while-revalidate")
    return decision("revalidate", "stale")
