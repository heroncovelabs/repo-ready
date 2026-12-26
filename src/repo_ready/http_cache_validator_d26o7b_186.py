"""RFC 9111 ``Cache-Control`` parsing and freshness/revalidation decisions.

The module is pure and standard-library only.  It offers:

* :func:`parse_cache_control` - case-insensitive parsing of request or response
  ``Cache-Control`` header values into a :class:`CacheControl`.
* :func:`parse_delta_seconds` - strict delta-seconds parsing.  A value is
  malformed when it is missing, empty, negative, or contains anything other
  than the digits ``0``-``9`` (optionally wrapped in double quotes).  Values
  above ``2**31`` are valid and clamp to :data:`MAX_DELTA_SECONDS`.
* :func:`freshness_lifetime` - freshness lifetime for a shared or private cache.
* :func:`current_age` - the RFC 9111 section 4.2.3 current age calculation.
* :func:`decide_cache_action` - one of ``store_fresh``, ``serve_stale``,
  ``revalidate`` or ``bypass`` for a stored response.

Malformed age directives are never silently replaced by a default.  A
malformed ``max-age`` or ``s-maxage`` gives a freshness lifetime of zero.  In a
shared cache a malformed ``s-maxage`` does not fall back to ``max-age``; a
private cache ignores ``s-maxage`` whether or not it is malformed.  A malformed
``Age`` header makes the response's age unbounded, so it is never fresh.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "ACTION_BYPASS",
    "ACTION_REVALIDATE",
    "ACTION_SERVE_STALE",
    "ACTION_STORE_FRESH",
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

MAX_DELTA_SECONDS = 2**31

ACTION_STORE_FRESH = "store_fresh"
ACTION_SERVE_STALE = "serve_stale"
ACTION_REVALIDATE = "revalidate"
ACTION_BYPASS = "bypass"
ACTIONS = (ACTION_STORE_FRESH, ACTION_SERVE_STALE, ACTION_REVALIDATE, ACTION_BYPASS)

# Directives whose value is a delta-seconds number.  A malformed value of any of
# these is recorded in ``CacheControl.malformed``.
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")

_DIGITS = re.compile(r"[0-9]+\Z", re.ASCII)


@dataclass(frozen=True)
class CacheControl:
    """Parsed ``Cache-Control`` directives.

    ``max_age``, ``s_maxage`` and ``stale_while_revalidate`` are ``None`` when
    absent *or* malformed; a malformed one is also listed in ``malformed``.
    Field-list arguments (``no-cache="Set-Cookie"``, ``private="X"``) are
    accepted and treated as the whole directive, which is the conservative reading.
    """

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    immutable: bool = False
    malformed: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class CacheDecision:
    """Outcome of :func:`decide_cache_action`."""

    action: str
    freshness_lifetime: int
    current_age: float


def parse_delta_seconds(value: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` when it is malformed.

    The value may be wrapped in double quotes.  Anything else (``None``, empty,
    a sign, whitespace, a fraction, or non-ASCII digits) is malformed.
    """
    if value is None:
        return None
    text = value
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if not _DIGITS.match(text):
        return None
    return min(int(text), MAX_DELTA_SECONDS)


def _split_directives(text: str) -> list[str]:
    """Split on commas that are outside quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    in_quotes = False
    escaped = False
    for ch in text:
        if in_quotes:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = False
        elif ch == '"':
            in_quotes = True
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [part.strip() for part in parts if part.strip()]


def _join_values(value: str | Iterable[str] | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return ",".join(item for item in value if item)


def parse_cache_control(value: str | Iterable[str] | None) -> CacheControl:
    """Parse one or more ``Cache-Control`` field values.

    Directive names are matched case-insensitively.  Unknown directives are
    ignored.  Repeated delta-seconds directives must agree; if they do not, the
    directive is treated as malformed.
    """
    seen: dict[str, list[int | None]] = {name: [] for name in _DELTA_DIRECTIVES}
    flags = {
        "no-cache": False,
        "no-store": False,
        "private": False,
        "public": False,
        "must-revalidate": False,
        "immutable": False,
    }
    for part in _split_directives(_join_values(value)):
        name, sep, arg = part.partition("=")
        name = name.strip().lower()
        if name in seen:
            seen[name].append(parse_delta_seconds(arg if sep else None))
        elif name in flags:
            flags[name] = True

    numbers: dict[str, int | None] = {}
    malformed: set[str] = set()
    for name, results in seen.items():
        if not results:
            numbers[name] = None
        elif None in results or len(set(results)) > 1:
            numbers[name] = None
            malformed.add(name)
        else:
            numbers[name] = results[0]

    return CacheControl(
        max_age=numbers["max-age"],
        s_maxage=numbers["s-maxage"],
        stale_while_revalidate=numbers["stale-while-revalidate"],
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        private=flags["private"],
        public=flags["public"],
        must_revalidate=flags["must-revalidate"],
        immutable=flags["immutable"],
        malformed=frozenset(malformed),
    )


def _header(headers: Mapping[str, str | Iterable[str] | None] | None, name: str) -> str | None:
    """Look up a header case-insensitively; repeated values are comma-joined."""
    if not headers:
        return None
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            if value is None:
                return None
            return _join_values(value)
    return None


def _epoch(value: str | None) -> float | None:
    """Parse an HTTP-date to epoch seconds, or ``None`` if it is invalid."""
    if value is None:
        return None
    try:
        parsed = parsedate_to_datetime(value.strip())
    except (TypeError, ValueError, IndexError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def freshness_lifetime(
    response_headers: Mapping[str, str | Iterable[str] | None],
    *,
    shared: bool,
    response_time: float | None = None,
) -> int:
    """Return the freshness lifetime in whole seconds (RFC 9111 section 4.2.1).

    Order of precedence:

    1. In a shared cache, a valid ``s-maxage``; a malformed one yields ``0``.
    2. A valid ``max-age``; a malformed one yields ``0``.
    3. ``Expires`` minus ``Date``; an invalid ``Expires`` yields ``0``.  A
       missing or invalid ``Date`` uses ``response_time`` when it is given.
    4. Otherwise ``0``.
    """
    cc = parse_cache_control(_header(response_headers, "Cache-Control"))
    if shared:
        if "s-maxage" in cc.malformed:
            return 0
        if cc.s_maxage is not None:
            return cc.s_maxage
    if "max-age" in cc.malformed:
        return 0
    if cc.max_age is not None:
        return cc.max_age

    expires_raw = _header(response_headers, "Expires")
    if expires_raw is None:
        return 0
    expires = _epoch(expires_raw)
    if expires is None:
        return 0
    date = _epoch(_header(response_headers, "Date"))
    if date is None:
        date = response_time
    if date is None:
        return 0
    return max(0, min(math.floor(expires - date), MAX_DELTA_SECONDS))


def current_age(
    response_headers: Mapping[str, str | Iterable[str] | None],
    *,
    request_time: float,
    response_time: float,
    now: float,
) -> float:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    A missing ``Age`` header counts as zero.  A malformed ``Age`` header
    counts as infinite, so the response is not treated as fresh.  Times are
    epoch seconds.
    """
    date = _epoch(_header(response_headers, "Date"))
    if date is None:
        date = response_time
    apparent_age = max(0.0, response_time - date)

    age_raw = _header(response_headers, "Age")
    if age_raw is None:
        age_value: float = 0.0
    else:
        parsed_age = parse_delta_seconds(age_raw)
        age_value = math.inf if parsed_age is None else float(parsed_age)

    response_delay = max(0.0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = max(0.0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_headers: Mapping[str, str | Iterable[str] | None],
    request_headers: Mapping[str, str | Iterable[str] | None] | None = None,
    *,
    shared: bool,
    request_time: float,
    response_time: float,
    now: float,
) -> CacheDecision:
    """Decide what a cache does with a stored response for a new request.

    Checks run in this order, and the first match wins:

    1. ``bypass`` - ``no-store`` on the request or the response, which takes
       precedence over every other directive.  A shared cache also bypasses a
       ``private`` response.
    2. ``revalidate`` - ``no-cache`` on the request or the response, a request
       ``max-age`` the current age exceeds, or a stale response that must not be
       served stale (``must-revalidate``, or no ``stale-while-revalidate`` window).
    3. ``store_fresh`` - the response is still fresh.
    4. ``serve_stale`` - the response is stale but within its
       ``stale-while-revalidate`` window, and may be served while revalidating.
    5. ``revalidate`` - otherwise.
    """
    resp = parse_cache_control(_header(response_headers, "Cache-Control"))
    req = parse_cache_control(_header(request_headers, "Cache-Control"))
    lifetime = freshness_lifetime(response_headers, shared=shared, response_time=response_time)
    age = current_age(
        response_headers,
        request_time=request_time,
        response_time=response_time,
        now=now,
    )

    def done(action: str) -> CacheDecision:
        return CacheDecision(action=action, freshness_lifetime=lifetime, current_age=age)

    if req.no_store or resp.no_store:
        return done(ACTION_BYPASS)
    if shared and resp.private:
        return done(ACTION_BYPASS)
    if req.no_cache or resp.no_cache:
        return done(ACTION_REVALIDATE)
    if "max-age" in req.malformed:
        return done(ACTION_REVALIDATE)
    if req.max_age is not None and age > req.max_age:
        return done(ACTION_REVALIDATE)
    if age < lifetime:
        return done(ACTION_STORE_FRESH)
    if resp.must_revalidate:
        return done(ACTION_REVALIDATE)
    window = resp.stale_while_revalidate or 0
    if window > 0 and age - lifetime < window:
        return done(ACTION_SERVE_STALE)
    return done(ACTION_REVALIDATE)
