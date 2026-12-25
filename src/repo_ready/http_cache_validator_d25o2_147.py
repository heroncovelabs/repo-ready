"""RFC 9111 Cache-Control parsing and cache freshness decisions.

``parse_cache_control`` turns a ``Cache-Control`` header value into a
:class:`CacheControl` record. Directive names are matched case-insensitively
and quoted arguments may contain commas. Delta-seconds arguments (``max-age``,
``s-maxage``, ``stale-while-revalidate``) must be non-negative integers;
anything else is recorded in :attr:`CacheControl.malformed` instead of
raising, and the directive value is left unset.

``freshness_lifetime`` and ``current_age`` follow RFC 9111 sections 4.2.1 and
4.2.3. ``decide`` combines them into one deterministic action:

- ``bypass``: ``no-store`` on either side, or a ``private`` response in a
  shared cache; the response must not be stored or served from cache;
- ``store_fresh``: the stored response is fresh and may be served as is;
- ``serve_stale``: the response is stale but inside its
  ``stale-while-revalidate`` window, so it may be served while revalidating
  in the background;
- ``revalidate``: the response must be validated with the origin first.

A malformed ``max-age`` or ``s-maxage`` makes the response stale (RFC 9111
section 4.2.1); a malformed ``stale-while-revalidate`` is ignored. Only the
Python standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide",
    "freshness_lifetime",
    "parse_cache_control",
    "parse_delta_seconds",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")

# One directive: a token name, optionally followed by a token or quoted value.
_DIRECTIVE_RE = re.compile(
    r'[\s,]*([^\s=,"]+)\s*(?:=\s*("(?:[^"\\]|\\.)*"|[^\s,"]*))?\s*(?:,|$)'
)
_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Parsed Cache-Control directives; ``None`` means absent or malformed."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()
    extensions: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class CacheDecision:
    """The action chosen by :func:`decide` and the numbers behind it."""

    action: str
    freshness_lifetime: float
    current_age: float
    reasons: tuple[str, ...]


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is not one."""
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS_RE.fullmatch(value):
        return None
    return int(value)


def _split_directives(header: str) -> list[tuple[str, str | None]] | None:
    directives: list[tuple[str, str | None]] = []
    pos = 0
    while pos < len(header):
        if not header[pos:].strip(" \t,"):
            break
        match = _DIRECTIVE_RE.match(header, pos)
        if match is None or match.end() == pos:
            return None
        directives.append((match.group(1).lower(), match.group(2)))
        pos = match.end()
    return directives


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a Cache-Control header value without ever raising on bad input."""
    if not header or not isinstance(header, str):
        return CacheControl()
    directives = _split_directives(header)
    if directives is None:
        return CacheControl(malformed=("cache-control",))

    deltas: dict[str, int | None] = {}
    flags: set[str] = set()
    malformed: list[str] = []
    extensions: dict[str, str | None] = {}
    for name, value in directives:
        if name in _DELTA_DIRECTIVES:
            seconds = parse_delta_seconds(value)
            if seconds is None or (name in deltas and deltas[name] != seconds):
                # Unparseable or conflicting duplicates invalidate the directive.
                deltas[name] = None
                if name not in malformed:
                    malformed.append(name)
            else:
                deltas.setdefault(name, seconds)
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
        else:
            extensions[name] = value

    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        malformed=tuple(malformed),
        extensions=extensions,
    )


def _check_seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    expires: float | None = None,
    date: float | None = None,
) -> float:
    """Return the response freshness lifetime in seconds (RFC 9111 4.2.1).

    ``expires`` and ``date`` are epoch seconds from the Expires and Date
    headers. No heuristic freshness is applied: without explicit information
    the lifetime is 0.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if "max-age" in response.malformed:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, _check_seconds(expires, "expires") - _check_seconds(date, "date"))
    return 0


def current_age(
    *,
    date_value: float,
    request_time: float,
    response_time: float,
    now: float,
    age_header: str | None = None,
) -> float:
    """Return the current age in seconds (RFC 9111 4.2.3).

    All times are epoch seconds. A missing or malformed Age header counts
    as 0.
    """
    date_value = _check_seconds(date_value, "date_value")
    request_time = _check_seconds(request_time, "request_time")
    response_time = _check_seconds(response_time, "response_time")
    now = _check_seconds(now, "now")
    if request_time > response_time or response_time > now:
        raise ValueError("expected request_time <= response_time <= now")

    age_value = parse_delta_seconds(age_header) or 0
    apparent_age = max(0, response_time - date_value)
    response_delay = response_time - request_time
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    return corrected_initial_age + (now - response_time)


def decide(
    response_header: str | None,
    request_header: str | None = None,
    *,
    age: float = 0,
    shared: bool = False,
    expires: float | None = None,
    date: float | None = None,
) -> CacheDecision:
    """Choose the cache action for a stored response of the given ``age``."""
    age = _check_seconds(age, "age")
    if age < 0:
        raise ValueError("age must be non-negative")
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)
    lifetime = freshness_lifetime(response, shared=shared, expires=expires, date=date)
    reasons = [f"{name}: malformed directive ignored" for name in response.malformed]
    reasons += [f"request {name}: malformed directive ignored" for name in request.malformed]

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, (*reasons, reason))

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store forbids caching")
    if shared and response.private:
        return result(BYPASS, "private response must not be stored by a shared cache")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache requires validation")

    fresh = age < lifetime
    if fresh and response.immutable:
        return result(STORE_FRESH, "immutable response is fresh")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache requires validation")
    if request.max_age is not None and age > request.max_age:
        return result(REVALIDATE, "age exceeds request max-age")
    if fresh:
        return result(STORE_FRESH, "response is fresh")

    swr = response.stale_while_revalidate
    if swr is not None and age < lifetime + swr:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "response is stale")
