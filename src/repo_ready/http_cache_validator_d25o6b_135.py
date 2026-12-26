"""Parse HTTP ``Cache-Control`` headers and decide cache actions (RFC 9111).

Pure standard library.  :func:`parse_cache_control` turns a request or
response ``Cache-Control`` field value into a :class:`CacheControl`.
Directive names are matched case-insensitively, quoted arguments may contain
commas (``private="Set-Cookie, X-Id"``), and the first occurrence of a
repeated directive wins (RFC 9111 section 4.2.1).

Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) must be a non-negative integer, optionally
quoted.  A negative, non-integer or missing argument never raises: the
directive's value is left as ``None`` and its name is recorded in
:attr:`CacheControl.malformed`.  Values above ``2**31`` are clamped to
``2**31`` (RFC 9111 section 1.2.2).

:func:`freshness_lifetime` and :func:`current_age` implement sections 4.2.1
and 4.2.3, and :func:`decide_cache_action` combines them into one of four
deterministic actions:

``bypass``
    ``no-store`` on the request or response, or a ``private`` response in a
    shared cache.  ``no-store`` takes precedence over every other directive.
``revalidate``
    ``no-cache`` on the request or response, a request ``max-age`` the
    current age exceeds, or a stale response not covered by
    ``stale-while-revalidate``.
``store_fresh``
    The response is fresh: its freshness lifetime exceeds its current age.
``serve_stale``
    The response is stale by no more than its ``stale-while-revalidate``
    window; serve it while revalidating in the background.

A malformed ``max-age`` or ``s-maxage`` makes the response stale (lifetime
0), as section 4.2.1 encourages; a malformed ``stale-while-revalidate`` or
request ``max-age`` is ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ACTIONS",
    "MAX_DELTA_SECONDS",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_cache_action",
    "freshness_lifetime",
    "parse_cache_control",
]

ACTIONS = ("store_fresh", "revalidate", "serve_stale", "bypass")
MAX_DELTA_SECONDS = 2**31

_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DIGITS = re.compile(r"[0-9]+")
# One comma-separated directive; commas inside quoted strings do not split.
_DIRECTIVE = re.compile(r'(?:[^,"]|"(?:[^"\\]|\\.)*")+')


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` header."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    malformed: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache takes for a stored response, and why."""

    action: str
    reason: str
    freshness_lifetime: int
    age: int


def _parse_delta_seconds(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not _DIGITS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; ``None`` or ``""`` is empty."""
    fields: dict[str, object] = {}
    malformed: list[str] = []
    seen: set[str] = set()
    for item in _DIRECTIVE.findall(header or ""):
        name, sep, value = item.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(value if sep else None)
            if seconds is None:
                malformed.append(name)
            else:
                fields[name.replace("-", "_")] = seconds
        elif name in _FLAG_DIRECTIVES:
            fields[name.replace("-", "_")] = True
    return CacheControl(**fields, malformed=tuple(malformed))


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Seconds a response stays fresh (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage`` over ``max-age``; a private cache
    ignores ``s-maxage``.  Without usable directives the lifetime is 0.
    """
    if shared and "s-maxage" in response.malformed:
        return 0
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    now: float,
    response_time: float,
    request_time: float | None = None,
    date: float | None = None,
    age_header: str | None = None,
) -> int:
    """Current age in whole seconds (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  ``request_time`` and ``date`` default
    to ``response_time``; a missing or malformed ``Age`` header counts as 0.
    """
    if request_time is None:
        request_time = response_time
    if date is None:
        date = response_time
    age_value = _parse_delta_seconds(age_header) or 0
    apparent_age = max(0.0, response_time - date)
    response_delay = max(0.0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0.0, now - response_time)
    return int(corrected_initial_age + resident_time)


def _as_cache_control(value: CacheControl | str | None) -> CacheControl:
    if isinstance(value, CacheControl):
        return value
    return parse_cache_control(value)


def decide_cache_action(
    request: CacheControl | str | None,
    response: CacheControl | str | None,
    *,
    age: int,
    shared: bool,
) -> CacheDecision:
    """Decide how a cache handles a stored ``response`` of the given ``age``.

    ``request`` and ``response`` are header strings or parsed
    :class:`CacheControl` values; see the module docstring for the rules.
    """
    req = _as_cache_control(request)
    resp = _as_cache_control(response)
    lifetime = freshness_lifetime(resp, shared=shared)

    def decision(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, reason, lifetime, age)

    if req.no_store or resp.no_store:
        return decision("bypass", "no-store")
    if shared and resp.private:
        return decision("bypass", "private response in shared cache")
    if resp.no_cache:
        return decision("revalidate", "response no-cache")
    if req.no_cache:
        return decision("revalidate", "request no-cache")
    if req.max_age is not None and age > req.max_age:
        return decision("revalidate", "age exceeds request max-age")
    if lifetime > age:
        reason = "fresh (immutable)" if resp.immutable else "fresh"
        return decision("store_fresh", reason)
    swr = resp.stale_while_revalidate
    if swr is not None and age - lifetime <= swr:
        return decision("serve_stale", "within stale-while-revalidate")
    return decision("revalidate", "stale")
