"""Parse ``Cache-Control`` headers and decide what an HTTP cache should do.

This module implements the parts of RFC 9111 (HTTP Caching), RFC 5861
(``stale-while-revalidate``) and RFC 8246 (``immutable``) needed to answer
one question for a stored response: may it be served as-is, served stale
while it is revalidated in the background, must it be revalidated first, or
must the cache be bypassed entirely?

Parsing
-------
:func:`parse_cache_control` accepts a header value (or several header field
lines) and returns a :class:`CacheControl`.  Directive names are matched
case-insensitively, quoted values are unquoted, commas inside quoted strings
do not split directives, and unknown directives are ignored as RFC 9111
section 5.2 requires.  Recognised directives are ``max-age``, ``s-maxage``,
``stale-while-revalidate``, ``no-cache``, ``no-store``, ``immutable``,
``private`` and ``public``.  Qualified ``no-cache="..."`` and
``private="..."`` forms are treated like their unqualified forms, which is
the conservative reading allowed by RFC 9111 sections 5.2.2.4 and 5.2.2.7.

Age directives take delta-seconds: one or more ASCII digits.  Negative,
fractional, empty or otherwise non-integer values never raise; the directive
is dropped, its name is added to :attr:`CacheControl.invalid` and a message
is added to :attr:`CacheControl.errors`.  Values above ``2**31`` are clamped
to ``2**31`` (RFC 9111 section 1.2.2).  When a directive repeats, the first
occurrence wins and the repeat is reported as an error.

Decisions
---------
:func:`decide` returns a :class:`CacheDecision` whose ``action`` is one of
:data:`STORE_FRESH`, :data:`SERVE_STALE`, :data:`REVALIDATE` or
:data:`BYPASS`.  Rules are applied in this order, so the result is
deterministic:

1. ``no-store`` on the request or the response bypasses the cache.  A shared
   cache also bypasses ``private`` responses, and responses to requests with
   ``Authorization`` unless the response is ``public`` or has ``s-maxage``.
2. A response whose applicable age directive was malformed is treated as
   stale (RFC 9111 section 4.2.1) and must be revalidated.
3. Response ``no-cache`` and request ``no-cache`` require revalidation.
4. A fresh response is served unless the request ``max-age`` is exceeded;
   ``immutable`` fresh responses ignore the request ``max-age``, since that is
   how browsers express a plain reload.
5. A stale response within its ``stale-while-revalidate`` window is served
   stale (unless the request ``max-age`` forbids it); otherwise it must be
   revalidated.

Freshness comes from ``s-maxage`` (shared caches only) or ``max-age``; no
heuristic freshness is applied, so a response with neither has a lifetime of
zero.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

MAX_DELTA_SECONDS = 2**31

_AGE_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")
_DELTA_SECONDS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one request's or response's ``Cache-Control``."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: frozenset[str] = frozenset()
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The action a cache should take, with the numbers it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(header: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in header:
        if escaped:
            escaped = False
        elif in_quotes and char == "\\":
            escaped = True
        elif char == '"':
            in_quotes = not in_quotes
        elif char == "," and not in_quotes:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return re.sub(r"\\(.)", r"\1", value[1:-1])
    return value


def parse_delta_seconds(value: str | None) -> int | None:
    """Return ``value`` as delta-seconds, or ``None`` if it is malformed."""
    if value is None:
        return None
    value = value.strip()
    if not _DELTA_SECONDS.fullmatch(value):
        return None
    return min(int(value), MAX_DELTA_SECONDS)


def parse_cache_control(header: str | Iterable[str] | None) -> CacheControl:
    """Parse a ``Cache-Control`` value, or several field lines, safely."""
    if header is None:
        lines: list[str] = []
    elif isinstance(header, str):
        lines = [header]
    else:
        lines = list(header)

    ages: dict[str, int] = {}
    flags: set[str] = set()
    seen: set[str] = set()
    invalid: set[str] = set()
    errors: list[str] = []

    for line in lines:
        for part in _split_directives(line):
            part = part.strip()
            if not part:
                continue
            name, sep, raw_value = part.partition("=")
            name = name.strip().lower()
            value = _unquote(raw_value.strip()) if sep else None
            if name not in _AGE_DIRECTIVES and name not in _FLAG_DIRECTIVES:
                continue
            if name in seen:
                errors.append(f"{name}: duplicate directive ignored")
                continue
            seen.add(name)
            if name in _FLAG_DIRECTIVES:
                flags.add(name)
                continue
            seconds = parse_delta_seconds(value)
            if seconds is None:
                invalid.add(name)
                errors.append(
                    f"{name}: expected non-negative integer seconds, got {value!r}"
                )
            else:
                ages[name] = seconds

    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=frozenset(invalid),
        errors=tuple(errors),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool = False) -> int:
    """Return the response's freshness lifetime in seconds (RFC 9111 4.2.1)."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date_value: int | None = None,
    age_value: str | int | None = None,
) -> int:
    """Return the stored response's current age (RFC 9111 section 4.2.3).

    Times are seconds since the epoch.  ``date_value`` is the parsed ``Date``
    header (``response_time`` is used when absent) and ``age_value`` is the
    ``Age`` header; a malformed ``Age`` is ignored.
    """
    if isinstance(age_value, int):
        age = max(0, age_value)
    else:
        age = parse_delta_seconds(age_value) or 0
    if date_value is None:
        date_value = response_time
    apparent_age = max(0, response_time - date_value)
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def _has_invalid_freshness(response: CacheControl, shared: bool) -> bool:
    if shared and response.s_maxage is not None:
        return False
    if shared and "s-maxage" in response.invalid:
        return True
    return "max-age" in response.invalid


def decide(
    response: CacheControl,
    age: int,
    *,
    request: CacheControl | None = None,
    shared: bool = False,
    authorization: bool = False,
) -> CacheDecision:
    """Decide how a cache should handle ``response`` at the given ``age``."""
    request = request or CacheControl()
    lifetime = freshness_lifetime(response, shared=shared)

    def result(action: str, reason: str) -> CacheDecision:
        return CacheDecision(action, lifetime, age, reason)

    if response.no_store or request.no_store:
        return result(BYPASS, "no-store")
    if shared and response.private:
        return result(BYPASS, "private response in shared cache")
    if (
        shared
        and authorization
        and not response.public
        and response.s_maxage is None
    ):
        return result(BYPASS, "authorized request in shared cache")
    if _has_invalid_freshness(response, shared):
        return result(REVALIDATE, "malformed freshness directive")
    if response.no_cache:
        return result(REVALIDATE, "response no-cache")
    if request.no_cache:
        return result(REVALIDATE, "request no-cache")

    within_request_max_age = request.max_age is None or age <= request.max_age
    if age < lifetime:
        if within_request_max_age or response.immutable:
            return result(STORE_FRESH, "fresh")
        return result(REVALIDATE, "request max-age exceeded")

    swr = response.stale_while_revalidate
    if swr is not None and age - lifetime <= swr and within_request_max_age:
        return result(SERVE_STALE, "within stale-while-revalidate window")
    return result(REVALIDATE, "stale")
