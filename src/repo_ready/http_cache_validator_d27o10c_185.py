"""RFC 9111 ``Cache-Control`` parsing and cache freshness decisions.

``parse_cache_control`` turns a request or response ``Cache-Control`` field
value into a :class:`CacheControl`. Directive names are matched
case-insensitively, quoted arguments are accepted, and the first occurrence of
a repeated directive wins. Delta-seconds arguments (``max-age``, ``s-maxage``,
``stale-while-revalidate``) that are missing, negative or non-integer are never
raised as errors; they are recorded in :attr:`CacheControl.invalid` instead.

``evaluate_cache`` combines both headers with the response timing to compute
the freshness lifetime (RFC 9111 section 4.2.1) and current age (section
4.2.3), then picks exactly one action:

- ``bypass``: ``no-store`` on either side, ``private`` in a shared cache, or an
  authorized request without ``public``/``s-maxage`` in a shared cache;
- ``revalidate``: ``no-cache``, a request ``max-age`` the age exceeds, or a
  stale response outside its ``stale-while-revalidate`` window;
- ``serve_stale``: a stale response still inside ``stale-while-revalidate``;
- ``store_fresh``: a fresh response that may be served from cache.

Invalid freshness information makes a response stale, as section 4.2.1 advises.
Only the Python standard library is used and the result depends only on the
inputs, so identical inputs always yield identical decisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BYPASS",
    "REVALIDATE",
    "SERVE_STALE",
    "STORE_FRESH",
    "CacheControl",
    "CacheDecision",
    "current_age",
    "decide_action",
    "evaluate_cache",
    "freshness_lifetime",
    "parse_cache_control",
]

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

# RFC 9111 section 1.2.2: delta-seconds beyond this are clamped to it.
_MAX_DELTA_SECONDS = 2**31
_DELTA_SECONDS = re.compile(r"[0-9]+")
_DELTA_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = ("no-cache", "no-store", "immutable", "private", "public")


@dataclass(frozen=True)
class CacheControl:
    """Directives parsed from one ``Cache-Control`` field value."""

    max_age: int | None = None
    s_maxage: int | None = None
    stale_while_revalidate: int | None = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    invalid: tuple[str, ...] = ()


@dataclass(frozen=True)
class CacheDecision:
    """The chosen cache action and the figures it was based on."""

    action: str
    freshness_lifetime: int
    current_age: int
    reason: str


def _split_directives(value: str) -> list[str]:
    """Split on commas that are not inside a quoted string."""
    parts: list[str] = []
    current: list[str] = []
    in_quotes = False
    escaped = False
    for char in value:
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


def _unquote(argument: str) -> str:
    if len(argument) >= 2 and argument[0] == argument[-1] == '"':
        return re.sub(r"\\(.)", r"\1", argument[1:-1])
    return argument


def _parse_delta_seconds(argument: str | None) -> int | None:
    """Return the delta-seconds value, or ``None`` if it is malformed."""
    if argument is None or not _DELTA_SECONDS.fullmatch(argument):
        return None
    return min(int(argument), _MAX_DELTA_SECONDS)


def parse_cache_control(value: str | None) -> CacheControl:
    """Parse a ``Cache-Control`` field value; unknown directives are ignored."""
    deltas: dict[str, int] = {}
    flags: set[str] = set()
    invalid: list[str] = []
    seen: set[str] = set()
    for part in _split_directives(value or ""):
        name, sep, argument = part.partition("=")
        name = name.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if name in _DELTA_DIRECTIVES:
            seconds = _parse_delta_seconds(_unquote(argument.strip()) if sep else None)
            if seconds is None:
                invalid.append(name)
            else:
                deltas[name] = seconds
        elif name in _FLAG_DIRECTIVES:
            flags.add(name)
    return CacheControl(
        max_age=deltas.get("max-age"),
        s_maxage=deltas.get("s-maxage"),
        stale_while_revalidate=deltas.get("stale-while-revalidate"),
        no_cache="no-cache" in flags,
        no_store="no-store" in flags,
        immutable="immutable" in flags,
        private="private" in flags,
        public="public" in flags,
        invalid=tuple(invalid),
    )


def freshness_lifetime(
    response: CacheControl,
    *,
    shared: bool,
    date: int | None = None,
    expires: int | None = None,
) -> int:
    """Return the freshness lifetime in seconds (RFC 9111 section 4.2.1).

    A shared cache prefers ``s-maxage``, then ``max-age``, then
    ``Expires - Date``. A malformed directive that would have been chosen
    yields ``0``, so the response is treated as stale. With no explicit
    information the lifetime is ``0``; heuristic freshness is not applied.
    """
    if shared:
        if "s-maxage" in response.invalid:
            return 0
        if response.s_maxage is not None:
            return response.s_maxage
    if "max-age" in response.invalid:
        return 0
    if response.max_age is not None:
        return response.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    *,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    age: str | None = None,
) -> int:
    """Return the current age in seconds (RFC 9111 section 4.2.3).

    Times are epoch seconds. ``age`` is the raw ``Age`` field value; a
    malformed one is ignored. A missing ``Date`` means the response was
    generated when it was received.
    """
    age_value = _parse_delta_seconds(age.strip() if age is not None else None) or 0
    apparent_age = max(0, response_time - date) if date is not None else 0
    response_delay = max(0, response_time - request_time)
    corrected_initial_age = max(apparent_age, age_value + response_delay)
    resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    lifetime: int,
    age: int,
    authorized: bool = False,
) -> tuple[str, str]:
    """Return ``(action, reason)`` for a response of the given lifetime and age."""
    if request.no_store or response.no_store:
        return BYPASS, "no-store forbids storing the response"
    if shared and response.private:
        return BYPASS, "private response in a shared cache"
    if shared and authorized and not (response.public or response.s_maxage is not None):
        return BYPASS, "authorized request without public or s-maxage"
    if response.no_cache:
        return REVALIDATE, "response no-cache requires revalidation"
    if lifetime > age:
        if response.immutable:
            return STORE_FRESH, "immutable response is fresh"
        if request.no_cache:
            return REVALIDATE, "request no-cache requires revalidation"
        if request.max_age is not None and age > request.max_age:
            return REVALIDATE, "age exceeds request max-age"
        return STORE_FRESH, "response is fresh"
    if request.no_cache:
        return REVALIDATE, "request no-cache requires revalidation"
    window = response.stale_while_revalidate
    if window is not None and age < lifetime + window:
        return SERVE_STALE, "stale within stale-while-revalidate window"
    return REVALIDATE, "response is stale"


def evaluate_cache(
    request_header: str | None,
    response_header: str | None,
    *,
    shared: bool,
    request_time: int,
    response_time: int,
    now: int,
    date: int | None = None,
    expires: int | None = None,
    age: str | None = None,
    authorized: bool = False,
) -> CacheDecision:
    """Parse both ``Cache-Control`` headers and decide the cache action."""
    request = parse_cache_control(request_header)
    response = parse_cache_control(response_header)
    lifetime = freshness_lifetime(response, shared=shared, date=date, expires=expires)
    age_seconds = current_age(
        request_time=request_time,
        response_time=response_time,
        now=now,
        date=date,
        age=age,
    )
    action, reason = decide_action(
        request,
        response,
        shared=shared,
        lifetime=lifetime,
        age=age_seconds,
        authorized=authorized,
    )
    return CacheDecision(action, lifetime, age_seconds, reason)
