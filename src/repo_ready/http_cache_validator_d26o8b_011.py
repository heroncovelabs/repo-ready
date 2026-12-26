"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine.

The parser is lenient: malformed or unknown directives never raise. Malformed
delta-seconds values (negative, non-integer, empty) are ignored and recorded in
``CacheDirectives.malformed`` so callers can inspect them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Tuple

ACTION_STORE_FRESH = "store_fresh"
ACTION_REVALIDATE = "revalidate"
ACTION_SERVE_STALE = "serve_stale"
ACTION_BYPASS = "bypass"

_DELTA_SECONDS_RE = re.compile(r"[0-9]+")
_TOP_LEVEL_COMMA_RE = re.compile(r',(?=(?:[^"]*"[^"]*")*[^"]*$)')

_SECONDS_DIRECTIVES = ("max-age", "s-maxage", "stale-while-revalidate")
_FLAG_DIRECTIVES = (
    "no-cache",
    "no-store",
    "must-revalidate",
    "private",
    "public",
    "immutable",
)


@dataclass(frozen=True)
class CacheDirectives:
    """Parsed Cache-Control directives. Names are case-insensitive."""

    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    must_revalidate: bool = False
    private: bool = False
    public: bool = False
    immutable: bool = False
    malformed: Tuple[str, ...] = field(default_factory=tuple)


def parse_delta_seconds(value: object) -> Optional[int]:
    """Return ``value`` as a non-negative integer, or ``None`` if invalid."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    text = value.strip()
    if not _DELTA_SECONDS_RE.fullmatch(text):
        return None
    return int(text)


def parse_cache_control(header: Optional[str]) -> CacheDirectives:
    """Parse a request or response Cache-Control header value.

    Directive names are matched case-insensitively. ``None``/empty input yields
    default directives. Malformed seconds values are ignored and reported in
    ``malformed``; conflicting duplicate seconds values are also reported.
    """
    if not isinstance(header, str) or not header.strip():
        return CacheDirectives()

    seconds: dict = {}
    flags: dict = {}
    malformed: list = []

    for part in _TOP_LEVEL_COMMA_RE.split(header):
        part = part.strip()
        if not part:
            continue
        name, sep, raw_value = part.partition("=")
        name = name.strip().lower()
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]

        if name in _SECONDS_DIRECTIVES:
            parsed = parse_delta_seconds(value) if sep else None
            if parsed is None:
                malformed.append(part)
                continue
            if name in seconds and seconds[name] != parsed:
                malformed.append(part)
                continue
            seconds[name] = parsed
        elif name in _FLAG_DIRECTIVES:
            flags[name] = True

    return CacheDirectives(
        max_age=seconds.get("max-age"),
        s_maxage=seconds.get("s-maxage"),
        stale_while_revalidate=seconds.get("stale-while-revalidate"),
        no_cache=flags.get("no-cache", False),
        no_store=flags.get("no-store", False),
        must_revalidate=flags.get("must-revalidate", False),
        private=flags.get("private", False),
        public=flags.get("public", False),
        immutable=flags.get("immutable", False),
        malformed=tuple(malformed),
    )


def parse_age_header(value: Optional[str]) -> int:
    """Return the Age header as seconds; invalid or negative values yield 0."""
    parsed = parse_delta_seconds(value)
    return parsed if parsed is not None else 0


def freshness_lifetime(
    directives: CacheDirectives,
    *,
    shared: bool = True,
    date: Optional[int] = None,
    expires: Optional[int] = None,
) -> int:
    """Return the freshness lifetime in seconds for a response.

    Shared caches prefer ``s-maxage`` over ``max-age``; private caches ignore
    ``s-maxage``. Without either directive, ``Expires - Date`` is used when both
    timestamps are known. Otherwise the response has no explicit lifetime (0).
    """
    if shared and directives.s_maxage is not None:
        return directives.s_maxage
    if directives.max_age is not None:
        return directives.max_age
    if expires is not None and date is not None:
        return max(0, expires - date)
    return 0


def current_age(
    age_header: Optional[str] = None,
    *,
    date: Optional[int] = None,
    request_time: Optional[int] = None,
    response_time: Optional[int] = None,
    now: Optional[int] = None,
) -> int:
    """Compute the current age of a stored response in seconds (RFC 9111 4.2.3).

    Missing timestamps contribute 0. Invalid ``Age`` values are treated as 0.
    """
    age_value = parse_age_header(age_header)
    apparent_age = 0
    response_delay = 0
    if date is not None and response_time is not None:
        apparent_age = max(0, response_time - date)
    if request_time is not None and response_time is not None:
        response_delay = max(0, response_time - request_time)
    corrected_age_value = age_value + response_delay
    corrected_initial_age = max(apparent_age, corrected_age_value)
    resident_time = 0
    if now is not None and response_time is not None:
        resident_time = max(0, now - response_time)
    return corrected_initial_age + resident_time


def decide_cache_action(
    response_header: Optional[str],
    request_header: Optional[str] = None,
    *,
    shared: bool = True,
    age: int = 0,
    date: Optional[int] = None,
    expires: Optional[int] = None,
) -> str:
    """Return one of store_fresh, revalidate, serve_stale or bypass.

    Precedence: ``no-store`` (request or response) and ``private`` responses in
    shared caches bypass the cache. ``no-cache`` on either side forces
    revalidation. Otherwise a response within its freshness lifetime (and within
    any request ``max-age``) is stored as fresh. A stale response is served
    stale only while within ``stale-while-revalidate``; else it is revalidated.
    """
    response = parse_cache_control(response_header)
    request = parse_cache_control(request_header)

    if request.no_store or response.no_store:
        return ACTION_BYPASS
    if shared and response.private:
        return ACTION_BYPASS
    if response.no_cache or request.no_cache:
        return ACTION_REVALIDATE

    lifetime = freshness_lifetime(
        response, shared=shared, date=date, expires=expires
    )
    if request.max_age is not None:
        lifetime = min(lifetime, request.max_age)

    if age < lifetime:
        return ACTION_STORE_FRESH

    swr = response.stale_while_revalidate
    if swr is not None and (age - lifetime) <= swr:
        return ACTION_SERVE_STALE
    return ACTION_REVALIDATE
