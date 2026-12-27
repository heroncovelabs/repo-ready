"""RFC 9111 Cache-Control parser and freshness/revalidation decision engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

STORE_FRESH = "store_fresh"
REVALIDATE = "revalidate"
SERVE_STALE = "serve_stale"
BYPASS = "bypass"

_DELTA_SECONDS = re.compile(r"[0-9]+\Z")
_AGE_DIRECTIVES = {"max-age", "s-maxage", "stale-while-revalidate"}
_FLAG_DIRECTIVES = {"no-store", "immutable", "public", "must-revalidate"}
# These accept an optional field-name argument, e.g. private="Set-Cookie".
_QUALIFIED_FLAG_DIRECTIVES = {"no-cache", "private"}


@dataclass(frozen=True)
class CacheControl:
    max_age: Optional[int] = None
    s_maxage: Optional[int] = None
    stale_while_revalidate: Optional[int] = None
    no_cache: bool = False
    no_store: bool = False
    immutable: bool = False
    private: bool = False
    public: bool = False
    must_revalidate: bool = False
    malformed: Tuple[str, ...] = ()


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


def _parse_delta_seconds(value: str) -> Optional[int]:
    """Return a non-negative integer, or None for anything else."""
    if not _DELTA_SECONDS.match(value):
        return None
    return int(value)


def parse_age_header(value: Optional[str]) -> Optional[int]:
    """Parse an Age header value; None when missing or malformed."""
    if not isinstance(value, str):
        return None
    return _parse_delta_seconds(_unquote(value.strip()))


def parse_cache_control(value: Optional[str]) -> CacheControl:
    """Parse a request or response Cache-Control header case-insensitively.

    Malformed or negative age directives are ignored and recorded in
    ``malformed``; this function never raises on bad input.
    """
    if not isinstance(value, str):
        return CacheControl()

    ages: dict = {}
    flags = {"no-cache": False, "private": False, "no-store": False,
             "immutable": False, "public": False, "must-revalidate": False}
    malformed = []

    for raw in value.split(","):
        item = raw.strip()
        if not item:
            continue
        name, sep, arg = item.partition("=")
        name = name.strip().lower()
        arg = arg.strip()

        if name in _AGE_DIRECTIVES:
            seconds = _parse_delta_seconds(_unquote(arg)) if sep else None
            if seconds is None:
                malformed.append(item)
            elif name in ages:
                if ages[name] != seconds:
                    # Conflicting duplicates are invalid (RFC 9111 4.2.1).
                    ages[name] = None
                    malformed.append(item)
            else:
                ages[name] = seconds
        elif name in _QUALIFIED_FLAG_DIRECTIVES:
            flags[name] = True
        elif name in _FLAG_DIRECTIVES:
            if sep:
                malformed.append(item)
            else:
                flags[name] = True
        # Unknown directives are ignored.

    return CacheControl(
        max_age=ages.get("max-age"),
        s_maxage=ages.get("s-maxage"),
        stale_while_revalidate=ages.get("stale-while-revalidate"),
        no_cache=flags["no-cache"],
        no_store=flags["no-store"],
        immutable=flags["immutable"],
        private=flags["private"],
        public=flags["public"],
        must_revalidate=flags["must-revalidate"],
        malformed=tuple(malformed),
    )


def freshness_lifetime(response: CacheControl, *, shared: bool) -> int:
    """Freshness lifetime in seconds. Shared caches prefer s-maxage."""
    if shared and response.s_maxage is not None:
        return response.s_maxage
    if response.max_age is not None:
        return response.max_age
    return 0


def current_age(*, now: float, date_value: float, age_value: Optional[int] = 0) -> float:
    """Current age: the Age value plus the time resident in this cache."""
    resident = max(0.0, now - date_value)
    return max(0, age_value or 0) + resident


def decide_action(
    request: CacheControl,
    response: CacheControl,
    *,
    shared: bool,
    age: float,
) -> str:
    """Return store_fresh, revalidate, serve_stale or bypass.

    ``shared`` selects shared-cache rules (s-maxage, private responses are
    not stored). no-store on either side always wins and yields bypass.
    """
    if request.no_store or response.no_store:
        return BYPASS
    if shared and response.private:
        return BYPASS
    if response.no_cache:
        return REVALIDATE

    lifetime = freshness_lifetime(response, shared=shared)
    request_too_old = request.max_age is not None and age > request.max_age
    fresh = age < lifetime and not request_too_old

    if request.no_cache and not (response.immutable and fresh):
        return REVALIDATE
    if fresh:
        return STORE_FRESH
    if request_too_old:
        return REVALIDATE

    # s-maxage implies proxy-revalidate for shared caches (RFC 9111 4.2.1).
    must_revalidate = response.must_revalidate or (
        shared and response.s_maxage is not None
    )
    swr = response.stale_while_revalidate
    if not must_revalidate and swr is not None and (age - lifetime) <= swr:
        return SERVE_STALE
    return REVALIDATE
